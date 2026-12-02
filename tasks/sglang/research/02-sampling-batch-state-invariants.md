# 第二阶（进阶方向 1）：修复 `SamplingBatchInfo` 动态缩容时的 `top_p` / `min_p` 状态粘滞退化

> **涉及模块**：`python/sglang/srt/sampling/sampling_batch_info.py`、`python/sglang/srt/managers/schedule_batch.py`、`python/sglang/srt/layers/sampler.py`
> **技术层级**：连续批处理（Continuous Batching）状态机不变量（State Invariant）与采样快慢路径调度
> **硬件需求**：**纯 CPU 环境即可 100% 完成开发与单元测试验证**（无需本地 GPU）
> **直接前序参考**：[PR #50400 (`4a909c3ba6`)](https://github.com/sgl-project/sglang/pull/50400) — `[Perf] sampling: Re-derive the top-k flags when a running batch drops rows`

> **2026-11-19 结论**：⚪ **PR 已主动关闭**。BBuf review agent 要求 current main 上的 E2E 数据；实测（main `981becd7af` vs main+PR，Qwen3-8B，1×L40S，bench_serving oai-chat + 每请求采样参数，640 条 × 256 输出，并发 32，交替 3 轮）输出吞吐中位数：对照 1063.2 vs 1063.5，2% min_p 1047.7 vs 1047.6，2% top_p 1050.3 vs 1050.5，轮间波动约 0.2%，无可测收益。原因：flag 卡住时多跑的只是几个采样 kernel，相对约 24 ms 的 decode step 可忽略。行为结论（flag 会粘住）仍成立，但不值得占用 review。
>
> **2026-11-17 状态更新**：🟡 **已实现并提交 [PR #50978](https://github.com/sgl-project/sglang/pull/50978)，当前 Open，尚未合入**。分支 `perf/sampling-refresh-top-p-min-p-flags` 基于 `e55e2eeb1f`，提交 `72e5dae046`。实现将 top-p / top-k / min-p 的 request-derived flags 统一交给 `_sampling_flags(...)` 推导，并在 `ScheduleBatch.filter_batch` 后按保留请求刷新；回归测试验证过滤后的全部 sampling flags 与由保留请求直接构造的新 batch 完全一致。

---

## 一、 背景与核心问题剖析

### 1. SGLang 连续批处理的采样元数据生命周期
在 SGLang 的 `Scheduler` 中，每个运行中的 Batch 持有一个 `SamplingBatchInfo` 对象（定义在 `python/sglang/srt/sampling/sampling_batch_info.py`），它维护了一组**批次级布尔快路径标志（Batch-wide Sampling Flags）**：
- `is_all_greedy`: 是否所有请求都是 Greedy（`top_k <= 1`）
- `is_any_greedy`: 是否有任意请求是 Greedy
- `need_top_k_sampling`: 是否有任意请求开启了 `top_k != -1`
- `need_top_p_sampling`: 是否有任意请求开启了 `top_p != 1.0`
- `need_min_p_sampling`: 是否有任意请求开启了 `min_p > 0`
- `npu_top_k_top_p_eligible`: NPU 融合采样准入标志
- `max_top_k`: 当所有请求都限制了 `top_k` 时的上界（用于避免全词表 `sort`）

这些标志决定了 `Sampler.forward()`（`python/sglang/srt/layers/sampler.py`）在每一步 Decode 时走哪条内核路径：
1. **最快路径 (`is_all_greedy == True`)**：直接跑单次 `sampler_argmax(logits)`，连 Softmax 都不用算；
2. **次快路径 (`simple_sampling_case == True`)**：当 `not need_top_p_sampling and not need_top_k_sampling and not need_min_p_sampling` 时（例如带 `temperature` 但不带 `top_k/top_p/min_p`，或 RL 训练采样），直接走 `sampling_from_probs_torch` 或确定性 Gumbel Trick `_sample_from_logprobs`；
3. **复合采样路径 (`need_min_p_sampling == False`)**：调用单个融合算子 `top_k_top_p_sampling_from_probs`；
4. **最慢路径 (`need_min_p_sampling == True`)**：在 FlashInfer 后端下，必须**串行启动 3 个全词表 Kernel**：
   ```python
   # python/sglang/srt/layers/sampler.py:412-416
   probs = top_p_renorm_prob(probs, sampling_info.top_ps)
   probs = top_k_renorm_prob(probs, sampling_info.top_ks)
   batch_next_token_ids = min_p_sampling_from_probs(probs, sampling_info.min_ps)
   ```

---

### 2. 前序 PR `#50400` 做了什么，又漏掉了什么？

在连续批处理过程中：
- 当新请求加入时，`merge_batch` 用 `|=` 和 `&=` 更新了上述所有标志；
- **当某个请求生成完毕退出 Batch 时**，`ScheduleBatch.filter_batch` 会调用 `SamplingBatchInfo.filter_batch`。

在 [PR #50400](https://github.com/sgl-project/sglang/pull/50400)（2026-11-13 合入）之前，`filter_batch` 根本没有更新任何布尔标志！这意味着只要 Batch 里曾经混入过一个特殊请求，哪怕它 1 个 Token 后就退出了，整個长驻运行 Batch 的标志位也会**永久粘滞（Sticky）**，直到所有请求全部跑完清空。

`#50400` 的作者意识到了这个问题，于是在 `sampling_batch_info.py` 中新增了 `_top_k_flags(top_ks)` 和 `refresh_top_k_flags(top_ks)`，并在 `ScheduleBatch.filter_batch` 中调用：

```python
# python/sglang/srt/sampling/sampling_batch_info.py:300-309
        ret = cls(
            temperatures=temperatures,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            sampling_seed=sampling_seed,
            need_top_p_sampling=any(r.sampling_params.top_p != 1.0 for r in reqs),
            need_min_p_sampling=any(r.sampling_params.min_p > 0 for r in reqs),
            **_top_k_flags([r.sampling_params.top_k for r in reqs]),
```

```python
# python/sglang/srt/managers/schedule_batch.py:3416-3419
        self.sampling_info.filter_batch(keep_indices, keep_indices_device)
        self.sampling_info.refresh_top_k_flags(
            [req.sampling_params.top_k for req in self.reqs]
        )
```

**但是，仔细看上面第 306–307 行！`#50400` 只抽取了与 `top_k` 相关的 5 个字段，却把同处一室的 `need_top_p_sampling` 和 `need_min_p_sampling` 彻底漏掉了！**

---

### 3. 漏掉 `need_top_p_sampling` 和 `need_min_p_sampling` 带来的真实线上性能退化

#### 场景 A：单个 `min_p > 0` 请求污染整个 Running Batch（触发 3x Kernel 慢路径）
1. 假设线上正在跑一个 64 并发的常驻 Decode Batch，其中 63 个请求使用标准 `top_p=0.9, min_p=0.0`，只有 1 个短请求使用了 `min_p=0.05`；
2. `merge_batch` 将 `sampling_info.need_min_p_sampling` 置为 `True`；
3. 几步之后，这个带 `min_p=0.05` 的短请求生成结束，通过 `ScheduleBatch.filter_batch` 移出 Batch；
4. 此时剩余 63 个请求的 `min_p` 全是 `0.0`，但因为 `filter_batch` 没有重算 `need_min_p_sampling`，它**一直保持为 `True`**；
5. 结果：在后续几百甚至上千个 Decode Step 中，这 63 个普通请求每一步都不能走单算子 `top_k_top_p_sampling_from_probs`，而是被迫在每一步串行执行 `top_p_renorm_prob` -> `top_k_renorm_prob` -> `min_p_sampling_from_probs` 三个全词表（`[63, 151936]`）算子！

#### 场景 B：单个 `top_p < 1.0` 请求污染 `simple_sampling_case`（打断 RL On-Policy 确定性快路径与 Pure-Temperature 快路径）
1. 当剩余请求的 `top_k == -1`（`TOP_K_ALL`）、`top_p == 1.0`、`min_p == 0.0` 时（例如 RL Rollout 采样或纯温度采样），原本 `#50400` 刷掉了 `need_top_k_sampling`，期望让 Batch 回到 `simple_sampling_case = True`；
2. 但只要之前有过一个 `top_p < 1.0` 或 `min_p > 0` 的请求退出，`need_top_p_sampling` 或 `need_min_p_sampling` 依然粘滞在 `True`，导致 `simple_sampling_case` 永远为 `False`；
3. 在 `Sampler.forward`（第 266–280 行）中，这不仅会让普通采样多跑一遍核函数，还会让 `self.use_log_softmax_logprob and self.enable_deterministic` 的 RL On-Policy 请求**掉出 `_sample_from_logprobs` 快路径**，退化到对 `[B, 151936]` 做全词表 `probs.sort(dim=-1, descending=True)`！

---

## 二、 PR #50978 的实际实现

### 1. 修改 `python/sglang/srt/sampling/sampling_batch_info.py`

保留 `_top_k_flags`，新增 `_sampling_flags(top_ps, top_ks, min_ps)` 作为全部 request-derived sampling flags 的统一推导入口：

```python
def _sampling_flags(
    top_ps: List[float],
    top_ks: List[int],
    min_ps: List[float],
) -> Dict[str, Any]:
    return {
        "need_top_p_sampling": any(p != 1.0 for p in top_ps),
        "need_min_p_sampling": any(p > 0 for p in min_ps),
        **_top_k_flags(top_ks),
    }
```

具体调用关系：

- `from_schedule_batch` 从请求提取 `top_ps_host`、`top_ks_host`、`min_ps_host`，构造 device tensors 时复用这些列表，并通过 `_sampling_flags(...)` 初始化 flags；
- 原 `refresh_top_k_flags` 扩展并重命名为 `refresh_sampling_flags`；
- `ScheduleBatch.filter_batch` 在过滤 device tensors 后，将保留请求的 top-p / top-k / min-p 传入刷新方法；
- 回归测试覆盖保留 top-p 请求、保留 min-p 请求、只保留纯温度请求三种情况，断言全部 flags 与 fresh batch 恒等。

---

## 三、 单元测试设计（符合 `.claude/rules/unit-test-admission.md`）

打开 `test/registered/unit/sampling/test_sampling_batch_info.py`（第 840–900 行）：
- 这是一个注册在 `base-a-test-cpu` 的纯 CPU 单元测试文件；
- 符合单测准入标准第 2 条：**“Boundary or invariant tests whose expected value is derived from a mathematical or structural property（过滤后的 Batch 状态必须等价于由剩余请求直接构造的新 Batch 状态）”**。
- 我们可以在 `TestFromScheduleBatch` 中补充测试：
  1. 包含 `(top_p=0.9, min_p=0.0)` 与 `(top_p=1.0, min_p=0.05)` 的混合 Batch，在 `filter_batch` 移除第 2 个请求后，`need_min_p_sampling` 恢复为 `False`；移除第 1 个请求后，`need_top_p_sampling` 恢复为 `False`；
  2. 当带 `top_p=0.9` 和 `min_p=0.1` 的请求都退出、只剩纯温度请求 `(top_k=-1, top_p=1.0, min_p=0.0)` 时，`need_top_k_sampling`、`need_top_p_sampling`、`need_min_p_sampling` 全部恢复为 `False`（重新进入 `simple_sampling_case` 快路径）。

---

## 四、 已提交 PR

**PR Title:**
```text
[Perf] sampling: Re-derive top-p and min-p flags when filtering a batch
```

**PR Description:**
```markdown
## Motivation

#50400 added `refresh_top_k_flags` in `ScheduleBatch.filter_batch` so a finished request no longer leaves `need_top_k_sampling` / `max_top_k` sticky for the rest of the running batch.

However, `need_top_p_sampling` (`any(top_p != 1.0)`) and `need_min_p_sampling` (`any(min_p > 0)`) are still never refreshed when rows drop out in `filter_batch`:
1. A single finished request with `min_p > 0` permanently keeps `need_min_p_sampling = True` for the remaining batch, forcing every subsequent decode step onto the 3-kernel FlashInfer chain (`top_p_renorm_prob` -> `top_k_renorm_prob` -> `min_p_sampling_from_probs`) instead of the single fused `top_k_top_p_sampling_from_probs` kernel.
2. A finished request with `top_p < 1.0` or `min_p > 0` prevents a remaining pure-temperature batch from returning to `simple_sampling_case = True` (and forces RL on-policy deterministic sampling off the `_sample_from_logprobs` fast path into a full-vocab sort).

## Modifications

- Extend the post-filter flag refresh in `SamplingBatchInfo` / `ScheduleBatch.filter_batch` so `need_top_p_sampling` and `need_min_p_sampling` are re-derived alongside the top-k flags from the kept requests, matching `SamplingBatchInfo.from_schedule_batch`.
- Add unit tests in `test/registered/unit/sampling/test_sampling_batch_info.py` verifying that `filter_batch` + refresh matches a fresh batch across `top_k`, `top_p`, and `min_p` combinations.
```
