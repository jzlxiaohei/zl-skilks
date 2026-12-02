# SGLang 性能候选验证计划：Scheduler Python 热路径、DP 协调与 Logprob 物化

> **调查快照**：`sgl-project/sglang@6321f714ddd9c5da511b0cfefa0ebabc4277cf36`（2026-11-17）
> **定位**：先重构问题、定位瓶颈并设计最小验证实验；本文不提出代码改动方案。
> **证据范围**：当前代码、仓库测试与 profiling 入口、Git 历史、相关 PR / Issue，以及可复现的纯 Python 下界微基准。

> **与现有贡献的边界（2026-11-17）**：已合入的 [#48629](https://github.com/sgl-project/sglang/pull/48629)（模型 Q/K norm）和 [#50696](https://github.com/sgl-project/sglang/pull/50696)（Qwen3-Next gate fusion），以及开放的 [#50932](https://github.com/sgl-project/sglang/pull/50932)（mem-cache slot reset），均不覆盖本文三个 scheduler / logprob / DP 协调候选。因此本文候选状态不因这三个 PR 改为“已完成”。

---

## 一、问题重构

“从 benchmark 或火焰图寻找性能优化点”不能直接等价为“看到一个 Python 循环就删除它”。需要先区分四层问题：

1. **观察到的症状**：吞吐下降、TTFT / TPOT / ITL 上升，或 scheduler 暴露在 GPU forward 之外。
2. **瓶颈解释**：Python 扫描、Python 对象物化、collective、D2H 同步或 straggler。
3. **候选手段**：增量维护、批量化、延迟物化或调整协调协议。
4. **真正目标**：减少目标 workload 中无法被 GPU forward 隐藏的 scheduler wall time，而不是单独降低一个微基准数字。

因此，候选必须先通过两道门：

- 在 scheduler stage metrics、CPU profile 或 CPU/GPU 时间线中可见；
- 能用单变量实验排除 GPU、collective、排队策略和 workload 分布等竞争解释。

只有通过测量门槛后，才进入改动设计。

---

## 二、当前仓库提供的测量基础

### 1. 仓库没有现成 flamegraph 产物

当前仓库未提交可直接复用的 flamegraph，因此不能从静态产物声称某条 Python 路径是端到端瓶颈。

### 2. 已有 profiler 与 scheduler 分阶段指标

`docs/docs/developer_guide/benchmark_and_profiling.mdx` 已提供：

- `bench_serving --profile`；
- `SGLANG_TORCH_PROFILER_DIR`；
- `benchmark.one_batch`、`benchmark.offline_throughput`；
- `/start_profile` 与 `/stop_profile`；
- PD disaggregation 下分别 profile prefill / decode worker 的入口。

`python/sglang/srt/observability/scheduler_stage_metrics.py` 将 scheduler wall time划分为互斥阶段：

- `get_next_batch_to_run`
- `run_batch`
- `process_batch_result`
- `process_input_requests`
- `process_queue`
- `idle`

对应 Prometheus counter 为：

```text
sglang:scheduler_stage_seconds_total
```

DP Attention 另有直接指标：

```text
sglang:dp_attention_sync_wait_seconds
```

这使实验可以先回答“时间在哪个阶段暴露”，再进入函数级 py-spy / PyTorch Profiler / NVTX / Nsight 时间线。

---

## 三、候选 1：稳态 Decode 每步扫描整个 Running Batch

### 1. 已确认事实

`python/sglang/srt/managers/scheduler.py:4357-4362` 在每个 scheduler step 无条件执行：

```python
running_bs = running_batch.batch_size()
running_batch.filter_batch()
if running_batch.batch_size() < running_bs:
    running_batch.batch_is_full = False
```

`python/sglang/srt/managers/schedule_batch.py:3335-3350` 在没有预计算 `keep_indices` 时扫描所有请求：

```python
keep_indices = [
    i
    for i in range(len(self.reqs))
    if not self.reqs[i].finished() and self.reqs[i] not in reqs_to_exclude
]
```

`Req.finished()` 当前只是检查 `finished_reason is not None`，所以单次调用很轻，但整体扫描仍是 **O(B) / scheduler step**。

这条扫描与 [PR #46272](https://github.com/sgl-project/sglang/pull/46272) 处理的 O(B²) membership 问题不同：#46272 消除的是列表 membership 造成的二次复杂度；这里关注的是在没有请求结束时，稳态 decode 仍每步扫描整个 batch。

### 2. 可复现的下界微基准

以下微基准只保留 list comprehension、Python method call 和 `finished_reason` 等价判断，不包含真实 `ScheduleBatch` 的其他工作，因此只能作为扫描成本下界：

```python
import timeit

class Req:
    __slots__ = ()

    def finished(self):
        return False

for n in (256, 512, 1024, 2048, 4096):
    reqs = [Req() for _ in range(n)]
    stmt = "[i for i in range(len(reqs)) if not reqs[i].finished()]"
    number = max(1000, 1_000_000 // n)
    samples = timeit.repeat(
        stmt, globals={"reqs": reqs}, number=number, repeat=7
    )
    median_us = sorted(samples)[len(samples) // 2] / number * 1e6
    print(n, median_us)
```

本机结果：

| Batch size | 每次扫描中位耗时 |
| ---: | ---: |
| 256 | 9.9 µs |
| 512 | 20.5 µs |
| 1024 | 44.0 µs |
| 2048 | 90.5 µs |
| 4096 | 185.7 µs |

结果支持线性增长判断，但**不能证明端到端可见**。

### 3. 推断

在大 batch、短 decode step、GPU forward 较短或 overlap 不充分时，这个 O(B) 扫描可能进入 `get_next_batch_to_run` 的暴露时间。

### 4. 未知与最强反证

- 普通常见 batch size 是否足够大；
- 扫描是否已经被 GPU forward 完全隐藏；
- `filter_batch` 之外的调度逻辑是否远大于该扫描；
- 请求结束、retraction、beam tail 和 overlap 生命周期是否要求每步检查，导致可优化空间实际很小。

最强反证是：在 B≤256 的主要生产 workload 中，该扫描在时间线上始终落于 GPU forward 内，移除扫描的理论收益也不会改变 TPOT 或吞吐。

### 5. 最小验证实验

固定模型、输入长度、输出长度和采样参数，使用 decode-only 压力，扫描：

```text
B = 64 / 256 / 512 / 1024
```

每个配置：

1. warmup 后采集 `sglang:scheduler_stage_seconds_total{stage="get_next_batch_to_run"}`；
2. 用 py-spy 统计 `ScheduleBatch.filter_batch` 与 `Req.finished` 栈占比；
3. 用 PyTorch Profiler / NVTX 判断该 CPU span 是否暴露在 GPU forward 之外；
4. 至少重复 5 次，报告中位数与离散程度。

**Go 条件**：高并发配置下扫描稳定占 `get_next_batch_to_run` 的显著比例，并且对应 CPU 时间未被 forward 隐藏。

**No-Go 条件**：只在不现实的 B=2048/4096 微基准中可见，或真实 serving 中始终被 GPU 隐藏。

---

## 四、候选 2：普通 Serving 的 Logprob 结果物化与 Detokenization

### 1. 已确认事实

`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:706-722` 与 `1306-1319` 在返回 logprob 时，将以下结果转为 Python list：

- `next_token_logprobs`
- `next_token_top_logprobs_val`
- `next_token_top_logprobs_idx`
- `next_token_token_ids_logprobs_val`

decode 路径中，转换随 step 发生；成本随 batch size、top-k 和返回 token-id 数量增长。

`python/sglang/srt/managers/tokenizer_manager.py:3427-3445` 还存在明确 TODO：

```python
# TODO: The current implementation only batches the detokenization for top-k tokens per single position.
# We should batch all top-k tokens in all positions.
```

当前实现逐位置调用 `detokenize_logprob_tokens`，仅在单个位置内部 batch top-k token。

[PR #49413](https://github.com/sgl-project/sglang/pull/49413) 优化的是 multi-item scoring 的 label-logprob readback 与 embed override，不覆盖普通 online serving 的 decode top-logprobs，因此不是同一个工作项。

### 2. 推断

对显式请求 `return_logprob` 且 top-k 较大的流量，scheduler 侧 `.tolist()`、Python 嵌套对象构造和 tokenizer detokenization 可能推高 `process_batch_result`，并进一步增加 tokenizer manager 的 CPU 开销。

### 3. 未知与最强反证

- 生产流量中请求 logprob 的比例；
- `.tolist()`、IPC、JSON 序列化和 detokenization 各自占比；
- Python 对象是否最终为 API 响应所必需，只能移动成本而不能消除；
- top-k 结果的 D2H 是否已经异步化，真正暴露的只是后续消费等待；
- 非 streaming 与 streaming 路径是否具有相同瓶颈。

最强反证是：绝大多数 serving 请求不返回 logprob；或者 profile 显示主要成本在 JSON / 网络发送而不是结果物化。

### 4. 最小验证实验

固定相同请求和并发，只改变：

```text
return_logprob = false / true
top_logprobs_num = 0 / 5 / 20
decode_to_text = false / true
```

采集：

- `process_batch_result` stage wall time；
- py-spy 中 `.tolist()`、logprob result processor 和 tokenizer 栈；
- streaming 与 non-streaming 的 TTFT、TPOT、ITL、输出吞吐；
- Python allocation / GC 变化；
- CPU/GPU 时间线中的 D2H 等待位置。

**Go 条件**：成本随 top-k 或位置数近似线性增长，且主要集中在可明确归因的物化或 detokenization 路径。

**No-Go 条件**：差异主要来自 API 序列化、网络发送或不可避免的最终响应对象生成。

---

## 五、候选 3：DP Attention Scheduler Metadata Sync

### 1. 已确认事实

`python/sglang/srt/managers/scheduler_components/dp_attn.py:246-321` 的 `MLPSyncBatchInfo.all_gather`：

1. 构造本 rank metadata；
2. 执行 `exchange_sync_rows` 或 `all_reduce`；
3. 将 gathered metadata 整体复制到 CPU：

```python
tp0_info_cpu = global_info_tensor.cpu()[:, 0, :]
```

随后通过 `.tolist()`、`.min()`、`.max()` 生成 scheduler 决策所需的 Python 标量和列表。

代码注释明确说明整体 `.cpu()` 是为了把多个字段合并成一次 D2H，避免每个 `.item()` / `.tolist()` 各自同步。因此，“把 `.cpu()` 简单拆小”不是合理方向；真正的问题是整个协调边界是否成为 exposed wait。

`python/sglang/srt/managers/scheduler.py:4374-4405` 显示 DP Attention / spec 路径在一轮调度中会根据条件调用 `maybe_prepare_mlp_sync_batch`，协调频率和路径依赖 workload。

仓库已经用以下 histogram 记录同步等待：

```text
sglang:dp_attention_sync_wait_seconds
```

### 2. 推断

潜在瓶颈更可能来自：

- collective latency；
- 最慢 DP rank；
- collective 后的 D2H 决策边界；
- spec + DP 下额外协调频次；

而不是 `tolist()` 或 `min/max` 这些小型 CPU 操作本身。

### 3. 未知与最强反证

- `sync_wait_seconds` 中 collective 与 D2H 各占多少；
- DP=4/8 时是否由单个慢 rank 主导；
- chunked prefill、decode 和 speculative decoding 的协调频率；
- metadata 规模很小，D2H 本身是否可忽略；
- 协调是否是保证跨 rank batch 一致性的必要临界路径。

最强反证是：等待几乎全部来自 collective / straggler，metadata CPU 后处理低于测量噪声；此时 Python 层不是正确优化层。

### 4. 最小验证实验

扫描：

```text
DP = 1 / 4 / 8
workload = decode-only / chunked-prefill / spec-decode
```

采集：

- `sglang:dp_attention_sync_wait_seconds`；
- `get_next_batch_to_run` stage wall time；
- 各 rank 的 step timestamp 与 batch metadata；
- NCCL collective 时间；
- `.cpu()` 前后 NVTX range；
- p50 / p95 / p99 TPOT 与 throughput。

实验必须同时报告 rank 间方差，否则不能区分协议固定成本与 straggler。

**Go 条件**：D2H 或 Python 决策在 collective 完成后仍形成稳定、显著的 exposed span。

**No-Go 条件**：等待由 collective 或慢 rank 主导；Python 后处理不可见。

---

## 六、策略候选：Idle-to-Burst 不是无条件性能优化

[Issue #50920](https://github.com/sgl-project/sglang/issues/50920) 讨论 idle 后首个 prefill 与紧随其后的 burst 被拆成 `1+N` 的行为。Issue 中已有证据显示某些 burst workload 的 TTFT 可明显下降，但 steady throughput 可能损失。

因此它属于**调度策略权衡**：

- 适合先确认目标 SLO、流量 burst 分布和吞吐预算；
- 适合作为 issue / RFC 协作项；
- 不适合作为无条件 `[Perf]` 修复直接实现。

---

## 七、已被近期 PR 覆盖的热点：避免重复劳动

截至调查日，下列 PR 均为 OPEN：

1. [#46272](https://github.com/sgl-project/sglang/pull/46272)：消除 `filter_batch`、result processor 和 rank metadata 中的 O(B²) list scan；
2. [#46337](https://github.com/sgl-project/sglang/pull/46337)：增量维护 prefill admission 的 `num_held_rows`；
3. [#41167](https://github.com/sgl-project/sglang/pull/41167)：减少 overlap batch snapshot 的重复工作；
4. [#48310](https://github.com/sgl-project/sglang/pull/48310)：合并 tokenizer output notification；
5. [#44502](https://github.com/sgl-project/sglang/pull/44502)：将普通 tokenization 移出 event loop；
6. [#49038](https://github.com/sgl-project/sglang/pull/49038)：绕过 `/v1/completions` streaming chunk 的 Pydantic 序列化；
7. [#49413](https://github.com/sgl-project/sglang/pull/49413)：避免 multi-item scoring label-logprob readback 的 host sync。

这些 PR 同时说明一个趋势：明显的 O(B²)、event-loop 阻塞、重复 snapshot 和序列化热点已经有人处理。新的贡献应通过 profile 证明不与这些工作重叠。

---

## 八、与研究文档 01–04 的关系

### `01-model-fusion-plumbing-backlog.md`

01 聚焦模型层已有融合算子的接入遗漏，例如 QK norm、sigmoid gate 和 alt stream。本文不扫描模型算子，不与其候选重叠。

### `02-sampling-batch-state-invariants.md`

02 聚焦 batch 缩容后 sampling flags 的状态不变量，已经给出明确缺陷与实现方案。本文的候选 1 虽然也涉及 `filter_batch`，但问题不同：

- 02：过滤发生后状态刷新不完整，属于正确性约束导致的性能退化；
- 本文：没有请求退出时仍每步 O(B) 扫描，属于稳态调度成本假设。

候选 1 必须先 profile，不能因为 02 已证明 `filter_batch` 有缺陷，就推断整个扫描是端到端瓶颈。

### `03-triton-kernel-strided-qknorm-fix.md`

03 已通过可达性分析将一个看似明显的零拷贝优化降级为低优先级一致性工作。本文沿用同一原则：静态代码形态和微基准不足以证明真实收益，必须审计命中面和时间线暴露。

### `04-host-sync-and-hicache-deep-dive.md`

04 聚焦可明确证明的 device scalar assignment host sync，以及 RadixCache / HiCache。本文候选 3 也涉及 D2H 边界，但不能套用“看到 `.cpu()` 就消除”的结论：

- 04 的若干标量 `index_put_` 有同仓注释和已知同步机制作为直接证据；
- DP metadata 的整体 `.cpu()` 已经是将多次同步合并为一次的有意设计；
- 候选 3 必须先拆分 collective、straggler 与 D2H，属于协调协议调查，而不是机械替换 API。

---

## 九、推荐验证顺序

### P1：Running Batch O(B) 扫描

- 新颖性较高；
- 纯 CPU 下界容易复现；
- 实验矩阵最小；
- 但最容易被 GPU overlap 反证。

### P2：普通 Serving Logprob 物化

- 命中面边界清楚；
- 与 #49413 不重叠；
- 可以通过 top-k 单变量实验建立缩放关系；
- 仅影响显式请求 logprob 的流量。

### P3：DP Attention Metadata Sync

- 潜在收益最高；
- 但需要多卡环境；
- 最可能最终归因到 collective / straggler，而不是 Python；
- 在证据不足前不应设计协议改动。

Idle-to-burst 暂列 issue / RFC，不进入实现队列。

---

## 十、调查结论

### 事实

- 最新主线每步调用 `running_batch.filter_batch()`，其默认路径为 O(B) Python 扫描；
- 普通 serving logprob 路径存在逐 step 的 tensor-to-list 物化和逐位置 detokenization；
- DP Attention 每轮协调包含 collective、一次整体 D2H 和 CPU 决策；
- 仓库已有 scheduler stage metrics、DP sync wait histogram 和完整 profiler 入口；
- 多个更明显的 Python / scheduler 热点已有开放 PR。

### 推断

- 候选 1 可能影响高并发短-step decode；
- 候选 2 可能影响 logprob-heavy serving；
- 候选 3 可能影响高 DP、spec 或 chunked-prefill 下的协调暴露时间。

### 未知

- 三个候选在真实目标 workload 中的端到端占比；
- CPU 工作是否暴露在 GPU forward 之外；
- DP 等待中 collective、straggler、D2H 和 Python 各自占比；
- 生产流量的 batch、logprob 和 burst 分布。

下一步应执行三个最小实验，而不是先写优化代码。只有候选通过对应 Go 条件后，再单独进行实现设计、正确性不变量分析与 PR 拆分。
