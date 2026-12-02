# Expert-pack cache acquire：修复 I/O 失败脏缓存命中、活跃槽位驱逐与 Prefill 容量溢出崩溃

- 状态：⏸️ 本地分支保留备选（非主流生产模块，后续不再重复排查）
- 源码仓库键：`sglang`
- 分支：`fix/expert-pack-cache-acquire-safety`（commit `39507e4bc7`）
- PR：暂缓创建（优先推进主流模块修复）
- 相关调研：[`../../research/08-bugfix-and-competitor-audit-directions.md`](../../research/08-bugfix-and-competitor-audit-directions.md)
- PR 文案：[`./pr-body.md`](./pr-body.md)

## 模块背景与不再重复检查的原因（Git 考古结论）

- `expert_pack`（`python/sglang/srt/layers/moe/expert_pack.py`、`layers/quantization/expert_pack.py`、`model_loader/expert_pack*`）于 `2026-08-26` 由外部高校贡献者通过 [#35314 (`2d8484740d`)](https://github.com/sgl-project/sglang/pull/35314) 一次性合入（+8,347 行），目标是跑通单张 RTX 5090 的演示脚本（`benchmark_deepseek_5090.py` / `benchmark_kimi_k3_5090.py`）。
- 合入后近 3 个月无任何核心 Maintainer 进行功能迭代或线上修复；SGLang 官方主推的通用生产级 MoE 三级卸载方案是 `@N3mezis` 开发的 **`paged_experts`**（见 `docs/docs/advanced_features/paged_experts.mdx:302`）。
- 因此，本分支代码与单测已完整提交保留，可随时作为低成本补充 PR 提交，但**后续源码排查直接跳过 `expert_pack` 相关全部文件，不再重复检查**。

## 目标

修复 `ExpertPackStore.acquire` 与 `ExpertPackMoEMethod.apply` 中的三处正确性与并发安全缺陷：
1. `acquire` 在磁盘 `preadv` 与 `_install_staging` 完成前提前提交槽位索引（`_cache_slots`、`_key_to_slot`、`_lru`），且在分片读取失败时未等待其余 in-flight 读任务完成，导致后台线程继续写 `staging` 缓冲并在后续调用中将未写入的新专家误判为 Cache Hit（直接读取被驱逐旧专家的脏权重）。
2. `_victim_slot` 未保护 `self._active_keys`（已 `acquire` 但尚未 `mark_used` 的槽位），且 DeepSeek 路径缺少 `try ... finally: self.store.mark_used(host_slots)`。
3. DeepSeek `ExpertPackMoEMethod.apply` 在多 Token Prefill 时将整批 `topk_ids` 一次性传给 `acquire`，当批内去重路由专家数超过 GPU 缓存槽位数（`slot_count >= top_k`）时触发 `RuntimeError("expert cache cannot evict the active top-k working set")` 崩溃。

## 当前状态

- 已确认 GitHub 上无其他 PR 处理上述问题（仅有的开放 PR #49510 为修改 `route_ids` 列表推导的 `[Perf]` PR）。
- 已在 `sglang` 仓库基于最新 `origin/main`（`81844a31d7`）切出分支 `fix/expert-pack-cache-acquire-safety`。
- 已完成 `python/sglang/srt/layers/moe/expert_pack.py`、`python/sglang/srt/layers/quantization/expert_pack.py` 与 `test/registered/expert_pack/test_expert_pack_runtime.py` 的修改。
- 严格遵循 `unit-test-admission.md` 验证：3 个回归单测在修复前代码上 100% 稳定复现失败，在修复后代码上连同原有测试共 14 项测试（`test_expert_pack_runtime.py`）+ 9 项测试（`test_kimi_k3_gguf.py`）在本机 CPU 上 0.34 秒全部通过，并通过 `isort` 与 `ruff` 检查。

## 2026-11-19 复审结论（可触发性）

| 问题 | 生产可触发性 | 依据 |
| :--- | :--- | :--- |
| 1. I/O 失败后脏缓存命中 | ❌ 不可触发 | 旧代码确实在读盘前提交槽位元数据；但 forward 中的 `OSError` 会使 scheduler 进程退出，不存在"后续 `acquire()`"。仅库级调用方捕获异常重试时才会读到旧权重，PR 文案中 "silently serves stale weights" 属夸大。 |
| 2. `_active_keys` 未受驱逐保护 | ❌ 正常流程不可触发 | Kimi 与 DeepSeek 两条路径均为 `acquire → 计算 → mark_used` 串行，下一次 `acquire` 时 `_active_keys` 为空；属防御性加固。 |
| 3. 多 Token Prefill 容量溢出 | ✅ 可触发（条件较窄） | `initialize_device_cache` 只保证 `slot_count >= top_k`，expert_pack 未限制 prefill 长度；单层批内去重专家数超过 `slot_count` 即崩。DeepSeek 默认 `cache_vram_mib = 20 GiB` 时通常不触发，显存紧张（`free - reserve` 小）或手动调小 `cache_vram_mib` 时触发。 |

- 冲突检查：与 `#49510`（`[Perf]`，自 11-10 无更新）在 `acquire` 有文本冲突，语义不重复；与最新 `origin/main` 可干净 cherry-pick。
- `close()` 中的 `atexit.unregister` 与上述问题无关，提交时应删除或单独说明。

## 下一步

- 暂缓，不主动提交。若日后恢复：仅保留问题 3（`_token_spans` 分段 + DeepSeek 路径 `try ... finally: mark_used`），问题 1/2 删除或降级为"顺带加固"表述，并按上表重写 PR 文案。

## 风险与边界

- 单 Token Decode 或批内去重专家数不超过 `len(self.store._cache_slots)` 时，`_token_spans` 直接返回单区间 `[(0, num_tokens)]`，不引入额外 CPU 同步或 `torch.cat` 开销。
- Slack 消息默认只生成草稿，除非用户明确要求发送。
