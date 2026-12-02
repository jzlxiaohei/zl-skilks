# Mem-cache slot reset：使用 `index_fill_` 消除 Host Sync

- 状态：PR Review 中
- 源码仓库键：`sglang`
- 分支：`perf/mem-cache-slot-clear-index-fill`
- PR：[#50932](https://github.com/sgl-project/sglang/pull/50932)（Open）
- 相关调研：[`../../research/04-host-sync-and-hicache-deep-dive.md`](../../research/04-host-sync-and-hicache-deep-dive.md)
- PR 文案：[`./pr-body.md`](./pr-body.md)

## 目标

将剩余 slot reset 路径中的 Python scalar 索引赋值改为 `index_fill_`，避免 pageable H2D copy 导致的 Host Sync，并用单测和基准数据证明行为一致及收益。

## 当前状态

- PR 已于 2026-11-17 创建，当前为 `OPEN / REVIEW_REQUIRED`，尚未合入主线。
- 改动覆盖 `DraftStateView.clear_slots`、`ShortConvPool.reset_slots` 与 `NGramPool.reset_slots`。
- PR 文案、CPU / CUDA 单测、A100 基准数据和后续 KDA 路径数据已经归档。
- 最新主线 `6321f714dd` 仍保留三处 scalar assignment；在 #50932 合入前不能将该方向标为完成。

## 下一步

1. 2026-11-18 BBuf Review Agent 在 Slack 线程回复：要等 PR 有**当前 main 上的端到端数据**（例如主流模型上的 bench_serving）才开始 review；现有数字只是 slot reset 算子的微基准。按 [`e2e-benchmark-plan.md`](./e2e-benchmark-plan.md) 补数据，数据到位后在原线程再 ask。
   - 2026-11-19 第一次尝试：RunPod RTX PRO 6000 WK（容器内存上限 125 GB）跑 cookbook 单卡配置，启动阶段主机内存打满（CPU 99%、RAM 100%、GPU 0%），SSH 无响应，已 Stop（无 volume，数据丢失）。下次需选主机内存明显大于 128 GB 的机器，且 baseline 改用当前 main 而非 PR 的 merge-base。
2. 按 reviewer 反馈修订，并在需要时重跑相关 CI。
3. 合入后更新本任务状态并归档；再决定是否提交 KDA accept-lens 的后续独立 PR。

## 风险与边界

- device tensor 作为右值的相邻路径不属于本次修改范围。
- NPU 是否需要保留 scalar assignment，必须按具体模块的平台可达性判断。
- Slack 消息默认只生成草稿，除非用户明确要求发送。
