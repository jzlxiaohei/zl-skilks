# Encoder receiver：在同一 Tick 接收 Embedding 前先行处理 `AbortReq`，防止被取消请求乱序逃逸

- 状态：🟡 PR 已提交，待 review
- 源码仓库键：`sglang`
- 分支：`fix/encoder-receiver-abort-order`（commit `f62b13b91e`）
- PR：[#51519](https://github.com/sgl-project/sglang/pull/51519)（2026-11-19 创建）
- 相关调研：[`../../research/09-track-b-disagg-and-scheduler-bug-candidates.md`](../../research/09-track-b-disagg-and-scheduler-bug-candidates.md)
- PR 文案：[`./pr-body.md`](./pr-body.md)

## 目标

修复 `MMReceiverBase._process_waiting_requests`（`python/sglang/srt/disaggregation/encoder/receiver.py`）中 `AbortReq` 与已完成等待的多模态请求发生顺序倒置导致 Abort 失效的缺陷：
- 在 `Scheduler.ingest_requests()` 中，`_process_waiting_requests` 先于 `Scheduler.process_input_requests`（即 `Scheduler.abort_request`）执行；
- 原实现在输入循环中直接将 `AbortReq` 放入 `new_recv_reqs` 头部，随后才执行 `_drain_scheduler_embeddings()` 与 `waiting_req._try_recv_mm_data()`；
- 若被取消的等待请求恰好在同一调度 Tick 收齐了 Embedding，它会变为 `SUCCESS`、移出 `waiting_list` 并追加到 `new_recv_reqs` 中 `AbortReq` 的**后面**；
- 紧接着 `Scheduler.process_input_requests` 先处理 `AbortReq`（此时该请求既不在 `mm_receiver.waiting_list` 中，也尚未进入 `Scheduler.waiting_queue` 或 `running_batch`，导致 Abort 被丢弃），随后再把被取消的请求送入 `waiting_queue` 完整执行。

## 当前状态

- 已通过同行 Review 核验：逻辑完全成立，且已排查 `#41505`、`#43476`、`#47243` 等相关 PR 确认无人处理同一问题。
- 已基于最新 `origin/main`（`81844a31d7`）创建分支 `fix/encoder-receiver-abort-order`：在 `_process_waiting_requests` 遍历 `recv_reqs` 遇到 `AbortReq` 时先行调用 `self.abort_waiting_requests(recv_req)`（业务代码仅 `+6` 行），并保留 `new_recv_reqs.append(recv_req)` 供下游队列清理其他匹配请求。
- 已在 `test/registered/unit/disaggregation/test_encode_receiver.py` 新增两个回归单测 `test_an_abort_in_the_completion_tick_stops_the_waiting_request`（已在 `waiting_list` 中的请求在完成接收的同一 Tick 收到 `AbortReq`）与 `test_an_abort_batched_after_its_request_stops_the_request`（`[recv_req, abort]` 同批到达且当轮完成接收），共 4 项测试全部通过。

## 下一步

1. 推送分支并创建 PR。
2. 生成 Slack `#pull-requests` 触发草稿供用户确认。

## 风险与边界

- `AbortReq` 在进入 `_apply_mm_receiver` 前已完成跨 TP Rank 广播（`request_receiver.py:128`），因此所有 TP Rank 在 `_process_waiting_requests` 中看到的 `AbortReq` 完全一致，不会影响后续 `all_reduce` 状态同步。
- Slack 消息默认只生成草稿，除非用户明确要求发送。
