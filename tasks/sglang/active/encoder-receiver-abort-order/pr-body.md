# PR 提交材料（分支 `fix/encoder-receiver-abort-order`）

## Title

```text
[Fix] encoder: Abort waiting requests before draining embeddings in the same tick
```

## Body（`gh pr create` / `gh pr edit <N> --body-file` 用这一段）

```markdown
## Motivation

In `Scheduler.ingest_requests()`, `self.request_receiver.recv_requests()` runs `self.mm_receiver.process_waiting_requests(recv_reqs)` before `self.process_input_requests(recv_reqs)` dispatches `AbortReq` to `Scheduler.abort_request()`.

Inside `MMReceiverBase._process_waiting_requests()` (`python/sglang/srt/disaggregation/encoder/receiver.py`):
1. The initial loop over `recv_reqs` appends `AbortReq` directly to `new_recv_reqs` without calling `self.abort_waiting_requests(recv_req)` (and places any newly arrived multimodal `TokenizedGenerateReqInput` into `self.waiting_list`).
2. Right after that loop, `_drain_scheduler_embeddings()` and `waiting_req._try_recv_mm_data()` run. If the target waiting request finishes receiving its embeddings in the same scheduler tick, it transitions to `WaitingMMRequestStatus.SUCCESS`, leaves `self.waiting_list`, and is appended to `new_recv_reqs` **behind** the `AbortReq`.
3. When `Scheduler.process_input_requests(new_recv_reqs)` then runs, it processes `AbortReq` first -- at which point the request is already gone from `mm_receiver.waiting_list` and not yet in `waiting_queue` or `running_batch` -- so the abort is dropped. The request right behind it is then added to `waiting_queue` as a new request.

Impact: the abort is silently ignored. The request runs a full prefill and decode on the language-only server and finishes normally instead of with `FINISH_ABORT`: a disconnected client's request keeps using GPU time and KV until it completes, and an explicit or timeout abort does not take effect. It triggers when the `AbortReq` lands in the same scheduler tick in which the request's embeddings complete, either for a request already waiting on the encoder or for a request and its abort read in one batch.

## Modifications

- Call `self.abort_waiting_requests(recv_req)` when `isinstance(recv_req, AbortReq)` is encountered in `MMReceiverBase._process_waiting_requests()` (while still forwarding `recv_req` into `new_recv_reqs` for requests already past `mm_receiver`), so any matching request in `self.waiting_list` is marked `FAIL` and releases its resources before `_drain_scheduler_embeddings()` / `_try_recv_mm_data()` run.
- Add unit tests in `test/registered/unit/disaggregation/test_encode_receiver.py` covering both an `AbortReq` arriving in the completion tick of an already-waiting request and `[recv_req, AbortReq]` arriving in the same batch.

## Accuracy Tests

Unit tests (`base-a-test-cpu`):

- `PYTHONPATH=python python3 test/registered/unit/disaggregation/test_encode_receiver.py -v`: 4 passed (verified both new regression cases fail before the fix and pass with it).

## Speed Tests and Profiling

Not applicable (bug fix in EPD multimodal request abort ordering).
```
