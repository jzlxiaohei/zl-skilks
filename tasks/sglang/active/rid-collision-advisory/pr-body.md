## Motivation

With `--tokenizer-worker-num > 1`, each tokenizer worker rejects a duplicate `rid` only among its own requests (`TokenizerManager._init_req_state`). A client-supplied `rid` can therefore be in flight on two workers at once. Downstream, the scheduler and the detokenizer key per-request state by `rid`, so the two requests share it:

- On current `main`, non-final output rows are routed by the detokenize header stored for that `rid`, so they reach the other request's worker and are appended to its response. Non-streaming requests are affected as well, through the rows sent every `SGLANG_FORCE_STREAM_INTERVAL` (default 50) tokens.
- On releases v0.5.1 through v0.5.23, the old detokenizer extends one shared `decode_ids` per `rid`. Two same-`rid` rows in one batch therefore decode each other's tokens.
- One request finishing or being aborted releases the shared detokenize state, and the other request's remaining text is dropped.

The trigger is two clients (or a gateway) reusing a `rid` such as `req-1` while running more than one tokenizer worker. A single tokenizer worker, the default, is not affected. The Rust server already makes client rids unique (`Rid::from_client` in `rust/sglang-server/src/message/ids.rs`) for this reason.

Reported privately as GHSA-cqmm-76j9-g78h.

## Modifications

- New `python/sglang/srt/managers/worker_rid.py`: make, add and strip a per-worker rid suffix (`#` plus 8 hex characters, using the same separator as the Rust server).
- `TokenizerManager`:
  - In multi-worker mode, `init_ipc_channels` gives each worker its own suffix. `worker_rid_suffix` defaults to `""` on the class, so the single-worker path is unchanged.
  - `_init_req_state` appends the suffix to `obj.rid` (and to sub-objects already cached by `__getitem__`) before registering. Everything downstream (scheduler, detokenizer, encoder dispatch, disconnect aborts) sees a rid that is unique across workers.
  - A duplicate rid on one worker is still rejected with 400, and the error names the client's rid.
  - `abort_request` accepts either the client's rid or the suffixed rid. A rid this worker does not hold is still forwarded unchanged, so prefix aborts across workers keep working.
  - `meta_info["id"]` strips the suffix, so clients (including the OpenAI-compatible endpoints, which build their ids from it) see the rid they sent.
- Tests in `test/registered/unit/managers/test_tokenizer_manager_rid_cleanup.py` (`TestMultiWorkerRidIsolation`):
  - One client rid on two workers is handed on as two rids. This test fails on `main`.
  - Cached sub-objects carry the handed-on rid.
  - A duplicate on one worker is still rejected by the client rid.
  - Abort and `meta_info["id"]` use the rid the client sent.

## Accuracy Tests

End to end on 1x RTX 4090 with `Qwen/Qwen2.5-0.5B-Instruct`, base `main` @ `0a8693fbe3`, default flags plus `--tokenizer-worker-num`.

Each run sends 40 concurrent pairs of `/generate` requests. The two requests in a pair share one `rid`: one asks the model to repeat "APPLE" (256 tokens) and the other to repeat "BANANA" (160 tokens), at temperature 0. The outcomes are counted as:

- **mixed**: either response contains the other request's word.
- **ok**: both requests are served, neither contains the other's text, and `meta_info.id` equals the rid the client sent.
- **400**: both requests landed on the same worker, so the existing duplicate check rejected one.

| run | stream | non-stream | abort by the client rid |
| :--- | :--- | :--- | :--- |
| `main`, 2 workers | **mixed 4**, 400: 36 | **mixed 3**, ok 4, 400: 33 | - |
| this PR, 2 workers | **ok 29, mixed 0**, 400: 11 | **ok 10, mixed 0**, 400: 30 | 16/16 aborted, ids match |
| this PR, 1 worker | 400: 40 | 400: 40 | 16/16 aborted, ids match |

The detokenizer's continuity and dropped-text warnings ("do not continue" / "Dropped the text") went from 1055 lines on `main` with 2 workers to 0 with this PR.

Unit tests, run on CPU on Mac: `test_tokenizer_manager_rid_cleanup.py` has 71 passing with this PR versus 67 on `main`. The same 3 `TestChatStreamDisconnect` cases fail on both, because `xgrammar` is not installed locally, so this PR adds no new failures.

Not run locally: `test/registered/tokenizer/test_multi_tokenizer.py`, which needs 2 large GPUs.

## Speed Tests and Profiling

Not applicable. The change is one string concatenation per request in multi-worker mode and nothing in single-worker mode.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
