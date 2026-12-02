<!--
Draft for GitHub "Report a vulnerability" (sgl-project/sglang -> Security -> Advisories).
Private reporting is enabled on the repo (checked 2026-11-23). Fill the form fields below;
everything under "Description" goes into the Description box as Markdown.
Do NOT open a public issue or PR before the maintainers respond.
-->

# Form fields

- **Title**: Cross-request output leakage when two in-flight requests share a client-supplied `rid` with `--tokenizer-worker-num > 1`
- **Ecosystem / package**: pip / `sglang`
- **Affected versions**: `main` since commit `8080507c3e` (#47260, 2026-10-30). No PyPI release is affected yet: `v0.5.23` and earlier do not contain that commit.
- **Patched versions**: none yet
- **Severity**: Medium. Suggested CVSS 3.1 vector `AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:L/A:N` (4.8); maintainers may adjust `PR` if deployments require an API key.
- **CWE**: CWE-488 (Exposure of Data Element to Wrong Session)

---

# Description

## Summary

When the Python HTTP server runs with more than one tokenizer worker (`--tokenizer-worker-num > 1`), two concurrent requests that carry the same client-supplied `rid` and land on different workers share a single detokenizer state. After the second request's first output, the first request's non-final output rows are routed to the second request's worker and appended to the second request's response. In other words, **client B receives text generated for client A**. Both streaming and non-streaming requests are affected.

No attacker is required: two unrelated clients (or a gateway that forwards client or trace IDs as `rid`) that reuse a predictable ID such as `req-1` trigger it. If an attacker can predict an in-flight `rid`, they can also trigger it on purpose and receive fragments of another user's output.

## Root cause

1. `rid` is accepted from the request body on `/generate` and the OpenAI-compatible endpoints without format or length validation. The duplicate check (`TokenizerManager`, `tokenizer_manager.py` "Duplicate request ID detected") only covers the worker process's own `rid_to_state`, so the same `rid` can be in flight on two workers at once.
2. The detokenizer keeps per-request state keyed by the bare `rid` (`DetokenizeStateTable.start`, `incremental_detokenize.py`). The second request's first output replaces the first request's state, including the `http_worker_ipc` stored in its `DetokenizeHeader`.
3. Since #47260, the scheduler attaches `http_worker_ipc` only to finished rows (`output_streamer.py`: `ipc = req.http_worker_ipc if req.finished() else None`). Non-final rows are routed by the stored header (`DetokenizerManager._route_rows`), which now points at the second request's worker.
4. The receiving `TokenizerManager` looks the row up by bare `rid` (`_handle_batch_output`: `self.rid_to_state.get(rid)`), finds the second request's `ReqState`, and appends the text and output ids with `state.append_text(...)` / `state.output_ids.extend(...)` before the `is_stream` branch.
5. Non-streaming requests are affected as well. The scheduler emits a non-final row every `SGLANG_FORCE_STREAM_INTERVAL` (default 50) tokens for `stream=False` requests, and the final response returns `state.get_text()` / `state.output_ids`, which then include the other request's tokens.

The code already anticipates the situation: the comment in `_route_rows` says "one rid in flight on two workers", and `test_a_finished_row_routes_by_its_ipc_not_the_stored_headers` covers it. However, only finished rows were fixed. Non-final rows and the shared state were not. Detokenizer continuity mismatches are raised only in CI (`SGLANG_IS_IN_CI`); in production they are logged as warnings, so the leak is silent.

The Rust server (`SGLANG_RUST_SERVER`) is not affected: `Rid::from_client` in `rust/sglang-server/src/message/ids.rs` makes client rids unique for internal use, and its comment describes exactly this failure mode.

## Conditions

- Python HTTP server (default) with `--tokenizer-worker-num > 1` (default is 1).
- Two in-flight requests with the same client-supplied `rid`, accepted by different tokenizer workers. Server-generated uuid rids do not collide.
- The receiving request must still be in flight after its own first emitted row. For non-streaming requests, that means it generates more than 50 tokens.

## Reproduction

### End to end (verified 2026-11-23)

- Hardware: 1x RTX 4090.
- sglang `main` @ `2be81e0ddc`, torch 2.14.1+cu130, flashinfer 0.7.4.
- Model: `Qwen/Qwen2.5-0.5B-Instruct`, default flags plus `--tokenizer-worker-num 2`.

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000 --tokenizer-worker-num 2
```

The probe sends 40 concurrent pairs of `/generate` requests. Each pair shares one `rid`; one request asks the model to repeat "APPLE" (256 tokens), the other to repeat "BANANA" (160 tokens), with temperature 0. A pair counts as leaked when either response contains the other's word. Probe script attached.

| tokenizer workers | mode | 40 pairs |
| :---: | :--- | :--- |
| 2 | stream | 23 leaked, 17 rejected (same worker, 400 duplicate rid) |
| 2 | non-stream | 9 leaked, 5 clean, 26 rejected |
| 1 (control) | both | 40 rejected, 0 leaked |

Example non-streaming leak: the final JSON `text` returned to the BANANA request was `' \n\nBANANANANA...NANAPPLEAPPLEAPPLE...'`.

### CPU-only unit-level reproduction

This drives the real `DetokenizerManager` and multi-worker event loop with the fake tokenizer from `test/registered/unit/managers/test_incremental_detokenize.py`. Run it from the repo root:

```python
import sys
sys.path.insert(0, "test/registered/unit/managers")
import test_incremental_detokenize as t
from sglang.srt.runtime_context import get_context

with get_context().override_server_args(kv_canary="none"):
    detok = t._detokenizer()
    sa, sb = {}, {}
    outs = [
        t._output(sa, [("r", [10], t._header([1], ipc="worker-a"), False)], ipc="worker-a"),
        t._output(sb, [("r", [70], t._header([6], ipc="worker-b"), False)], ipc="worker-b"),
        t._output(sa, [("r", [11], None, False)], ipc="worker-a"),
        t._output(sa, [("r", [12], None, False)], ipc="worker-a"),
        t._output(sb, [("r", [71], None, False)], ipc="worker-b"),
        t._output(sa, [("r", [13], None, True)], ipc="worker-a"),
    ]
    for worker, rid, text, finished in t._deliver(detok, outs):
        print(worker, repr(text), finished)
```

Output: A's tokens `11.` and `12.` are delivered to `worker-b`; A receives only `10.` and `13.`.

## Impact

- **Confidentiality:** fragments of one request's generated output, which can echo its prompt, are delivered to another client.
- **Integrity:** both responses are corrupted. B's response contains foreign text, and A's response is missing segments or is truncated after the other request finishes and releases the shared state.

## Suggested fix

1. **Preferred:** make client-supplied rids unique at the `TokenizerManager` entry point, mirroring the Rust `Rid::from_client` (append a per-process random base plus a counter internally, and strip it from `meta_info.id`). This makes the collision unrepresentable downstream and also removes related same-rid effects in the scheduler (an abort for one request aborting the other; running-timeout polling skipping the second one via `seen_rids`).
2. **Alternative:** attach `http_worker_ipc` to every row in multi-worker mode, key `DetokenizeStateTable` by `(http_worker_ipc, rid)`, and carry the ipc in `DetokenizeReleaseReq`. This fixes the detokenizer only.
3. **Defense in depth:** bound `rid` length and character set.

A regression test can extend `test_a_finished_row_routes_by_its_ipc_not_the_stored_headers` to assert that non-final rows reach their own worker and that the text does not mix.

## Notes

- Introduced by #47260 (`8080507c3e`). Before it, every row carried its own `http_worker_ipc`.
- Since no release contains the change yet, fixing it before the next release (after v0.5.23) would avoid shipping it.
