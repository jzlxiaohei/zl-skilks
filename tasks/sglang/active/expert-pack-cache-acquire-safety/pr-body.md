# PR 提交材料（分支 `fix/expert-pack-cache-acquire-safety`）

## Title

```text
[Fix] expert_pack: Commit cache slots after staging install and bound prefill spans
```

## Body（`gh pr create` / `gh pr edit <N> --body-file` 用这一段）

```markdown
## Motivation

`ExpertPackStore` and `ExpertPackMoEMethod` have three correctness hazards around slot replacement, failed disk reads, and multi-token prefill batches:

1. **Premature cache-directory mutation and unjoined split reads on I/O failure (`ExpertPackStore.acquire`)**:
   - Before submitting `preadv` jobs or copying staging buffers into `self._cache[slot_index]` via `_install_staging`, `acquire()` already pops the old resident key and binds `slot.key = key`, `slot.generation = generation`, `self._key_to_slot[key] = slot_index`, `self._lru[key] = None`, and `self._active_keys.update(requested)`.
   - If any `preadv` future raises `OSError`, `acquire()` exits immediately while sibling split futures in the batch are still writing into `self._staging`, and leaves the uninstalled slot recorded in `_key_to_slot` with the new generation while `self._cache[slot_index]` still holds the previous expert's weights. A subsequent `acquire()` for `key` then takes the cache-hit branch and silently serves stale weights.
2. **In-use `_active_keys` are not protected from eviction**:
   - `acquire()` records in-flight keys in `self._active_keys` until `mark_used()` is called, but `_victim_slot()` only checks the current call's `protected` set (`requested`) and never consults `self._active_keys`. In addition, ` close()` leaves `self.close` registered with `atexit`.
3. **Multi-token prefill batches in `ExpertPackMoEMethod.apply` fail when unique routed experts exceed `slot_count`**:
   - `initialize_device_cache()` only requires `slot_count >= self.header.top_k` (one token's working set). While the Kimi path loops token-by-token under `try ... finally: self.store.mark_used(host_slots)`, the DeepSeek MXFP4 path passes the entire multi-token `topk_ids` (`[num_tokens, top_k]`) to a single `acquire()` call without a `finally` guard. Whenever a multi-token batch routes to more unique experts than `slot_count`, `_victim_slot()` raises `RuntimeError: expert cache cannot evict the active top-k working set`.

## Modifications

- **`python/sglang/srt/layers/moe/expert_pack.py`**:
  - Include `self._active_keys` in the `protected` set passed to `_victim_slot()`, and track `reserved_slots` across misses within the same `acquire()` call so victim selection does not pick the same slot twice before installation.
  - Commit slot eviction and bind `slot.key`, `slot.generation`, `slot.frequency`, `self._key_to_slot[key]`, and `self._lru[key]` only after `_install_staging()` succeeds for that slot, and update `self._active_keys` once the call completes.
  - Wait for all submitted futures in `jobs` (`concurrent.futures.wait`) in an exception handler before re-raising so no background reader continues writing into `self._staging` after `acquire()` fails.
  - Unregister `self.close` from `atexit` in `ExpertPackStore.close()`.
- **`python/sglang/srt/layers/quantization/expert_pack.py`**:
  - Partition multi-token batches in `ExpertPackMoEMethod.apply` into maximal contiguous token spans (`_token_spans`) whose unique routed experts fit within `len(self.store._cache_slots)`, and guard each span's execution with `try ... finally: self.store.mark_used(host_slots)`. Single-token decode and batches with `num_tokens * top_k <= slot_count` take the fast single-span path without host tensor conversion.
- **`test/registered/expert_pack/test_expert_pack_runtime.py`**:
  - Switch `TestExpertPackRuntime` to `CustomTestCase` and add deterministic CPU regression tests covering failed split reads + retry, active-key eviction protection, and multi-token prefill batches exceeding cache slot capacity.

## Accuracy Tests

Unit tests (`base-a-test-cpu`):

- `PYTHONPATH=python python3 test/registered/expert_pack/test_expert_pack_runtime.py -v`: 13 passed, 1 skipped (0.33s on CPU). Verified that all 3 new regression tests fail on `main` before the fix and pass with the fix.
- `PYTHONPATH=python python3 test/registered/expert_pack/test_kimi_k3_gguf.py -v`: 9 passed (0.01s on CPU).

## Speed Tests and Profiling

Not applicable (bug fix). Decode (`num_tokens == 1`) and batches where `num_tokens * top_k <= len( _cache_slots)` take an $O(1)$ integer check in `_token_spans` and execute in a single span as before.
```
