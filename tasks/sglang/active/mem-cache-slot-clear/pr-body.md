# PR B 提交材料（分支 `perf/mem-cache-slot-clear-index-fill`）

## Title

```text
[Perf] mem_cache: Use index_fill_ in the remaining slot-reset paths to avoid host syncs
```

## Body（`gh pr create` / `gh pr edit <N> --body-file` 用这一段，保留 bot 维护的 pr-states 块）

```markdown
## Motivation

Assigning a Python scalar through a device index tensor (`t[indices] = 0`) dispatches to `aten::index_put_` with a CPU scalar tensor (`aten::lift_fresh`), which forces a pageable host-to-device copy (`value.to(self.device())`) and blocks the host until the CUDA stream drains. The repository already treats this as a rule, in comments next to the fixed call sites:

- `StateView.clear_slots` (`mem_cache/kv/layout/state.py:360`): "index_fill_, not `view[indices] = 0`: assigning a Python scalar through an index tensor synchronizes the host."
- `MambaPool.clear_slots` (`mem_cache/memory_pool.py:1190-1204`, switched in #45472): uses `conv.index_fill_(1, idx64, 0)` and `temporal.index_fill_(1, idx64, 0)` unconditionally, yet its first loop (`for sibling in self._slot_siblings: sibling.reset_slots(indices)`) dispatches into `ShortConvPool.reset_slots` and `NGramPool.reset_slots`, which still use the scalar form.
- `SWATokenToKVPoolAllocator.clear_full_to_swa_mapping` (`mem_cache/allocator/swa.py:506`).
- `mem_cache/kv/alloc/band.py:1751` puts a number on it: the scalar form "blocks the scheduler on a pageable H2D copy (~16 ms per 8192-token free)."

Three slot-reset paths still use the scalar form:

1. `DraftStateView.clear_slots` (`mem_cache/kv/layout/state.py:544`) zeroes the draft's state block with `view[:, indices] = 0` and `temporal[:, indices] = 0`. It subclasses the very `StateView.clear_slots` that carries the comment above, and its own docstring says the draft needs this clear on the decode, target-verify and draft-extend forwards -- the paths where a host stall costs a whole queued forward.
2. `ShortConvPool.reset_slots` (`mem_cache/ple_state_pool.py:115`) zeroes `conv_state[:, indices]` on every PLE short-conv slot reset.
3. `NGramPool.reset_slots` (`mem_cache/ple_state_pool.py:232`) writes `self.eos_token_id`, a Python int, through an index tensor.

The neighbouring `copy_from` / `copy_slots` / `load_cpu_slots` are left as they are: their right-hand sides are device tensors, so they carry no host scalar and do not synchronize.

## Modifications

- Reset the slots with `index_fill_` in the three paths above, each along its own slot axis: dim 1 for the draft views and the short-conv pool (slot sits behind the layer dim), dim 0 for the ngram pool.
- No platform branch is added. `swa.py` keeps a scalar assignment under `_is_npu` because `aclnnIndexFill` is unoptimized there; `mem_cache/kv/layout/state.py` belongs to the CUDA-only unified-memory (`KVArena`) subsystem and its parent `StateView.clear_slots` calls `index_fill_` unconditionally, while `ShortConvPool` / `NGramPool` are the `_slot_siblings` of `MambaPool.clear_slots` (`memory_pool.py:1192`), which #45472 likewise switched to unconditional `index_fill_`.
- Add `test_reset_slots_fills_the_slot_axis_of_each_ple_part` to `test/registered/unit/mem_cache/kv/test_ple_state_coordinates.py`, pinning each PLE part's slot axis. The two pools had no reset coverage, and an `index_fill_` on the wrong axis wipes live slots while sparing the dead one with the shapes still lining up.

## Accuracy Tests

`index_fill_` and the scalar `index_put_` write identical values (`torch.equal` is `True` across all shapes and slot counts in the benchmark below), so the change is output-identical by construction and no eval run applies.

Unit tests:

- `test/registered/unit/mem_cache/test_dense_fused_draft_geometry.py`: 21 passed (CPU). Its `test_slot_ops_clear_the_draft_block_and_spare_the_host` is the existing bug-regression test for `DraftStateView.clear_slots`; filling dim 0 instead of dim 1 makes it fail, so it covers the new spelling.
- `test/registered/unit/mem_cache/kv/test_ple_state_coordinates.py`: 3 passed (CPU & 1x A100 80GB PCIe), including `test_reset_slots_fills_the_slot_axis_of_each_ple_part`.
- `test/registered/unit/mem_cache/test_unified_scheduling_no_host_sync.py`: 6 passed on 1x A100 80GB PCIe.
- Under `torch.cuda.set_sync_debug_mode("error")` on 1x A100 80GB PCIe: all three paths raise `RuntimeError: called a synchronizing CUDA operation` before this change and pass with `None` after.

## Speed Tests and Profiling

Hardware: 1x NVIDIA A100 80GB PCIe (driver 595.91.07), torch 2.8.0+cu129, CUDA 12.9.

Workload: microbenchmark of the three slot-reset operations over a 512-slot pool (`DraftStateView` strided `conv` `[1, 513, 6144, 3]` bf16 + `temporal` `[1, 513, 32, 128, 128]` fp32 views inside a `KVArena`; `ShortConvPool.conv_state` `[36, 513, 2048, 3]` bf16; `NGramPool.context` `[513, 4]` int64) for `slots = 1, 4, 16, 64, 128`:
1. **Eager latency**: timed with `marker.do_bench(..., use_cuda_graph=False)` (cold L2 cache flush per iteration, median, us).
2. **Host enqueue latency behind an in-flight GEMM**: median wall-clock time on the host (`time.perf_counter()`, us) to issue the reset while a ~560 us `4096x4096` bf16 GEMM is in flight on the stream. The scalar `index_put_` form stalls the host until the in-flight GEMM finishes (~570-620 us), whereas `index_fill_` enqueues asynchronously and returns to the host in 22-31 us.

| path | slots | eager before (us) | eager after (us) | eager speedup | host enqueue before (us) | host enqueue after (us) | bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| `DraftStateView.clear_slots` | 1 | 66.85 | 14.59 | 4.58x | 594.4 | 28.9 | True |
| `DraftStateView.clear_slots` | 4 | 80.64 | 25.15 | 3.21x | 623.2 | 29.6 | True |
| `DraftStateView.clear_slots` | 16 | 121.15 | 58.14 | 2.08x | 622.6 | 29.7 | True |
| `DraftStateView.clear_slots` | 64 | 278.40 | 180.03 | 1.55x | 616.9 | 30.9 | True |
| `DraftStateView.clear_slots` | 128 | 474.56 | 341.34 | 1.39x | 609.2 | 31.0 | True |
| `ShortConvPool.reset_slots` | 1 | 31.30 | 11.39 | 2.75x | 577.4 | 22.3 | True |
| `ShortConvPool.reset_slots` | 4 | 35.36 | 14.46 | 2.44x | 576.9 | 22.5 | True |
| `ShortConvPool.reset_slots` | 16 | 53.79 | 29.12 | 1.85x | 576.8 | 22.7 | True |
| `ShortConvPool.reset_slots` | 64 | 124.26 | 81.41 | 1.53x | 577.8 | 23.3 | True |
| `ShortConvPool.reset_slots` | 128 | 216.51 | 153.73 | 1.41x | 570.2 | 23.6 | True |
| `NGramPool.reset_slots` | 1 | 27.04 | 9.89 | 2.73x | 572.5 | 22.0 | True |
| `NGramPool.reset_slots` | 4 | 27.20 | 9.44 | 2.88x | 564.5 | 21.9 | True |
| `NGramPool.reset_slots` | 16 | 27.10 | 9.63 | 2.81x | 573.2 | 22.1 | True |
| `NGramPool.reset_slots` | 64 | 28.22 | 9.89 | 2.85x | 564.7 | 22.5 | True |
| `NGramPool.reset_slots` | 128 | 28.13 | 10.53 | 2.67x | 566.2 | 22.8 | True |
```

---

## PR A 的实测数据存档（供下一个 PR `kda_backend.py:1270` 直接使用）

在同一次 1x A100 80GB PCIe 租机中已一并测完 `KDAAttnBackend.forward_extend` 的 `self.accept_lens_pool[slots] = 1` vs `self.accept_lens_pool.index_fill_(0, slots, 1)`：

- `torch.cuda.set_sync_debug_mode("error")`: `before_sync=True (RuntimeError)` -> `after_sync=False`

| path | slots | eager before (us) | eager after (us) | eager speedup | host enqueue before (us) | host enqueue after (us) | bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| `KDA accept_lens_pool` (per KDA layer) | 1 | 21.28 | 6.11 | 3.48x | 556.2 | 10.5 | True |
| `KDA accept_lens_pool` (per KDA layer) | 4 | 21.54 | 6.40 | 3.37x | 561.9 | 11.0 | True |
| `KDA accept_lens_pool` (per KDA layer) | 16 | 21.38 | 5.98 | 3.57x | 559.6 | 11.0 | True |
| `KDA accept_lens_pool` (per KDA layer) | 64 | 21.89 | 5.95 | 3.68x | 563.0 | 11.2 | True |
| `KDA accept_lens_pool` (per KDA layer) | 128 | 22.37 | 6.46 | 3.46x | 560.7 | 11.1 | True |
