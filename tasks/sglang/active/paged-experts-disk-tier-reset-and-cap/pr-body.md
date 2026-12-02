# PR 提交材料（分支 `fix/paged-experts-disk-tier-reset-and-cap`）

## Title

```text
[Fix] paged-experts: Cap auto K at the disk tier plan kernel limit
```

## Body（`gh pr create` / `gh pr edit <N> --body-file` 用这一段）

```markdown
## Motivation

Small invariant follow-up to #47476 and #49195:

When an explicit `--paged-experts-num-resident` is passed, `disk_tier.host_rows()` enforces both `num_slots <= rows` and `num_slots <= _MAX_TIER_SLOTS` (`1024`, the single-block thread bound in `paged_experts_tiered_plan`).

Under `--paged-experts-num-resident auto`, `host_rows()` is called at construction time with the initial `num_slots = top_k`, and `ExpertSlotSizing.size()` later grows `K` up to `PagedExpertsMoEMethod.max_resident`. Because `max_resident` only returned `self.host_rows`, a tiered layer with `num_experts > host_rows > 1024` (applicable to models with $\ge 1026$ routed experts per layer) would grow `K` past `1024` during auto-sizing and fail the `RuntimeCheck(k <= 1024)` in `paged_experts_tiered_plan` at graph capture / first step rather than capping at `_MAX_TIER_SLOTS`.

## Modifications

- Add `disk_tier.max_slots(rows)` (`min(rows, _MAX_TIER_SLOTS)`) and use it in both `disk_tier.host_rows()` (explicit `--paged-experts-num-resident`) and `PagedExpertsMoEMethod.max_resident` (auto), so both paths share one definition of the bound.
- `max_resident` returns `disk_tier.max_slots(self.host_rows)` when `self.tiered` is `True`, leaving untiered layers (`self.host_rows == self.num_experts`) unchanged. The explicit-path check is equivalent (it runs after `rows >= num_slots` is enforced) and keeps its error message.
- Add `TestDiskTierGuards.test_auto_size_caps_a_tiered_layer_at_max_tier_slots` in `test/registered/unit/layers/moe/paged_experts/test_paged_experts.py`.

## Accuracy Tests

Unit tests (`base-a-test-cpu`):

- `TestDiskTierGuards.test_auto_size_caps_a_tiered_layer_at_max_tier_slots` passes with the fix and fails on `main` (`AssertionError: 10 != 6`).
- `TestDiskTierGuards` / `TestSizing` / `TestDiskTier` show no new failures versus `main`. Locally on an arm64 macOS host the same set of pre-existing tests error on both branches because of platform guards (`os.posix_fallocate` missing, disk tier limited to x86-64); CI's Linux x86-64 CPU job covers them.

## Speed Tests and Profiling

Not applicable (startup slot-sizing bound alignment).
```
