# Paged-experts disk tier：重置全局 `ModelContext` 并为 `auto` 扩容限制 `_MAX_TIER_SLOTS`

- 状态：🟢 已精简分支（只保留 1024 上限；`reset_model()` 已移除）
- 源码仓库键：`sglang`
- 分支：`fix/paged-experts-disk-tier-reset-and-cap`（commit `b6c2494c6f`）
- PR：[#51498](https://github.com/sgl-project/sglang/pull/51498)（2026-11-19 创建，待 Slack 触发 review）
- 相关调研：[`../../research/08-bugfix-and-competitor-audit-directions.md`](../../research/08-bugfix-and-competitor-audit-directions.md)
- PR 文案：[`./pr-body.md`](./pr-body.md)

## 结论（2026-11-19 定稿：只提 1024 上限，放弃 `reset_model()`）

1. **`loading_done()` 重置 `disk_tier._MODEL`：放弃**
   - **现状边界**：`check_paged_experts_compat` 要求单卡且禁止投机解码（无 draft `ModelRunner`），也禁止在线权重更新；当前生产环境中每个子进程只有一个 `ModelRunner` 且 `load_model` 只调用一次（失败即进程退出），不会触发“同进程第二次加载”。
   - **“未来投机解码”论点不成立**：放开投机解码后，draft 同进程二次加载时，重置并不正确——显式 `--paged-experts-host-memory-gb` 下 `host_memory_budget_bytes()` 直接返回 `int(gb * _GIB)`，重置会让 draft 重新拿到完整预算，target + draft 合计钉住约 2 倍用户上限；不重置则 fits 场景 `pinned_bytes` 累加误报。正确语义（两者分同一份预算、`_DeviceState` / replay hook 是否共用）只能由实现投机解码的 PR 整体设计；现有 compat 检查已显式拒绝投机解码，是现成护栏。
   - **“测试污染”论点不成立**：`origin/main` 的 `test_paged_experts.py` 已有 4 处 `patch.object(disk_tier, "_MODEL", ModelContext())` 主动隔离，无实际污染。
2. **`max_resident` 增加 `_MAX_TIER_SLOTS (1024)` 上限：提交（显式/自动路径不变量对称 + 细粒度 MoE 防御）**：
   - **现状边界**：触发需满足 `num_experts > host_rows > 1024`（单层至少 1026 个路由专家），当前主流 MoE 模型（DeepSeek 256、Qwen3 128、Qwen3-Next 512、Kimi-K3 896）均小于 1024。
   - **修复价值**：`disk_tier.host_rows()` 已经对显式 `--paged-experts-num-resident` 做了 `num_slots <= _MAX_TIER_SLOTS (1024)` 的硬检查，说明作者设计上就要求守住 `paged_experts_tiered_plan` 的单 Block 1024 线程上限，只是 `auto` 路径的 `max_resident` 漏了这一对称约束。随着 MoE 专家数从 128 $\to$ 256 $\to$ 512 $\to$ 896 持续增长，补齐该上界可防止 $>1024$ 专家的模型在 `auto` 模式下直接触发 CUDA Kernel `RuntimeCheck` 崩溃。
3. **PR 表述策略**：
   - 切勿在 PR 描述中夸大为“当前主流模型线上必现崩溃”；应诚实表述为 **对齐 `auto` / 显式 `--paged-experts-num-resident` 两条入口的 `_MAX_TIER_SLOTS` 上界不变量**，并写明触发条件（单层 ≥ 1026 路由专家）。

## 目标

修复 `#49195`（Disk Tier）与 `#47476`（Auto Sizing）交互处的上界不变量遗漏：
- `PagedExpertsMoEMethod.max_resident` 在 Disk Tier（`self.tiered == True`）下仅返回 `self.host_rows`，未按 `disk_tier._MAX_TIER_SLOTS`（`1024`，`paged_experts_tiered_plan` 单 Block 线程上限）截断，与显式 `--paged-experts-num-resident` 路径（`disk_tier.host_rows()` 强制 `num_slots <= _MAX_TIER_SLOTS`）不一致。

## 当前状态

- 已完成分支精简（commit `b6c2494c6f`）：彻底移除了 `reset_model()` 相关改动，仅保留 `method.py`（`+6 / -1` 行）与 `test_paged_experts.py`（`+21` 行，`test_auto_size_caps_a_tiered_layer_at_max_tier_slots`）。
- 与当前开放的 `#50317`、`#51279`、`#51471`、`#51200` 均无任何代码冲突。
- 单测 `test_auto_size_caps_a_tiered_layer_at_max_tier_slots` 已验证修复前必挂、修复后 0.039 秒通过。

## 2026-11-19 复审补充

- **冲突检查**：无 PR / issue 处理同一问题。与 `#50317`（TP 支持）在 `disk_tier.py` 有文本冲突（双方都在 `ModelContext` 附近加代码，易解决；它新增的 `local_tp_size` 字段也会被 `reset_model()` 一并清掉，语义兼容）；与 `#51279` / `#51471` / `#51200` 及最新 `origin/main` 均可干净 cherry-pick。
- **`sizing.size()` 中的第二次 `reset_model()` 冗余**：`loading_done()` 在 `alloc_memory_pool → ExpertSlotSizing.size()` 之前已重置；`materialize → store.bind` 在新上下文里创建 `_DeviceState`，事后再清空无收益。若恢复提交应删掉。
- `max_resident` 对未分层层从 `host_rows` 改为 `num_experts`：未分层时两者恒等，行为不变。

### 面向未来是否值得修

| 改动 | 未来触发路径 | 结论 |
| :--- | :--- | :--- |
| `max_resident` ≤ `_MAX_TIER_SLOTS` | 单层路由专家数 ≥ 1026 的模型（细粒度 MoE 趋势；Kimi-K3 已到 896）。显式 K 路径（`host_rows()`）已校验 1024，`auto` 路径漏校验，属于两条入口不变量不对称；后果是 graph capture / 首个 step 才在 kernel `RuntimeCheck` 报错，而非启动期给出可操作的报错。 | **值得修**：一行 `min()`，零运行时开销，无设计争议。可作为极小 `[Fix]` 单独提，或等有维护者改动 sizing 时顺手附带。 |
| `loading_done()` 重置 `_MODEL` | 唯一现实路径是未来支持投机解码（`#50317` 已把它列为 out-of-scope 的后续工作）：draft `ModelRunner` 在同进程二次 `load_model`。但届时 draft 与 target **是共享还是各自独立** host 预算、`_DeviceState`（`capacity` 取 target 的 `num_hidden_layers`）、replay hook，需要由实现者整体设计；现在无条件重置等于替未来做了一个未必正确的语义决定。 | **放弃**：没有可证的失败场景；在投机解码场景下重置反而会让 draft 重新拿到完整 host 预算（见顶部结论）。留给支持投机解码的 PR 处理。 |

## 下一步

- 精简分支后提交：只保留 `max_resident` 上限 + `test_auto_size_caps_a_tiered_layer_at_max_tier_slots`，删除两处 `reset_model()` 与对应单测，PR 文案如实写明触发条件（单层 ≥ 1026 专家）与"显式 / auto 入口不变量对齐"的动机。
- 主线精力转向轨 B（DP Attention / Disaggregation 核心主干）排查。

## 风险与边界

- 未分层（`self.tiered == False`）的层不调用 `paged_experts_tiered_plan`，其 `max_resident` 保持 `self.num_experts` 不变。
- Slack 消息默认只生成草稿，除非用户明确要求发送。
