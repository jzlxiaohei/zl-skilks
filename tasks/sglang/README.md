# SGLang 性能优化 (`[Perf]`) 贡献路线图与技术档案库

本目录用于系统化沉淀 SGLang 推理引擎的性能优化切入点、底层原理分析、源码定位、微基准测试方案及 PR 模板。

## 工作入口

- 项目配置：[`project.yaml`](./project.yaml)
- 当前任务：[`active/encoder-receiver-abort-order/CURRENT.md`](./active/encoder-receiver-abort-order/CURRENT.md)

---

## 一、 已完成 / 进行中的 PR 复盘

| 序号 | 状态 | PR / 分支 | 标题与核心改动 | 核心收益 |
| :--- | :--- | :--- | :--- | :--- |
| **PR #1** | ✅ **Merged** ([#48629](https://github.com/sgl-project/sglang/pull/48629)) | `822e3e2dd1` | `[Perf] models: use fused apply_qk_norm in Exaone, HunYuan-V3, AfMoE, and BailingMoE` | 消除 6 个模型在 `qkv.split` 后的 2 次隐式 `reshape` 显存拷贝，接入 `fused_inplace_qknorm`（单算子原位更新）并透传 `alt_stream` 双流重叠 |
| **PR #2** | ✅ **Merged** ([#50696](https://github.com/sgl-project/sglang/pull/50696)) | `bb0d416adb` | `[Perf] qwen3-next: Use fused_sigmoid_mul for the attention output gate` | 消除 CUDA / ROCm 路径的 `gate.reshape` 隐式克隆与非融合 `sigmoid + mul`；直接消费 3D strided gate view，并补充 QK prologue 与 sigmoid gate 单测 |
| **PR #3** | 🟡 **Open** ([#50932](https://github.com/sgl-project/sglang/pull/50932)) | `f1b7b6c4ec` | `[Perf] mem_cache: Use index_fill_ in the remaining slot-reset paths to avoid host syncs` | 覆盖 `DraftStateView`、`ShortConvPool`、`NGramPool` 三条 slot reset；A100 微基准显示 eager 1.39–4.58×，in-flight GEMM 后 host enqueue 从约 565–623 µs 降至 22–31 µs |
| **PR #4** | ⚪ **Closed** ([#50978](https://github.com/sgl-project/sglang/pull/50978)，2026-11-19 实测无 E2E 收益后主动关闭) | `72e5dae046` | `[Perf] sampling: Re-derive top-p and min-p flags when filtering a batch` | 请求退出后重新推导 `need_top_p_sampling` / `need_min_p_sampling`，避免剩余 batch 持续停留在 min-p 三算子链或错过 simple-sampling 快路径 |
| **Fix 候选 #1（已精简）** | 🟢 **Ready**（仅保留 1024 上限，已移除 `reset_model`） | `b6c2494c6f` (`fix/paged-experts-disk-tier-reset-and-cap`) | `[Fix] paged-experts: Cap auto K at the disk tier plan kernel limit` | 在 Disk Tier 下为 `max_resident` 增加 `_MAX_TIER_SLOTS (1024)` 上界保护，对齐显式与 `auto` 入口不变量（`reset_model()` 因投机解码下会翻倍计算预算已放弃移除） |
| **Fix 候选 #2（边缘原型，放弃）** | 🚫 **Abandoned**（后续不再排查该模块） | `39507e4bc7` (`fix/expert-pack-cache-acquire-safety`) | `[Fix] expert_pack: Commit cache slots after staging install and bound prefill spans` | 修复 #35314 遗留的 I/O 异常脏缓存命中、`_active_keys` 未保护与多 Token Prefill 槽位溢出崩溃（因 `expert_pack` 系非主流演示原型，不提交） |
| **PR #5** | 🟡 **Open** ([#51519](https://github.com/sgl-project/sglang/pull/51519)) | `f62b13b91e` (`fix/encoder-receiver-abort-order`) | `[Fix] encoder: Abort waiting requests before draining embeddings in the same tick` | 修复 `MMReceiverBase._process_waiting_requests` 将同 Tick 完成接收的等待请求排到 `AbortReq` 之后导致 Abort 丢失、请求逃逸进入调度的 Bug |

> **2026-11-17 状态核验**：#50932 仍为 `OPEN / REVIEW_REQUIRED`，尚未进入主线；因此研究文档 04 的 PR B 只能标为“已提交”，不能标为“已完成”。PR B 之外的 KDA accept-lens（PR A）和 ReplaySSM write-position（PR C）也尚未提交。

---

## 二、 后续进阶贡献路线图（从“外围接线”到“核心引擎”）

前两个 PR 帮助我们打通了 SGLang 的代码规范、CI 门禁与审稿流程，但本质上属于**“模型层横向接线（Model Plumbing）”**。为了提升后续贡献的技术含金量，我们将后续方向按技术深度划分为 **三个阶梯**，分别整理在以下独立文档中：

### 📁 文档导航

1. **[`01-model-fusion-plumbing-backlog.md`](./research/01-model-fusion-plumbing-backlog.md) —— 第一阶：模型层算子融合与零拷贝积压库（保底快手 PR）**
   - **定位**：低风险、高通过率的横向扩展储备（难度 ★☆☆☆☆ ~ ★★☆☆☆）。
   - **包含内容**：
     - **方向 B**：为 `Apertus`、`Moss-VL`、`MiniCPM` 接入 `apply_qk_norm`（PR `#48629` 姊妹篇，消除显式 `.contiguous()` 与 `.reshape()` 拷贝）。
     - **方向 C**：为 `HrmText`、`AfMoE`、`GigaChat3.5`、`MiniCPM` 等 Gated Attention 模型接入原位 `fused_sigmoid_mul`。
     - **方向 D-1**：修复 `Step3p5` Attention 中悬空未使用的 `self.alt_stream`。

2. **[`02-sampling-batch-state-invariants.md`](./research/02-sampling-batch-state-invariants.md) —— 第二阶（系统状态机级）：修复 `SamplingBatchInfo` 动态缩容时的状态粘滞退化**
   - **定位**：深入 Continuous Batching 调度与采样核心层（`schedule_batch.py` + `sampling_batch_info.py` + `sampler.py`），难度 ★★★☆☆，**本机纯 CPU 即可完整跑通单测**。
   - **核心痛点**：补全刚合入的 [PR #50400](https://github.com/sgl-project/sglang/pull/50400) 遗留的状态机漏洞——当运行 Batch 中唯一带 `min_p > 0` 或 `top_p < 1.0` 的请求完成退出后，`filter_batch` 未重新推导 `need_min_p_sampling` 与 `need_top_p_sampling`，导致剩余整个 Batch 在后续数百步 Decode 中永久卡在慢速的 3 算子串联重归一化分支或全词表排序分支。

3. **[`03-triton-kernel-strided-qknorm-fix.md`](./research/03-triton-kernel-strided-qknorm-fix.md) —— 备选方向（算子一致性与单测补齐）：对齐 `fused_qk_gemma_rmsnorm` 的 3D 跨步寻址**
   - **定位**：轻量级 Kernel 一致性修复与单测补充（`python/sglang/srt/models/utils.py`），**优先级已下调至 `02` 之后**。
   - **审计结论**：虽然 `q.reshape(-1, head_dim)` 在 `num_heads > 1` 时触发隐式拷贝的数学推导完全成立，但经调用链可达性核查，该函数目前仅在 `qwen3_5.py` 的 `_is_hip` / `_is_xpu` 且 `attn_output_gate=False` 分支下被调用（CUDA 走 `fused_qk_gemma_rmsnorm_rope_gate`，CPU 已重绑定至 C++ `fused_qk_gemma_rmsnorm_cpu`，ROCm 默认 `attn_output_gate=True` 走 `fused_qk_gemma_rmsnorm_with_gate`）。因此适合作为与 `#27656` 对齐寻址方式并补齐单测的 `[Kernel]` PR，而不宜声称大幅端到端性能收益。

4. **[`04-host-sync-and-hicache-deep-dive.md`](./research/04-host-sync-and-hicache-deep-dive.md) —— 第三阶（系统架构级·PR B 已提交，PR A / C 待实现）：消除隐式 `GPU -> CPU` Host Sync 阻塞点**
   - **定位**：直接对标刚合入的 [PR #50197](https://github.com/sgl-project/sglang/pull/50197)，在 `layers/attention/linear/` 与 `mem_cache/` 中完成静态扫描，并对每个候选做过源码复核与**可举证性**评估。拆为三个 PR，**提交顺序 B → A → C**（按能否本机闭环举证排序，而非按改动价值）：
     1. **PR B（已提交：[#50932](https://github.com/sgl-project/sglang/pull/50932)，尚未合入）** `mem_cache/kv/layout/state.py:543-552` 的 `DraftStateView.clear_slots`（父类 `:360` 已写明规范却漏改；注意**全仓没有 `FusedDraftStateView` 这个类名**）、`ple_state_pool.py:115-117` 的两个 `reset_slots`。单测与 A100 基准已经补齐；最新主线仍保留原 scalar assignment。
     2. **PR A（价值最高，但举证链更长）** `kda_backend.py:1270`：`self.accept_lens_pool[slots] = 1`，注释自述 `Runs once per KDA layer`，是唯一的每层热路径；紧邻上一行右值为 device 张量，不改。单测挂 `test_kda_fused_accept_indices.py`（`1-gpu-small`，本机只能 skip，需等 CI 或租机）。
     3. **PR C（通用池，需 NPU 分支）** `replayssm_write_pos` 三处（`memory_pool.py:1267` / `static_kv_storage.py:680` / `kv/storage.py:728`）。
   - **已排除**：`mem_cache/allocator/hisparse.py:180,287,524,662` ——该函数下一行就在做布尔掩码索引（数据依赖形状），本来就会同步，改了净收益为零。
   - **两条硬约束**：① `_is_npu` 分支**按模块的平台可达性决定，不要一律加**：PR A 在 FlashInfer 专属路径上（NPU 恒为 `None`）、PR B 所在的 `KVArena` 子系统仅 CUDA 运行且父类无条件调用 `index_fill_`，这两个都不加；只有 PR C 的通用池要照 `swa.py:501-508` 加。② `set_sync_debug_mode("error")` 在部分 torch 版本抓不到标量 H2D 拷贝，测试必须照 `test_swa_unittest.py:182` 的 `skipTest` 模式写，不能断言"修改前必抛"。
   - **举证材料**：`mem_cache/kv/alloc/band.py:1751` 的注释里有维护者实测的 `~16 ms per 8192-token free`，是本方向最有力的 Motivation 数据。

5. **[`05-apply-qk-norm-fundamentals-tutorial.md`](./research/05-apply-qk-norm-fundamentals-tutorial.md) —— 基础内功教程：从零读懂 `apply_qk_norm` 背后的底层机制**
   - **定位**：面向具备基础 Python 与 Transformer 概念的开发者，以 PR `#48629` 为切入点，从零讲透大模型推理优化的四大底层基石。
   - **包含内容**：
     - **PyTorch 内存模型**：Storage / Shape / Stride 原理，为什么 `q.view(B, -1, D)` 是 100% 零拷贝而 `q.reshape(-1, D)` 会触发隐式显存拷贝（附 10 行可运行验证脚本）。
     - **GPU 架构与算子融合**：HBM 显存 vs 寄存器带宽瓶颈、Kernel Launch 开销，以及 Fused + In-place 为什么能大幅提速。
     - **JIT 即时编译算子**：为什么运行时动态编译 `head_dim` 模板能实现 16B 向量化访存与循环展开。
     - **GPU 并发模型**：Thread / Half-Warp / Block 协作归约机制、`qknorm.cuh` 源码拆解与 `alt_stream` 双流并发，以及分阶段权威学习资料推荐。

6. **[`06-beyond-kv-cache-state-pools-tutorial.md`](./research/06-beyond-kv-cache-state-pools-tutorial.md) —— 基础教程：除了 KV Cache，现代大模型推理里还有哪些 Cache？**
   - **定位**：全景解析 `MambaPool`、PLE 旁路状态（`ShortConvPool` / `NGramPool`）、SWA 滑窗与 `DraftStateView` 的显存布局及 `clear_slots` 生命周期。

7. **[`07-scheduler-python-performance-candidates.md`](./research/07-scheduler-python-performance-candidates.md) —— 性能候选验证计划：Scheduler Python 热路径、DP 协调与 Logprob 物化**
   - **定位**：针对 `running_batch.filter_batch()` O(B) 扫描、普通 Serving Logprob 物化与 DP Attention Metadata Sync 的测量驱动验证方案。

8. **[`08-bugfix-and-competitor-audit-directions.md`](./research/08-bugfix-and-competitor-audit-directions.md) —— `[Fix]` 转型与竞品对标（Strata / vLLM）探索全景图及优先级评估**
   - **定位**：应对 2026-11 起 `[Perf]` PR 严苛的 $\ge 3\%$ 主流模型 E2E 准入门槛，梳理 8 大高价值 `[Fix]` 探索方向（5 个内部并发/死锁/性能悬崖机制方向 + 3 个对标 Strata 引擎与 OSDI'26 论文的衍生方向），确立「同行预审三问」筛选标准并归档轨 A 结论。

9. **[`09-track-b-disagg-and-scheduler-bug-candidates.md`](./research/09-track-b-disagg-and-scheduler-bug-candidates.md) —— 轨 B 深度排查报告：PD 分离（Disaggregation）与多模态 Encoder 生产主干 Bug 候选及同行预审**
   - **定位**：基于「同行预审三问」对生产主干 `disaggregation/` 进行深度排查，锁定 3 个纯 CPU 单测可 100% 确定性复现的真 Bug：**B-1**（EPD 多模态 `MMReceiverBase._process_waiting_requests` 中 `AbortReq` 越过等待请求导致 Abort 丢失）、**B-2**（`NixlKVManager._prefetch_staging_reqs` 漏接 `#47200` 的 `upto_tokens` 参数且过早锁死 `prefetched_rooms`）、**B-3**（Optimistic Prefill 半握手窗口期主线程并发访问 `transfer_infos[room]` 的 `RuntimeError` / `KeyError` 竞态，补齐 `#51077`）。

10. **[`10-http-rid-collision-and-abort-audit.md`](./research/10-http-rid-collision-and-abort-audit.md) —— HTTP 入口安全审计：用户自带 `rid` 的跨请求冲突与 `/abort_request` 前缀误杀**
   - **定位**：回答"A 的回复会不会打到 B"。**S-1**：多 tokenizer worker 下，同一 `rid` 共享 detokenizer 状态，且非结束行不带自身路由、按被后者覆盖的 header 路由，导致 **A 的中间流式文本被串发到 B 的 worker 并追加进 B 的响应**（CPU 已复现），属跨请求隔离失效的信息泄露；**S-2**：`AbortReq` 前缀匹配导致正常断连/超时误杀同前缀请求（上游已有 3 个开放 PR）。

11. **[`11-http-rid-and-abort-audit-supplement.md`](./research/11-http-rid-and-abort-audit-supplement.md) —— `10` 补充审计：Bug vs 安全问题定性、同域新增缺陷与上游 PR 查重**
   - **定位**：修订 **S-1 / S-2** 定性（**S-1** 因中间行错投并入对方响应，定性为中等严重度信息泄露/跨请求隔离失效，优先在入口唯一化 `rid`；**S-2** 按功能性可用性 Bug 处理且上游已有 #41481/#41502/#43476），横向新增 **N-1**（`n > 1` 下 `regenerate_rid()` 导致预处理/Warmup Abort 逃逸，已与 #41763 撞车）、**N-2**（多 Worker 下 `abort_all=True` 未广播至其他 Worker 且 `pause_generation(mode="abort")` 仅检查发起方进程锁）、**N-3**（`/v1/responses` 的 `request_id` 前缀契约不一致与重复 ID 覆写 Store）。

---

## 三、 挖掘高质量 `[Perf]` 贡献点的通用方法论

1. **对照 `.agents/skills/llm-torch-profiler-analysis/references/fuse-overlap-catalog.md`**：
   - 仓库内置的这份目录列出了所有已知的算子融合（Fusion）与多流重叠（Overlap）模式；
   - 检查新模型或次主力路径是否漏掉了目录中的标准融合模式。
2. **追踪近一周主干刚合入的 `[Perf]` Commit 并做“不变量完备性审查”**：
   - 运行 `git log --grep="^\[Perf\]" -n 30 --oneline`；
   - 当某个核心开发者修复了一个点（例如 `#50400` 刷新了 `top_k` 标志、`#23575` 融合了 `GemmaRMSNorm`），立刻用数学不变量或内存布局原理审视它：**“它的对称变量（`top_p`/`min_p`）刷了吗？它的输入张量在 `num_heads > 1` 时真的没拷贝吗？”**——这是发现高技术含量 PR 最有效的捷径。
3. **按“可举证性”而不是只按技术深度排序**：
   - 一个候选在立项前必须回答三个问题：**调用链在目标平台上真的可达吗**（`03` 就是在这一步被下调的）？**它所在的函数是否本来就会同步/拷贝**（`04` 的 HiSparse 候选就是在这一步被排除的）？**我能拿到前后对比数据吗**（纯 CPU 单测 > 单卡微基准 > 需要多卡 + 特定投机配置的 E2E）？
   - 仓库内已有的实测数字（如 `band.py:1751` 的 `~16 ms`）和维护者自己写的约束性注释，比任何自行推导都更有说服力，优先引用。
   - 提交与跟进流程（PR 描述四小节、Slack review agent 的触发方式、哪些 CI 红色可忽略、租 GPU 跑数据）见 [`skills/sglang/pr-submission/SKILL.md`](../../skills/sglang/pr-submission/SKILL.md)。
4. **严守 SGLang 架构红线（`.claude/rules/`）**：
   - 新数据结构用 `msgspec.Struct` 而非 `@dataclass`；
   - 禁止防御性 `getattr(obj, "x", None)`；
   - 禁止业务代码直接读 `server_args`，必须通过 `RuntimeContext`（如 `get_exec()`、`get_schedule()`）读取；
   - 新增单测必须满足 `unit-test-admission.md` 的三条准入标准之一（真实 Bug 回归 / 边界与不变量属性 / 关键路径账本同步）。
