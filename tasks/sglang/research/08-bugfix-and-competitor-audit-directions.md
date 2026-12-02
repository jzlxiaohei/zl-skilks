# SGLang `[Fix]` 转型与竞品对标（Strata / vLLM）探索全景图及优先级评估

> **调查基线**：`sgl-project/sglang@981becd7af`（2026-11-19）
> **核心背景**：自 2026-11 起，SGLang Review Agent 对 `[Perf]` PR 设立了硬性准入门槛（要求当前 `main` 上主流模型端到端吞吐/延迟提升 $\ge 3\%$，微基准不再单独过审，且严禁新增 CLI flag / env var）。相比之下，主线近期合入的 110+ 个 `[Fix]` PR **无需提供多卡/大模型 E2E 跑分数据**，只要满足 **「真实逻辑/并发/状态机缺陷 + 在 `base-a-test-cpu` 上 100% 确定性复现（修复前必红、修复后必绿）的纯 CPU 单元测试」** 即可快速过审合入。
> **文档目标**：将前序讨论的 **5 个内部高发 Bug 方向** 与 **3 个竞品（Strata / vLLM）对标衍生方向**（共 8 个方向）系统化归档，厘清它们之间的正交/包含关系，并从「过审确定性、本机纯 CPU 可验证性、代码新鲜度（Bug 密度）、维护者响应速度」四个维度评估哪些方向最有希望。

---

## 一、 `[Fix]` vs `[Perf]` 的审稿边界与硬约束

在转向 `[Fix]` 挖掘前，必须严格遵守以下两条实证准则（源自 `skills/sglang/pr-submission/SKILL.md` 与仓库 `.claude/rules/unit-test-admission.md`）：

1. **真 `[Fix]` 的判定标准与「同行预审三问（Production Reachability Filter）」**：
   - **不能包装**：输出语义、协议和状态机完全正常，仅仅减少一次显存拷贝或消除一次隐式 Host Sync 的改动，在 SGLang 中一律定性为 `[Perf]`，强行改标 `[Fix]` 会被审稿人或 Agent 退回。
   - **立项前必须通过「同行预审三问」**（吸取轨 A 排查复盘经验，避免在边缘原型或极端参数上耗费主力精力）：
     1. **是否处于主流生产模块？** 必须在 `Scheduler`、`DP Attention`、`Overlap`、`Disaggregation`、`UnifiedRadixCache`、`TokenizerManager`、`paged_experts` 等有核心 Maintainer 持续迭代的主干路径上，直接排除无人维护的外部演示原型（如 `expert_pack`）。
     2. **主流模型（DeepSeek / Qwen / Llama / Kimi）的真实配置下能否触发？** 触发条件不能依赖当前不存在的模型参数（例如要求单层专家数 $E \ge 1026$）。
     3. **生产单进程正常生命周期内是否会真实发生？** 必须是正常线上服务期间因并发请求、Abort、Retract、Chunked Prefill、多 Rank 负载差异即可触发的死锁、崩溃、资源泄漏或吞吐雪崩，而非仅在同一进程反复调用 `load_model` 的单元测试中才出现的清理问题。
   - **两类 `[Fix]` 的定位区分**：
     - **A 类（主力攻坚：现网可触发的生产故障）**：满足上述三问，直接导致死锁、崩溃、静默算错、显存/锁泄漏或性能悬崖。
     - **B 类（轻量顺手修：契约完备性与未来防御 / 测试隔离）**：当前主流参数或单进程生命周期下难以触发，但存在明确的**代码契约不对称**（例如手动传参路径做了 `_MAX_TIER_SLOTS = 1024` 校验而 `auto` 路径漏做、`loading_done()` 承诺清空进程内加载状态却漏清新增的 `disk_tier._MODEL`）。此类改动若已写好，PR 描述必须**诚实克制**，定性为“对齐显式/自动路径不变量与测试隔离契约”，绝不夸大为现网崩溃故障。
2. **单元测试准入铁律（`unit-test-admission.md` 第 1 条）**：
   - 必须在修复前代码上稳定复现失败（Fail），在修复后代码上稳定通过（Pass）；
   - 对于并发 / 协程 / 多线程 Bug，必须用 `threading.Barrier`、Mock 注入或 `asyncio.create_task` + `sleep(0)` **100% 确定性地构造交错时序**，严禁提交依赖运气的概率性压力循环（Probabilistic Stress Loop）。

---

## 二、 8 大探索方向全景梳理（5 个内部机制方向 + 3 个竞品对标方向）

我们将讨论中沉淀的 8 个方向按来源分为两组，并标明各自的源码靶区、近期主线真实合入先例与本机验证方式。

### A 组：基于 SGLang 核心状态机与并发机制的 5 个方向

#### 方向 1：DP Attention / 多 Rank 调度协同中的「Collective 死锁」与「负载失真」
- **核心机制**：在 `--enable-dp-attention` 下，各 DP Rank 拥有独立的请求队列与 `running_batch` 大小，但在每步调度的关键节点（`PrefillDelayer` 协商、`mlp_sync`、控制消息广播）必须在同一通信组上同步执行 Collective（`all_gather` / `all_reduce` / `broadcast_pyobj`）。**一旦某个 Rank 因本地局部条件（如 `_should_defer_prefill`、空队列、retract、chunked prefill 暂停、grammar 等待）触发 early return 跳过或少做一次 Collective，全组立刻死锁；若跳过负载快照发布，Router 会持续把流量灌向状态失真的单卡，导致吞吐断崖下跌。**
- **主线近期合入先例**：
  - [#50146](https://github.com/sgl-project/sglang/pull/50146) (`552e16968b`)：`running_batch >= min_bs` 的 DP Rank 触发 `_should_defer_prefill` 跳过 prefill 规划，而 `< min_bs` 的 Rank 进入规划并调用 `prefill_delayer` 的 `all_gather`，两边进入不同 Collective 死锁。
  - [#51038](https://github.com/sgl-project/sglang/pull/51038) (`173cbe4558`)：跑 `ForwardMode.IDLE` 陪跑 Collective 的 DP Rank 既不触发 `on_idle` 也不满足 `is_extend()`，导致负载快照长期停滞、DP 路由失衡。
  - [#50147](https://github.com/sgl-project/sglang/pull/50147) (`73c0e14438`)：`AbortReq` 走全局广播通道，比走 DP Worker 专属 Socket 的原请求先到，导致 Abort 被静默丢弃。
- **源码靶区**：
  - `python/sglang/srt/managers/scheduler.py`
  - `python/sglang/srt/managers/scheduler_components/dp_attn.py`
  - `python/sglang/srt/managers/prefill_delayer.py`
  - `python/sglang/srt/managers/scheduler_components/request_receiver.py`
  - `python/sglang/srt/managers/data_parallel_controller.py`
- **本机 CPU 单测落点**：`test/registered/unit/managers/test_scheduler_prefill_decode_interval.py`、`test_scheduler_on_idle_load.py`、`test_data_parallel_controller.py`（均注册在 `base-a-test-cpu`，已有基于 `threading.Barrier` 的 `_CpuGroup` 死锁检测夹具）。

---

#### 方向 2：Overlap Scheduler 双流异步竞态（`schedule_stream` vs `forward_stream`）与 `ScheduleBatch` 原位修改污染
- **核心机制**：
  1. **跨流读写竞争**：Overlap 模式下，GPU `forward_stream` 仍在异步执行上一轮 Batch，CPU 已在 `schedule_stream` 准备下一轮或执行控制指令（权重更新、LoRA 加载/卸载、内存池释放/恢复、Cache Flush、路由专家重置）。若控制路径漏调 `wait_for_launched_forward()`（即 `schedule_stream.wait_stream(forward_stream)`），会直接覆写或释放正在被上一轮 Forward 读取的张量。
  2. **违反 `ScheduleBatch` 不可变约束**：仓库专门设立了 `.claude/rules/schedule-batch-out-of-place-mutation.md` 与 `forward-batch-init-new-purity.md` 两条规则——Overlap 队列依赖 `ScheduleBatch.copy()` 的旧快照保持冻结；任何对 `ScheduleBatch` 直接字段的原位修改（`.extend()`、`+=`、`.add_()`、切片赋值）都会污染飞行中的上一轮快照或导致派生缓存（如 `seq_lens_sum`）失步。
- **主线近期合入先例**：
  - [#50717](https://github.com/sgl-project/sglang/pull/50717) (`f74df0c3d6`)：`weight_updater.py` 的 7 个权重更新入口在 Overlap / PP 模式下未等待上一轮已发射的 `forward_stream` 完成便直接写权重。
- **源码靶区**：
  - `python/sglang/srt/managers/scheduler.py` 及 `scheduler_components/` 下除 `weight_updater.py` 外的其余控制请求处理器；
  - `python/sglang/srt/managers/schedule_batch.py` 与 `model_executor/forward_batch_info.py`。
- **本机 CPU 单测落点**：`test/registered/unit/managers/test_scheduler_weight_version_tracking.py`（使用 `_RecordingStream` 验证流等待顺序，纯 CPU 运行）。

---

#### 方向 3：PD 分离（Disaggregation）/ Mooncake / 多模态 Encoder 的多线程竞争与回退死锁
- **核心机制**：`python/sglang/srt/disaggregation/` 是全仓重度使用 Python `threading.Thread`、后台传输队列、非阻塞 ZMQ 轮询与超时状态机的模块：
  1. **多线程共享字典无锁读写**：后台传输 Worker 线程直接遍历 `dict.values()` / `dict.items()` 未做 `list(...)` 快照，主线程并发增删触发 `RuntimeError: dictionary changed size during iteration`，或错误分支漏加锁（如 `session_lock`）。
  2. **Retract / 队列满时的推进死锁（Progress Starvation）**：Decode 端因内存不足触发 Retract 等待 KV 释放时，主循环提前返回跳过了对传输队列的 Poll，而释放资源的完成信号恰恰在传输队列中，造成永久互锁。
  3. **超时边界 Tick 竞态与 Teardown 泄漏**：请求恰好在超时那一个 Tick 完成了数据接收（状态变为 `SUCCESS`），但紧随其后的超时判断未检查当前状态，直接按超时将其释放；或 Teardown 时漏关底层连接/存储组件导致线程泄漏。
- **主线近期合入先例**：
  - [#50712](https://github.com/sgl-project/sglang/pull/50712) (`372b35034d`)：Decode 端存在 Retracted 请求等待时停止了轮询 Transfer Queue 导致死锁。
  - [#51077](https://github.com/sgl-project/sglang/pull/51077) (`cd3045fa6e`)：Mooncake Worker 无快照遍历 `transfer_infos[room].values()`，以及 Aux 写失败时漏加 `session_lock` 更新黑名单。
  - [#51123](https://github.com/sgl-project/sglang/pull/51123) (`8f2e5fe54e`)：Encoder Receiver 在 Timeout Tick 误杀刚成功到达的结果。
  - [#51134](https://github.com/sgl-project/sglang/pull/51134) (`7a04e8f443`)：KV Manager Teardown 时漏关 `PPConsensusStore`。
- **源码靶区**：
  - `python/sglang/srt/disaggregation/decode.py`、`prefill.py`
  - `python/sglang/srt/disaggregation/mooncake/conn.py`、`mori/conn.py`、`nixl/`
  - `python/sglang/srt/disaggregation/encoder/receiver.py`
- **本机 CPU 单测落点**：`test/registered/unit/disaggregation/` 下的 `test_decode_queue_cleanup.py`、`test_encode_receiver.py`、`test_pd_role_switch.py`（均注册在 `base-a-test-cpu`）。

---

#### 方向 4：`TokenizerManager` / `Detokenizer` 异步协程竞态、Abort 泄漏与优雅退出死锁
- **核心机制**：`TokenizerManager` 在 `asyncio` 事件循环中管理请求的完整生命周期，并通过 ZMQ 与多进程 Scheduler / 多 Tokenizer Worker 通信。当高并发下发生 **客户端断连、Abort、Timeout、流式提前退出或收到 SIGTERM** 时，容易出现：
  1. `await` 挂起点前后的状态交错竞态（如响应或 Abort Echo 在请求路由清理后到达）；
  2. 异常或早退分支漏清理以 `rid` 为 Key 的内部状态字典（长期运行导致内存泄漏或阻塞后续请求）；
  3. 多 Worker 进程优雅退出（Drain）时的关闭顺序错误。
- **主线近期合入先例**：
  - [#50518](https://github.com/sgl-project/sglang/pull/50518) (`eae4bcb70b`)：多 Tokenizer Worker 模式下，SIGTERM Drain 尚未等所有 Worker 排空便提前停止了 Scheduler。
  - [#48254](https://github.com/sgl-project/sglang/pull/48254) (`44227af064`)：请求 Abort 后 Routing 已清理，但 Abort Echo 仍尝试读取 `routed-experts`。
- **源码靶区**：
  - `python/sglang/srt/managers/tokenizer_manager.py`
  - `python/sglang/srt/managers/multi_tokenizer_mixin.py`
  - `python/sglang/srt/managers/detokenizer_manager.py`
  - `python/sglang/srt/entrypoints/http_server.py`
- **本机 CPU 单测落点**：`test/registered/unit/managers/test_tokenizer_manager_rid_cleanup.py`、`test_multi_tokenizer_sigterm_drain.py`（纯 CPU `asyncio` 测试）。

---

#### 方向 5：特定条件下触发主流模型「性能悬崖（Performance Cliff）」的 GC / 缓存 / 调度退化 Bug
- **核心机制**：平时短基准测试表现正常，但在特定分支或长稳态运行下性能断崖式暴跌甚至 OOM：
  1. **GC Freeze 失效或循环引用泄漏**：SGLang 依赖 `gc.freeze()` 避免主循环触发 Python Full GC。若某个操作（如 CUDA Graph 重捕、弹性扩缩容）解冻了 GC Heap 却在某条分支漏了重冻，或留下了跨对象循环引用，会导致每步 Decode 遭受 Full GC 停顿或旧图显存无法释放。
  2. **调度器优先级 / 预算计算反直觉退化**：如 Shortest-Prefill-First (SPF) 共享前缀去重顺序颠倒、Chunk 预约漏算特定开销导致频繁 Over-admit 与 Retract 风暴。
- **主线近期合入先例**：
  - [#50981](https://github.com/sgl-project/sglang/pull/50981) (`d1e7987757`) & [#50982](https://github.com/sgl-project/sglang/pull/50982) (`c67db7c762`)：CUDA Graph 捕获后漏掉重新冻结 GC Heap，以及重捕前未调 `backend.cleanup()` 释放旧图。
  - [#46022](https://github.com/sgl-project/sglang/pull/46022) (`0e8c255117`) & [#46063](https://github.com/sgl-project/sglang/pull/46063) (`9bf6da2214`)：SPF 调度下共享前缀去重顺序写反、Chunk 预约漏算 Encoder-replay 行。
- **源码靶区**：
  - `python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py`
  - `python/sglang/srt/managers/schedule_policy.py`
- **本机 CPU 单测落点**：`test/registered/unit/managers/` 下的调度策略单测。

---

### B 组：基于竞品对标（Strata / vLLM）转化的 3 个方向

直接拉起竞品跑大模型端到端对比代价过高（需百 GB 内存、支持 `O_DIRECT` 的物理 NVMe 盘及多卡环境），但通过**白盒审计 SGLang 为追赶竞品刚刚合入的新子系统，以及对照顶会论文/竞品已知痛点排查同位置漏洞**，可以将代价降至纯本机 CPU 单测级别：

#### 方向 6：审计 SGLang 对标 Strata 引擎的新模块 `paged_experts`（主推）与 `expert_pack`（已降级归档，不再重复排查）
- **竞品背景**：2026 年 9–11 月爆火的本地 MoE 推理引擎 **Strata** 主打将超大 MoE（如 Qwen3.8-Flash-Next 180B-A6B、DeepSeek-V4.1-Flash）拆分到 **GPU VRAM 动态热专家缓存 + Host RAM + SSD 磁盘层**。SGLang 仓库内存在两套相关实现，**必须严格区分其生产地位**：
  1. **`paged_experts`（`python/sglang/srt/layers/moe/paged_experts/`，✅ 核心主推生产模块）**：
     - 由核心开发者 `Jan Schalkamp (@N3mezis)` 在 10 月底至 11 月中旬密集迭代合入（[#42557](https://github.com/sgl-project/sglang/pull/42557) $\to$ [#48642](https://github.com/sgl-project/sglang/pull/48642) $\to$ [#49195](https://github.com/sgl-project/sglang/pull/49195)），具备 4,600+ 行单测覆盖与完整文档（`docs/docs/advanced_features/paged_experts.mdx`）。
     - **已完成排查并精简分支（分支 `fix/paged-experts-disk-tier-reset-and-cap`，commit `b6c2494c6f`）**：
       - 已放弃候选：`expert_cache.loading_done()` 重置 `disk_tier._MODEL`。**推演结论**：`ModelContext` 的生命周期贯穿构建与服务期；若未来放开投机解码，无条件重置反而会让 Draft 重新获取一份完整的 `--paged-experts-host-memory-gb` 预算（Target + Draft 钉住双倍主机内存，突破用户上限），且现有单测已通过 `patch.object` 显式隔离，故彻底移除 `reset_model()`。
       - 已保留候选：`PagedExpertsMoEMethod.max_resident` 在 Disk Tier 下限制 `_MAX_TIER_SLOTS (1024)`（`+6 / -1` 行），对齐 `auto` 与显式 `--paged-experts-num-resident` 两条入口的 1024 上界不变量（触发条件为单层 $\ge 1026$ 专家）。
  2. **`expert_pack`（`python/sglang/srt/layers/moe/expert_pack.py` & `layers/quantization/expert_pack.py`，🚫 非主流边缘原型，后续不再重复检查）**：
     - **Git 考古结论**：该模块于 `2026-08-26` 由外部高校团队通过单次大 PR [#35314 (`2d8484740d`)](https://github.com/sgl-project/sglang/pull/35314)（+8,347 行）合入，初衷仅是为跑通同 PR 附带的单卡演示脚本 `examples/runtime/deepseek_v4/benchmark_deepseek_5090.py` 与 `benchmark_kimi_k3_5090.py`（默认设置 `20 GiB` 缓存，在跑分脚本下从不触发槽位驱逐或 I/O 异常重试）。合入近 3 个月以来，除全仓机械性重构外，**无任何核心 Maintainer 对其做过功能维护**，且功能定位已被通用的 `paged_experts` 取代（见 `paged_experts.mdx:302`）。
     - **已保留分支但不再追加投入**：排查中发现的 3 个真 Bug（① `acquire` 在 `preadv` 与 `_install_staging` 完成前提前提交 `_key_to_slot` 导致 I/O 失败后产生脏缓存命中且未 `wait` 同批分片线程；② `_victim_slot` 未保护 `self._active_keys`；③ DeepSeek 多 Token Prefill 在去重专家数超 `slot_count` 时崩溃且缺 `finally: mark_used`）已完整修复并提交至本地分支 `fix/expert-pack-cache-acquire-safety`（commit `39507e4bc7`）留存备选。**后续大规范排查直接跳过 `expert_pack`* 相关全部文件，避免在边缘原型上重复耗费时间。**
- **本机 CPU 单测落点**：`test/registered/unit/layers/moe/paged_experts/test_paged_experts.py`、`test_expert_cache.py`（均注册在 `base-a-test-cpu`）。

---

#### 方向 7：对照 OSDI'26 Strata 论文，审计 `UnifiedRadixCache` / `HiCache` 的预取、树分裂与锁账本
- **竞品/论文背景**：OSDI 2026 论文《Strata: Hierarchical Context Caching for Long Context Language Model Serving》由 SGLang 核心团队发表，对应 SGLang 内的 `HiCache` / `UnifiedRadixCache`（对比 `vLLM-LMCache` 与 `TensorRT-LLM`）。论文专门指出分层 KV 缓存最脆弱的三个环节是：**Delay Hit（并发请求同时 Miss 同一前缀引发重复加载与覆盖）**、**L3/L2 异步预取提前终止时的引用计数与内存账本同步**、以及 **混合注意力（SWA / Mamba）下的树节点分裂检查点**。
- **主线近期合入先例**：
  - [#49328](https://github.com/sgl-project/sglang/pull/49328) (`388b190aec`)：L3 Prefetch 期间另一并发请求已缓存同一前缀，导致重复部分释放时统计与账本错位。
  - [#50059](https://github.com/sgl-project/sglang/pull/50059) (`90121c62a8`)：SWA 分支点与 Prompt End 检查点插入不一致导致缓存状态错乱。
- **源码靶区**：
  - `python/sglang/srt/mem_cache/unified_radix_cache.py`
  - `python/sglang/srt/mem_cache/radix_cache.py`
  - `python/sglang/srt/mem_cache/hicache_storage.py`
- **本机 CPU 单测落点**：`test/registered/unit/mem_cache/unified_radix_cache/test_unified_radix_cache_core.py`、`test_unified_radix_cache_storage.py`（纯 CPU 单测）。

---

#### 方向 8：跨模块 / 跨引擎「同构缺陷对称扫描（Isomorphic Bug Scanning）」
- **核心思路**：这不是一个单独的子目录，而是一套贯穿方向 1–7 的**高命中排查方法论**。每当 SGLang 主线（或竞品 vLLM）刚合入一个高价值的并发/状态机 `[Fix]`，立即用其缺陷模式对全仓同构代码做横向扫描：
  - **模式 A（来自 #50146）**：某处修复了 `_should_defer_prefill` 跳过 `prefill_delayer` Collective 的死锁 $\to$ 扫描所有其他可能导致部分 DP Rank 跳过 `prefill_delayer` 或 `mlp_sync` 的分支（如 DLLM、Speculative Decoding、Chunked Prefill、Retract）。
  - **模式 B（来自 #50717）**：某处修复了 `weight_updater` 漏调 `wait_for_launched_forward()` $\to$ 扫描所有其他在 `Scheduler` 中修改模型状态/权重/缓存池的入口是否同样漏掉了流等待。
  - **模式 C（来自 #51077 / #51134）**：某处修复了 `MooncakeKVManager` 的线程字典遍历崩溃或 Teardown 漏关连接 $\to$ 对称检查同目录下的 `MoriKVManager`、`NixlKVManager`、`AscendKVManager` 是否有完全相同的未修代码。

---

## 三、 结构对齐：8 个方向的去重与正交关系

为了避免排查时重复劳动，先厘清这 8 个方向的内在关系：
- **方向 7（HiCache / UnifiedRadixCache）** 本质上是 **方向 5（性能悬崖 Bug）** 在分层缓存子系统上的精确聚焦（因为缓存 `lock_ref` 泄漏或 Prefetch 账本错乱直接导致可用缓存枯竭、吞吐断崖下跌）。
- **方向 8（同构缺陷对称扫描）** 是切入 **方向 1、2、3、6、7** 最快的方法论抓手，而不是独立的代码模块。
- 因此，落到源码目录上，我们实际上拥有 **6 个完全正交的独立代码靶区** + **1 套对称扫描打法**。

---

## 四、 深度评估：哪些方向最有希望？（按 ROI 与命中率排序）

结合当前 SGLang 的审稿规则与我们的本地环境条件（Mac 本机开发、希望尽量避免租用多卡大模型跑重型 E2E），我对全部方向从四个硬指标进行打分排序：

| 排名 | 方向 | `[Fix]` 属性纯度（免 E2E 跑分） | 本机纯 CPU 闭环验证 | Bug 密度（代码新鲜度/复杂度） | Review 响应与合入速度 | 综合推荐等级 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Top 1** | **方向 6：`paged_experts` & `expert_pack`（对标 Strata 的新模块）** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ (`test_paged_experts.py` 在 `base-a-test-cpu`) | 🔥 **极高**（#48642 / #49195 刚合入几天，含多线程 I/O、超时重放、混合内存预算） | ⭐⭐⭐⭐⭐（作者 Jan Schalkamp 极度活跃） | **S 级（首选新矿）** |
| **Top 2** | **方向 1 + 8：DP Attention 协同死锁 / 负载发布遗漏（对称扫描）** | ⭐⭐⭐⭐⭐（死锁与路由失衡是典型 P0 Bug） | ⭐⭐⭐⭐⭐（`_CpuGroup` 多线程 Barrier 秒级复现） | ⭐⭐⭐⭐☆（DP + Delayer + Spec + Idle 组合分支极多） | ⭐⭐⭐⭐⭐（BBuf Agent 对此类带 CPU 复现的死锁 Fix 秒批） | **S 级（并列首选）** |
| **Top 3** | **方向 3 + 8：PD 分离（Disaggregation / Mooncake / Mori / Encoder）多线程与回退死锁** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐☆（Mock 传输层即可在 CPU 跑通） | ⭐⭐⭐⭐⭐（真正使用 Python `threading.Thread` 最密集的目录） | ⭐⭐⭐⭐⭐（Oncall `ShangmingCai` 几乎每天合入同类小 Fix） | **A+ 级（最稳快手）** |
| **Top 4** | **方向 2 + 8：Overlap Scheduler 跨流同步遗漏 & `ScheduleBatch` 原位修改** | ⭐⭐⭐⭐☆（跨流踩内存或污染快照属真 Bug；纯规范清理需防被判 Refactor） | ⭐⭐⭐⭐⭐（`_RecordingStream` 纯 CPU 验证） | ⭐⭐⭐⭐☆（刚立 `.claude/rules`，历史遗留多） | ⭐⭐⭐⭐☆ | **A 级** |
| **Top 5** | **方向 7（含方向 5 缓存部分）：`UnifiedRadixCache` / `HiCache` 预取取消与锁账本** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐（有完整 CPU Mock Fixture） | ⭐⭐⭐⭐☆（逻辑极其精密，需仔细推导状态转移） | ⭐⭐⭐⭐☆（KV Cache Oncall 审稿细致） | **A 级** |
| **Top 6** | **方向 4：`TokenizerManager` 异步生命周期与 Abort 泄漏** | ⭐⭐⭐⭐☆ | ⭐⭐⭐⭐⭐（纯 `asyncio` 单测） | ⭐⭐⭐☆☆（近期已被修过一轮，需深挖多 Worker / 多模态交错） | ⭐⭐⭐⭐☆ | **B+ 级** |

---

### 为什么强烈建议优先猛攻「Top 1（方向 6：`paged_experts`）」和「Top 2（方向 1+3 的对称扫描）」？

1. **为什么 `paged_experts`（方向 6）是当前全仓最大的“富矿”？**
   - **时间窗口极佳**：`expert_cache.py`（#48642）和 `disk_tier.py`（#49195）是过去几天才刚刚写完合入主线的数千行新代码，还没有被外部贡献者大规模扫描过。
   - **系统复杂度高但单测极友好**：它在一个模块里同时塞进了 **进程全局状态（`_MODEL = ModelContext()`）、容器内存/磁盘空间边界计算、多线程并发 `preadv` Direct I/O、后台 Host 线程与 GPU 邮箱轮询、超时放弃后的 Mamba 状态回滚重放**，而且它的核心测试文件 `test_paged_experts.py` 就注册在 `base-a-test-cpu`，本机 Mac 不需要 GPU 就能跑。

2. **为什么「DP Attention Collective 死锁 + PD 分离多线程竞态的对称扫描」（方向 1 + 3 + 8）是确定性最高的“双保险”？**
   - 主线过去 7 天合入的 `[Fix]` 里，占比最高的就是这两类（如 #50146、#50712、#51038、#51077、#51123、#51134）。
   - 它们的修法、PR 描述模板、以及纯 CPU 确定性复现单测写法（`_CpuGroup` 线程屏障、Mock 传输队列）已经有现成的满分样板，一旦扫出对称遗漏（比如 `MooncakeKVManager` 修了而 `MoriKVManager` / `NixlKVManager` 没修，或者 DP Attention 在另一条分支跳过了 Collective），几乎是 100% 稳过的 PR。

---

## 五、 下一步大规范排查行动计划（建议执行顺序）

1. **第一批次（新矿攻坚 + 对称快筛并行）**：
   - **轨 A（方向 6）—— ✅ 已完成排查与本地修复**：
     - `paged_experts`：已定位并修复 `disk_tier._MODEL` 跨次加载残留与 `auto` 模式 `max_resident` 越过 `_MAX_TIER_SLOTS` 两个边界 Bug（分支 `fix/paged-experts-disk-tier-reset-and-cap`，commit `ae49859a26`），详见 [`../active/paged-experts-disk-tier-reset-and-cap/CURRENT.md`](../active/paged-experts-disk-tier-reset-and-cap/CURRENT.md)；
     - `expert_pack`：经 Git 历史核验为 #35314 单次合入的边缘演示原型，3 个 Bug 修复已保存在本地分支 `fix/expert-pack-cache-acquire-safety`（commit `39507e4bc7`），详见 [`../active/expert-pack-cache-acquire-safety/CURRENT.md`](../active/expert-pack-cache-acquire-safety/CURRENT.md)，**后续不再重复检查 `expert_pack` 相关代码**。
   - **轨 B（方向 1 & 3 对称扫描）—— ✅ 第一轮排查已完成（详见 [`09-track-b-disagg-and-scheduler-bug-candidates.md`](./09-track-b-disagg-and-scheduler-bug-candidates.md)）**：
     - 已锁定 **B-1**（`encoder/receiver.py` 中 `AbortReq` 越过等待请求导致已完成接收的多模态请求逃逸 Abort）、**B-2**（`NixlKVManager._prefetch_staging_reqs` 漏接 `#47200` 的 `upto_tokens` 参数抛 `TypeError` 且过早锁死 `prefetched_rooms`）、**B-3**（补齐 `#51077` 遗留的主线程 `transfer_infos[room]` 跨线程快照与 TOCTOU `KeyError` 防护）。
2. **第二批次（流同步与缓存账本深挖）**：
   - **轨 C（方向 2）**：对照 #50717 与 `.claude/rules/schedule-batch-out-of-place-mutation.md` 审计 Overlap 控制路径与 `ScheduleBatch` 原位修改；
   - **轨 D（方向 7）**：审计 `unified_radix_cache.py` 中 `ongoing_prefetch` 在 Abort / Retract / Evict 交错下的 `host_lock_ref` 与 token 账本不变量。
