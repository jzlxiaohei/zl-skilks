# #50932 E2E 基准方案

目的：给 #50932 补一份"在受影响场景下的端到端实测"，对标已合入的同类 PR #50197（GDN state reset 去 host sync，+75/-2，Qwen3.5-0.8B `/v1/score` 负载 +17% req/s，每请求 sync 53→17）。结果无论大小都如实写进 PR 描述；不为凑 3% 挑数据。

## 1. 哪些配置会走到被改的代码（已核对 `origin/main`）

| 路径 | 触发条件 | 能否测 |
|---|---|---|
| `ShortConvPool.reset_slots` / `NGramPool.reset_slots` | 只有 Qwen4-Exp 架构（`models/qwen4_exp.py`，公开模型 **Qwen3.8-Flash-Next**，176B / 6B active）启用 PLE 池；它们挂在 `MambaPool._slot_siblings` 上，`MambaPool.clear_slots` 每次都先调它们 | **能**：本方案主测这条 |
| `DraftStateView.clear_slots` | `--enable-unified-memory` + 草稿头自带 recurrent state（`draft_state_layer_ids` 要求 `mtp_local_layer_ids`，目前只有 Inkling 系列）。Inkling-2-Small NVFP4 约 394 GB，需 TP4 B200/GB300 级别 | 成本过高，本轮不测；PR 里写明只测了 PLE 路径 |

`MambaPool.clear_slots` 的调用点：`model_runner.py:2061`（extend forward 且 `mamba_clear_indices` 非空，即**有新请求拿到 slot 时**），`multi_layer_eagle_worker_v2.py:601`（草稿侧），`prefill_cuda_graph_runner.py:1982`（warmup 后，不在 capture 内）。所以 sync 频率 ≈ 含新请求的 prefill batch 数，**不是每个 decode step**。负载要选"新请求多、输出短"的。

## 2. 硬件与模型

- 1× RTX PRO 6000 Blackwell 96 GB（SM120），TP=1，`RadixArk/Qwen3.8-Flash-Next-NVFP4`。这是 cookbook 里已验证的单卡配置（`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` 的 "RTX PRO 6000 notes"）。
- 主机内存 ≥ 128 GB：47.7 GiB 的 FP8 N-gram 表必须放 CPU pinned memory（`--ple-offload-embedding`），cookbook 要求 ≥ 64 GB 空闲 RAM 加 checkpoint 页缓存；Docker 需 `--ulimit memlock=-1`。
- 启动参数照抄 cookbook 的两个 cell，只换代码版本：
  - 无 MTP：`--mem-fraction-static 0.93`，并发 64
  - MTP：`--mem-fraction-static 0.96`，并发 16
  - 两者都 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- 代码：源码安装（不用 `dev-qwen38-next-local` 镜像，它早于 main），baseline = PR 的 merge-base，patch = PR head。用 `git checkout <rev> -- <3 files>` 切换，恢复用 `git checkout HEAD -- <file>`，每次启动前 `grep -n "index_fill_" ple_state_pool.py` 确认版本。
- 风险：上游 main 能否直接加载该 checkpoint 未验证；第 0 步先验证，不行就停。

## 3. 步骤（按成本递增，每步有止损点）

**第 0 步：环境与可加载性（~1 h，含下载）**
启动 baseline，跑 20 条 greedy 请求确认能出结果。加载失败 → 停，改走 oncall。

**第 1 步：sync 计数（决定是否值得做第 2 步，~30 min）**
仿 #50197：Nsight Systems `--trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi`，`/start_profile` 带 `activities=["CUDA_PROFILER"]` 包住 N=50 条请求，`nsys stats --report cuda_api_sum` 取 `cudaStreamSynchronize` 与 `cudaMemcpyAsync`（pageable H2D）次数，除以请求数。baseline / patch 各一次。
- 记录：每请求 sync 总数、其中 reset 相关的数量（patch 后应减少的那部分）。
- **止损**：如果 reset 相关 sync 只占每请求 sync 的很小一部分（例如 <10%），E2E 大概率淹没在噪声里，直接带着这个数字去找 oncall，不跑第 2 步。

**第 2 步：吞吐 A/B（~1.5 h）**
`python -m sglang.bench_serving`，随机 token，`--request-rate inf`，`--num-prompts 2000`，每格 3 轮，baseline/patch 交替启动（A B A B A B）防止漂移，取中位数。
- 主负载（高 churn，放大效应）：input 512 / output 16，并发 64（无 MTP）
- 次负载：input 512 / output 16，并发 16（MTP）
- 对照（证明无回退）：cookbook 的 1024-in / 256-out，并发 64
- 记录：req/s、TTFT p50/p99、TPOT p50、总吞吐 tok/s。baseline 跑两遍的差值作为噪声参考写进表里。

**第 3 步：一致性（~15 min）**
同一组 200 条 greedy prompt，baseline 与 patch 输出逐条比较（预期完全一致，PR 已有 `torch.equal` 证明，这里只是 E2E 层面的抽查）。

## 4. 预期与如实汇报

- 我的预估（未实测）：每次 sync 让 host 等 GPU 队列排空，损失该步的 CPU/GPU overlap，约 0.5–2 ms/次；主负载下可能有可见收益，对照负载应接近 0。达不到 3% 的可能性不小。
- 不论结果，PR 描述的 Speed 小节写：硬件、commit、完整启动命令、负载、每格中位数和噪声参考、每请求 sync 数。收益小就写小。
- 结果出来后：≥3% → Slack 顶层消息 @BBuf；<3% → 带数字找 KV Cache Merge Oncall（Zhiqiang Xie / Ke Bao），说明是小幅 perf 改进。

## 5. 成本（估算）

RTX PRO 6000 单卡按每小时约 2 美元计（以下单时的实际报价为准），总计约 4 小时，约 8–10 美元；第 1 步止损的话约 3–4 美元。跑完立刻 Stop + Terminate，日志拷回本地 `scratch/`。
