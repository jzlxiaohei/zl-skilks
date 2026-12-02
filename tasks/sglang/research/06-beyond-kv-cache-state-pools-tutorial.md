# 基础教程（06）：除了 KV Cache，现代大模型推理里还有哪些 Cache？（Mamba 状态池、PLE 旁路状态、SWA 滑窗与 Draft 融合块全景解析）

> **关联分支 / PR**：`perf/mem-cache-slot-clear-index-fill`（`state.py`、`ple_state_pool.py`）与 `kda_backend.py`
> **前置知识要求**：知道标准 Transformer 里有 KV Cache（每生成一个 Token 就要把它的 Key 和 Value 存下来）。
> **核心目标**：搞懂为什么在 SGLang 的 `python/sglang/srt/mem_cache/` 目录下，除了经典的 KV Cache 之外，还有 `MambaPool`（`conv` + `temporal`）、`ShortConvPool`、`NGramPool`、`DraftStateView`、`ReplaySSM` 等五花八门的状态池，以及它们在显存里长什么样、为什么需要 `clear_slots` / `reset_slots`。

---

## 目录

1. [为什么只有 KV Cache 不够用了？（从 $O(N)$ 膨胀到 $O(1)$ 固定槽位）](#一-为什么只有-kv-cache-不够用了从-on-膨胀到-o1-固定槽位)
2. [全景地图：SGLang 中的 5 大类显存缓存池](#二-全景地图sglang-中的-5-大类显存缓存池)
3. [第 1 类：线性注意力状态池 (`MambaPool` / `StateView` —— `conv` + `temporal`)](#三-第-1-类线性注意力状态池-mambapool--stateview--conv--temporal)
4. [第 2 类：投机解码草稿状态视图 (`DraftStateView`)](#四-第-2-类投机解码草稿状态视图-draftstateview)
5. [第 3 类：PLE 旁路状态池 (`ShortConvPool` 与 `NGramPool`)](#五-第-3-类ple-旁路状态池-shortconvpool-与-ngrampool)
6. [第 4 类：滑动窗口缓存池 (`SWAKVPool`)](#六-第-4-类滑动窗口缓存池-swakvpool)
7. [第 5 类：投机回放环形缓冲 (`ReplaySSM` / `accept_lens_pool`)](#七-第-5-类投机回放环形缓冲-replayssm--accept_lens_pool)
8. [生命周期总结：为什么“按请求分配的槽位”必须在回收时 `clear_slots`？](#八-生命周期总结为什么按请求分配的槽位必须在回收时-clear_slots)

---

## 一、 为什么只有 KV Cache 不够用了？（从 $O(N)$ 膨胀到 $O(1)$ 固定槽位）

在传统的 Transformer（如 Llama-3、Qwen2.5）中，每当模型生成第 10,000 个词时，Full Attention（全注意力）必须回头看前面全部 9,999 个词的 Key 和 Value。
- **传统 KV Cache 的痛点**：上下文越长，KV Cache 占用的显存就按 **$O(N)$ 线性暴涨**（比如 256K 上下文时，单条请求的 KV Cache 就能吃掉几十 GB 显存），而且每一步 Decode 都要把这几十 GB 数据从显存读一遍。

为了解决长上下文的显存爆炸问题，2025–2026 年的新一代旗舰大模型（如 **`Qwen3-Next`、`Qwen3.5`、`Qwen4-Exp`、`Kimi-Linear`、`MiniMax-M2/M3`、`Step3.5`**）纷纷采用了 **“混合架构（Hybrid Architecture）”**：
- 每 4 层里，只保留 **1 层 Full Attention**（用传统 KV Cache 保证精确回忆能力）；
- 其余 **3 层替换为线性注意力 / 状态空间模型（Mamba2 / Gated DeltaNet (GDN) / Kimi Delta Attention (KDA)）**！

**线性注意力层的革命性特征**：
它不需要把历史每一个词的 K 和 V 都存下来，而是像人脑做“读书笔记”一样，把过去所有看过的词**压缩进一个大小完全固定的状态矩阵（Recurrent State）**里！
- 不管你输入了 100 个词还是 1,000,000 个词，这层线性注意力占用的显存**永远只有固定的一小块（$O(1)$ 恒定大小）**！

---

## 二、 全景地图：SGLang 中的 5 大类显存缓存池

正是因为模型里同时存在“按 Token 增长的层”和“按请求固定大小的层”，SGLang 的 `mem_cache/` 演化出了两套截然不同的寻址体系：

| 缓存池名称 | 寻址粒度 | 显存随长度增长？ | 核心源码位置 | 典型使用模型 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 经典 KV Cache (`MHATokenToKVPool` / `MLATokenToKVPool`)** | **按 Token (Page)** 寻址 | 是，$O(N)$ 线性增长 | `mem_cache/memory_pool.py` | 所有含 Full Attention / MLA 的模型 |
| **2. 滑动窗口 KV Cache (`SWAKVPool`)** | **按窗口内 Token** 寻址 | 封顶在窗口长度 $W$（如 4096） | `mem_cache/allocator/swa.py` | Gemma3/4、Step3.5、Inkling、MiMo |
| **3. 线性注意力状态池 (`MambaPool` / `StateView`)** | **按请求槽位 (`slot`)** 寻址 | **否，$O(1)$ 完全固定** | `mem_cache/kv/layout/state.py`<br>`mem_cache/memory_pool.py` | Qwen3-Next、Qwen3.5、Kimi-Linear、Falcon-H1 |
| **4. 投机草稿状态块 (`DraftStateView`)** | **按请求槽位 (`slot`)** 寻址 | **否，$O(1)$ 完全固定** | `mem_cache/kv/layout/state.py:494` | 开启 MTP / EAGLE 的混合架构模型 |
| **5. PLE 旁路状态池 (`ShortConvPool` + `NGramPool`)** | **按请求槽位 (`slot`)** 寻址 | **否，$O(1)$ 完全固定** | `mem_cache/ple_state_pool.py` | Qwen4-Exp / Qwen3.8-Flash-Next |

---

## 三、 第 1 类：线性注意力状态池 (`MambaPool` / `StateView` —— `conv` + `temporal`)

打开 `python/sglang/srt/mem_cache/kv/layout/state.py` 或 `memory_pool.py`，你会看到 `mamba_cache` 里面永远包含两个核心张量：**`conv`** 和 **`temporal`**。它们分别干什么？

### 1. `conv`（短一维因果卷积状态，`conv_state`）
在线性注意力（Mamba2 / GDN / KDA）进入递归计算之前，都会先经过一个窗口很小的 **1D 因果卷积（Causal Conv1d，通常窗口大小 `kernel_size = 4`）**，用来捕捉相邻三四个词的局部搭配关系。
- 在 Decode 阶段，每次只进来 **1 个新词**；要算出窗口大小为 4 的卷积，模型必须记得**当前请求紧挨着的前 3 个词（`kernel_size - 1 = 3`）的向量**！
- 这前 3 个词的缓存就存在 `mamba_cache.conv` 里，形状为 `[num_layers, max_slots, conv_dim, kernel_size - 1]`。

### 2. `temporal`（时序递归状态矩阵，`ssm_state` / `recurrent_state`）
这是线性注意力的核心“记忆大脑”（状态矩阵 $H_t$）。
- 每进来一个新词 $x_t$，模型执行一步递推公式：
  $$H_t = A_t \cdot H_{t-1} + B_t \cdot x_t$$
- 算完之后，新的 $H_t$ 直接**原地覆盖**写回 `mamba_cache.temporal` 中该请求对应的 `slot` 里（形状通常为 `[num_layers, max_slots, num_heads, head_k_dim, head_v_dim]`）。

---

## 四、 第 2 类：投机解码草稿状态视图 (`DraftStateView`)

这是我们在 `python/sglang/srt/mem_cache/kv/layout/state.py:494` 修改的第一个类。

- **背景**：开启投机解码（MTP / EAGLE）时，系统里同时跑着两个模型：**主模型（Target / Host Model）** 和 **草稿小模型（Draft Model）**。
- 当草稿小模型也包含线性注意力层（Mamba/GDN）时，它也需要存自己的 `conv` 和 `temporal` 状态。
- **SGLang 的 Unified Memory 巧妙设计**：为了省去给草稿模型单独维护一套槽位分配器的开销，SGLang 把每一个请求槽位（Slot Entry）扩大了一截：
  ```text
  同一个物理 Slot Entry 的显存布局（见 state.py:40）：
  [ 主模型 conv x L 层 | 主模型 temporal x L 层 | 草稿模型 conv x Ld 层 | 草稿模型 temporal x Ld 层 ]
  ```
- **`DraftStateView.clear_slots` 干的事**：当草稿模型在 `decode`、`target-verify`、`draft-extend` 阶段需要重置某几个请求的草稿状态时，它必须**只清零右边属于草稿模型的那半截（`self.mamba_cache.conv` 和 `temporal` 视图），绝对不能把左边主模型正在用的状态给清掉**！

---

## 五、 第 3 类：PLE 旁路状态池 (`ShortConvPool` 与 `NGramPool`)

这是我们在 `python/sglang/srt/mem_cache/ple_state_pool.py` 修改的两个类。

### 什么是 PLE（Per-Layer Embedding）？
在最新的超稀疏架构（如 **`Qwen4-Exp` / `Qwen3.8-Flash-Next`**）中，为了在不增加主干参数计算量的前提下大幅提升模型容量，引入了 **Per-Layer Embedding (PLE)** 机制：在每一层 Decoder Layer 开始前，额外查一张与当前词及前几个词相关的词表嵌入，并注入到残差流中。

这套 PLE 机制需要每个请求维护两份极其轻量的“旁路状态（Side States）”：

1. **`ShortConvPool`（PLE 短卷积池，`ple_state_pool.py:42`）**：
   - PLE 分支内部也有一个局部短卷积层，需要记住每个请求在每一层最近几个 step 的短卷积滑窗。
   - 张量 `self.conv_state` 形状为 `(层数, max_slots + 1, 通道数, 窗口长度)` —— 所以它的 **Slot 轴在第 1 维（`dim=1`）**，重置时调用 `self.conv_state.index_fill_(1, indices, 0)`。

2. **`NGramPool`（N-Gram 历史词 ID 池，`ple_state_pool.py:148`）**：
   - PLE 查表需要知道当前请求**最近生成的 $K$ 个 Token ID 是什么**（构成一个 N-Gram 词组来哈希查表）。这份历史 Token ID 是整个请求全局共享的（不分层）。
   - 张量 `self.context` 形状为 `(max_slots + 1, context_len)` —— 所以它的 **Slot 轴在第 0 维（`dim=0`）**！
   - 当一个新请求刚开始、还没有历史词时，窗口里应该填什么？不能填 `0`（因为 Token ID `0` 在词表里代表字符 `!` 或其他真词），必须填 **`self.eos_token_id`（句子结束符 ID）** 作为空白占位符！所以重置时调用 `self.context.index_fill_(0, indices, self.eos_token_id)`。

---

## 六、 第 4 类：滑动窗口缓存池 (`SWAKVPool`)

在 `Gemma3/4`、`Step3.5`、`Mistral` 等模型中，部分 Attention 层采用 **Sliding Window Attention (SWA，滑动窗口注意力)**：
- 比如设置窗口大小 $W = 4096$，意味着模型生成第 10,000 个词时，这层 Attention **只看最近的 4096 个词（第 5905 ~ 10000 个词）**，第 1 ~ 5904 个词的 KV Cache 已经过期作废，可以立刻回收给别的请求用！
- 因此 `SWAKVPool` 维护了一张映射表 `full_to_swa_index_mapping`，把全局 Token 位置映射到滑动窗口池里的物理槽位；一旦某个页滑出窗口被释放，就调用 `index_fill_(0, full_indices, 0)` 把映射清零。

---

## 七、 第 5 类：投机回放环形缓冲 (`ReplaySSM` / `accept_lens_pool`)

在投机解码（Speculative Decoding）中，草稿模型一口气猜了 4 个词，主模型一次性验证（Verify）这 4 个词，结果发现**前 2 个词猜对了，后 2 个词猜错了**！
- 对于普通 KV Cache 很好办：把后 2 个词的 KV 指针往回退 2 格就行。
- **但对于线性注意力（Mamba / GDN / KDA）就麻烦了**：因为状态矩阵 $H_t$ 是每一步原地覆盖更新的，算完第 4 个词后，$H_2$ 已经被 $H_4$ 覆盖掉了，怎么回滚到第 2 个词的状态？
- 为此 SGLang 设计了两套机制：
  1. **Scratch 快照 + `accept_lens_pool`（即 PR A `kda_backend.py:1270` 所在处）**：验证时把猜的每一步状态暂存在 `intermediate_ssm[slot, step]` 里，并用 `accept_lens_pool[slot]` 记录上一轮接受了几个词，下一轮直接从对应的 `step` 槽位读取，省去来回拷贝；
  2. **`ReplaySSM` 环形缓冲（即 PR C `replayssm_write_pos` 所在处）**：维护一个小型环形队列和写指针 `replayssm_write_pos[slot]`，记录尚未合并的步数。

---

## 八、 生命周期总结：为什么“按请求分配的槽位”必须在回收时 `clear_slots`？

对比一下 **传统 KV Cache** 和 **Mamba / PLE 状态池** 的区别，你就彻底明白为什么我们的 PR 这么重要了：

- **传统 KV Cache（先写后读，无需清零）**：
  当新 Token 分到 KV Cache 的第 500 行时，Attention 算子会先把当前 Token 算出来的 $K$ 和 $V$ **覆盖写入**第 500 行，然后再去读它。所以第 500 行里原来有什么垃圾数据根本无所谓，不用清零。
- **Mamba / PLE 状态池（先读后写，不清零就串台！）**：
  递推公式是 $H_t = A_t \cdot H_{t-1} + B_t \cdot x_t$。当新请求的第一步（Prefill / Extend）开始算 $H_1$ 时，**它上来第一步就要去读 $H_0$（即槽位里现有的值）**！
  如果槽位 `#3` 里还留着上一个刚结束的请求的数据（$H_{\text{old}} \neq 0$），新请求就会把上一个人的记忆当成自己的初始记忆算进去（发生跨请求状态污染）！

因此，在混合架构模型中，**每当槽位分配给新请求或重置时，`clear_slots` / `reset_slots` 是每次必跑的关键路径**；而将它们从触发 CPU-GPU 同步阻塞的 `t[idx] = scalar` 改为异步零阻塞的 `index_fill_`，正是保障 Overlap Scheduler 流水线满速运转的关键一环。
