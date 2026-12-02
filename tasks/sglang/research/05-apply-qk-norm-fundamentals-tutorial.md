# 基础教程（05）：从零读懂 `apply_qk_norm` 背后的底层机制（PyTorch 内存模型、算子融合、JIT 编译与 GPU 并发）

> **关联 PR**：[#48629](https://github.com/sgl-project/sglang/pull/48629) (`822e3e2dd1` — `[Perf] models: use fused apply_qk_norm in Exaone, HunYuan-V3, AfMoE, and BailingMoE`)
> **前置知识要求**：只需基础 Python 语法与 Transformer 基本概念（知道 Attention 里有 Q、K、V 和多头机制）。
> **核心目标**：彻底搞懂为什么表面上只是把几行 `reshape + q_norm + k_norm` 换成 `apply_qk_norm`，底层却消除了显存拷贝、合并了 GPU Kernel、用上了即时编译（JIT）与双流并发（`alt_stream`）。

---

## 目录

1. [全景调用链：`apply_qk_norm` 的三层代码结构](#一-全景调用链apply_qk_norm-的三层代码结构)
2. [知识点 1：PyTorch 张量的底层真相 —— 为什么 `view(B, -1, D)` 是零拷贝，而 `reshape(-1, D)` 会触发拷贝？](#二-知识点-1pytorch-张量的底层真相--为什么-viewb--1-d-是零拷贝而-reshape-1-d-会触发拷贝)
3. [知识点 2：GPU 是怎么干活的？为什么“融合（Fused）+ 原地（In-place）”这么重要？](#三-知识点-2gpu-是怎么干活的为什么融合fused-原地in-place这么重要)
4. [知识点 3：什么是 JIT（即时编译）算子？它在干嘛？](#四-知识点-3什么是-jit即时编译算子它在干嘛)
5. [知识点 4：GPU 里的 Thread / Warp / Stream 是什么？（看懂 `qknorm.cuh` 和 `alt_stream`）](#五-知识点-4gpu-里的-thread--warp--stream-是什么看懂-qknormcuh-和-alt_stream)
6. [源码逐行对照：再看一遍 `apply_qk_norm` 实现](#六-源码逐行对照再看一遍-apply_qk_norm-实现)
7. [权威教程与系统学习路线推荐](#七-权威教程与系统学习路线推荐)

---

## 一、 全景调用链：`apply_qk_norm` 的三层代码结构

在 SGLang 中，`apply_qk_norm` 的完整实现跨越了从 Python 到 C++/CUDA 的四个核心文件：

| 层级 | 文件路径 | 核心职责 |
| :--- | :--- | :--- |
| **1. Python 统一调度入口** | `python/sglang/srt/models/utils.py` (`apply_qk_norm`) | 判断当前硬件（CPU / CUDA / 其他）和运行模式，分发到最优路径（CPU 融合算子 / CUDA JIT 融合算子 / 双流 Fallback）。 |
| **2. JIT 算子编译与封装层** | `python/sglang/kernels/ops/layernorm/norm.py` (`fused_inplace_qknorm`) | 根据模型运行时的 `head_dim` 和 `dtype`，动态编译（JIT）并缓存对应的 CUDA C++ 模板。 |
| **3. CUDA JIT Kernel 实现** | `python/sglang/kernels/jit/csrc/elementwise/qknorm.cuh` (`QKNormKernel`) | GPU 硬件加速核心：支持跨步视图（Strided View）零拷贝读取、Q/K 统一任务池调度、Half-Warp 16B 向量化访存与原地写回。 |
| **4. CPU AOT Kernel 实现** | `python/sglang/kernels/aot/csrc/cpu/norm.cpp` (`fused_qk_norm_cpu`) | CPU 硬件加速核心：通过 OpenMP 多线程并行 + AVX/AMX 向量化指令原地完成 Q/K 归一化。 |

---

## 二、 知识点 1：PyTorch 张量的底层真相 —— 为什么 `view(B, -1, D)` 是零拷贝，而 `reshape(-1, D)` 会触发拷贝？

### 2.1 Tensor 不是“多维数组”，而是“一维内存 + 说明书”

在 Python 里你看到的张量可能是二维、三维的，但在显卡的物理显存（Memory）里，**所有数据永远是一条一维的、连续排列的数字长龙（称为 `Storage`）**。

PyTorch 之所以能把一维内存看成多维张量，靠的是两张“说明书”（元数据 Metadata）：
- **`shape`（形状）**：每个维度有多长。
- **`stride`（步长）**：在某个维度上“往前走一步”，需要在底层一维内存里**跨过多少个数字**。

> **核心定律**：只要能通过**修改说明书（`shape` 和 `stride`）**来改变张量的形状，而**不动底层内存里的任何数字**，就叫做**零拷贝（Zero-Copy / View）**，耗时几乎为 0！

### 2.2 用具体数字看 `qkv.split` 发生了什么

假设我们有一个微缩版的 GQA（Grouped-Query Attention）层：
- `batch_size (token数) = 2`（Token 0 和 Token 1）
- `head_dim = 2`
- `q` 有 **2 个 head**（长度 $2 \times 2 = 4$），`k` 有 **1 个 head**（长度 $2$），`v` 有 **1 个 head**（长度 $2$）。

**第一步**：`qkv, _ = self.qkv_proj(hidden_states)` 算出来一个形状为 `[2, 8]` 的大张量。它在物理显存里是这样排布的：

```text
物理显存地址:   0        1        2        3        4        5        6        7        8        9       10       11       12       13       14       15
显存内容:    [ T0_Q_h0_0, T0_Q_h0_1, T0_Q_h1_0, T0_Q_h1_1, T0_K_h0_0, T0_K_h0_1, T0_V_h0_0, T0_V_h0_1, T1_Q_h0_0, T1_Q_h0_1, T1_Q_h1_0, T1_Q_h1_1, T1_K_h0_0, T1_K_h0_1, T1_V_h0_0, T1_V_h0_1 ]
             |<------------ Token 0 的 Q (4个数) ----------->|<--- Token 0 K/V (4个数) --->|<------------ Token 1 的 Q (4个数) ----------->|<--- Token 1 K/V (4个数) --->|
             |<-------------------------------- Token 0 (共 8 个数) ---------------------->|<-------------------------------- Token 1 (共 8 个数) ---------------------->|
```

**第二步**：执行 `q, k, v = qkv.split([4, 2, 2], dim=-1)`。
`split` **不会复制内存**！它只是给 `q` 写了一张说明书，让 `q` 依然指向 `qkv` 的同一块物理显存：
- `q.shape = (2, 4)`（2 个 Token，每个 Token 4 个数）
- `q.stride = (8, 1)`：
  - 在第 1 维（同一个 Token 内部往右走 1 步）：内存跨 **1** 个数。
  - 在第 0 维（从 Token 0 跳到 Token 1）：内存必须跨过 **8** 个数（因为中间夹着 Token 0 的 K 和 V！）。

注意：**此时 `q` 在显存里是“有空洞”的（非连续，Non-contiguous）**：读完 Token 0 的 4 个 Q 元素（地址 `0~3`）后，必须跳过地址 `4~7`（K 和 V），才能在地址 `8` 读到 Token 1 的 Q。

### 2.3 为什么原来手写的 `q.reshape(-1, head_dim)` 会被迫拷贝内存？

在你的 PR 修改之前，各个模型里的写法是 `q.reshape(-1, 2)`，也就是想把形状从 `(2, 4)` 变成二维的 `(4, 2)`（一共 4 个 head，每个 head 2 个数）：
- 第 0 行（`T0_Q_h0`）：物理地址起点是 **0**
- 第 1 行（`T0_Q_h1`）：物理地址起点是 **2**（跟上一行起点相差 **2**）
- 第 2 行（`T1_Q_h0`）：物理地址起点是 **8**（跟上一行起点相差 **6**！）
- 第 3 行（`T1_Q_h1`）：物理地址起点是 **10**（跟上一行起点相差 **2**）

**矛盾出现了**：
在二维张量 `(4, 2)` 里，第 0 维（行与行之间）只能有**一个固定的步长 `stride[0]`**！
但现在，第 0 行到第 1 行跨了 **2** 个数，第 1 行到第 2 行却跨了 **6** 个数！**没有任何一个固定的 `stride` 数字能同时描述“有时跨 2、有时跨 6”**。

所以：
- 如果你写 `q.view(-1, 2)`，PyTorch 会直接报错：`RuntimeError: view size is not compatible with input tensor's size and stride`。
- 如果你写 `q.reshape(-1, 2)`，`reshape` 的规则是“能不拷就不拷，实在不行就偷偷申请一块新显存把数据搬过去”。于是 PyTorch 被迫在 GPU 上新开辟一块内存，把 `T0_Q` 和 `T1_Q` 搬过去拼成紧凑的一块（`aten::clone`）。**这就白白多出了显存分配 + 数据搬运的开销！**

### 2.4 为什么 `q.view(batch_size, -1, head_dim)` 就能 100% 零拷贝？

现在看 `apply_qk_norm` 里的写法：`q.view(2, 2, 2)`（即 `[batch_size, num_heads, head_dim]`，保留 3 个维度）：
- **第 0 维（Token 与 Token 之间）**：从 Token 0 到 Token 1，固定跨 **8** 个数！
- **第 1 维（同一个 Token 内的 Head 与 Head 之间）**：从 `h0` 到 `h1`，固定跨 **2** 个数！
- **第 2 维（同一个 Head 内的元素之间）**：固定跨 **1** 个数！

三个维度，刚好用三个固定步长 `stride = (8, 2, 1)` 完美描述任意一个元素的物理地址：
$$\text{物理地址} = \text{token\_id} \times 8 + \text{head\_id} \times 2 + \text{dim\_id} \times 1$$

**结论**：`q.view(batch_size, -1, head_dim)` **只需要改一下说明书，完全不需要移动或复制显存里的任何一个字节**，实现 100% 零拷贝！

### 2.5 动手验证：10 行 Python 脚本亲眼看内存地址

你可以在本地终端直接运行下面这段纯 Python 代码验证：

```python
import torch

# 模拟 2 个 token，q_size=4 (2个head * head_dim=2), kv_size=2
qkv = torch.randn(2, 8)
q, k, v = qkv.split([4, 2, 2], dim=-1)

print("原始 qkv 首地址:", qkv.data_ptr())
print("split 后 q 首地址:", q.data_ptr(), "shape:", q.shape, "stride:", q.stride())

# 1. 旧写法：reshape(-1, head_dim) -> 首地址变了！发生了隐式内存拷贝！
q_reshaped = q.reshape(-1, 2)
print("reshape(-1, 2) 后首地址:", q_reshaped.data_ptr(), "是否同一块内存:", q_reshaped.data_ptr() == q.data_ptr())

# 2. 新写法：view(batch_size, -1, head_dim) -> 首地址完全不变！100% 零拷贝！
q_viewed = q.view(2, -1, 2)
print("view(2, -1, 2) 后首地址:", q_viewed.data_ptr(), "是否同一块内存:", q_viewed.data_ptr() == q.data_ptr())
print("view(2, -1, 2) 的 stride:", q_viewed.stride())  # 输出 (8, 2, 1)
```

---

## 三、 知识点 2：GPU 是怎么干活的？为什么“融合（Fused）+ 原地（In-place）”这么重要？

### 3.1 厨房比喻：显存（HBM） vs 寄存器（Registers / SRAM）

你可以把 GPU 想象成一家有上万名厨师（CUDA 核心）的超级厨房：
- **显存（HBM，比如 80GB）**：是**远处的冷冻仓库**。容量极大，但搬运食材来回一趟非常慢。
- **寄存器/共享内存（Registers/SRAM，只有几十 MB）**：是厨师面前的**切菜案板**。速度极快（比显存快上百倍），但空间极小。

像 `RMSNorm` 这种计算：
$$\text{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^D x_j^2 + \epsilon}} \cdot w_i$$
它的数学计算非常简单，厨师在案板上一眨眼就算完了；**90% 的时间都花在“从仓库（显存）把数据搬到案板，算完再搬回仓库”的路上**。这类算子在高性能计算中叫做 **访存密集型算子（Memory-bound Operator）**。

### 3.2 CPU 派活的开销（Kernel Launch Overhead）

Python 跑在 CPU 上，矩阵和向量计算跑在 GPU 上。每当你在 Python 里调一次算子（比如 `q.reshape` 拷贝、`self.q_norm`、`self.k_norm`），CPU 都要往 GPU 发送一次“派工单”（称为 **Kernel Launch**）。
如果算子切得很碎，GPU 厨师干活只用了 2 微秒，CPU 填派工单却花了 5 微秒，GPU 就会经常处于“等 CPU 派活”的空转状态。

### 3.3 旧写法 vs `apply_qk_norm` 的执行流水对比

```mermaid
flowchart TD
    subgraph Old["旧写法：手写 _apply_qk_norm (4 次显存读写 + 4 次 GPU Kernel)"]
        O1["1. q.reshape(-1, D)<br/>分配新显存 + 拷贝 Q"] --> O2["2. self.q_norm(q)<br/>读 Q -> 算 Norm -> 写新显存 Q_out"]
        O2 --> O3["3. k.reshape(-1, D)<br/>分配新显存 + 拷贝 K"]
        O3 --> O4["4. self.k_norm(k)<br/>读 K -> 算 Norm -> 写新显存 K_out"]
    end

    subgraph New["新写法：apply_qk_norm (1 次原位读写 + 1 次 GPU Kernel)"]
        N1["q.view & k.view<br/>仅修改 shape/stride 元数据，0 耗时"] --> N2["fused_inplace_qknorm<br/>1 个 Kernel 直接按 stride 读取 Q 和 K，<br/>算完直接写回 qkv 原内存位置 (In-place)"]
    end
```

通过对比可以看到 `apply_qk_norm` 做了两件大事：
1. **算子融合（Operator Fusion）**：把 `q_norm` 和 `k_norm` 合成 **1 个** GPU 任务，CPU 只派一次工。更重要的是，在 GQA 模型中，`k` 的头数往往很少（例如 `q` 有 32 个头，`k` 只有 2 个头），单独为 `k` 启动一次 GPU 任务会导致大量 GPU 核心闲置；把 `q` 和 `k` 拼在一个任务池里（共 34 个头）一起算，就能让所有 GPU 核心满载运行！
2. **原地操作（In-place）**：直接从 `qkv` 的原始内存位置读出 `q` 和 `k`，在寄存器上算完归一化后，**直接覆盖写回原来的内存格子**，连输出张量的显存分配都省了。

---

## 四、 知识点 3：什么是 JIT（即时编译）算子？它在干嘛？

在 `python/sglang/kernels/ops/layernorm/norm.py` 中，你看到 `fused_inplace_qknorm` 调用了 `_jit_qknorm_module(head_dim, q.dtype)`：

```python
@cache_once
def _jit_qknorm_module(
    head_dim: int, dtype: torch.dtype, half_warp: bool = True
) -> Module:
    args = make_cpp_args(head_dim, is_arch_support_pdl(), dtype, half_warp)
    return load_jit(
        "qknorm",
        *args,
        cuda_files=["elementwise/qknorm.cuh"],
        cuda_wrappers=[("qknorm", f"QKNormKernel<{args}>::run")],
    )
```

### 4.1 Python、AOT 与 JIT 的区别

- **Python 不能直接跑在 GPU 上**：GPU 只认识编译好的二进制机器码（由 CUDA C++ 编译生成）。
- **AOT（Ahead-Of-Time，预先编译）**：在安装 PyTorch 或 `sgl-kernel` 时，开发者提前把 C++/CUDA 代码编译成 `.so` 二进制文件打包好。缺点是：**打包的时候不知道你将来跑的模型 `head_dim` 是 64、128 还是 256**。如果写通用循环代码，性能不够极致；如果把所有参数组合提前全部编译一遍，安装包会膨胀到几个 GB。
- **JIT（Just-In-Time，即时编译）**：当你启动 SGLang 加载模型时，Python 已经知道了当前模型的 `head_dim = 128`、`dtype = bfloat16` 以及当前显卡架构。于是 Python **当场调用 `nvcc`（NVIDIA 编译器）**，把 `qknorm.cuh` 这份 C++ 模板专门针对 `head_dim=128, dtype=bf16` 编译成一个极致优化的二进制模块，并用 `@cache_once` 缓存在内存和磁盘中，后续推理直接调用！

### 4.2 为什么把 `head_dim` 变成编译期常量能让 GPU 更快？

在 `qknorm.cuh` 中，`kHeadDim` 是 C++ 模板参数（编译时就写死的常量）：
```cpp
template <int64_t kHeadDim, bool kUsePDL, typename Float>
__global__ void fused_qknorm_warp(const QKNormParams __grid_constant__ params)
```
当编译器在编译阶段就明确知道 `kHeadDim == 128` 且 `sizeof(Float) == 2`（即 `bf16` / `fp16`）时：
1. **寄存器分配精确到字节**：1 个 Head 刚好是 $128 \times 2 = 256$ 字节。
2. **128-bit 向量化访存**：如果派 16 个 GPU 线程合作处理这 1 个 Head，每个线程刚好负责 $256 \div 16 = 16$ 字节（8 个 `bf16` 数字）。GPU 硬件有一条专门的指令（`ld.global.v4.u32`），可以**一条指令一口气从显存搬运 16 字节到寄存器**，比一个数字一个数字搬快得多。
3. **零循环开销**：因为大小固定，编译器会把所有循环完全展开（Loop Unrolling），没有任何多余的判断跳转指令。

---

## 五、 知识点 4：GPU 里的 Thread / Warp / Stream 是什么？（看懂 `qknorm.cuh` 和 `alt_stream`）

### 5.1 Thread（线程）、Warp（线程束）与 Block/CTA（线程块）

GPU 的成千上万个计算核心是按三级编制管理的：
1. **Thread（线程）**：最小的打工人，每个线程有自己独立的寄存器，负责加载和计算几个数字。
2. **Warp（线程束）**：**固定 32 个线程组成一个班组**，它们在硬件上步调完全一致。
   - 在 `RMSNorm` 里，因为要把整个 Head（比如 128 个数字）求平方和 $\sum x_i^2$，单个线程手里只有 8 个数字的局部平方和，所以需要同一个班组里的线程互相交换手里的数值（硬件指令叫 **Warp Shuffle**，直接在寄存器之间传纸条，只需几个时钟周期），瞬间算出整个 Head 的平方和均值！
   - 在 `qknorm.cuh` 中：
     - 当 `head_dim == 128` 时，使用 **`fused_qknorm_half_warp`**：把 32 人的 Warp 拆成两个 16 人的小组（Half-Warp），**一个 Warp 同时算 2 个 Head**！
     - 当 `head_dim <= 256` 时，使用 **`fused_qknorm_warp`**：1 个 Warp（32 人）算 1 个 Head。
     - 当 `head_dim > 256`（512 / 1024）时，使用 **`fused_qknorm_cta`**：1 个大队（Block / CTA，包含多个 Warp）通过共享内存（Shared Memory）合作算 1 个 Head。

### 5.2 `qknorm.cuh` 是如何同时处理 Q 和 K 的？

看 `qknorm.cuh` 第 47~65 行的核心循环：

```cpp
  const auto num_q_and_k_heads = num_qo_heads + num_kv_heads;
  const auto num_works = num_q_and_k_heads * num_tokens;
  ...
  for (auto idx = start_worker_id; idx < num_works; idx += num_workers) {
    const int64_t token_id = idx / num_q_and_k_heads;
    const int64_t head_id = idx % num_q_and_k_heads;
    const auto load_q = head_id < num_qo_heads;
    const auto input = load_q ? pointer::offset(q, 2 * (token_id * q_stride + head_id * kHeadDim))
                              : pointer::offset(k, 2 * (token_id * k_stride + head_id * kHeadDim));
    const auto weight = load_q ? q_weight : k_weight;
    const auto input_vec = gmem.load(input);
    const auto weight_vec = gmem.load(weight);
    const auto output_vec = norm::apply_norm_warp<kHeadDim>(input_vec, weight_vec, eps);
    gmem.store(input, output_vec);
  }
```

这段代码的精妙之处：
1. **统一任务编号**：假设每个 Token 有 32 个 Q Head、4 个 K Head，那每个 Token 就有 $32 + 4 = 36$ 个 Head 需要做 RMSNorm。
   - 当 `head_id` 在 `0 ~ 31` 之间时，`load_q = true`，线程去 `q` 的地址读数据，乘 `q_weight`；
   - 当 `head_id` 在 `32 ~ 35` 之间时，`load_q = false`，线程去 `k` 的地址读数据，乘 `k_weight`。
2. **直接按 `q_stride` / `k_stride` 跨步寻址**：`token_id * q_stride + head_id * kHeadDim` 直接算出了该 Head 在 `qkv` 原始张量中的物理偏移量，读出来算完后 `gmem.store(input, output_vec)` 原地写回！
3. **指针预偏移技巧**：注意 `k` 的地址计算写的是 `head_id * kHeadDim` 而不是 `(head_id - num_qo_heads) * kHeadDim`。因为 Host 端在启动 Kernel 前（第 209 行），已经提前把传入的 `k` 指针减去了 `num_qo_heads * kHeadDim`，从而在 GPU 内部循环里省掉了一次减法指令。

### 5.3 你在 PR 中传递的 `alt_stream`（CUDA 流）又是什么？

在 `bailing_moe_linear.py`、`bailing_moe_v3.py`、`exaone_moe.py`、`hunyuan_v3.py` 中，你还给 `apply_qk_norm` 传入了 `alt_stream=self.alt_stream`：

- **CUDA Stream（流）** 就像是给 GPU 派活的**流水线队列**。默认情况下，所有算子都排在一条主队列（`current_stream`）里顺序执行。
- 万一遇到不支持 JIT 融合算子的场景（例如非 CUDA 硬件、`head_dim` 不在支持列表、或开启了确定性推理模式），`apply_qk_norm` 会进入 Fallback 分支，分别调用 `q_norm` 和 `k_norm`。
- 此时在 CUDA Graph 捕获模式下，代码会利用副流 `alt_stream` 实现**双流并行**：
  - 主流（`current_stream`）执行 `q_norm(q)`；
  - **与此同时**，副流（`alt_stream`）并行执行 `k_norm(k)`；
  - 最后 `current_stream.wait_stream(alt_stream)` 汇合。这样即使走降级路径，也能让 Q 和 K 的归一化重叠执行！

---

## 六、 源码逐行对照：再看一遍 `apply_qk_norm` 实现

理解了上面 4 个知识点后，现在再回看 `python/sglang/srt/models/utils.py` 中的 `apply_qk_norm`，每一行都清晰明了：

```python
def apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    alt_stream: Optional[torch.cuda.Stream] = None,
    allow_inplace: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = q.size(0)
    q_eps = q_norm.variance_epsilon
    k_eps = k_norm.variance_epsilon

    # 【路径 1：CPU 融合路径】
    # 在 CPU 上且满足条件时，调用 C++ OpenMP + 向量化算子原地完成 Q/K Norm
    if allow_inplace and can_use_fused_qk_norm_cpu(q, k, head_dim, q_eps, k_eps):
        torch.ops.sgl_kernel.fused_qk_norm_cpu(
            q, k, q_norm.weight, k_norm.weight, q_eps
        )
        return q, k

    # 【路径 2：CUDA JIT 原地融合路径（主力加速路径）】
    if (
        _is_cuda
        and allow_inplace
        and (q_eps == k_eps)
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and get_exec().graph.cuda_graph_config.prefill.tc_compiler
        != "inductor"  # 如果开了 inductor 编译，交给 inductor 自动融合
        and can_use_fused_inplace_qknorm(head_dim, q.dtype)
    ):
        # 关键点：使用 3D .view(batch_size, -1, head_dim) 实现 100% 零拷贝视图！
        # 然后在 1 个 JIT CUDA Kernel 里原地修改 q 和 k
        fused_inplace_qknorm(
            q=q.view(batch_size, -1, head_dim),
            k=k.view(batch_size, -1, head_dim),
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            head_dim=head_dim,
            eps=q_eps,
        )
        return q, k

    # 【路径 3：Fallback 降级路径（支持 alt_stream 双流并行）】
    if alt_stream is not None and get_is_capture_mode():
        current_stream = get_current_device_stream_fast()
        alt_stream.wait_stream(current_stream)
        q_by_head = _reshape_for_qk_norm(q, head_dim)
        q_by_head = q_norm(q_by_head)
        with torch.cuda.stream(alt_stream):
            k_by_head = _reshape_for_qk_norm(k, head_dim)
            k_by_head = k_norm(k_by_head)
        current_stream.wait_stream(alt_stream)
    else:
        q_by_head = _reshape_for_qk_norm(q, head_dim)
        q_by_head = q_norm(q_by_head)
        k_by_head = _reshape_for_qk_norm(k, head_dim)
        k_by_head = k_norm(k_by_head)
    q = q_by_head.view(q.shape)
    k = k_by_head.view(k.shape)
    return q, k
```

---

## 七、 权威教程与系统学习路线推荐

如果你想系统补齐“大模型推理加速 / PyTorch 底层机制 / GPU 编程”这块拼图，不需要一上来就啃几千页的 C++ 手册，按下面 **4 个阶段（由浅入深）** 阅读最权威、最直观的资料：

### 第 1 阶段：搞懂 PyTorch 张量内存模型与底层机制（耗时：1~2 天）
1. **[Edward Z. Yang — PyTorch Internals (必读神作)](http://blog.ezyang.com/2019/05/pytorch-internals/)**
   - **作者**：PyTorch 核心作者之一。
   - **内容**：用极简的图解把 Tensor、Storage、Stride、View、Dispatch 机制一次性讲透。读完这篇，你对 `view`、`reshape`、`contiguous`、`split` 永远不会再迷糊。
2. **[PyTorch 官方文档：Tensor Views](https://pytorch.org/docs/stable/tensor_view.html)**
   - **内容**：官方列出了哪些 PyTorch 操作返回 View（零拷贝），哪些情况下会触发拷贝。

### 第 2 阶段：搞懂 GPU 硬件架构与算子融合原理（耗时：2~3 天）
1. **[Horace He — Making Deep Learning Go Brrrr From First Principles (必读神作)](https://horace.io/brrr_intro.html)**
   - **作者**：PyTorch 团队核心成员（`torch.compile` 与性能优化核心作者）。
   - **内容**：完全从零开始，用最通俗的比喻讲清楚 GPU 的 **Compute-bound（计算瓶颈）**、**Memory-bound（访存瓶颈）**、**Overhead-bound（CPU 调度瓶颈）**，以及为什么 **Operator Fusion（算子融合）** 能大幅加速。这是几乎所有大模型推理工程师的启蒙必读文章。
2. **[GPU Mode 公开课 (YouTube / GitHub)](https://github.com/gpu-mode/lectures)**
   - **内容**：由 PyTorch、NVIDIA、Meta 一线工程师联合录制。前 4 讲非常适合入门，可视化展示了 GPU 线程是如何读写显存的。

### 第 3 阶段：动手体验 GPU Kernel 编程（耗时：1~2 周）
1. **[Sasha Rush — GPU Puzzles](https://github.com/srush/GPU-Puzzles)**
   - **作者**：康奈尔大学教授、《The Annotated Transformer》作者。
   - **内容**：交互式 Jupyter Notebook 闯关游戏！用纯 Python 语法模拟 CUDA 线程（`threadIdx`、`blockIdx`、Shared Memory），通过画图让你亲手写出向量加法、归约求和等，完全不用配 C++ 环境。
2. **[OpenAI Triton 官方 Tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)**
   - **内容**：先看它的 **Tutorial 01 (Vector Add)** 和 **Tutorial 05 (Layer Norm)**。Triton 用 Python 写 GPU 算子，看懂 Triton 的 LayerNorm 教程后，再回头看 CUDA 的 `qknorm.cuh` 会发现逻辑一模一样。
3. **SGLang 仓库自带的 JIT Kernel 教程（强烈推荐）**：
   - 仓库内路径：`.claude/skills/add-jit-kernel/SKILL.md`
   - **内容**：手把手教你 SGLang 的 `load_jit`、`TensorMatcher`、`qknorm.cuh` 这套轻量级 JIT 算子框架是如何设计和编写的。

### 第 4 阶段：深入 GPU 并行计算体系结构
1. **《Programming Massively Parallel Processors (PMPP, 第 4 版)》**（作者：Wen-mei Hwu, David Kirk）
   - CUDA 编程领域的“圣经”，前 6 章非常易读，专门讲解 Thread / Warp / Block / Memory 层次结构。
2. **SGLang 算子融合目录参考**：
   - 仓库内路径：`.agents/skills/llm-torch-profiler-analysis/references/fuse-overlap-catalog.md`
   - 汇总了 SGLang 中所有经典的算子融合与多流重叠优化模式。
