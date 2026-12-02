# 第一阶：模型层算子融合与零拷贝积压库 (Model Plumbing Backlog)

> **定位**：延续已合入的 [PR #48629](https://github.com/sgl-project/sglang/pull/48629) 和 [PR #50696](https://github.com/sgl-project/sglang/pull/50696) 的模式，把仓库已有的高性能融合算子（`apply_qk_norm`、`fused_sigmoid_mul`）或 `alt_stream` 双流重叠普及到遗漏的模型中。
> **特点**：改动小、风险低、Review 快，适合作为日常保持活跃度的补充 PR。

## 2026-11-17 主线复核

调查基线：`sgl-project/sglang@6321f714dd`。

| 项目 | 状态 | 主线证据 |
| :--- | :--- | :--- |
| Exaone / HunYuan-V3 / AfMoE / BailingMoE 的 `apply_qk_norm` 接入 | ✅ 已完成 | [#48629](https://github.com/sgl-project/sglang/pull/48629)，merge commit `822e3e2dd1` |
| Qwen3-Next 3D strided gate 的 `fused_sigmoid_mul` | ✅ 已完成 | [#50696](https://github.com/sgl-project/sglang/pull/50696)，merge commit `bb0d416adb` |
| 方向 B：Apertus / Moss-VL / MiniCPM 的 `apply_qk_norm` | ⬜ 未完成 | 主线仍分别存在 `.contiguous().view(...)` 或 split view 上的 `.reshape(...)` |
| 方向 C：HrmText / AfMoE / GigaChat3.5 的 attention gate | ⬜ 未完成 | 主线仍使用 `torch.sigmoid(...) * attn_output` |
| 方向 D-1：Step3p5 `alt_stream` | ⬜ 未完成 | `self.alt_stream` 仍只保存未使用，`forward_prepare_native` 串行执行 Q/K norm |

注意：#48629 虽然修改了 `afmoe.py`，完成的是 **Q/K norm 融合**；本文方向 C 中 AfMoE 的 **attention output gate 融合**仍未完成，不能按文件名重叠误判。

---

## 方向 B：为 `Apertus`、`Moss-VL`、`MiniCPM` 接入 `apply_qk_norm`（`#48629` 姊妹篇）

### 1. 问题根因 (Root Cause)
在 `qkv, _ = self.qkv_proj(hidden_states)` 之后通过 `q, k, v = qkv.split(...)` 切分出的 `q` 和 `k` 是第 0 维步长不连续的切片视图（`stride(0) = q_size + 2 * kv_size`）。
目前以下三个模型仍在手写 `q_norm` / `k_norm`，不仅无法命中 CUDA 的 `fused_inplace_qknorm`（单算子原位融合）和 CPU 的 `fused_qk_norm_cpu`，还会触发 2 次隐式（甚至显式）的 DtoD 显存拷贝：

1. **`python/sglang/srt/models/apertus.py`（第 203–206 行）**：
   ```python
   qkv, _ = self.qkv_proj(hidden_states)
   q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
   q = self.q_norm(q.contiguous().view(-1, self.head_dim)).view_as(q)
   k = self.k_norm(k.contiguous().view(-1, self.head_dim)).view_as(k)
   ```
   - 这里直接显式调用了 `.contiguous()`，每层强制分配并拷贝 `q` 和 `k`！
   - `self.q_norm` 和 `self.k_norm` 均为标准 `RMSNorm(self.head_dim, eps=config.rms_norm_eps)`。

2. **`python/sglang/srt/models/moss_vl.py`（第 966–970 行，`MossVLSelfAttention.forward`）**：
   ```python
   qkv, _ = self.qkv_proj(hidden_states)
   q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
   q = self.q_norm(q.reshape(-1, self.head_dim)).view(q.shape)
   k = self.k_norm(k.reshape(-1, self.head_dim)).view(k.shape)
   ```
   - `q.reshape(-1, self.head_dim)` 在非连续 `qkv.split` 视图上触发隐式 `aten::clone`。
   - `self.q_norm` 和 `self.k_norm` 均为标准 `RMSNorm(self.head_dim, eps=config.rms_norm_eps)`。
   - *(注：同文件第 755 行的 `MossVLTextCrossAttention` 因 `k` 仅在 `cross_attention_states is not None` 时存在且来自独立 `k_proj`，保持原样不动，只改 `MossVLSelfAttention`)*。

3. **`python/sglang/srt/models/minicpm.py`（第 325–331 行，`MiniCPMAttention.forward`）**：
   ```python
   qkv, _ = self.qkv_proj(hidden_states)
   q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

   if self.qk_norm:
       q = self.q_norm(q.reshape(-1, self.head_dim))
       k = self.k_norm(k.reshape(-1, self.head_dim))
   ```
   - 同样是标准 `RMSNorm(self.head_dim, eps=self.rms_norm_eps)`，当 `self.use_rope` 为 `True` 时紧接着又执行了 `q = q.reshape(-1, self.num_heads * self.head_dim)`。接入 `apply_qk_norm` 后可直接保持 `[B, q_size]` 形状，连第 333–334 行的二次 `reshape` 都可以省掉。

### 2. 修改方案
在 `apertus.py`、`moss_vl.py`、`minicpm.py` 中统一引入 `from sglang.srt.models.utils import apply_qk_norm`，并将上述代码块替换为：

```python
q, k = apply_qk_norm(
    q=q,
    k=k,
    q_norm=self.q_norm,
    k_norm=self.k_norm,
    head_dim=self.head_dim,
)
```

---

## 方向 C：为 Gated Attention 模型接入原位 `fused_sigmoid_mul`

### 1. 问题根因 (Root Cause)
在带有 Sigmoid 输出门控（Gated Attention）的模型中，Attention 算完后会执行 `attn_output * torch.sigmoid(gate)`。
在 PyTorch Eager 模式下，这会发射 **2 个独立的 Elementwise Kernel**（`aten::sigmoid` + `aten::mul`）并分配 **2 块临时显存**。
而 `sglang.kernels.ops.elementwise.elementwise.fused_sigmoid_mul(attn_output, gate, inplace=True)`（以及 CPU 上的 `torch.ops.sgl_kernel.fused_sigmoid_mul_cpu`）可以在 **1 个 Kernel 内完成计算并原位写回 `attn_output`**，且支持 2D 非连续行切片（`gate.stride(0)`）和 3D 非连续头切片。

目前尚未接入 `fused_sigmoid_mul` 的模型位置包括：

1. **`python/sglang/srt/models/hrm_text.py`（第 224–233 行，`HrmTextAttention.forward`）**：
   ```python
   gqkv, _ = self.gqkv_proj(hidden_states)
   g, q, k, v = gqkv.split(
       [self.q_size, self.q_size, self.kv_size, self.kv_size], dim=-1
   )
   q, k = self.rotary_emb(positions, q, k)
   attn_out = self.attn[str(current_step)](q, k, v, forward_batch)
   # Sigmoid gate (HrmText / Qwen3Next style).
   attn_out = torch.sigmoid(g) * attn_out
   ```
   - 这里的 `g` 是从 `gqkv.split` 切出来的 2D 非连续列切片（`g.stride(0) = 2 * q_size + 2 * kv_size`，`g.stride(1) = 1`）。
   - `fused_sigmoid_mul` 第 96–98 行专门写了：
     ```python
     # A 2D gate may be a column slice of a wider GEMM output.
     if gate.ndim == 2:
         assert gate.stride(1) == 1, "a 2D gate must have inner stride 1"
         gate_stride_row = gate.stride(0)
     ```
   - 因此 `fused_sigmoid_mul(attn_out, g, inplace=True)` 可以直接零拷贝读取 `g` 并原位更新 `attn_out`！

2. **`python/sglang/srt/models/afmoe.py`（第 415–417 行，`AfmoeAttention.forward`）**：
   ```python
   gate_vals, _ = self.gate_proj(hidden_states)
   attn_output = attn_output * torch.sigmoid(gate_vals)
   output, _ = self.o_proj(attn_output)
   ```
   - 可在 CUDA/HIP 下直接替换为 `attn_output = fused_sigmoid_mul(attn_output, gate_vals, inplace=True)`（参考 `muse_glimmer.py` 第 317–320 行的写法）。

3. **`python/sglang/srt/models/gigachat35.py`（第 313–315 行，`GigaChat35MLA._o_proj_gate_hook`）**：
   ```python
   gate, _ = self.attn_gate(self._gate_input)
   attn_output = attn_output * torch.sigmoid(gate)
   ```
   - 同样可替换为 `fused_sigmoid_mul(attn_output, gate, inplace=True)`。

---

## 方向 D-1：修复 `Step3p5` Attention 中悬空未使用的 `self.alt_stream`

### 1. 问题根因 (Root Cause)
在阶跃星辰模型 `python/sglang/srt/models/step3p5.py` 中：
- `Step3p5DecoderLayer.__init__` 特意将 `alt_stream` 传给了 `Step3p5Attention`；
- `Step3p5Attention.__init__` 第 365 行也保存了 `self.alt_stream = alt_stream`；
- 但是在 `Step3p5Attention.forward_prepare_native`（第 367–375 行）中，`self.alt_stream` 完全没被使用，而是串行执行了两次 `GemmaRMSNorm`（且在 ROCm/XPU/CPU 下也没有调用 `fused_qk_gemma_rmsnorm`）：

```python
    def forward_prepare_native(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(q.reshape(-1, self.head_dim)).reshape(q_shape)
        k = self.k_norm(k.reshape(-1, self.head_dim)).reshape(k_shape)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v
```

### 2. 修改方案
完全对齐 `qwen3_next.py` / `qwen3_5.py` 中的 `_apply_qk_norm` 逻辑：
- 当 `self.alt_stream is not None and get_is_capture_mode()` 时，在主 Stream 上执行 `self.q_norm`，在 `self.alt_stream` 上并发执行 `self.k_norm`；
- 在 `_is_hip or _is_xpu or _is_cpu` 时调用 `fused_qk_gemma_rmsnorm`。
*(注：可与 [`03-triton-kernel-strided-qknorm-fix.md`](./03-triton-kernel-strided-qknorm-fix.md) 中的 `fused_qk_gemma_rmsnorm` 零拷贝修复联动提交)*。
