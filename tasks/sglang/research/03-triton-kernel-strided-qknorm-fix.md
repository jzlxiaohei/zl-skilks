# 备选方向（03）：`fused_qk_gemma_rmsnorm` 的 3D 跨步寻址对齐与单测补齐

> **状态评估（经二次审视更新）**：⚠️ **优先级下调（建议作为 Code Cleanup / Test 补齐，而非主力 `[Perf]` PR）**
> **涉及模块**：`python/sglang/srt/models/utils.py`、`test/registered/kernels/ops/layernorm/test_fused_qk_gemma_rmsnorm_gate.py`
> **核心结论**：张量步长的数学推导完全成立，但该函数在主干当前的**实际命中面极窄**（CUDA 与 CPU 均不走此路径，ROCm 常规 `attn_output_gate=True` 也不走此路径）。因此不应将其包装为高收益 `[Perf]` PR，而应定位为**“与 `fused_qk_gemma_rmsnorm_with_gate` (#27656) 统一 3D 跨步寻址实现 + 补齐单测覆盖”**的轻量级一致性 PR。

> **2026-11-17 主线复核**：⬜ **尚未完成，优先级维持不变**。`6321f714dd` 中 `fused_qk_gemma_rmsnorm` 仍以 `q.reshape(-1, head_dim)` / `k.reshape(-1, head_dim)` 展平，并只传单一 row stride；GitHub 搜索未发现对应的 3D strided indexing PR。

---

## 一、 张量内存布局分析（为什么 `q.reshape(-1, head_dim)` 会触发拷贝）

查看 `python/sglang/srt/models/utils.py` 第 744–789 行的 `fused_qk_gemma_rmsnorm`：

```python
# python/sglang/srt/models/utils.py:744-789
def fused_qk_gemma_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused QK GemmaRMSNorm — single Triton kernel for both q_norm and k_norm.

    grid = q_rows; every block processes its Q row, and the first k_rows
    blocks also process K.  No torch.cat, no slice, no tl.where.
    Passes input strides to the kernel so non-contiguous tensors (e.g. from
    qkv.split()) are read correctly without an extra .contiguous() copy.
    """
    q_flat = q.reshape(-1, head_dim)
    k_flat = k.reshape(-1, head_dim)
...
    _fused_qk_gemma_rmsnorm_kernel[(q_rows,)](
        q_flat,
        k_flat,
        q_out,
        k_out,
        q_weight,
        k_weight,
        q_flat.stride(0),
        k_flat.stride(0),
        ...
```

### 数学机制说明
1. 当 `q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)` 时，`q` 的形状为 `[seq_len, num_heads * head_dim]`，步长为 `(W, 1)`（其中 `W = q_size + 2 * kv_size`）。
2. 将 `q` 視為 3D 张量 `(seq_len, num_heads, head_dim)` 时，其三维步长为 `(W, head_dim, 1)`。
3. 当 `seq_len > 1` 且 `num_heads > 1` 时，由于跨 Token 步长 `W` 不等于 `num_heads * head_dim`，第 0 维和第 1 维无法合并为具有单一固定行步长的 2D 视图。
4. 因此 `q_flat = q.reshape(-1, head_dim)` 会分配新显存并触发一次隐式连续拷贝（`aten::clone`），拷贝后的 `q_flat.stride(0)` 恒等于 `head_dim`。
5. 后续在 [PR #27656](https://github.com/sgl-project/sglang/pull/27656) 中新增的姊妹函数 `fused_qk_gemma_rmsnorm_with_gate`（同文件第 856–914 行）则采用了 `k_3d = k.view(seq_len, num_kv_heads, head_dim)` 并在 Kernel 内通过 `(token_stride, head_stride)` 二维寻址，从而真正避免了 `reshape` 拷贝。

---

## 二、 调用链可达性（Reachability）与真实收益面审计

在动手前必须看清当前仓库对 `utils.py::fused_qk_gemma_rmsnorm` 的真实调用链路：

1. **全仓唯一调用点在 `qwen3_5.py:1420`（`Qwen3_5AttentionDecoderLayer._apply_qk_norm`）**：
   ```python
   elif _is_hip or _is_xpu or _is_cpu:
       q_by_head, k_by_head = fused_qk_gemma_rmsnorm(...)
   ```
2. **各硬件后端的实际分流情况**：
   - **CUDA (`_is_cuda`)**：当 `attn_output_gate=True` 时走 `forward_prepare_cuda_fused`（调用 `fused_qk_gemma_rmsnorm_rope_gate`）；当 `attn_output_gate=False` 时走 `alt_stream` 分支或 `else` 分支，**完全不经过 `fused_qk_gemma_rmsnorm`**。
   - **CPU (`_is_cpu`)**：`qwen3_5.py` 第 274 行执行了 `fused_qk_gemma_rmsnorm = torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu`，将同名符号重绑定到了 C++ AMX 算子（`norm.cpp:1061`，内部通过 `NormParams` 原生支持跨步读取），**也不经过 `utils.py` 的 Triton 函数**。
   - **ROCm (`_is_hip`) 与 XPU (`_is_xpu`)**：在 `_prepare_qkv_gate`（第 1576 行）中，由于 Qwen3.5 默认 `self.attn_output_gate=True`，会进入 `forward_prepare_fused_gate` 并直接调用 **`fused_qk_gemma_rmsnorm_with_gate`**。只有当 `self.attn_output_gate=False` 时，才会回退调用 `_apply_qk_norm` 里的 `fused_qk_gemma_rmsnorm`。
3. **测试覆盖缺失**：
   - 在 `test/registered/kernels/ops/layernorm/test_fused_qk_gemma_rmsnorm_gate.py` 中，目前只测试了 `fused_qk_gemma_rmsnorm_with_gate`，而 `fused_qk_gemma_rmsnorm` 本身甚至没有任何 GPU 算子单测。

---

## 三、 正确的 PR 策略定位（避免过度承诺性能收益）

鉴于上述可达性分析：
1. **不要作为无 Benchmark 的 `[Perf]` PR 单独提交**：在没有 ROCm 实测数据、且主流 `attn_output_gate=True` 路径已走 `fused_qk_gemma_rmsnorm_with_gate` 的情况下，声称端到端性能提升缺乏说服力。
2. **注意区分 ROCm 原生算子限制与本 Triton 算子**：
   - `utils.py:583-588` 的 `_reshape_for_qk_norm` 注释中提到 ROCm 原生 `RMSNorm` C++ Kernel 假设输入连续（`#21734` 被 `#23159` revert 的原因）。
   - 而 `fused_qk_gemma_rmsnorm` 是独立分配连续输出 `q_out = torch.empty(q_rows, head_dim)` 的自定义 Triton Kernel，本身通过显式 stride 指针读取输入，不受 ROCm 原生 `RMSNorm` 限制。但在 PR 描述中需清晰说明“输出 `q_out`/`k_out` 仍保持 100% contiguous”。
3. **推荐做法（二选一）**：
   - **选项 A（轻量级 Kernel 一致性与单测补齐 PR）**：将 `fused_qk_gemma_rmsnorm` 的寻址方式与同文件的 `fused_qk_gemma_rmsnorm_with_gate` (`#27656`) 统一为 3D `view(seq_len, num_heads, head_dim)` + `(token_stride, head_stride)`，并在 `test_fused_qk_gemma_rmsnorm_gate.py` 中补齐针对非连续 `qkv.split` 输入的数值一致性单测。
   - **选项 B（搁置，优先做 `02-sampling-batch-state-invariants.md`）**：相比于这个仅影响非门控 ROCm/XPU 分支的算子，**方向 02（`SamplingBatchInfo` 状态刷新）** 在全平台（CUDA / ROCm / CPU / NPU）的 Continuous Batching 主干路径上都直接生效，且本机 CPU 即可跑通完整单测，性价比远高于本方向。

---

## 四、 若提交一致性修复时的中性 PR 模板（遵循社区礼仪）

**PR Title:**
```text
[Kernel] layernorm: align fused_qk_gemma_rmsnorm with 3D strided indexing and add unit tests
```

**PR Description:**
```markdown
## Motivation

In `python/sglang/srt/models/utils.py`, `fused_qk_gemma_rmsnorm_with_gate` (#27656) uses a 3D view `(seq_len, num_heads, head_dim)` and `(token_stride, head_stride)` indexing so non-contiguous slices from `qkv.split()` are read directly without intermediate copies, while always writing contiguous `q_out` / `k_out` tensors.

Its non-gated counterpart `fused_qk_gemma_rmsnorm` (#23575) currently calls `q_flat = q.reshape(-1, head_dim)` before kernel launch, which materializes a contiguous copy when `seq_len > 1` and `num_heads > 1`, and did not yet have unit test coverage in `test_fused_qk_gemma_rmsnorm_gate.py`.

## Modifications

- Update `fused_qk_gemma_rmsnorm` and `_fused_qk_gemma_rmsnorm_kernel` to use the same `(token_stride, head_stride)` 3D view indexing pattern as `fused_qk_gemma_rmsnorm_with_gate` (outputs `q_out` and `k_out` remain contiguous `(q_rows, head_dim)` / `(k_rows, head_dim)` tensors).
- Add unit tests for `fused_qk_gemma_rmsnorm` on non-contiguous `qkv.split` views in `test/registered/kernels/ops/layernorm/test_fused_qk_gemma_rmsnorm_gate.py`.
```
