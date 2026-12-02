# 第三阶（进阶方向 3 & 4）：异步流水线去同步 (Host Sync Elimination) 与 RadixCache / HiCache 核心优化

> **状态更新（2026-11-17）**：✅ 已完成静态扫描与验证设计；🟡 **PR B 已提交为 [#50932](https://github.com/sgl-project/sglang/pull/50932)，当前 Open，尚未合入**；PR A / C 尚未提交。结论仍是 **4 个靶点值得立项、1 个候选（HiSparse）已排除**，拆成 3 个 PR。
> **定位**：深入 SGLang 推理引擎最核心的护城河——**Overlap Scheduler 异步调度流水线** 与 **Unified RadixCache / HiCache 内存管理子系统**。
> **技术层级**：系统架构级（★★★★☆），直接对标 [PR #50197 (`077acd49a1`)](https://github.com/sgl-project/sglang/pull/50197)、[PR #46990 (`d5bc823ad5`)](https://github.com/sgl-project/sglang/pull/46990) 与 [PR #36759 (`d56706459c`)](https://github.com/sgl-project/sglang/pull/36759)。

## 当前完成度核验

调查基线：`sgl-project/sglang@6321f714dd`。

| 工作项 | 状态 | 核验证据 |
| :--- | :--- | :--- |
| PR B：`DraftStateView` + PLE 两个 slot reset | 🟡 已提交，未完成 | [#50932](https://github.com/sgl-project/sglang/pull/50932) 为 `OPEN / REVIEW_REQUIRED`；主线仍是 scalar assignment |
| PR A：KDA `accept_lens_pool` reset | ⬜ 未提交 | 主线 `kda_backend.py:1272` 仍为 `self.accept_lens_pool[slots] = 1` |
| PR C：ReplaySSM write-position reset | ⬜ 未提交 | `memory_pool.py`、`static_kv_storage.py`、`kv/storage.py` 三处仍为 scalar indexed assignment |
| HiSparse 候选 | 🚫 已排除 | 下游数据依赖形状同步仍在，单改 scalar assignment 不能消除函数级同步 |

[#50932](https://github.com/sgl-project/sglang/pull/50932) 的文件范围严格对应 PR B：`state.py`、`ple_state_pool.py` 与 PLE slot-axis 单测。它没有覆盖 PR A 或 PR C，因此即使 #50932 合入，也不能把整个方向标成完成。

---

## 一、 核心机制：为什么 `cuda_tensor[index_tensor] = scalar` 会阻塞 CUDA Stream？

当对 CUDA 张量执行 `tensor[index_tensor] = 0`（或 `= 1`）时，Python 的 `__setitem__` 走 `aten::index_put_`，右侧的 Python `int` 会被包装成一个 **CPU 0-D Tensor**，随后触发 pageable Host-to-Device 拷贝并阻塞 stream。改用 `tensor.index_fill_(dim, index_tensor.to(torch.int64), scalar)` 则把标量直接作为 CUDA Kernel 启动参数传入，**零 H2D 拷贝、零流同步**。

### 1. 仓库内已确立的规范（三处注释）

1. `python/sglang/srt/mem_cache/allocator/swa.py:501-508`——**注意它是平台条件分支，不是无条件替换**：
   ```python
   full_indices = full_indices.to(torch.int64)
   if _is_npu:
       # NPU: aclnnIndexFill is unoptimized; direct assignment avoids the overhead.
       self.full_to_swa_index_mapping[full_indices] = 0
   else:
       # CUDA: index_fill_ passes the 0 as a kernel argument; mapping[idx] = 0
       # copies a host-resident scalar and blocks until the stream drains.
       self.full_to_swa_index_mapping.index_fill_(0, full_indices, 0)
   ```
2. `python/sglang/srt/mem_cache/kv/layout/state.py:360-363`（`StateView.clear_slots`）：
   ```python
   # index_fill_, not `view[indices] = 0`: assigning a Python scalar
   # through an index tensor synchronizes the host.
   self._entry_words.index_fill_(0, indices.to(torch.int64), 0)
   ```
3. `python/sglang/srt/mem_cache/kv/alloc/band.py:1748-1753`——**这条带实测数字，是整个方向最有力的举证材料**：
   > `Never the scalar t[idx] = -1 form: it materialises -1 on the CPU and blocks the scheduler on a pageable H2D copy (~16 ms per 8192-token free).`

### 2. 两条必须遵守的约束

- **只有「标量右值」才同步**。`a[idx] = b[idx]`（右值是 device 张量）走的同样是 `index_put_`，但没有 host 标量、不触发 H2D 拷贝，**不要顺手改**。下文每个靶点都已按这条筛过。
- **`_is_npu` 分支按模块的平台可达性决定，不要一律加**。`swa.py` 需要分支是因为 `SWATokenToKVPoolAllocator` 在 NPU 上真的会跑；可达性不同的模块照抄反而会被 reviewer 追问。本文四个靶点的判定：

  | 靶点 | 加 `_is_npu` 分支？ | 依据 |
  | :--- | :--- | :--- |
  | 1. `kda_backend.py:1270` | ❌ **绝对不要加** | `accept_lens_pool` 只在 `_can_fuse_accept_state` 为真时分配，而它第一句就是 `if not verify_backend.is_flashinfer(): return False`。FlashInfer `recurrent_kda` 是纯 CUDA 路径，NPU 上该张量恒为 `None`。在 FlashInfer 专属分支里判断 NPU 只会让人困惑。 |
  | 2. `state.py:543` | ❌ 不需要 | `mem_cache/kv/layout/state.py` 属于 `--enable-unified-memory`（`KVArena`）子系统，目前仅 CUDA 运行，**整个文件没有引入 `is_npu`**，父类第 363 行也是无条件 `index_fill_`。与父类保持完全一致最自然。 |
  | 3. `ple_state_pool.py:117, 232` | ❌ 不需要 | 它们作为 `_slot_siblings` 被 `MambaPool.clear_slots` (`memory_pool.py:1192`) 调用，而 #45472 已将 `MambaPool.clear_slots` 改为无条件 `index_fill_`（移除了旧的 `_is_npu` 分支）。与宿主和 `state.py:363` 保持一致。 |
  | 4. `memory_pool.py:1267` 等 | ✅ **需要** | `MambaPool` 是通用状态池，NPU 可达，照 `swa.py:501-508` 的形状加分支。 |

---

## 二、 已锁定的 4 个靶点

> 靶点编号按代码位置排列，**不代表提交顺序**。实际顺序是 **PR B（靶点 2 + 3）→ PR A（靶点 1）→ PR C（靶点 4）**，理由见 §5：靶点 2 的单测文件注册为 `register_cpu_ci`，本机就能跑出前后对比；靶点 1 虽然收益最高，但只能在 GPU runner 上验证。

### 靶点 1：`kda_backend.py:1270` —— KDA Prefill 每层一次 Host Sync（收益最高，但举证需 GPU）

- **文件位置**：`python/sglang/srt/layers/attention/linear/kda_backend.py:1259-1270`（`KDAAttnBackend.forward_extend`）
- **现有代码**：
  ```python
  if (
      self.accept_lens_pool is not None
      and not forward_batch.forward_mode.is_draft_extend_v2()
  ):
      # Fused-accept staging: the extend kernel just wrote this request's
      # committed state; copy it into scratch slot 0 and reset the accept
      # length to 1 so the first verify reads slot 0. Runs once per KDA
      # layer (the nat write is idempotent; the scratch copy is per-layer).
      slots = cache_indices.to(torch.int64)
      intermediate_ssm = mamba_cache_params.intermediate_ssm
      intermediate_ssm[slots, 0] = ssm_states[slots].to(intermediate_ssm.dtype)
      self.accept_lens_pool[slots] = 1
  ```
- **问题分析**：
  注释自己写着 `Runs once per KDA layer`。`self.accept_lens_pool` 是 `req_to_token_pool.size + 1` 的 GPU `int32` 张量（`kda_backend.py:556-560` 分配），`self.accept_lens_pool[slots] = 1` 的右值是 Python `int`，于是**每个 KDA 层的 `forward_extend` 都要吃一次 H2D 拷贝 + 流同步**。
- **修复方案**（`slots` 已经是 `int64`，不需要再 `.to()`）：
  ```python
  self.accept_lens_pool.index_fill_(0, slots, 1)
  ```
- **写 PR 时必须主动说明的两点**（否则一定被 reviewer 追问）：
  1. **紧邻上一行的 `intermediate_ssm[slots, 0] = ssm_states[slots].to(...)` 不改**：右值是 device 张量，没有 host 标量，不触发同步。
  2. **触发条件**：这段代码只在 `self.accept_lens_pool is not None` 时执行，而该张量仅在 `_can_fuse_accept_state(verify_backend)`（`kda_backend.py:564-592`）全部五个条件为真时分配：verify backend 是 FlashInfer（`recurrent_kda`）、开了投机解码、`disable_radix_cache`、未开 `enable_linear_replayssm_spec`、非 PD 分离。PR 的收益声明要限定在这个配置上，不要写成"所有 KDA 推理"。
- **现成的单测落点**：`test/registered/attention/unittests/hybrid_linear/test_kda_fused_accept_indices.py`（`register_cuda_ci(est_time=11, stage="base-b", runner_config="1-gpu-small")`）里已经在直接构造 `accept_lens_pool=pool` 做断言，回归测试加在这个文件最顺；`test/registered/kernels/ops/attention/test_kda_fused_verify_backend.py` 也碰这个张量，但它是 `1-gpu-large`、`est_time=90`，不必往那儿加。

---

### 靶点 2：`mem_cache/kv/layout/state.py:543-552` —— `DraftStateView.clear_slots` 漏改

> **类名以源码为准**：类定义是 `class DraftStateView(StateView):`（`state.py:494`），**全仓没有 `FusedDraftStateView` 这个名字**。它的 docstring 写着 "A fused draft runner's recurrent state"、构造它的工厂函数叫 `fused_draft_state`（`unified_draft_pool.py:283`），很容易误记成 `Fused...`。PR 描述里写错名字，reviewer 搜代码会搜不到。

- **现有代码**：
  ```python
  def clear_slots(self, indices: torch.Tensor) -> None:
      """Zero this runner's state block in the given slots, the block only:
      the host's streams share the entry and stay live while a new request
      takes over the draft's block. The host's whole-entry clear covers the
      block too, but only on a plain extend forward, not on the decode,
      target-verify and draft-extend forwards the draft needs it in."""
      for view in self.mamba_cache.conv:
          view[:, indices] = 0
      self.mamba_cache.temporal[:, indices] = 0
  ```
- **问题分析**：
  **同一个文件**第 360 行的 `StateView.clear_slots` 已经写明 `index_fill_, not view[indices] = 0`，而第 543 行这个版本（docstring 自己说明它服务于 `decode`、`target-verify`、`draft-extend` 三条热路径）仍是标量赋值。这是最不需要额外解释的一类改动：**同文件、同方法名、现成的反例注释**。
- **修复方案**（`index_fill_(1, ...)` 对任意维度都等价于 `[:, idx] = 0`，因为它填充的是该维度上的整个切片）：
  ```python
  slot_ids = indices.to(torch.int64)
  for view in self.mamba_cache.conv:
      view.index_fill_(1, slot_ids, 0)
  self.mamba_cache.temporal.index_fill_(1, slot_ids, 0)
  ```
- **下方的 `copy_from`（第 554-560 行）不动**：右值是 device 张量。
- **现成的单测落点（而且是 CPU 的）**：`test/registered/unit/mem_cache/test_dense_fused_draft_geometry.py:411` 已经有 `test_slot_ops_clear_the_draft_block_and_spare_the_host` 在直接测 `DraftStateView.clear_slots`，第 401、422 行就在构造 `DraftStateView(...)`。该文件注册为 **`register_cpu_ci(est_time=10, suite="base-a-test-cpu")`**——意味着**本机 Mac 就能跑通**，这是 PR B 相对 PR A 的最大优势。
  注意边界：CPU 测试能断言的是"值等价"（清零语义不变），**证明不了"不同步"**（没有 CUDA）。无同步这条性质要么靠 GPU 测试（照 §4.1 的 skip 模式），要么靠 `forbid_host_syncs` 这类 dispatch mode。务实的做法是：在这个 CPU 文件里补值等价断言，把"不同步"的论证放在 PR 描述里（引 `state.py:360` 的父类注释 + `band.py:1751` 的实测数字），这和 `swa.py` 那组改动当初的举证方式一致。

---

### 靶点 3：`mem_cache/ple_state_pool.py:115, 232` —— `ShortConvPool.reset_slots` 与 `NGramPool.reset_slots`

- **现有代码**：
  ```python
  # ShortConvPool (slot is dim 1, behind the layer dim):
  def reset_slots(self, indices: torch.Tensor) -> None:
      if self.conv_state is not None and indices.numel() > 0:
          self.conv_state[:, indices] = 0

  # NGramPool (slot is dim 0, no layer dim):
  def reset_slots(self, indices: torch.Tensor) -> None:
      if self.context is not None and indices.numel() > 0:
          self.context[indices.to(dtype=torch.long)] = self.eos_token_id
  ```
- **问题分析**：
  1. `qwen4_exp.py` 经 `hybrid_linear_attn_backend.py` 使用这两个状态池；
  2. 更直接的证据是：在 `memory_pool.py:1566-1569` 中，`ShortConvPool` 和 `NGramPool` 被注册进 `MambaPool._slot_siblings`。当 [#45472](https://github.com/sgl-project/sglang/pull/45472) 将 `MambaPool.clear_slots`（`memory_pool.py:1190-1204`）本体改为无条件的 `conv.index_fill_(1, idx64, 0)` 和 `temporal.index_fill_(1, idx64, 0)` 以消除 Host Sync 时，`clear_slots` 第一行调用的 `for sibling in self._slot_siblings: sibling.reset_slots(indices)` 却被漏掉了，导致每次 `clear_slots` 依然被这两个 sibling 拖入同步！
- **修复方案**：
  ```python
  # ShortConvPool.reset_slots:
  self.conv_state.index_fill_(1, indices.to(torch.int64), 0)

  # NGramPool.reset_slots:
  self.context.index_fill_(0, indices.to(dtype=torch.long), self.eos_token_id)
  ```
- 同文件的 `copy_slots` / `load_cpu_slots` 不动：右值是 device 张量。
- **现成的单测落点**：`test/registered/unit/mem_cache/kv/test_ple_state_coordinates.py`（`register_cpu_ci(est_time=4, suite="base-a-test-cpu")`），新增 `test_reset_slots_fills_the_slot_axis_of_each_ple_part` 锁死两个池各自的 slot 轴（`dim=1` vs `dim=0`）与 `int32` 索引转换。

---

### 靶点 4：ReplaySSM 写指针重置（3 处）

- **文件位置**：
  - `python/sglang/srt/mem_cache/memory_pool.py:1267`（`MambaPool.copy_from`）：`self.replayssm_write_pos[dst_indices] = 0`
  - `python/sglang/srt/mem_cache/static_kv_storage.py:680`（`restart_replay`）：`write_pos[self._allocator.state_ids(sub_pool).ids(slots)] = 0`
  - `python/sglang/srt/mem_cache/kv/storage.py:728`（`restart_replay`）：`write_pos[self._allocator.state_ids(sub_pool).ids(slots)] = 0`
- **修复方案**：统一替换为 `index_fill_(0, indices.to(torch.int64), 0)`。后两处的索引是函数调用结果，先取出到局部变量再传，避免在一行里重复求值。
- **`_is_npu`**：这一组**需要**加分支——`MambaPool` 是通用状态池、NPU 可达，照 `swa.py:501-508` 的形状写。
- **优先级**：低于靶点 1-3（不在每层路径上）。因为它是四个靶点里唯一需要 NPU 分支的，建议**单独第三个 PR**，不要并进 PR B。

---

## 三、 已排除 / 暂缓的候选（不要混入当前 PR）

### 1. HiSparse 索引映射清理（已排除：下游紧跟数据依赖形状同步）

`python/sglang/srt/mem_cache/allocator/hisparse.py` 的第 180、287、524、662 行确实还在写 `self.full_to_hisparse_device_index_mapping[indices] = 0`，初看是和 `swa.py` 完全对称的遗漏。但**看完整上下文就会发现改了也拿不到收益**：

```python
hisparse_indices = self.full_to_hisparse_device_index_mapping[allocated_indices]
self.full_to_hisparse_device_index_mapping[allocated_indices] = 0   # ← 候选靶点
hisparse_indices = hisparse_indices[hisparse_indices > 0]           # ← 布尔掩码索引
```

下一行的 `hisparse_indices[hisparse_indices > 0]` 是**数据依赖形状**的操作：输出 shape 取决于 GPU 上有多少个 `True`，CPU 必须等 GPU 算完——这本身就是一次强制同步，而且正是 `host_sync_guard.py` 文档里点名的那一类。`free_hisparse` 的 `_translate_loc_to_hisparse_device(...)` 之后同样紧跟掩码索引。

**在一个本来就会同步的函数里消掉另一次同步，净收益为零**，reviewer 一眼就能看出来。要真正去掉 HiSparse 的同步，得把掩码索引改成固定形状（`torch.where` + 计数在 kernel 内完成），那是另一个量级的改动，单独立项再说。

### 2. 全仓其余 `[indices] = scalar` 候选的排查结论（后续 TODO 备忘）

对 `python/sglang/srt/` 全仓其余命中项逐一核查后的结论：
- **`deepseek_v4_memory_pool.py:2089-2090` (`clear_c4_req_states`) —— 暂缓（有 Owner 迁移 TODO）**：
  虽然 `state[state_locs, :half] = 0` 和 `state[state_locs, half:] = float("-inf")` 是标量赋值（可改为 `state[:, :half].index_fill_(0, state_locs, 0)`），但：(1) 该函数第 2080 行 `torch.as_tensor(req_pool_indices, dtype=torch.long, device=device)` 从 Python `list` 直接构造 CUDA 张量本身就会触发同步 H2D 拷贝（需连同 `async_h2d` 一起改）；(2) 其唯一调用点 `kv_cache_configurator.py:2196` 挂着明确的 `# TODO(ch-wan): these C4 ring and request-window resets race the row's previous forward; run them in the next forward, as reset_new_rows does`。按照 `code-cleanup` 规范，有明确 Owner 正在迁移的路径暂不抢改，留作后续观察项。
- **`sampling/watermarking/core.py:673` (`self.num_watermarked_contexts[pool_indices] = 0`) —— 低优备选**：
  同一函数第 651、657、660 行连续三次使用 `torch.tensor(..., device=device)` 从 Python list 同步构造 GPU 张量，单改第 673 行无法消除该函数的同步，若后续立项需将整个 `WatermarkState` 的 host-to-device 路径一并改为 `async_h2d` + `index_fill_`。
- **`managers/overlap_utils.py:98` (`buf[indices] = -1`) —— 无需修改**：
  该函数带有 `@torch.compile(dynamic=True, disable=_is_npu)`，Inductor 会将标量直接编译内联进生成的 Triton kernel，不走 Eager `index_put_`。
- **`mem_cache/sparsity/core/sparse_coordinator.py:46-51` —— 无需修改**：
  全仓无调用方的死代码。

---

## 四、 验证方法与举证材料

### 1. `set_sync_debug_mode` 抓不到时必须 skip，不能断言"必抛"

这点很关键，**不要**写成"修改前必抛 `RuntimeError: synchronized on CUDA`"。仓库自己的测试已经承认该模式在部分 torch 版本/路径下抓不到标量 H2D 拷贝，采用的是「抓到就断言、抓不到就 skip」的防御式写法：

```python
# test/registered/unit/mem_cache/test_swa_unittest.py:182
self.skipTest("sync debug mode does not flag a blocking H2D copy here")
```

同文件 556、598 行附近还有两处 `skipTest("sync debug mode does not flag a data-dependent shape here")`。照这个模式写，否则 CI 在某个 torch 版本上会直接红。可直接复用的既有测试与封装：

- `test/registered/unit/mem_cache/test_swa_unittest.py`（`register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")`，第 84-92 行是现成的 sync 窗口封装，含 warmup）；
- `test/registered/kernels/ops/attention/test_gdn_mis_output.py`（`#50197` 的回归测试）；
- `python/sglang/multimodal_gen/test/unit/host_sync_guard.py` 里的 `forbid_host_syncs()` 是 `TorchDispatchMode`，**纯 CPU 也能判定**；但它住在 `multimodal_gen` 的测试目录下，跨树 import 大概率会被 reviewer 拦。若想走 CPU 验证路线，正规做法是先把这个 guard 提升到 `sglang.test` 下共用——那本身是一个独立且有价值的 infra PR。

单测准入：落在 `unit-test-admission.md` 第 1 条（真实 Bug 回归，黑盒行为 = "这条路径不同步"），docstring 写一到两行说明"不能回来的行为"即可。

### 2. 性能举证：优先微基准 + 仓库实测数字，E2E 性价比很低

- **最有力的一句**：直接引用 `band.py:1751` 的 `~16 ms per 8192-token free`——维护者自己量的单次代价，比任何推理都硬。
- **微基准（1 卡即可，便宜）**：用 `sglang.kernels.jit.benchmark.marker.do_bench` 对比 `t[idx] = v` 与 `t.index_fill_(dim, idx, v)`，张量形状取真实的（PR B 取 conv/temporal 视图，PR A 取 `accept_lens_pool`），覆盖 `len(idx)` 从 1 到 batch 上限；再用 `torch.equal` 证明两种写法结果一致。这是本组改动最合适的举证形态。
  **PR B 先提的代价**：它的值等价断言本机能跑，但微基准仍需要一张卡。可以先用本机 CPU 测试确认语义不变、把微基准放在同一次租机里和 PR A 的一起跑完——一次 1 卡 A100（约 \$1.8/hr）就能覆盖两个 PR 的 Speed Tests 小节。
- **E2E 不建议作为必交项**：靶点 1 的触发条件是 KDA 模型 + 投机解码 + flashinfer `recurrent_kda` verify。按 cookbook（`docs/cookbook/autoregressive/Moonshotai/Kimi-Linear.mdx`）Kimi-Linear-48B-A3B 的推荐部署是 `--tp 4`，单卡 A100 80GB 放不下，租机成本和配置复杂度都远高于前两个 PR。先交微基准 + 同步回归测试，若 reviewer 坚持要 E2E 再租 4 卡补。
- 租机流程、`uv` 安装、before/after 代码切换的坑（必须用 `git checkout HEAD -- <file>` 恢复），见 [`skills/sglang/pr-submission/SKILL.md`](../../../skills/sglang/pr-submission/SKILL.md) 第 6 节。

---

## 五、 PR 拆分与描述模板

一个 PR 同时动 `kda_backend` + 三个 `mem_cache` 子系统范围太宽，review 会卡住。拆三个，**按 B → A → C 的顺序提**：先交唯一能在本机跑出前后对比的 PR B，拿它把流程（描述格式、Slack 触发、CI 门禁）走顺，再提收益更高但必须依赖 GPU runner 举证的 PR A。

PR 描述必须包含模板的四个小节（`## Motivation` / `## Modifications` / `## Accuracy Tests` / `## Speed Tests and Profiling`），且数据写在描述里而非评论里——Slack 侧 review agent 只读描述，详见 `pr-submission` skill 第 1、2 节。

### PR B（已提交为 #50932）：slot-clear 对称性补齐，本机可闭环

覆盖靶点 2 + 靶点 3，已提交为 [PR #50932](https://github.com/sgl-project/sglang/pull/50932)。选择先提它而不是 PR A 的理由是举证链：`test_dense_fused_draft_geometry.py` 注册为 `register_cpu_ci`，本机 Mac 可验证值语义；随后又在 A100 上补齐了 sync debug 与微基准。当前 PR 等待 maintainer review，主线尚未包含这些修改。

**PR Title:**
```text
[Perf] mem_cache: Use index_fill_ in the remaining slot-reset paths to avoid host syncs
```

**PR Description:**
```markdown
## Motivation

Assigning a Python scalar through a device index tensor (`t[indices] = 0`) dispatches to `aten::index_put_` with a CPU scalar tensor, which forces a pageable host-to-device copy and blocks the host until the stream drains. `StateView.clear_slots` (`mem_cache/kv/layout/state.py:360`) states the rule in a comment and uses `index_fill_`; `mem_cache/kv/alloc/band.py:1751` measures the scalar form at ~16 ms per 8192-token free.

Three slot-reset paths still use the scalar form:

1. `DraftStateView.clear_slots` (`mem_cache/kv/layout/state.py:543-552`) zeroes the draft's state block with `view[:, indices] = 0` and `temporal[:, indices] = 0`. Its own docstring says the draft needs this on the decode, target-verify and draft-extend forwards -- the paths where a host stall costs the most -- and it subclasses the very `StateView.clear_slots` that uses `index_fill_`.
2. `ShortConvPool.reset_slots` (`mem_cache/ple_state_pool.py:115-117`) zeroes `conv_state[:, indices]` on every slot reset.
3. `NGramPool.reset_slots` (`mem_cache/ple_state_pool.py:230-232`) writes the Python integer `eos_token_id` through a device index tensor.

The neighbouring `copy_from` / `copy_slots` / `load_cpu_slots` are left as is: their right-hand sides are device tensors, so they carry no host scalar and do not synchronize.

## Modifications

- Reset the slots with `index_fill_` along each pool's slot axis: dim 1 for draft views and `ShortConvPool`, dim 0 for `NGramPool`.
- No platform branch is added: the draft state belongs to the CUDA-only `KVArena` subsystem；两个 PLE pool 是 `MambaPool.clear_slots` 的 slot siblings，而宿主路径已经无条件使用 `index_fill_`。
- 保留 `test_dense_fused_draft_geometry.py` 的 draft-state 回归覆盖，并在 `test_ple_state_coordinates.py` 增加两个 PLE pool 的 slot-axis 测试。

## Accuracy Tests

`index_fill_` and the scalar `index_put_` write identical values. The CPU test asserts the cleared block and the spared host entry are bit-identical to the previous spelling, so no eval run is needed.

## Speed Tests and Profiling

已完成 A100 微基准与 sync-debug 验证；完整数据保存在 [`../active/mem-cache-slot-clear/pr-body.md`](../active/mem-cache-slot-clear/pr-body.md)。
```

### PR A（待提交）：单行修复，改动价值最高

举证只能靠 `1-gpu-small` runner（本机 skip），所以排在 PR B 之后；但它是四个靶点里唯一的**每层**热路径，收益最高。

**PR Title:**
```text
[Perf] kda: Use index_fill_ for the fused-accept length reset to avoid a per-layer host sync
```

**PR Description:**
```markdown
## Motivation

Assigning a Python scalar through a device index tensor (`t[indices] = 1`) dispatches to `aten::index_put_` with a CPU scalar tensor, which forces a pageable host-to-device copy and blocks the host until the stream drains. The repository already treats this as a rule: `StateView.clear_slots` (`mem_cache/kv/layout/state.py:360`) and `SWATokenToKVPoolAllocator` (`mem_cache/allocator/swa.py:506`) both use `index_fill_` for exactly this reason, and `mem_cache/kv/alloc/band.py:1751` measures the scalar form at ~16 ms per 8192-token free.

`KDAAttnBackend.forward_extend` (`kda_backend.py:1270`) still uses the scalar form:

```python
self.accept_lens_pool[slots] = 1
```

Its own comment says this runs once per KDA layer, so on an extend forward the host pays one H2D copy and one implicit sync per layer, stalling the overlap scheduler from enqueuing the next step. The path is active when fused-accept speculative decoding is in use (`accept_lens_pool` is allocated only when the verify kernel can seed itself from the accepted checkpoint).

The adjacent `intermediate_ssm[slots, 0] = ssm_states[slots].to(...)` is left as is: its right-hand side is a device tensor, so it carries no host scalar and does not synchronize.

## Modifications

- Replace `self.accept_lens_pool[slots] = 1` with `self.accept_lens_pool.index_fill_(0, slots, 1)`. `slots` is already `int64`, so no cast is added.
- Add a regression test that runs `forward_extend`'s fused-accept staging under `torch.cuda.set_sync_debug_mode("error")`, following the warmup-and-skip pattern of `test/registered/unit/mem_cache/test_swa_unittest.py`.

## Accuracy Tests

`index_fill_` and the scalar `index_put_` write identical values; the test asserts bit-identical pool contents (`torch.equal`) for both spellings across index sets, so no eval run is needed.

## Speed Tests and Profiling

<microbenchmark table: `do_bench` of `t[idx] = 1` vs `t.index_fill_(0, idx, 1)` on the real `accept_lens_pool` shape, index counts 1..batch max, with hardware and software versions>
```

### PR C（待提交，可选）：通用池的 ReplaySSM 写指针

覆盖靶点 4 的三处。**单独走，不要并进 PR B**：`MambaPool` 是 NPU 可达的通用池，需要照 `swa.py:501-508` 加 `_is_npu` 分支，并在 Modifications 里写一句 "NPU keeps the scalar assignment, matching `swa.py`"。和 PR B 混在一起，会让"为什么有的加分支有的不加"变成 review 的焦点——分开反而两边都好说清楚。

**PR Title:**
```text
[Perf] mem_cache: Use index_fill_ for the ReplaySSM write-position reset
```

---

## 六、 方向 4：`RadixCache` / `HiCache` 内存池与前缀树算法优化

### 1. 子系统架构概览
- **Python 层**：`python/sglang/srt/mem_cache/`（`radix_cache.py`、`unified_cache/`、`hicache_storage.py`、`prefill_budget.py`、`kv/alloc/`）
- **Rust 加速层**：`rust/sglang-radix-tree/`（与 `unified_cache/` 镜像对齐）

### 2. 近期 Maintainer 的优化范式
1. **[PR #47126 (`2af0a25457`)](https://github.com/sgl-project/sglang/pull/47126) — 复用堆结构消除重复建堆**：HiCache `write_back` 淘汰遍历中旧代码每淘汰一个节点就 `heapify` 一次，退化为 $O(K \cdot N)$；改为在一次 eviction walk 内复用同一个 Host Eviction Heap（同步改 `unified_cache/components/full.py` 与 `rust/sglang-radix-tree/src/components/full.rs`）。
2. **[PR #50311 (`a51b0e2b84`)](https://github.com/sgl-project/sglang/pull/50311) & [#50310 (`9ae8cf0608`)](https://github.com/sgl-project/sglang/pull/50310) — 批量分配与削减准入计算**：`prefill_budget.py` / `kv/alloc/chain.py` 的逐页分配在 128K prefill 下产生数千次 Python 调用，改为区间批量切片并短路链表遍历。

### 3. 本地验证命令（这个方向纯 CPU + Rust，本机可跑）
```bash
python3 test/registered/unit/mem_cache/test_radix_cache_unit.py
python3 test/registered/unit/mem_cache/test_prefill_memory_budget.py
cd rust/sglang-radix-tree && cargo test
```

这是方向 4 相对方向 3 的最大优势：**无需 GPU 即可完整自验**，与 [`02-sampling-batch-state-invariants.md`](./02-sampling-batch-state-invariants.md) 同属"本机能出证据"的一档。但目前还只是方向，没有已定位的具体缺陷——真要动手，第一步是在上述文件里找出复杂度或分配次数可以降低的具体函数，有命中再立项。
