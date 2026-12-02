# HTTP 入口安全审计：用户自带 `rid` 的跨请求冲突与 `/abort_request` 前缀误杀

> **调查基线**：`sgl-project/sglang@2b7bbf4b24`（`fix/encoder-receiver-abort-order` 合入 `origin/main` 后的 HEAD，2026-11-23）。下文行号均以此为准。
> **与最新 main 的差异**：比 `origin/main@2544c9ac34`（2026-11-22）落后 19 个 commit。这 19 个 commit 对本文涉及的文件只有一处改动：`scheduler.py` 初始化阶段新增 1 行 `forward_on_fence_stream`，与本文无关。另外，基线上的 `Scheduler.abort_request` 带有 PR #51519 自己的改动，删掉了开头对 `mm_receiver.abort_waiting_requests` 的调用；main 上仍保留这个调用。两边的 `matches()` 前缀匹配逻辑相同，结论不受影响。
> **调查方式**：只读源码审计 + 纯 CPU 复现脚本 + RunPod RTX 4090 端到端确认（S-1，见第五节）。全程未改动 sglang 代码。
> **起点问题**：HTTP 层是否可能把 A 的回复发给 B？成因可能是内部代码问题，也可能是没有对用户输入做强校验。
> **补充文档**：[`11-http-rid-and-abort-audit-supplement.md`](./11-http-rid-and-abort-audit-supplement.md)（定性讨论、同域新问题 N-1 ~ N-3、上游 PR 查重）。

---

## 一、结论总览

| 编号 | 问题 | 触发前提 | 实际后果 | 证据强度 |
| :---: | :--- | :--- | :--- | :--- |
| **S-1** | 用户可以自带 `rid`，但去重只在单个 TokenizerManager 进程内做；detokenizer 的增量解码状态**只按 `rid` 建 key**；未结束的中间行不带自己的路由，按存下的 header 路由 | `--tokenizer-worker-num > 1`，且两个在途请求的 `rid` 相同（无意撞车或刻意构造）。**流式和非流式请求都受影响**：非流式请求每生成 50 个 token 也会发出中间行（第二节第 4 步） | **A 的中间文本被投递到 B 所在的 worker，并追加进 B 的响应，即 B 的客户端收到 A 生成的内容**（非流式时混在 B 最终返回的 `text` 和 `output_ids` 里）；A 丢失这些段落。先结束的一方释放状态后，另一方的后续文本被丢弃 | ✅ CPU 复现 + **GPU 端到端确认**（第五节：2 worker 时流式 23/40 对、非流式 9/40 对泄露；1 worker 对照 0 泄露）。**已发布版本 v0.5.1 ~ v0.5.23 也受影响**，机制不同：同一个 batch 内的 token 级串扰，v0.5.23 已在 CPU 上验证（第五节末） |
| **S-2** | `AbortReq.matches()` 用 `rid.startswith(self.rid)` 做**前缀匹配** | 默认单 worker 即可：客户端断连、预处理失败或请求超时时，系统会自动按 rid 发 abort；外部调用 `/abort_request` 同样会触发 | 在途的 `req-1` 断连或超时时，会连带杀掉同时在途的 `req-10` ~ `req-19`、`req-100` ~ `req-199`。未配置 `--admin-api-key` 时，普通 key 还能 `abort_all`。只影响可用性，不泄露内容 | ✅ 源码确认；未做端到端验证 |

**更正记录**

1. 初稿判断 S-1 会让"B 的整段回复泄露给 A"。
2. 随后的更正又过度回调，改成"只会丢文本，不会串发内容"。这次更正的依据是一个不贴近真实行为的复现：脚本给每一行都填了 `http_worker_ipcs`，而真实的调度器只给结束行填。
3. 按真实路由语义重新复现后，结论是：**中间流式行会串发到对方的 worker，被对方的响应接收**。本版以此为准。

**默认部署（单 tokenizer worker、服务端生成的 uuid rid）**：不存在 S-1。S-2 只在 rid 互为前缀时触发，uuid hex 长度相同、互不为前缀，所以只有客户端自带 rid 时才会出现。

---

## 二、S-1：多 tokenizer worker 下的 `rid` 冲突导致串发

### 1. 链路

1. **用户可控 `rid`，没有校验**：`/generate` 以及 OpenAI 兼容接口的请求体都接受 `rid` 字段（`entrypoints/openai/protocol.py:454`、`:1135`、`:1563`、`:1591`、`:1645`），不限制格式、长度和字符集。
2. **去重只在本进程内**：`managers/tokenizer_manager.py:4282-4286`：

   ```python
   if rid in self.rid_to_state or rid in rids:
       raise ValueError(f"Duplicate request ID detected: {rid}")
   ```

   `rid_to_state` 是每个 tokenizer worker 进程私有的，跨 worker 时同一个 `rid` 可以同时在途。
3. **detokenizer 状态只按 `rid` 建 key**：`managers/incremental_detokenize.py:281-288`：

   ```python
   def start(self, *, rid, header, vocab_size):
       # A request's first output; it replaces any stale state of a reused rid.
       self._states.pop(rid, None)
       s = DetokenizeState.from_header(header=header, vocab_size=vocab_size)
       self._states[rid] = s
   ```

   B 的首包（带 header）会替换 A 正在用的状态，新 header 里的 `http_worker_ipc` 是 worker-b。
4. **只有结束行带自己的路由**：`managers/scheduler_components/output_streamer.py:649-653`：

   ```python
   # A finished row carries its http_worker_ipc, so it reaches its
   # tokenizer worker even with no stored state.
   ipc = req.http_worker_ipc if req.finished() else None
   ```

   未结束的中间行的 `http_worker_ipcs` 为 `None`。`DetokenizerManager._route_rows`（`detokenizer_manager.py:390-404`）对这类行使用存下的 header 里的 ipc，也就是已被 B 覆盖的 worker-b。

   **非流式请求同样会产生中间行**：`SchedulerOutputStreamer.accept`（`output_streamer.py:611-614`）对 `stream=False` 的请求执行

   ```python
   should_output = (
       len(req.output_ids) % self.default_force_stream_interval == 0
   )
   ```

   `DEFAULT_FORCE_STREAM_INTERVAL` 取自 `SGLANG_FORCE_STREAM_INTERVAL`，默认值为 50（`environ.py:744`）。所以非流式请求在第 50、100、150… 个 token 时各发一行 `finished=False`、ipc 为 `None` 的中间行。detokenize header 随**第一次发出的行**下发（`Req.take_detokenize_header_due`），对非流式请求来说就是第 50 个 token 那一行；生成不足 50 个 token 时，则随结束行下发。
5. **接收端只按裸 `rid` 绑定状态**：worker-b 的 `TokenizerManager._handle_batch_output` 执行 `state = self.rid_to_state.get(rid)`（`tokenizer_manager.py:2956`），拿到的是 B 的 `ReqState`，随后在判断 `is_stream` **之前**无条件执行 `state.append_text(delta_text)` 和 `state.output_ids.extend(delta_output_ids)`（`:3091-3095`）。**A 的文本因此成为 B 响应的一部分**：流式时作为增量直接推给 B；非流式时在 B 结束时随 `state.get_text()` 和 `state.output_ids.copy()` 一起返回（`:3126-3131`）。
6. **连续性检查在生产环境只告警**：`DetokenizeState._check_continuity` 只在 `SGLANG_IS_IN_CI` 为真时 raise，生产环境只打 warning，照常解码和路由。
7. **释放会连带另一方**：任一方 finished 时，或调度器在流外结束请求时发 `DetokenizeReleaseReq(rid=req.rid)`（`output_streamer.py:202-204`，只带 rid），都会删掉共享状态，另一方后续的行走到 "Dropped the text of an output" 分支（`detokenizer_manager.py:289-296`）。

多 detokenizer 模式下的 router 按 `zlib.crc32(rid)` 选 detokenizer（`managers/multi_tokenizer_mixin.py:542-557`），相同 `rid` 必然落到同一个 detokenizer 上，冲突同样成立。

代码自己承认"同一 rid 同时在两个 worker 在途"的场景：`detokenizer_manager.py:398-401` 的注释，以及 `test_incremental_detokenize.py` 中的 `test_a_finished_row_routes_by_its_ipc_not_the_stored_headers`，都来自 PR [#47260](https://github.com/sgl-project/sglang/pull/47260)。但当时只修了**结束行**的路由，中间行的路由和状态隔离都没有处理。那个单测也只断言结束行发往哪个 worker，没有断言中间行和文本内容。

同仓 Rust server 已经从根上处理了这个问题：`rust/sglang-server/src/message/ids.rs` 的 `Rid::from_client` 给客户端传入的 rid 追加进程随机基数和原子计数器，对外再剥离。注释里明确写了不这样做的后果：*"deliver its remaining chunks to the second's connection"*。

### 2. 后果

- **泄露的时序条件**：A 的某个中间行必须在 B 的首个发出行（携带 B 的 header）之后到达，而且此时 B 仍在途、还没结束。
  - B 是非流式请求时，这要求 B 生成超过 50 个 token：它的首个发出行是第 50 个 token 的中间行，B 之后还要继续生成。
  - B 不足 50 个 token 就结束时，它的首个发出行是结束行：先替换 A 的状态，随即释放。A 后续的文本被丢弃，表现为截断，B 不会收到 A 的内容。
- **已复现**
  - A 的中间文本被发到 worker-b，并入 B 的响应，即跨请求内容泄露。流式和非流式两条路径都已在 GPU 端到端复现（第五节）。
  - A 的响应缺少这些段落。
  - 一方结束或被流外释放后，另一方的后续文本被丢弃。
- **推断，未复现**
  - 不完整 UTF-8 时 offset 不推进，A 某一步解码可能夹带 B 未提交的字节。
  - 结束时 `trim_matched_stop(self.get_decoded_text() + new_text, ...)` 作用于混合文本，stop 截断可能错位。

### 3. 谁会触发

- **无意撞车**：多个客户端都用 `req-1` 这类固定或自增 rid；网关把上游 trace id 原样透传为 rid。这种情况下没有攻击者，也会发生用户间的数据泄露。
- **刻意构造**：网关透传客户端 rid 且 rid 可预测时，攻击者可以用相同 rid 并发请求，接收别人的中间输出。默认 uuid rid 猜不到。

### 4. 定性

S-1 是**中等严重度的信息泄露（跨请求隔离失效）**，应按安全问题私下报告，不宜直接开公开 PR。定性讨论和提交方式见文档 11 第一节。

---

## 三、S-2：`AbortReq` 前缀匹配

- 匹配逻辑：`managers/io_struct.py:2554-2556`

  ```python
  def matches(self, rid: str) -> bool:
      return self.abort_all or rid.startswith(self.rid)
  ```

  调度器在 `managers/scheduler.py:6664`（`abort_request`）里对 `request_lists` 和在途请求逐个调用 `matches`。
- **自动触发，不需要调用接口**：
  - 客户端断连或预处理失败时，`TokenizerManager` 自动调用 `self.abort_request(rid)`（`tokenizer_manager.py:2369`、`:2463`、`:2895`、`:4313`）。
  - 开启 `SGLANG_REQ_WAITING_TIMEOUT` / `SGLANG_REQ_RUNNING_TIMEOUT` 时，`Scheduler._poll_timeout_aborts` 在调度器内部构造 `AbortReq(rid=req.rid)`。
  - 前缀语义的来历：batch 请求传入单个字符串 rid 时，`GenerateReqInput._normalize_rid`（`io_struct.py:896-898`）会展开成 `f"{rid}_{i}"`。为了能用原 rid 一次 abort 整个 batch，调度器的比较从 `==` 改成了 `startswith`（[#4356](https://github.com/sgl-project/sglang/pull/4356)），后来封装为 `matches()`。
- 外部入口：`entrypoints/http_server.py:1755-1764` 直接透传 `rid` 和 `abort_all`，不做所有权校验。鉴权级别为 `admin_optional`（`utils/auth_levels.json`）：配置了 `admin_api_key` 时要求 admin key；只配置了 `api_key` 时普通 key 即可；两种 key 都没配时放行。这是设计预期（[#15908](https://github.com/sgl-project/sglang/pull/15908)、[#50559](https://github.com/sgl-project/sglang/pull/50559)）。
- 空 rid 已被拦截（`tokenizer_manager.py:2649-2652`）。
- 上游已有三个开放 PR 修前缀匹配：[#41481](https://github.com/sgl-project/sglang/pull/41481)、[#41502](https://github.com/sgl-project/sglang/pull/41502)、[#43476](https://github.com/sgl-project/sglang/pull/43476)。按普通 bug 处理，不再单独提 PR。

---

## 四、排除项（审过、未发现问题）

- **单 worker 下的重复 rid**：检查和插入在同一个 asyncio 事件循环里同步完成，中间没有 `await`，不存在竞态。
- **rid 复用与旧请求残留**：只有收到调度器的结束输出或 abort 回执后，才会删除 `rid_to_state`。已派发但被 abort 的请求，其状态会保留到回执到达（`tokenizer_manager.py:4299-4319`）；有 status code 的 abort 路径在删除前会检查 `rid_to_state.get(rid) is state`（`:2303-2304`）。所以新请求复用 rid 时，不会接收到旧请求的输出。

---

## 五、低成本复现（纯 CPU，Mac 可跑）

复用 `test/registered/unit/managers/test_incremental_detokenize.py` 里的假 tokenizer（每个 id 渲染为 `"<id>."`）、`_detokenizer()`、`_output()` 和 `_deliver()`：

- `_output()` 与真实调度器一致，只给结束行填 `http_worker_ipcs`。
- `_deliver()` 走真实的 `multi_http_worker_event_loop`，记录每一行最终发往哪个 worker。

在 sglang 仓库根目录执行（脚本存为任意路径的 `repro_rid_collision.py`）：

```bash
SGLANG_IS_IN_CI=false PYTHONPATH=python .venv/bin/python /path/to/repro_rid_collision.py
```

```python
"""Same rid in flight on two tokenizer workers. Only finished rows carry their
own http_worker_ipc (as the scheduler sends them); other rows route by the
stored detokenize header, which B's first output has replaced."""
import sys

sys.path.insert(0, "test/registered/unit/managers")
import test_incremental_detokenize as t
from sglang.srt.runtime_context import get_context

with get_context().override_server_args(kv_canary="none"):
    detok = t._detokenizer()
    sa, sb = {}, {}
    # A generates 10..13 on worker-a; B generates 70..71 on worker-b.
    outs = [
        t._output(sa, [("r", [10], t._header([1], ipc="worker-a"), False)], ipc="worker-a"),
        t._output(sb, [("r", [70], t._header([6], ipc="worker-b"), False)], ipc="worker-b"),
        t._output(sa, [("r", [11], None, False)], ipc="worker-a"),
        t._output(sa, [("r", [12], None, False)], ipc="worker-a"),
        t._output(sb, [("r", [71], None, False)], ipc="worker-b"),
        t._output(sa, [("r", [13], None, True)], ipc="worker-a"),  # A finishes
    ]
    for worker, rid, text, finished in t._deliver(detok, outs):
        print(f"delivered to {worker}: text={text!r} finished={finished}")
```

实测输出（2026-11-23，基线 `2b7bbf4b24`）：

```
delivered to worker-a: text='10.' finished=False   # A
delivered to worker-b: text='70.' finished=False   # B
delivered to worker-b: text='11.' finished=False   # A's token, delivered to B's worker
delivered to worker-b: text='12.' finished=False   # A's token, delivered to B's worker
delivered to worker-b: text='71.' finished=False   # B
delivered to worker-a: text='13.' finished=True    # A ends up with only 10. and 13.
```

worker-b 收到后按 rid 绑定到 B 的 `ReqState`（第二节第 5 步），所以 B 的客户端最终收到的文本是 `70.11.12.71.`。

### GPU 端到端确认（2026-11-23）

**环境**
- RunPod 1× RTX 4090 24GB，费用约 $0.13。
- sglang main `2be81e0ddc`（2026-11-23），torch 2.14.1+cu130，flashinfer 0.7.4。
- 模型 Qwen/Qwen2.5-0.5B-Instruct。除 `--tokenizer-worker-num` 外全部使用默认参数（这是一个最小复现，不是推荐的部署配置）。
- 在这个 commit 上逐条核对了本文引用的关键代码行，与基线一致。

**探测方法**
- 每轮并发 40 对 `/generate` 请求，每对使用同一个 rid。
- 一个要求重复输出 APPLE（256 token），另一个要求重复输出 BANANA（160 token），temperature 0。
- 一方的输出里出现另一方的词，记为 LEAK。
- 两个请求落到同一个 worker 时，会被 400 `Duplicate request ID detected` 拒绝，记为 rejected。

| worker 数 | 模式 | 结果（40 对） |
| :---: | :--- | :--- |
| 2 | 流式 | **LEAK 23**，rejected 17 |
| 2 | 非流式 | **LEAK 9**，clean 5，rejected 26 |
| 1（对照） | 流式 | rejected 40 |
| 1（对照） | 非流式 | rejected 40 |

**非流式泄露样例**：BANANA 请求最终返回的 JSON 中，`text` 为 `' \n\nBANANANANA…NANAPPLEAPPLEAPPLE…'`，即 B 的完整响应里混入了 A 生成的内容。

2 worker 那次的服务端日志里有 5935 行 detokenizer 的 "do not continue" / "Dropped the text" 告警；生产环境只告警、不报错。

脚本和日志保存在 `tasks/sglang/scratch/rid-collision-e2e/`（`setup.sh`、`serve.sh`、`probe.py`、`results/`），该目录被 gitignore，不进 git。

### 已发布版本（#47260 之前）同样受影响：另一条机制（2026-11-23 CPU 验证）

最初判断"v0.5.23 及以前的版本不受影响"，只看了路由（那时每一行都自带 `http_worker_ipc`），**这个判断是错的**。旧版 detokenizer 同样只按裸 rid 保存解码状态，`DetokenizerManager._decode_batch_token_id_output`（v0.5.23 `detokenizer_manager.py:310-428`）的流程是：

1. 对 batch 里的每一行：rid 已存在时，执行 `s.decode_ids.extend(本行新 token)`，**紧接着**切出 `read_ids = s.decode_ids[s.surr_offset:]`。
2. 整批解码完成后，才逐行推进 `surr_offset` / `read_offset`。

因此，同一个 rid 的两行出现在**同一个调度 batch** 里时（两个请求同时在 decode，这是常态），排在后面那一行切出的 `read_ids` 会包含前一行刚追加的 token。它的增量文本里带着对方的 token，并且按自己的 ipc 正确投递给自己的客户端。

CPU 复现：直接调用 v0.5.23 原版的 `_decode_batch_token_id_output`（源码用 `git archive v0.5.23` 导出；对缺失的 `IPython` / `uvloop` 只做导入级 stub），脚本为 `scratch/rid-collision-e2e/repro_v0523_cpu.py`：

```
== A and B decode in the same batch
  row of A (new ids [1, 10]) -> delivered to A's worker: '10.'
  row of B (new ids [6, 70]) -> delivered to B's worker: '10.6.70.'
  row of A (new ids [11]) -> delivered to A's worker: '11.'
  row of B (new ids [71]) -> delivered to B's worker: '11.71.'
  row of A (new ids [12]) -> delivered to A's worker: '12.'
  row of B (new ids [72]) -> delivered to B's worker: '12.72.'
```

两个请求不在同一个 batch 时，没有串。

**和 main 的区别**：
- 旧版是 batch 中排在后面的请求收到前面请求的**每一个 token**（与自己的 token 交错），方向取决于 batch 内的顺序。
- main（#47260 之后）是中间行整段被路由给对方。
- 两者都是跨请求内容泄露。

**受影响范围**：`--tokenizer-worker-num` 由 #6555（`7490e3f67d`，2025-08-08）引入，首次发布于 v0.5.1。v0.5.1、v0.5.10、v0.5.16 的 `detokenizer_manager.py` 都是"按 rid 判断，`extend` 之后立即切片"的同一结构。所以受影响的是 **v0.5.1 至 v0.5.23 的全部发布版本，加上 main**。实测覆盖：v0.5.23（CPU）和 main `2be81e0ddc`（GPU）；其余版本按代码结构推断，没有逐个运行。

---

## 六、修复方向（未实施）

**S-1**

1. **推荐：在 TokenizerManager 入口唯一化客户端 rid**，对齐 Rust 的 `Rid::from_client`。内部使用 `rid + 分隔符 + 进程随机基数 + 计数器`，`meta_info.id` 返回原 rid。这样冲突无法发生，调度器侧的同名问题（文档 11：abort 连坐、超时漏检）也一并消除。代价是 abort 和日志需要做外部 rid 到内部 rid 的映射。
2. 备选：把 detokenizer 状态的 key 改为 `(http_worker_ipc, rid)`。这需要**每一行**都带上 ipc（修改 `output_streamer.py:651`），`DetokenizeReleaseReq` 也要带 ipc。这个方案只修 detokenizer，调度器侧的同名问题仍然存在。
3. 给 `rid` 加长度上限和字符集校验，作为纵深防御。

回归测试：把第五节的脚本改写成 `test_incremental_detokenize.py` 中的一个 case，断言每一行都投递到自己的 worker，并且文本不串。在修复前必红，属于 `unit-test-admission` 的"bug regression"类别。

**S-2**：由上游开放 PR 处理。

---

## 七、与 PR #51519 的关系

无关。[#51519](https://github.com/sgl-project/sglang/pull/51519) 修的是 EPD encoder receiver 中 `AbortReq` 与同一 tick 内完成接收的请求之间的顺序问题。两者唯一的交集是都经过 `AbortReq.matches()`。该 PR 在 run `45026717362` 中的失败 job `wait-for-base-b` 挂在 `check-maintenance` 步骤（"CI Maintenance Mode is Active"，issue [#21065](https://github.com/sgl-project/sglang/issues/21065) 仍为 OPEN 状态），与代码无关。分支已包含 `MIN_BASE_SHA` `50322ac7`，维护模式解除后重跑即可。
