# `10` 补充审计：Bug vs 安全问题定性、同域新增缺陷与上游 PR 查重

> **调查基线**：`sgl-project/sglang@2b7bbf4b24`（2026-11-23）
> **前序文档**：[`10-http-rid-collision-and-abort-audit.md`](./10-http-rid-collision-and-abort-audit.md)
> **本文目标**：
> 1. 回答 `10` 中的 **S-1** 与 **S-2** 到底算“安全漏洞（Security Vulnerability）”还是“功能性 Bug（Implementation Bug）”，并补齐 `10` 遗漏的关键触发路径；
> 2. 跳出 S-1 / S-2，对同一子域（HTTP 入口、`rid` 生命周期、取消/排空控制面、多 Tokenizer Worker 协同、OpenAI `/v1/responses` 状态管理）做横向深挖，给出新发现的实锤 Bug；
> 3. 对照上游开放 PR 完成查重，明确哪些已被社区覆盖（避免撞车）、哪些是零冲突的 `[Fix]` PR 切入点。

---

## 一、 核心评估：S-1 与 S-2 算 Bug 还是安全问题？

> **2026-11-23 修订**：本节初版结论是"S-1 和 S-2 都是功能性 Bug，不宜定性为安全漏洞"，依据是"S-1 不会串发内容"。复核发现 S-1 的中间流式行会被路由到另一个 worker，并入对方的响应（复现见 `10` 第五节），这个依据不成立。修订后的结论见下方，原有分析保留在 1、2 小节中，其中被推翻的论点已逐条标注。

**修订后结论**：
- **S-1 按安全问题处理**：它是中等严重度的信息泄露，也就是跨请求隔离失效，B 的客户端会收到 A 生成的文本。这件事不需要攻击者，两个用户的 rid 无意撞上就会发生；在网关透传可预测 rid 的部署下，也可以被主动利用。"引擎没有多租户概念"只说明 API key 层面不区分租户，不等于请求之间可以不隔离；request 隔离是引擎的基本契约，代码里的 rid 去重和 Rust 侧的 rid 唯一化都在维护它。业界先例：2023 年 3 月 ChatGPT 因 redis-py 连接复用 bug 让用户看到他人的对话标题，当时按安全和隐私事件处理。**严重度限定**：需要 `--tokenizer-worker-num > 1`（非默认），并且需要客户端自带相同的 rid（默认 uuid 不会撞）；泄露的是被错误路由的中间片段，不一定是整段回复。**非流式请求同样受影响**：Scheduler 对 `stream=False` 的请求也会每 50 个 token（`SGLANG_FORCE_STREAM_INTERVAL` 默认值）发一行未结束的中间行，A 的这些中间行会被拼进 B 最终返回的 `text` 和 `output_ids`（机制和时序条件见 `10` 第二节）。因此这不是只存在于 SSE 流式接口的边缘问题。
- **S-2 仍按功能性 Bug 处理**：它只影响可用性，下文 2.(2) 的分析成立，且上游已有三个开放 PR。

### 1. 从"安全漏洞"视角看（初版分析，部分论点已推翻）

1. **SGLang 的架构信任边界不包含多租户隔离**
   - 在 `python/sglang/srt/utils/auth.py:117-196` 与 `auth_levels.json` 中，SGLang 仅提供进程级共享的 `--api-key`（数据面）与 `--admin-api-key`（控制面），不存在 `tenant_id` / `user_id` 概念。所有持有普通 `api_key` 的调用方在引擎内处于同一信任域。
   - 未配置 `--admin-api-key` 时，`admin_optional` 允许普通 `api_key` 调用是明确的设计预期（见 [#15908](https://github.com/sgl-project/sglang/pull/15908)、[#50559](https://github.com/sgl-project/sglang/pull/50559)），目的是让单租户或 RL 训练直接调用 `/abort_request`、`/flush_cache`、`/freeze_gc`。若部署方在未配 `--admin-api-key` 且无前置网关的情况下向不可信多租户暴露端口，调用方直接请求 `/flush_cache` 即可影响全局，无需借短 `rid` 前缀做碰撞。
   - *（修订注）这一点对 S-2 成立。但它不能用来论证 S-1 无害：S-1 泄露的是**数据面**内容，而且不需要任何控制面权限。*
2. **~~S-1 不构成可控的信息窃取（Confidentiality 影响极低）~~（已推翻）**
   - ~~`DetokenizerManager._route_rows`（`python/sglang/srt/managers/detokenizer_manager.py:390-404`）以每行输出自带的 `recv_obj.http_worker_ipcs` 优先，不会把 B 的整段回复发给 A。~~
   - *（修订注）只有**结束行**自带 ipc（`output_streamer.py:649-653`），中间流式行的 ipc 为 `None`，按存下的 header 路由。B 的首包覆盖 header 后，A 的中间行被发往 worker-b；worker-b 按裸 rid 绑定到 B 的 `ReqState`（`tokenizer_manager.py:2956`、`:3091-3094`），A 的文本因此进入 B 的响应。下面两条"边界串扰"仍然成立，但它们不是主要泄露路径。*
   - 代码中确实存在两条具体的“边界串扰”路径（可补齐 `10` 中“仅为推断”的机制说明）：
     - **不完整 UTF-8 边界残留**：在 `DetokenizeState.step()`（`python/sglang/srt/managers/incremental_detokenize.py:216-237`）中，若请求 B 的某一步解码出不完整的 UTF-8 序列（`new_text.endswith("�")`，走第 230 行 `else` 分支），此时 `surr_offset` 与 `read_offset` **不推进**，且 `sent_offset` 记录已发送的可打印前缀；若下一步请求 A 的 token 追加进同一个 `decode_ids`，`read_ids = self.decode_ids[self.surr_offset:]` 会将 B 尚未提交的残余 token 一并解码发给 A。
     - **Finished 时的 Stop 字符串截断错位**：在 `incremental_detokenize.py:239-247` 中，任一方结束时会执行 `trim_matched_stop(self.get_decoded_text() + new_text, ...)`，由于 `self.decoded_text` 混装了 A 和 B 的历史文本，若命中字符串 stop 词，截断位置与 `output_str[self.sent_offset:]` 会发生错位。
   - ~~但上述串扰需要两个不同 Worker 上的请求恰好同名且在多字节 UTF-8 边界或结束步交替输出，对攻击者不具备可控窃密价值，线上表现就是输出截断或末尾乱码 Bug。~~ *（修订注）这条判断只适用于上面两条边界串扰；主路径（中间行错投）每一步都会泄露，与 UTF-8 边界无关。*

---

### 2. 为什么作为“功能性 Bug”反而更严重？（补齐 `10` 遗漏的证据与路径）

#### （1）S-1 是 PR #47260 “只修了一半”的遗留缺陷，且在 Scheduler 侧同样存在碰撞

- **历史证据**：在 PR [#47260](https://github.com/sgl-project/sglang/pull/47260)（commit `8080507c3e`）中，作者已经在 `python/sglang/srt/managers/detokenizer_manager.py:399-400` 明确写下注释：
  ```python
  # A row's own route wins: the stored header may be missing (evicted)
  # or another request's (one rid in flight on two workers).
  ```
  并在 `test/registered/unit/managers/test_incremental_detokenize.py:250-266` 专门添加了单测 `test_a_finished_row_routes_by_its_ipc_not_the_stored_headers`（docstring 即 `"""One rid is in flight on two tokenizer workers at once."""`）。
- **漏修原因**：该单测只断言了路由方向 `[(worker, finished) for ...]`，且只让其中一个请求走完 `finished=True`，没有断言另一个请求后续步骤的解码文本。作者修了 `_route_rows` 的路由覆盖，却遗漏了：
  1. `DetokenizeStateTable`（`incremental_detokenize.py:274-294`）仍以裸 `rid` 为唯一 key，导致后到达的首包 `start(rid=...)` 直接 `pop` 覆盖先到达请求的状态，先结束的一方 `release(rid)` 直接清空另一方的状态；
  2. Scheduler 在流外结束请求时发送的 `DetokenizeReleaseReq(rid=req.rid)`（`python/sglang/srt/managers/scheduler_components/output_streamer.py:202-204`）同样只带 `rid`、不带 `http_worker_ipc`。
- **同仓 Rust Server 的设计对照**：`rust/sglang-server/src/message/ids.rs:69-100`（`Rid::from_client`）对所有客户端传入的 `rid` 强制追加 `#<base:08x><seq:08x>`（进程随机基数 + 原子计数器），对内用唯一 ID、对外返回时由 `client_facing()` 剥离后缀，注释明确指出：*"Nothing stops two concurrent requests from arriving with the same rid, and the rid is an identity downstream... Uniquifying here makes the collision unrepresentable"*。
- **`10` 遗漏的 Scheduler 侧同名 `rid` 冲突**：当 `--tokenizer-worker-num > 1` 且两个 Worker 放行了相同 `rid` 进入 Scheduler 时，除了 Detokenizer 丢文本，还会触发：
  1. **断连 Abort 连坐**：Worker A 上的客户端断开连接时，自动发出的 `AbortReq(rid=rid)` 会在 Scheduler 中把 Worker B 的同名在途请求一并取消；
  2. **运行超时漏检**：`Scheduler._poll_timeout_aborts()`（`python/sglang/srt/managers/scheduler.py:4116-4128`）使用 `seen_rids = set()` 按 `req.rid` 去重；若排在前面的同名请求尚未超时，排在后面的同名请求即使已超过 `SGLANG_REQ_RUNNING_TIMEOUT`，也会因 `req.rid in seen_rids` 被跳过。

#### （2）S-2 根本不需要调用 `/abort_request`，在默认单 Worker 正常业务下就会自动误杀

`10` 将 S-2 的触发前提限定为“外部调用 `/abort_request` 接口”，并认为“单 Worker 下必须先提交短 `rid` 再调接口 abort 它”。**实际上，S-2 在完全不调用 `/abort_request`、单 Worker、纯正常业务流下就会直接触发：**

- **历史成因**：当 batch 请求传入单个字符串 `rid` 时，`GenerateReqInput._normalize_rid`（`python/sglang/srt/managers/io_struct.py:896-898`）会将其展开为 `f"{self.rid}_{i}"`。早期代码在 commit `c76040e31b`（[#4356](https://github.com/sgl-project/sglang/pull/4356)）中将 Scheduler 的 `req.rid == recv_req.rid` 改成了 `req.rid.startswith(recv_req.rid)`，后在 [#43907](https://github.com/sgl-project/sglang/pull/43907) 中封装为 `AbortReq.matches()`。
- **两条自动触发路径（`10` 遗漏）**：
  1. **客户端正常断连或异常退出**：任何 `/generate` 或 OpenAI 兼容接口请求，只要客户端 HTTP 连接断开或预处理抛错，`TokenizerManager`（`python/sglang/srt/managers/tokenizer_manager.py:2369, 2463, 2895, 4313`）都会**自动调用 `self.abort_request(rid)`** 发送 `AbortReq(rid=rid)`。
  2. **Scheduler 内部排队/运行超时**：开启 `SGLANG_REQ_WAITING_TIMEOUT` 或 `SGLANG_REQ_RUNNING_TIMEOUT` 时，`Scheduler._poll_timeout_aborts()`（`python/sglang/srt/managers/scheduler.py:4102, 4131`）会在 Scheduler 内部直接构造 `AbortReq(rid=req.rid)` 并调用 `self.abort_request()`。
- **真实业务后果**：在最常见的单 Worker 默认部署下，只要客户端、压测脚本或上游网关使用自增序号 ID（如 `req-1`, `req-2`, ..., `req-10`, ..., `req-100`），一旦 **`req-1` 客户端断连**或 **`req-1` 超时**，Scheduler 执行 `rid.startswith("req-1")` 就会把同时在途的 **`req-10` ~ `req-19`、`req-100` ~ `req-199` 全部误杀**。

---

## 二、 跳出 S-1 与 S-2：同域横向深挖出的 3 个其他问题

围绕“`rid` 生命周期、取消/排空控制面、多 Worker 协同与 HTTP 入口状态管理”继续排查，我们在当前主干代码中进一步确认了 **3 个独立问题（N-1 ~ N-3）**：

| 编号 | 问题概述 | 涉及文件 | 触发前提 | 上游开放 PR 查重结论 |
| :---: | :--- | :--- | :--- | :--- |
| **N-1** | **`parallel_sample_num > 1`（`n > 1`）在 `_handle_batch_request` 中调用 `regenerate_rid()`，导致预处理/Warmup 期间的 Abort 逃逸，且展开后无法按原 `rid` 取消** | `managers/tokenizer_manager.py:2520-2595` | 默认单 Worker，`n > 1` | ⚠️ **已撞车**：开放 PR [#41763](https://github.com/sgl-project/sglang/pull/41763) 正在修复该问题 |
| **N-2** | **多 Tokenizer Worker 下 `abort_all=True` 未广播至其他 Worker，且 `pause_generation(mode="abort")` 仅轮询发起方单个 Worker 的 `model_update_lock`** | `managers/tokenizer_manager.py:2668-2706`、`managers/multi_tokenizer_mixin.py:501-518` | `--tokenizer-worker-num > 1` | ✅ **未覆盖**：[#47693](https://github.com/sgl-project/sglang/pull/47693) 与 [#52368](https://github.com/sgl-project/sglang/pull/52368) 均未处理跨 Worker 的 `abort_all` 预处理拦截与锁检查 |
| **N-3** | **OpenAI `/v1/responses` 接口的 `request_id` 前缀校验不一致、重复 ID 覆写全局 Store，以及 `background=True` 立即 Cancel 的状态覆盖竞态** | `entrypoints/openai/serving_responses.py:646-690, 1847-1940` | 开启 `/v1/responses`（默认 `enable_response_store=True`） | ✅ **未覆盖**：仅 [#38003](https://github.com/sgl-project/sglang/pull/38003) 涉及非 background 请求的 cancel 报错，未触及上述三条路径 |

---

### 1. N-1：`parallel_sample_num > 1`（`n > 1`）下的 `regenerate_rid()` 破坏 Abort 链路

#### 代码机制与三条断裂路径
PR [#47546](https://github.com/sgl-project/sglang/pull/47546)（commit `005b8e033f`）为 `TokenizerManager` 引入了 `state.abort_sent` 与 `_skip_dispatch_if_aborted(rid)`：当请求在分词或多模态预处理阶段（尚未派发给 Scheduler）收到 `abort_request` 时，标记 `state.abort_sent = True`，并在 `_send_one_request` / `_send_batch_request` 派发前拦截它。

但在 `TokenizerManager._handle_batch_request` 的 `parallel_sample_num > 1` 分支（`python/sglang/srt/managers/tokenizer_manager.py:2520-2595`）中，这套机制完全失效：

1. **阶段一（Pause Gate / Tokenize 期间被 Abort $\to$ 逃逸进 Warmup 与 Sample）**：
   - `generate_request` 入口（第 1098 行）调用 `self._init_req_state(obj, request)`，在 `self.rid_to_state` 中注册的是初始 `obj.rid`（如 `["r_0", "r_1"]`）。
   - 若在 `_tokenize_one_request`（第 2530 行）完成前收到 `abort_request("r_0")` 或 `abort_request(abort_all=True)`，被标记为 `abort_sent = True` 的是 `request_states["r_0"]`。
   - 然而第 2548 行（Warmup）和第 2581 行（Sample 展开）均执行：
     ```python
     tokenized_obj.rid = tmp_obj.regenerate_rid()
     self._init_req_state(tmp_obj)
     ```
     `regenerate_rid()` 生成了全新的随机 `uuid.uuid4().hex`，`_init_req_state(tmp_obj)` 为其创建了 `abort_sent = False` 的新 `ReqState`，且全程未检查初始 `request_states` 的 `abort_sent` 状态，导致 `_send_one_request` 中的 `_skip_dispatch_if_aborted` 形同虚设。
2. **阶段二（Warmup 期间被 `abort_all=True` 终止 $\to$ 吞掉 Abort 并继续派发 `n` 个子请求）**：
   - 在第 2554-2555 行：
     ```python
     await self._send_one_request(tokenized_obj)
     await self._wait_one_response(tmp_obj, request).__anext__()
     ```
   - 若在 Warmup 的 `prepare_for_dispatch_async` 期间或 Scheduler 排队期间收到 `abort_request(abort_all=True)`，`_wait_one_response(tmp_obj, request).__anext__()` 会正常返回一条 `finish_reason={"type": "abort", ...}` 的字典（不抛异常）。
   - 代码完全没有检查 Warmup 返回值是否为 abort，紧接着在第 2568-2590 行继续循环 `obj.parallel_sample_num` 次，用全新的随机 UUID 将 `n` 个采样请求全部派发给 Scheduler 跑完全程。
3. **阶段三（Sample 展开后按 `rid` 取消 100% 失灵）**：
   - 第 2560-2563 行将 `initial_rid` 从 `self.rid_to_state` 中删除，而实际在 Scheduler 中运行的 `n` 个子请求使用的是 `regenerate_rid()` 生成的随机 UUID（不带原 `rid` 前缀）。客户端在生成期间调用 `/abort_request` 传入原 `rid` 或 `<rid>_0`，在 `rid_to_state` 和 Scheduler 中均无法匹配。

> **查重结论**：上游开放 PR [#41763](https://github.com/sgl-project/sglang/pull/41763)（`[Fix] sampling: Abort parallel sampling requests by caller RID`）已通过 `_parallel_sample_groups` 映射表及检查 `phase1_output` 的 `_is_abort_output` 覆盖了上述三个阶段，因此 **N-1 不再重复提 PR**。

---

### 2. N-2：`--tokenizer-worker-num > 1` 下 `abort_all=True` 与 `pause_generation(mode="abort")` 的跨 Worker 漏洞

#### 代码定位
- `python/sglang/srt/managers/tokenizer_manager.py:2668-2706`
- `python/sglang/srt/managers/multi_tokenizer_mixin.py:487-518`

#### 具体机制
1. **`abort_request(abort_all=True)` 仅标记当前 Worker 的未派发请求**：
   - 在 `TokenizerManager.abort_request`（`tokenizer_manager.py:2668-2673`）中：
     ```python
     if abort_all:
         # The scheduler aborts only the requests it has received. Mark the
         # rest, except those a pause holds, so they are not dispatched.
         for pending in self.rid_to_state.values():
             if not pending.dispatched and not pending.waiting_at_pause_gate:
                 pending.abort_sent = True
     ```
   - 当 `--tokenizer-worker-num > 1` 时，`/abort_request`（带 `abort_all=True`）只会落到某一个 Tokenizer Worker（设为 Worker A）。Worker A 仅将自身进程内 `self.rid_to_state` 的预处理请求标为 `abort_sent = True`；而发出的 `AbortReq(abort_all=True)` 在 `MultiTokenizerRouter.router_worker_obj`（`multi_tokenizer_mixin.py:487-518`）中只转发给了 Scheduler，**并未广播给其他 Tokenizer Worker**。
   - 结果：此时在 Worker B、Worker C 上正处于分词或多模态特征传输（`not pending.dispatched`）的请求，`abort_sent` 仍为 `False`。待 `AbortReq(abort_all=True)` 在 Scheduler 执行完毕后，Worker B、C 上的这些请求完成预处理并被派发进 Scheduler，逃逸 `abort_all`。
2. **`pause_generation(mode="abort")` 只检查发起方单个 Worker 的进程锁**：
   - 在 `TokenizerManager.pause_generation`（`tokenizer_manager.py:2680-2705`）中：
     ```python
     if self.tokenizer_ipc_name is not None:
         await self._pause_continue_through_router(obj)
         if obj.mode == "abort":
             # Abort polling: only the originator checks its own lock state
             await self._abort_all_until_unlocked()
         return
     ```
     ```python
     async def _abort_all_until_unlocked(self):
         while True:
             self.abort_request(abort_all=True)
             is_locked = await self.model_update_lock.is_locked()
             if not is_locked:
                 break
             await asyncio.sleep(1.0)
     ```
   - `self.model_update_lock = RWLock()`（`tokenizer_manager.py:931`）是**每个 Tokenizer Worker 进程私有的协程读写锁**。
   - 当 `/pause_generation`（`mode="abort"`）落到当前无在途请求的 Worker A，而同时 Worker B 上有在途请求（甚至有刚跨过 `is_pause_cond` 门控、正在做多模态预处理的未派发请求）时：
     - Router 广播 `PauseContinueBroadcastReq(is_pause=True)`，但 `_apply_pause_continue_broadcast`（第 2730-2742 行）只设置 `self.is_pause = True`，不标记 `abort_sent`；
     - Worker A 执行一次 `self.abort_request(abort_all=True)`，随即可见自身的 `self.model_update_lock.is_locked()` 为 `False`，立即 `break` 并向客户端返回 200 OK；
     - 此时 Worker B 上的在途请求尚未清理完毕，且 Worker B 上正在预处理的未派发请求（因从未收到 `abort_all` 广播，且 Worker A 已停止每秒轮询发送 `AbortReq(abort_all=True)`）会在 `pause_generation` 返回成功后直接进入 Scheduler。
   - **与开放 PR 的关系**：
     - [#47693](https://github.com/sgl-project/sglang/pull/47693) 只在 Router 中记录并重放 `AbortReq(rid=..., forward=True)`，其单测 `test_owner_abort_and_abort_all_are_only_forwarded` 明确不对 `abort_all=True` 做特殊处理；
     - [#52368](https://github.com/sgl-project/sglang/pull/52368) 为 `_abort_all_until_unlocked` 增加了 `scheduler_idle_communicator` 轮询 Scheduler 是否 idle，但若 Worker B 的请求尚处于预处理阶段（未到达 Scheduler），Scheduler 此时本就是 idle 且 Worker A 的 `model_update_lock` 也是 unlocked，`pause_generation(mode="abort")` 依然会提前返回，随后 Worker B 将请求派发进 Scheduler。

---

### 3. N-3：OpenAI `/v1/responses` 接口的 `request_id` 校验不一致与状态污染

#### 代码定位
- `python/sglang/srt/entrypoints/openai/protocol.py:2112-2115`
- `python/sglang/srt/entrypoints/openai/serving_responses.py:646-690, 1847-1940`

#### 具体机制
1. **创建与查询/取消的 `resp_` 前缀契约不一致**：
   - `ResponsesRequest` 允许调用方传入自定义 `request_id: str`（未传时默认生成 `f"resp_{uuid.uuid4().hex}"`）。
   - `create_responses`（`serving_responses.py:592, 648, 666`）**不校验 `request.request_id` 是否以 `"resp_"` 开头**，直接将其作为 `response.id` 写入 `self.msg_store`、`self.response_store` 和 `self.background_tasks` 并返回给客户端。
   - 但 `retrieve_responses`（第 1899 行）和 `cancel_responses`（第 1915 行）却强制检查：
     ```python
     if not response_id.startswith("resp_"):
         return self._make_invalid_id_error(response_id)
     ```
     导致任何使用自定义非 `"resp_"` 前缀 `request_id` 创建的响应，一旦存入内存就永远无法通过 `/v1/responses/{response_id}` 查询或 `/cancel` 取消。
2. **重复 `request_id` 在触发 `TokenizerManager` 去重前提前覆写全局字典**：
   - 在 `create_responses` 中，第 606 行 `self._generate_with_builtin_tools(...)` 只是创建了异步生成器对象，尚未开始迭代，因此**尚未执行 `TokenizerManager._init_req_state` 的 `Duplicate request ID detected` 检查**。
   - 第 648 行和第 666-686 行在未检查 `request.request_id` 是否已存在于 `self.response_store` / `self.background_tasks` 的情况下，直接覆写：
     - `self.msg_store[request.request_id] = ...`
     - `self.response_store[response.id] = response`（状态重置为 `"queued"`）
     - `self.background_tasks[response.id] = task`
   - 当第二个同名 `background=True` 请求的后台任务启动并进入 `TokenizerManager.generate_request` 时，因第一个请求仍在 `rid_to_state` 中而抛出 `ValueError("Duplicate request ID detected: ...")`；随后 `_run_background_request`（第 1880-1891 行）捕获该异常并将 `self.response_store[response_id].status` 改写为 `"failed"`，同时新 task 的 `done_callback` 将 `self.background_tasks.pop(response.id, None)` 移除——导致正在正常运行的第一个请求在 `response_store` 中显示为 `"failed"` 且失去 `background_tasks` 句柄，再也无法被 `cancel_responses` 取消。
   - *（修订注）机制更正：第 666 行已经用第二个请求的 `response` 覆盖了 `response_store[id]`，所以被标成 `"failed"` 的是第二个请求的对象（第一个请求结束时会在第 3049 行再覆写一次）；第一个请求丢失 `background_tasks` 句柄，是第 686 行的覆盖导致的，不是 `done_callback` 的 `pop`。结论不变。*
3. **`background=True` 创建后立即 `cancel_responses` 的状态回退竞态**：
   - `create_responses`（第 665-690 行）将 `status="queued"` 的 `response` 放入 `response_store` 并 `asyncio.create_task(self._run_background_request(...))` 后立即返回。
   - 若在 `_run_background_request` 尚未执行到 `TokenizerManager._init_req_state`（甚至尚未执行第 1863 行 `async with self.response_store_lock`）时，`cancel_responses` 被调用：
     - `cancel_responses` 将 `response.status` 设为 `"cancelled"`，调用 `tokenizer_manager.abort_request(rid=response_id)`（因尚未进入 `rid_to_state`，单 Worker 下直接 `return`），并调用 `task.cancel()`；
     - 若 `_run_background_request` 抢在 `task.cancel()` 生效前进入第 1863-1866 行：
       ```python
       async with self.response_store_lock:
           stored_response = self.response_store.get(request.request_id)
           assert stored_response is not None
           stored_response.status = "in_progress"
       ```
       它会无条件将已被置为 `"cancelled"` 的状态覆盖回 `"in_progress"`。

---

## 三、 后续行动建议（按 PR 可行性与性价比排序）

1. **首选推荐提交：S-1（Detokenizer 状态表按 `(http_worker_ipc, rid)` 隔离）**
   - **定位**：~~直接作为 `[Fix] detokenizer:` Bug PR 提交，**不要包装成安全问题**。~~ *（修订注）S-1 会把内容串发给另一个请求，见第一节修订结论。处理顺序为：先完成端到端确认，再决定是否通过 GitHub Private vulnerability reporting 私下报告，不直接开公开 PR。端到端确认已于 2026-11-23 完成：在 main `2be81e0ddc` 上，2 worker 时流式和非流式请求都会泄露，1 worker 对照不泄露，结果见 `10` 第五节。修复方向也优先考虑在 TokenizerManager 入口唯一化 rid（对齐 Rust 的 `Rid::from_client`），见 `10` 第六节。下面的 `(http_worker_ipc, rid)` 方案作为备选保留。*
   - **查重状态**：✅ 零冲突（无开放 PR 涉及 `DetokenizeStateTable` 的多 Worker key 隔离）。
   - **叙事依据**：直接引用 PR [#47260](https://github.com/sgl-project/sglang/pull/47260) 在 `detokenizer_manager.py:399-400` 和 `test_incremental_detokenize.py:250` 留下的 *"one rid in flight on two workers"* 契约，指出当时只隔离了 `_route_rows` 的输出路由，遗漏了 `DetokenizeStateTable` 的状态 key 隔离，导致其中一个请求结束或流外释放（`DetokenizeReleaseReq`）时删掉另一个在途请求的增量解码状态并丢弃后续全部输出文本。
   - **修改闭环要点**：
     - `DetokenizeStateTable` 的 key 改为 `(http_worker_ipc, rid)`（或当 `http_worker_ipc` 为 `None` 时退化为 `(None, rid)`）；
     - 注意 `BatchTokenIDOutput.http_worker_ipcs` 在 `SchedulerOutputStreamer`（`output_streamer.py:649-655`）中默认**只有 `req.finished()` 的行或 `OutputSink.TOKENIZER` 才携带 `req.http_worker_ipc`**，中间流式步（非首包、非结束包）的 `http_worker_ipcs` 为 `None`！因此若用 `(http_worker_ipc, rid)` 做 key，必须在 `output_streamer.py:651` 在多 Tokenizer Worker 下（`req.http_worker_ipc is not None`）为每行输出都填入 `req.http_worker_ipc`，同时在 `DetokenizeReleaseReq`（`output_streamer.py:204`）中带上 `http_worker_ipc=req.http_worker_ipc`。
     - 单测可直接扩充 `test/registered/unit/managers/test_incremental_detokenize.py:250` 的 `test_a_finished_row_routes_by_its_ipc_not_the_stored_headers`，纯 CPU 秒级验证。

2. **次选推荐：N-3（`/v1/responses` 的 `request_id` 校验与重复 ID 保护）或 N-2（多 Worker `abort_all` 广播）**
   - **N-3** 改动完全收敛在 `serving_responses.py` 单文件内，纯 CPU 单测（`test/registered/unit/entrypoints/openai/test_serving_responses.py`）即可完整覆盖，不依赖 GPU CI。
   - **N-2** 建议等开放 PR [#47693](https://github.com/sgl-project/sglang/pull/47693) 与 [#52368](https://github.com/sgl-project/sglang/pull/52368) 状态明朗后再决定是否跟进，避免在 `multi_tokenizer_mixin.py` 和 `_abort_all_until_unlocked` 上产生合并冲突。

3. **明确放弃提 PR 的项：S-2 与 N-1**
   - **S-2** 已有开放 PR [#41481](https://github.com/sgl-project/sglang/pull/41481)、[#41502](https://github.com/sgl-project/sglang/pull/41502)、[#43476](https://github.com/sgl-project/sglang/pull/43476)；
   - **N-1** 已有开放 PR [#41763](https://github.com/sgl-project/sglang/pull/41763)。
