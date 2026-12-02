# 轨 B 深度排查报告：PD 分离（Disaggregation）与多模态 Encoder 生产主干 Bug 候选及同行预审

> **调查基线**：`sgl-project/sglang@81844a31d7`（2026-11-19）
> **筛选准则**：严格执行「同行预审三问」（① 必须位于核心 Maintainer 高频维护的主流生产模块；② 主流模型与标准生产配置下可触发；③ 在单进程正常服务周期内会产生真实故障，不替未实现特性预设语义）。
> **关联前序文档**：[`08-bugfix-and-competitor-audit-directions.md`](./08-bugfix-and-competitor-audit-directions.md)

---

## 一、 候选总览与同行预审评估表

本轮对轨 B（`python/sglang/srt/disaggregation/` 及 `managers/scheduler.py` 协同路径）进行了全量源码排查与 Git 历史对照（重点对标过去 48 小时内刚由领域 Oncall `ShangmingCai` 合入的 [#51077](https://github.com/sgl-project/sglang/pull/51077)、[#51123](https://github.com/sgl-project/sglang/pull/51123)、[#51134](https://github.com/sgl-project/sglang/pull/51134) 及 [#47200](https://github.com/sgl-project/sglang/pull/47200)），筛选出 **3 个证据确凿、纯 CPU 单测（`base-a-test-cpu`）可秒级复现的 `[Fix]` 候选**：

| 编号 | 候选名称 | 涉及文件 | 故障类型 | 同行 Review 定稿结论 | 最终动作 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **B-1** | **EPD 多模态 `MMReceiverBase._process_waiting_requests` 中 `AbortReq` 越过等待请求导致 Abort 丢失** | `disaggregation/encoder/receiver.py` | 客户端已取消的多模态请求在完成接收的同一 Tick 逃逸 Abort，被追加到 `AbortReq` 之后进入调度并跑完全程 | ✅ **成立，无重复 PR（已核查 #41505 / #43476 / #47243 均不涉及），值得单独提 PR** | **🟡 已提交 [#51519](https://github.com/sgl-project/sglang/pull/51519)** |
| **B-2** | **`NixlKVManager._prefetch_staging_reqs` 漏接 `#47200` 的 `upto_tokens` 参数** | `disaggregation/nixl/conn.py` | 开启 `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION` 时抛 `TypeError` | ❌ **重复：BBuf 的开放 PR [#50803](https://github.com/sgl-project/sglang/pull/50803) 已为 NIXL 补上 `upto_tokens` 参数（接收但不按 chunk 截断，保持按 room 全量预取），且 [#50807](https://github.com/sgl-project/sglang/pull/50807) 也在改同一调用点** | **🚫 放弃（避免与 #50803 撞车）** |
| **B-3** | **Prefill Staging 预取遍历 `transfer_infos[room]` 的跨线程竞态** | `disaggregation/common/staging_handler.py`、`mooncake/conn.py`、`nixl/conn.py` | `bootstrap_thread` 插入节点时主线程无快照遍历 | ⚠️ **前提过窄：`optimistic_prefill_attempts` 默认为 `0`（仅显式开启或特定策略下才打开），默认等所有 Decode 节点握手完才进 batch；需同时满足开启 optimistic + 开启 staging + 异构 TP + Decode TP $\ge 2$ + 恰好撞上 GIL 切换，不能作为必现 Bug 单独提** | **🚫 放弃（触发面过窄）** |

---

## 二、 候选 B-1 深度剖析：EPD 多模态 `MMReceiverBase` 的 `AbortReq` 乱序逃逸

### 1. 代码定位与现有逻辑

在 `Scheduler.ingest_requests()`（`python/sglang/srt/managers/scheduler.py:2354-2362`）中，每个调度步按以下先后顺序执行：
1. 先调用 `self.request_receiver.recv_requests()` $\to$ `self._apply_mm_receiver(recv_reqs)`（`request_receiver.py:260-278`） $\to$ `self.mm_receiver.process_waiting_requests(recv_reqs)`；
2. 后调用 `self.process_input_requests(recv_reqs)` $\to$ 当遇到 `AbortReq` 时调用 `Scheduler.abort_request(recv_req)`（`scheduler.py:6551-6554`） $\to$ `self.mm_receiver.abort_waiting_requests(recv_req)`。

现在看 `MMReceiverBase._process_waiting_requests`（`python/sglang/srt/disaggregation/encoder/receiver.py:2338-2505`）：

```python
    def _process_waiting_requests(self, recv_reqs, waiting_cls, **extra_kwargs):
        new_recv_reqs = []
        abort_reqs = []
        for recv_req in recv_reqs:
            if isinstance(recv_req, EncoderDispatchErrorReq):
                ...
                continue

            if (
                isinstance(recv_req, TokenizedGenerateReqInput)
                and recv_req.need_wait_for_mm_inputs is True
            ):
                ...
                self.waiting_list.append(waiting_req)
            else:
                new_recv_reqs.append(recv_req)   # <-- (1) AbortReq 在这里直接进入 new_recv_reqs 头部！

        if len(self.waiting_list) == 0:
            return new_recv_reqs, abort_reqs

        self._drain_scheduler_embeddings()
        current_time = time.time()
        local_status = []
        for waiting_req in self.waiting_list:
            waiting_req._try_recv_mm_data()      # <-- (2) 尚不知自己被 Abort 的请求在这里收齐 embedding，状态变为 SUCCESS！
            ...
        ...
        for i, waiting_req in enumerate(self.waiting_list):
            status_value = local_status[i].item()
            if status_value == WaitingMMRequestStatus.SUCCESS:
                new_recv_reqs.append(waiting_req.recv_req)  # <-- (3) 原请求被追加到 AbortReq 后面！
```

### 2. 故障触发时序（为什么 Abort 会 100% 丢失）

考虑以下两种在线上完全正常的客户端取消/超时断连场景：
- **场景 A（请求已在 `waiting_list` 等待 Encoder，同一 Tick 内 Encoder 数据与客户端 `AbortReq` 均到达）**：
  1. 请求 `r1` 在上一轮进入 `self.waiting_list`；
  2. 本轮 `recv_reqs` 收到 `[AbortReq(rid="r1")]`，同时 Encoder 完成了图像编码并将 embedding 发到了 ZMQ socket；
  3. 在 `_process_waiting_requests` 的前半段（第 2437 行），`AbortReq(rid="r1")` 直接进入 `new_recv_reqs = [AbortReq("r1")]`，**但此时并未调用 `self.abort_waiting_requests`**；
  4. 在 `_process_waiting_requests` 的后半段（第 2442–2470 行），`r1` 从 ZMQ socket 读出 embedding，组装多模态特征并占用 GPU Embedding Pool 槽位，状态变为 `SUCCESS`，从 `self.waiting_list` 移除并追加到 `new_recv_reqs` 末尾；
  5. `_process_waiting_requests` 返回 `new_recv_reqs = [AbortReq("r1"), TokenizedGenerateReqInput("r1")]`！
- **场景 B（`TokenizedGenerateReqInput("r1")` 与紧随其后的 `AbortReq("r1")` 在同一次 ZMQ 批量拉取中到达）**：
  1. `TokenizedGenerateReqInput("r1")` 进入 `self.waiting_list`，而排在它后面的 `AbortReq("r1")` 进入 `new_recv_reqs = [AbortReq("r1")]`；
  2. 若 `r1` 在本 Tick 内完成接收（或命中缓存），`TokenizedGenerateReqInput("r1")` 同样被追加到 `AbortReq("r1")` 之后！

**在这两种场景下，紧接着执行的 `Scheduler.process_input_requests(new_recv_reqs)` 会发生什么？**
1. 先处理第 0 个元素 `AbortReq("r1")`：
   - 调 `mm_receiver.abort_waiting_requests`：此时 `r1` **已经离开 `waiting_list`**，找不到；
   - 查 `Scheduler.waiting_queue` 与 `running_batch`：此时 `r1` **还没被分发进队列**，也找不到；
   - **`AbortReq("r1")` 彻底空转并被丢弃！**
2. 紧接着处理第 1 个元素 `TokenizedGenerateReqInput("r1")`：
   - 已经被用户 Abort 的 `r1` 被正常送入 `Scheduler.waiting_queue`，白白消耗 GPU 跑完整个 Prefill 和 Decode！

### 3. 同行预审三问自检

- **Q1：为什么不在 `Scheduler.abort_request` 里修，而在 `_process_waiting_requests` 里修？**
  - 因为 `_process_waiting_requests` 本身就是一个**改变消息相对顺序的缓冲队列**：它把 `TokenizedGenerateReqInput` 拦下延后放行，却让晚到的 `AbortReq` 直接穿过去排到了前面。只有当 `AbortReq` 经过 `_process_waiting_requests` 的输入循环时立即对当前 `self.waiting_list` 执行 `self.abort_waiting_requests(recv_req)`，才能保证**先于该 `AbortReq` 到达的所有等待请求在尝试接收 embedding 之前就被标记为 `FAIL` 并释放资源**，既消除了乱序逃逸，又省掉了该 Tick 无谓的 ZMQ 读取与 GPU Pool 拷贝。
- **Q2：在 `_process_waiting_requests` 中调用 `self.abort_waiting_requests(recv_req)` 会破坏 TP 多卡的 `all_reduce` 一致性吗？**
  - 不会。正如 `abort_waiting_requests` 的 docstring（`receiver.py:2065`）所写：`AbortReq is broadcast, so every TP rank does this and the status all-reduce stays consistent.` 所有 TP Rank 在 `_broadcast_reqs_across_ranks` 之后看到的 `recv_reqs` 序列完全一致，因此每个 TP Rank 都会在 `_drain_scheduler_embeddings()` 之前将匹配的 `waiting_req` 置为 `WaitingMMRequestStatus.FAIL`，并在当轮 `all_reduce` 后立即通过 `abort_reqs` 淘汰。

### 4. 修复代码与单测设计

**修改 `python/sglang/srt/disaggregation/encoder/receiver.py`**：
```python
            if isinstance(recv_req, EncoderDispatchErrorReq):
                waiting_req = self.waiting_by_rid.get(recv_req.rid)
                if waiting_req is None:
                    logger.debug(
                        "Ignoring encoder dispatch error for inactive request %s",
                        recv_req.rid,
                    )
                else:
                    waiting_req._fail_and_release(
                        recv_req.error_msg, recv_req.error_code
                    )
                continue

            if isinstance(recv_req, AbortReq):
                self.abort_waiting_requests(recv_req)
```
**单测落点**：`test/registered/unit/disaggregation/test_encode_receiver.py`（昨天 `#51123` 刚在此文件新增了 `TestWaitingRequestTimeout`），新增 `test_abort_in_the_same_tick_prevents_a_completed_waiting_request_from_escaping`：
- 构造一个在 `_try_recv_mm_data` 时会变为 `SUCCESS` 的 `waiting_req(rid="r")`；
- 传入 `recv_reqs=[AbortReq(rid="r")]` 调用 `receiver._process_waiting_requests`；
- 修复前：`new_recv_reqs` 返回 `[AbortReq(rid="r"), waiting_req.recv_req]`（`waiting_req.recv_req` 排在 `AbortReq` 后面逃逸，且 `abort_reqs` 为空）；
- 修复后：`new_recv_reqs` 仅有 `[AbortReq(rid="r")]`，而 `waiting_req` 走 `FAIL` 分支进入 `abort_reqs` 并释放资源，绝不混入 `new_recv_reqs`！

---

## 三、 候选 B-2 & B-3 深度剖析：PD Staging 预取的 NIXL `upto_tokens` 崩溃与 `transfer_infos` 跨线程竞态

这两个问题高度内聚于 PD 分离的 Prefill Staging 预取与传输请求入队路径（`prefill.py` $\to$ `mooncake/conn.py` / `nixl/conn.py` $\to$ `common/staging_handler.py`），非常适合作为一个聚焦 **PD Staging & Transfer Info 线程安全与协议一致性** 的 `[Fix]` PR 提交。

### 1. 缺陷 B-2：`NixlKVManager._prefetch_staging_reqs` 漏接 `#47200` 的 `upto_tokens` 且提前锁死 `prefetched_rooms`

1. **代码事实**：
   - 在 `python/sglang/srt/disaggregation/prefill.py:673-686`（`maybe_prefetch_staging_for_batch`）中：
     ```python
     lazy = envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
     for req in batch.reqs:
         room = getattr(req, "bootstrap_room", None)
         if room is not None and room in kv_mgr.transfer_infos:
             if lazy and req.extend_end is not None:
                 prefetch(room, upto_tokens=req.extend_end)
             else:
                 prefetch(room)
     ```
   - [#47200](https://github.com/sgl-project/sglang/pull/47200) (`c03b6b3df5`) 引入上述调用时，为 `MooncakeKVManager._prefetch_staging_reqs(self, room: int, upto_tokens: Optional[int] = None)`（`mooncake/conn.py:693`）和 `staging_handler.py:prefetch_staging_reqs` 加上了 `upto_tokens` 参数，但漏掉了同样实现 `_prefetch_staging_reqs` 的 `NixlKVManager`（`nixl/conn.py:1107`）：
     ```python
     def _prefetch_staging_reqs(self, room: int):
     ```
2. **两个具体故障**：
   - **故障 1（`TypeError` 崩溃）**：在 NIXL 后端下开启 `SGLANG_DISAGG_STAGING_BUFFER` 与 `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION` 时，`prefetch(room, upto_tokens=req.extend_end)` 直接抛出 `TypeError: NixlKVManager._prefetch_staging_reqs() got an unexpected keyword argument 'upto_tokens'`。
   - **故障 2（后续 Chunk 预取被 `prefetched_rooms` 短路）**：`NixlKVManager._prefetch_staging_reqs` 在第 1114 行检查 `if room in self._staging_ctx.prefetched_rooms: return`，并在第 1142 行无条件执行 `self._staging_ctx.prefetched_rooms.add(room)`。当传入 `upto_tokens`（仅预取当前 Chunk 的 Staging 槽位）时，若在第一个 Chunk 后就把 `room` 加入 `prefetched_rooms`，该请求后续所有 Chunk 的 ` _prefetch_staging_reqs` 都会在第 1114 行直接返回，导致后续 Chunk 丧失预取！（应仅在 `upto_tokens is None` 全量预取或 `not needs_staging` 时才将 `room` 记入 `prefetched_rooms`）。

### 2. 缺陷 B-3：Optimistic Prefill 半握手窗口期与 Chunked Prefill 下的 `transfer_infos[room]` 跨线程竞态（补齐 `#51077`）

1. **为什么在生产环境下 `self.transfer_infos[room]` 一定会发生跨线程并发读写？（回应同行预审）**：
   - 先看前人留下的直接证据：
     - `common/conn.py:897` 注释：`# Snapshot: the control thread can register a late peer for this room while we walk it, and iterating the live view would then raise.`
     - 昨天刚合入的 [#51077](https://github.com/sgl-project/sglang/pull/51077) (`cd3045fa6e`)：将 `MooncakeKVManager` worker 线程中的 `self.transfer_infos[kv_chunk.room].values()` 改为 `list(self.transfer_infos.get(kv_chunk.room, {}).values())`。
   - **更关键的触发场景——Optimistic Prefill + Decode TP $\ge 2$ 时的 `maybe_prefetch_staging_for_batch`**：
     - SGLang PD 分离默认开启 Optimistic Prefill（请求在 `req.pending_bootstrap == True`、尚未收齐所有 Decode TP Rank 的握手信息时，就已经进入 `batch.reqs` 开始跑 Prefill）。
     - 当 Decode 端开启 TP $\ge 2$（`required_dst_info_num >= 2`）时，后台 `bootstrap_thread`（`mooncake/conn.py:3412-3416`、`nixl/conn.py:3693-3696`）每收到一个 Decode TP Rank 的 ZMQ 握手包，就会无锁向 `self.transfer_infos[room]` 插入一个键：
       ```python
       if room not in self.transfer_infos:
           self.transfer_infos[room] = {}
       self.transfer_infos[room][session_id] = TransferInfo.from_zmq(waiting_req_bytes)
       ```
     - **一旦第 0 个 Decode TP Rank 到达，`room in kv_mgr.transfer_infos` 就变为 `True`**！此时主线程 `Scheduler` 执行 `maybe_prefetch_staging_for_batch(batch)` $\to$ `_prefetch_staging_reqs(room)` $\to$ `prefetch_staging_reqs(room, self.transfer_infos, ...)`，而后台 `bootstrap_thread` **正在并发往同一个 `self.transfer_infos[room]` 字典里插入第 $1 .. \text{TP}-1$ 个 Decode Rank**！
     - 同时，在 Chunked Prefill 下，若前一个已入队的 Chunk 在后台 `transfer_worker` 线程报错退出，worker 线程会执行 `self.transfer_infos.pop(room, None)`（`mooncake/conn.py:3252`、`nixl/conn.py:2095`）。
2. **主线程上遗漏的 5 处无快照遍历与 TOCTOU `KeyError`**：
   1. `common/staging_handler.py:1091`（`prefetch_staging_reqs`）：
      ```python
      for session_id, tinfo in transfer_infos[room].items():
      ```
      既未用 `.get(room, {})` 防 worker 线程并发 `pop(room)`，也未用 `list(...items())` 防 `bootstrap_thread` 并发插入其他 Decode TP Rank！
   2. `mooncake/conn.py:703` 与 `nixl/conn.py:1123`（`_prefetch_staging_reqs`）：
      遍历 `for tinfo in room_infos.values()` 未加 `list(...)` 快照。
   3. `mooncake/conn.py:3502-3512` 与 `nixl/conn.py:3572-3589`（`add_transfer_request`）：
      开头检查 `if bootstrap_room not in self.transfer_infos: return`（NIXL 中间还夹了一次 `_prefetch_staging_reqs(bootstrap_room)`），随后直接通过 `self.transfer_infos[bootstrap_room].keys()` / `.values()` 取值并遍历 live view。若期间后台 `transfer_worker` 因前序 Chunk 失败执行了 `self.transfer_infos.pop(bootstrap_room, None)`，主线程直接抛 `KeyError` 崩溃！
   4. `common/conn.py:2437`（`CommonKVSender.get_max_transfer_tokens`）：
      遍历 `self.kv_mgr.transfer_infos.get(self.bootstrap_room, {}).items()` 未加 `list(...)` 快照。

---

## 四、 同行 Review 定稿结论（2026-11-19）

1. **B-1（`encoder/receiver.py` `AbortReq` 乱序修复）—— ✅ 唯一通过严苛预审，正式立项实现**：
   - 机制完全成立，且已排查全仓开放 PR（包括 `#41505`、`#43476`、`#47243`）确认无人处理同一问题；
   - 在 `test_encode_receiver.py` 中可用纯 CPU 单测 100% 确定性复现（修复前 `waiting_req.recv_req` 排在 `AbortReq` 后逃逸，修复后被立即拦截并进入 `abort_reqs`）。
2. **B-2（`nixl` `_prefetch_staging_reqs` 缺少 `upto_tokens`）—— ❌ 因与 `#50803` 重复而排除**：
   - 经核查，BBuf 的开放 PR [#50803](https://github.com/sgl-project/sglang/pull/50803) 已为 `NixlKVManager._prefetch_staging_reqs` 补上了 `upto_tokens: Optional[int] = None` 参数（文档注释明确 NIXL 接收该参数但仍按 room 一次性全量预取，因此不存在后续 chunk 被 `prefetched_rooms` 短路的问题），且 [#50807](https://github.com/sgl-project/sglang/pull/50807) 也在修改同一调用点，故直接放弃。
3. **B-3（`transfer_infos[room]` 遍历竞态）—— ⚠️ 因默认前提不成立、触发面过窄而排除**：
   - `disagg.py:131` 中 `optimistic_prefill_attempts` 默认值为 `0`（仅显式配置或 `prefill_complete` 等特定条件下启用）；未开启时请求需等所有 Decode 节点握手完成才进入 batch，不会在 `maybe_prefetch_staging_for_batch` 中遇到并发写入。触发需叠加 5 个条件且依赖 GIL 切换，不具备单独作为 `[Fix]` PR 提交的说服力，故放弃。
