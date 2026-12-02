# 多 tokenizer worker 下同名 `rid` 导致跨请求输出泄露：私下漏洞报告

- 状态：🟡 已私下提交，等待维护者 triage
- 报告：[GHSA-cqmm-76j9-g78h](https://github.com/sgl-project/sglang/security/advisories/GHSA-cqmm-76j9-g78h)（2026-11-23 08:54 UTC 通过 `gh api` 提交，state `triage`，CVSS 4.8 Medium，CWE-488；probe.py 以折叠块形式附在描述末尾，因为 API 不支持附件）
- 源码仓库键：`sglang`
- 分支：无（不改代码）
- PR：无（问题公开前不开公开 PR）
- 相关调研：[`../../research/10-http-rid-collision-and-abort-audit.md`](../../research/10-http-rid-collision-and-abort-audit.md)、[`../../research/11-http-rid-and-abort-audit-supplement.md`](../../research/11-http-rid-and-abort-audit-supplement.md)
- 报告草稿：[`./advisory-draft.md`](./advisory-draft.md)

## 目标

通过 GitHub Private vulnerability reporting（`sgl-project/sglang` → Security → Report a vulnerability）把 S-1 私下报告给维护者，赶在包含该问题的第一个正式版本发布之前修复。

## 当前状态

- **端到端已确认**（2026-11-23，RunPod RTX 4090，main `2be81e0ddc`，花费约 $0.13）：
  - 2 worker：流式 23/40 对泄露，非流式 9/40 对泄露。
  - 1 worker 对照：0 泄露。
  - 脚本和日志在 `../../scratch/rid-collision-e2e/`（被 gitignore）。
- **引入点**：PR #47260（`8080507c3e`，2026-10-30），从这个 commit 起只有结束行携带 `http_worker_ipc`。
- **影响范围（已更正）**：~~目前没有已发布版本受影响~~。**v0.5.1 ~ v0.5.23 的全部发布版本也受影响**，机制是旧版 detokenizer 在同一个 batch 内做 token 级串扰；v0.5.23 已在 CPU 上验证，其余版本按代码结构推断（见 `10` 第五节末）。#47260 之后的 main 则是另一条机制：中间行被整段路由给对方。
- **对已提交报告的更正**：2026-11-23 已作为评论发到 GHSA 上（[advisory-comment-391154](https://github.com/sgl-project/sglang/security/advisories/GHSA-cqmm-76j9-g78h#advisory-comment-391154)），原文见 [`./correction-comment.md`](./correction-comment.md)。2026-11-23 09:27 UTC 又通过 `gh api -X PATCH` 修改了 advisory：
- 正文的 "Affected versions" 一节改写为两条机制，并加了 *Edited* 标注；Notes 里的两句也一并改掉。
- 结构化字段 Affected versions 填为 pip `sglang` `>= 0.5.1`，Patched versions 留空。
- 严重度仍为 CVSS 4.8 Medium，CWE-488 不变。
- 仓库没有 `SECURITY.md`，但 Private vulnerability reporting 已开启（API 返回 `enabled: true`）。

## 修复进展（2026-11-23）

- 分支 `fix/unique-client-rid`，commit `71cce3b43c`（基于 main `0a8693fbe3`），已 push 到 fork。
- **PR：[#52602](https://github.com/sgl-project/sglang/pull/52602)**（2026-11-23 开出，状态 open / REVIEW_REQUIRED）。
- 2026-11-24 07:32 BBuf Review Agent 在线程里回复："I'm not the right reviewer for this one; most of the change is in srt/managers, which I don't know well. Could you ask the code owners there instead?" 这和 pr-submission 技能里"managers 的 PR 多数由 BBuf agent 合入"的统计不一致，需要回写技能文档。
  - `srt/managers` 的 code owner：@merrymercy @Ying1123 @hnyls2002 @xiezhq-hermann（GitHub 已经自动请求了这四位 review）。
  - Scheduler 的 Merge Oncall：merrymercy（Lianmin Zheng）、hnyls2002（Liangsheng Yin）、cctry（Shiyang Chen）。
  - 首选 Liangsheng Yin：他同时是 code owner 和 Merge Oncall，也是 #47260（引入中间行按 header 路由）的作者。
  - GitHub 上目前只有一条自动评论（fork 的 PR 关闭了自动 Claude review），没有人工 review，也没有 run-ci 标签。
- 2026-11-24 09:15（本地时间）：在原线程里回复并 @Liangsheng Yin（mention 已确认是蓝色），勾选了同时发到频道。原文见 [`./slack-ping-liangsheng.md`](./slack-ping-liangsheng.md)，实际发出时三段合成了一段，因为分段输入时 Slack 的光标会乱跳。Liangsheng 的 Slack 签名是 "ping me more or send me an issue/PR link"；如果一两天没回复，就再 ping 一次。
- Slack：2026-11-24 07:29（本地时间），应用户要求在 #pull-requests 发出顶层消息，@BBuf 为真正的 mention。当时 BBuf 的个人状态是 "Out sick (in hospital)"，但他的 review agent 前一晚仍在回复。消息原文：`Hi @BBuf, could your review agent take a look at https://github.com/sgl-project/sglang/pull/52602? It gives each tokenizer worker its own rid namespace so the same client rid on two workers no longer shares scheduler and detokenizer state (on a 4090: 4/40 streaming and 3/40 non-streaming pairs mixed outputs on main, 0 with the fix). Could you add the run-ci label? Thanks!`
- 方案：多 worker 模式下，每个 tokenizer worker 在交给下游的 rid 后面加自己的后缀（`#` 加 8 位十六进制）；返回给客户端的 id 和按 rid abort 时去掉后缀。单 worker 行为不变，同一 worker 内的重复 rid 仍返回 400。
- 验证：
  - 4 个 CPU 单测，其中核心用例在 main 上失败。
  - RTX 4090 端到端：main 上流式 4/40、非流式 3/40 对串内容；修复后两种模式都是 0，abort 16/16（结果见 `../../scratch/rid-collision-e2e/results-fix/summary.md`，花费 $0.80）。
- PR 文案：[`./pr-body.md`](./pr-body.md)。
- 查重：开放 PR 中没有修这个问题的；#38850（scripted-runtime）会匹配 "Duplicate request ID detected: {rid}" 这条报错文本，修复后文本不变，兼容。

## 下一步

1. 关注 GHSA-cqmm-76j9-g78h 的回复（维护者可能调整严重度，或拉私有 fork 协作修复）。
2. 维护者确认后，再决定是否由我们提交修复（建议方案：在 TokenizerManager 入口唯一化 rid）；修复应在 advisory 的私有 fork 里做，不开公开 PR。

## 风险与边界

- 提交是对外发布行为，由用户本人操作；在维护者回应之前，不开公开 issue 或 PR，也不在公开渠道讨论复现方式。
- S-2（abort 前缀匹配）不放进这份报告：它只影响可用性，且上游已有三个公开的开放 PR（#41481、#41502、#43476）。
- 草稿中的所有文件和行号描述以 main `2be81e0ddc` 为准。
