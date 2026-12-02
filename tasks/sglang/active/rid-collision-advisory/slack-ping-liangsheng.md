# Slack ping to Liangsheng Yin (draft, not sent)

Where: reply in the thread under the 07:29 message in #pull-requests (the one the BBuf Review Agent answered), with "Also send to #pull-requests" checked.
Mention: type @Liangsheng Yin and pick him from the popup, so the mention turns blue.
The text avoids apostrophes and backticks, which the Slack editor rewrites.

---

Hi @Liangsheng Yin, the review agent pointed me to the srt/managers owners, could you take a look at https://github.com/sgl-project/sglang/pull/52602 ?

With --tokenizer-worker-num > 1, the duplicate rid check only covers one worker, so the same client rid can be in flight on two workers and share the scheduler and detokenizer state. Since #47260 non-final rows route by the stored header, so one request can get the other request text. The PR makes each worker append its own rid suffix and strips it from meta_info id and abort, single worker unchanged.

On a 4090 with Qwen2.5-0.5B and 2 workers: 4/40 streaming and 3/40 non-streaming same-rid pairs mixed outputs on main, 0 with the fix, abort by client rid 16/16. Could you also add the run-ci label? Thanks!
