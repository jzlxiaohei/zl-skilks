# SGLang PR #48629

- 状态：Merged
- PR：<https://github.com/sgl-project/sglang/pull/48629>
- Commit：`822e3e2dd1`
- 标题：`[Perf] models: use fused apply_qk_norm in Exaone, HunYuan-V3, AfMoE, and BailingMoE`

## 结果

消除 6 个模型在 `qkv.split` 后的隐式 reshape 显存拷贝，接入 `fused_inplace_qknorm` 并透传 `alt_stream`。

## 沉淀

- 提交流程已整理为 [`skills/sglang/pr-submission`](../../../../skills/sglang/pr-submission/SKILL.md)。
- 技术原理见 [`research/05-apply-qk-norm-fundamentals-tutorial.md`](../../research/05-apply-qk-norm-fundamentals-tutorial.md)。
