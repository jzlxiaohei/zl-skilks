# Eval Skills

用于设计和审阅 AI Agent / LLM 评测体系的通用方法 Skill。

- [`agent-eval-design`](./agent-eval-design/SKILL.md)：通用 Agent 评测设计底座（结果状态判分、确定性优先与裁判校准、`pass^k` 一致性、强对照组、负向与红队边界、防污染沙箱、Trace 归因及项目特化指南）。

具体项目需要评测 Skill 时，在 `skills/<project>/` 下基于 `agent-eval-design` 做薄层特化，只补充项目专属的冻结环境、终态判分器、领域陷阱和 CI 门禁。
