# Personal Skills & Tasks

个人工程工作台：统一维护可复用的 Agent Skills、项目调研和任务记录。项目源码仍保留在各自的外部仓库中。

跨 Agent 的项目级指令统一维护在 [`AGENTS.md`](./AGENTS.md)；`CLAUDE.md` 和 `GEMINI.md` 是指向它的兼容链接。

## 目录约定

- `skills/`：可重复执行的方法、流程和参考资料。
- `tasks/<project>/research/`：长期有效的项目知识。
- `tasks/<project>/active/`：正在推进的任务及其证据、PR 文案。
- `tasks/<project>/archive/`：已完成任务的复盘。
- `tasks/<project>/scratch/`：尚未验证、等待整理的临时记录。
- `repos/`：项目键到本地源码目录的映射；真实配置被 Git 忽略。
- `templates/`：新任务模板。

## 使用原则

> Skill 存方法，Research 存事实，Active 存状态，源码仓库存实现。

开始项目工作时，先阅读项目 `README.md`、`project.yaml` 和活跃任务的 `CURRENT.md`。

## 添加项目

1. 从 [`templates/project/project.yaml`](./templates/project/project.yaml) 创建 `tasks/<project>/project.yaml`，记录远端仓库和 `repo_key`。
2. 将源码 clone 到本机任意位置。
3. 从示例创建不提交到 Git 的本地映射：

```bash
cp repos/local.example.yaml repos/local.yaml
```

4. 在 `repos/local.yaml` 中填写 `repo_key` 对应的本机绝对路径。

这样 GitHub 上保存的是可移植的 Skill、任务、远端仓库信息和工作流；每台机器只维护自己的源码绑定。

## 安装 Skills

`skills/` 是唯一维护源。不同 Agent 按各自的发现目录安装。Cursor 示例：

```bash
ln -s "$PWD/skills/sglang/pr-submission" \
  "$HOME/.cursor/skills/sglang-pr-submission"
```

调研类 Skill 见 [`skills/research/README.md`](./skills/research/README.md)，评测类 Skill 见 [`skills/evals/README.md`](./skills/evals/README.md)。
