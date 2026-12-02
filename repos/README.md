# Local Repository Bindings

这里保存项目键到本地源码目录的映射。示例配置提交到 Git，包含真实绝对路径的配置不提交。

首次使用：

```bash
cp repos/local.example.yaml repos/local.yaml
```

编辑 `local.yaml`：

```yaml
schema_version: 1
repositories:
  sglang:
    path: /path/to/local/sglang
```

任务和项目配置只记录 `repo_key: sglang`。Agent 需要访问源码时，从 `repos/local.yaml` 解析实际路径；文件不存在或缺少对应键时再询问用户，不猜测目录布局。
