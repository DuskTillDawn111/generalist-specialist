# GSDeploy Python 包

当前论文主算法在同一个包内：

```text
algorithms/
  gs_kgs/       Stage I：部署优化；从 optimizer.py 和 search.py 开始
  gs_pgs/       Stage II：请求调度；从 policy.py 开始
  discrete.py   历史规划接口
  continuous.py 历史路由搜索接口
  refinement.py 历史细化接口
official/
  __main__.py   统一命令入口
  configs/      两阶段正式配置
  reproduction/ 400/800/1600 请求的原始配置、场景与环境说明
  provenance/   原源码快照、迁移映射、历史选择清单
```

快速查看：`python -m gsdeploy.official info`。

[复现指南](official/README.md) · [GS-KGS 核心代码](algorithms/gs_kgs/README.md) · [GS-PGS 核心代码](algorithms/gs_pgs/README.md)

`backends/`、`runtime/`、`profiling/` 等提供模型执行、测量及历史公共 API；保留其既有接口。
