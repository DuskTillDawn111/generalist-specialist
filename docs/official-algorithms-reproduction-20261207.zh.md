# GSDeploy 正式算法复现

完整的代码、配置、输入、环境检查、运行命令和复现包导出集中在 [gsdeploy/official/README.md](../gsdeploy/official/README.md)。

```bash
python -m gsdeploy.official info
python -m gsdeploy.official verify
```

部署核心：`gsdeploy/algorithms/gs_kgs/optimizer.py`、`search.py`、`knapsack.py`。
调度核心：`gsdeploy/algorithms/gs_pgs/policy.py`、`calendar.py`、`objective.py`。

旧版 `_current.py --show-config/--verify/--job` 命令仍兼容，转交同一正式包。
原本次整理前的说明保存在 [历史文档快照](../gsdeploy/official/provenance/previous/docs/official-algorithms-reproduction-20261207.zh.md)。
