# 脚本入口

当前正式两阶段统一使用 **`python -m gsdeploy.official`**，完整参数、输入和复现步骤见[复现指南](../gsdeploy/official/README.md)。

```bash
python -m gsdeploy.official info
python -m gsdeploy.official verify
python -m gsdeploy.official deploy --help
python -m gsdeploy.official schedule --help
```

三个已公开的脚本保留兼容，转交同一正式包：

| 脚本 | 阶段 |
| --- | --- |
| `run_gsdeploy_current.py` | 框架检查或分派单阶段作业 |
| `run_gs_kgs_current.py` | Stage I GS-KGS |
| `run_gs_pgs_current.py` | Stage II GS-PGS / Path10-FastView |

支持原有 `--show-config`、`--verify`、`--verify-history` 及显式作业参数。

`run_gs_pgs.py` 是历史 Physics-Guided Search **部署**入口；`run_gs_kgs.py` 是历史候选入口。其他采集、测量、绘图与实验脚本仍按原协议使用，见[整理前脚本导航](../gsdeploy/official/provenance/previous/scripts/README.md)。
