# GS-KGS：部署优化

**Generalist–Specialist Knapsack-Guided Search**。决定 GPU 上放哪些通用/专用模型、各放几个副本，以及每类请求的初始路由比例。

| 代码 | 职责 |
| --- | --- |
| `optimizer.py:optimize` | 正式算法：固定 `structure_exploration=True, diversity=False` |
| `search.py:optimize` | 256 次完整评价的搜索主循环 |
| `initialization.py:initialize` | 从空历史构造 16 个初始候选 |
| `knapsack.py:Construct.build` | 在 32 GiB 内，按任务覆盖与容量构造候选部署 |
| `global_search.py:Construct` | 正式版本的构造接线；关闭 diversity 时调用原背包构造 |
| `local.py:Physics.generate` | 增减/交换副本，修复并微调路由 |
| `selection.py:choose` | 定期优先探索尚未评价过的部署结构 |
| `workprior.py:score` | 低成本物理评分；只筛候选，不替代完整评价 |
| `oracle.py:Oracle.evaluate` | 调用冻结 v6 做完整评价，计算正式效用与可行性 |
| `runtime.py:run_kgs` | 单次运行、日志与计时 |

通俗地说：先按“书包能装多少、每种作业有没有人会做”选出一批模型组合，再尝试换一个模型、多放一个副本或调整分工。便宜的估算帮它挑下一次试谁，完整预测器负责认真打分；总共认真打分 256 次，返回满足条件的最好方案。

算法函数体、数字计算、候选顺序与历史封存实现保持一致；源码对应关系和 SHA 在 `gsdeploy/official/provenance/source-map.json`。

运行与复现见 [`../../official/README.md`](../../official/README.md)。
