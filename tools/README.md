# 历史研究工具

**当前正式主算法位于 [`gsdeploy/algorithms/`](../gsdeploy/algorithms/)，统一入口为 `python -m gsdeploy.official`。**

- [GS-KGS：部署优化](../gsdeploy/algorithms/gs_kgs/README.md)
- [GS-PGS：动态请求调度](../gsdeploy/algorithms/gs_pgs/README.md)
- [运行、环境与复现包](../gsdeploy/official/README.md)

本目录保留按课题和日期封存的原始实现、输入准备与复核工具，继续提供冻结预测器等依赖。迁移后的主算法保留原函数体；历史源码和实验凭据不改写。

| 历史目录 | 身份 |
| --- | --- |
| `gs_kgs_candidate_20261203/`、`gs_kgs_selection_diversity_20261203/`、`gs_knapsack_global_search_20261203/` | 最终 GS-KGS 的原始源码来源 |
| `workprior_full_sealed_20261203/` | 历史 Full WorkPrior / 旧 Stage I Physics-Guided Search |
| `unified_predictor_20261202/` | 继续使用的冻结 v6 预测器 |
| `official_algorithms_20261207/` | 整理前的选择适配层，保留作历史来源 |

更早的工具索引保存在[整理前导航快照](../gsdeploy/official/provenance/previous/tools/README.md)。
