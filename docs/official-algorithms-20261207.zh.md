# GSDeploy 当前正式算法（2026-12-07）

> 正式主算法已整理至 `gsdeploy/algorithms/gs_kgs/` 和 `gsdeploy/algorithms/gs_pgs/`；统一入口为 `python -m gsdeploy.official`。复现说明：`gsdeploy/official/README.md`。本文下面的 dated 源码路径保留作历史来源对照，当前源码逐文件迁移关系见 `gsdeploy/official/provenance/source-map.json`。

用户于 2026-12-07（Asia/Shanghai）正式选择以下两个已完成实验的实现。本次为选择及命名更新，算法代码和全部历史实验数据保持原字节。

| 层次 | 正式名称 | 英文全称 | 实现身份 |
| --- | --- | --- | --- |
| 框架 | GSDeploy | GSDeploy | 部署优化与请求调度整体框架 |
| Stage I | GS-KGS | Generalist–Specialist Knapsack-Guided Search | 后续通专背包构造＋结构探索；`structure_exploration=True, diversity=False` |
| Stage II | GS-PGS | Generalist–Specialist Path-Guided Scheduling | Path10-FastView；GPU 对比中的 Ours |

## Stage I：真实调用链与配置

`configs/stage1-optimizer-current.json` → `scripts/run_gs_kgs_current.py` →
`tools.official_algorithms_20261207.stage1.run` →
`tools.gs_kgs_candidate_20261203.runtime.run_kgs` →
`tools.gs_kgs_candidate_20261203.optimizer.optimize` →
`tools.gs_kgs_selection_diversity_20261203.optimize.optimize`。
选定包装固定 `structure_exploration=True, diversity=False`，不是额外 SD 多样性版本。

全局构造使用 `tools/gs_knapsack_global_search_20261203/global_search.py`：
`Construct.build()` 从空部署出发，按通用优先和专用优先两种顺序逐模型选择 0/1/2/3 副本，
以任务覆盖、共享容量缺口及显存筛选有限宽度的部分结构；`route_seeds()` 生成 replica、capacity、task_cost、shared_capacity 四类路由；`global_pool()` 用 WorkPrior 评分。
`tools/gs_kgs_selection_diversity_20261203/global_search.py:Construct` 在 `diversity=False` 时直接委托该原构造器。

`tools/gs_knapsack_global_search_20261203/local.py:Physics.generate()` 围绕三个不同部署结构的搜索中心，
构造 offload、consolidate、expand、exchange 和 route_transfer 候选。
`selection.py:choose()` 从第 21 次评价开始每四次保留一次新结构探索机会，优先尚未评价的全局新结构，再按原规则回退。

| 参数 | 封存值 |
| --- | --- |
| 完整评价预算 / 初始化 | 256 / 16；初始化计入预算 |
| 历史 | 空历史；已评价身份去重；每个计数评价真实调用完整 v6，无缓存命中填充 |
| 正常停止 | 达到 max_evaluations；原有显式候选生成失败仍保留为异常停止 |
| 全局刷新 | 初始化后每 32 次评价；前四次搜索保留原结构筛选 |
| 副本数 | 单模型 0～3，总数 ≤12 |
| 显存 | 组件实测成本之和 ≤32768 MiB，无额外板级 allowance |
| 背包 | 256 MiB 桶；同状态最多 3 路径；束宽 128；最终最多 64 个结构 |
| 联合候选池 | 全局最多 256；局部最多 256；合并最多 512 |
| 预测器 | v6，SHA256 `aeeb00a18e5f4d2011e255436d40ab9f74e5e0454271a4bd2ddcc2f869bbe7d4` |
| 效用 | `U=(N/42778)*P-1.60*(N/42778)*D-0.05*energy_j/7466888.7-0.06*memory_mib/32768` |

正式对比来源：
`experiments/gs-kgs-formal-comparison/`（400），
`experiments/gs-kgs-800-requests-20261205/`（800），
`experiments/gs-kgs-high-load-formal-comparison/`（1600）。
三档均比较 GS-KGS、Greedy、BOute、Clover、GS-KGS-Random；每档三个模型池、三个种子。
27 次 GS-KGS 均完成 256 次评价，实际评价记录含 2048 个 `global_knapsack` 候选。
GS-KGS-Random 将全局构造替换为随机可行结构采样，保留共同 WorkPrior、路由和局部机制。
400 档保留完整搜索恢复记录及遥测缺口；1600 档保留两次 BOute 部分失败（146、78 次评价），不补跑、不填充为 256。

## Stage II：真实 GPU 调用链与配置

`configs/dynamic-scheduler-current.json` → `scripts/run_gs_pgs_current.py` →
`tools.official_algorithms_20261207.stage2.run/policy` →
`gsdeploy_gpu_temporal_repeats_20261206/scripts/policies.py:Policy.select` 的 Ours 分支。

核心链：`RetainedLight` → `FastLight.calendar` → `FastAggregator`＋`Path10StateView` →
`path_objective.from_scores` → 模型族共享 RR → `Live.commit` → 原生 GPU worker。
依赖路径为 `gsdeploy_final_temporal_comparison/` 下的 retained_gs_aware、optimized_calendar、aggregation_implementations、state_view_implementation、implementation。
`RetainedLight` 的 `decide()` 继承原 `gsdeploy_gs_aware_scheduling/scripts/light.py:Light.decide()`。

先按固定路由构造 SWRR 参考计划。每次读取真实状态，只改变当前请求的模型族，后续请求保留原计划。
以四轮轻量日历计算各合法模型的终点效用与 60 个累计检查点均值，评分为
`0.9*(U_m-U_b)+0.1*(meanU_m-meanU_b)`。
原动作距最优不超过 `1e-10` 时保留；单一合法模型直接提交；近数值边界按原聚合复算。
选定后仅更新当前动作，并通过模型族 RR 进入 FIFO。
预测能量及在途剩余工作量用于决策；最终实验指标来自真实输出、墙钟响应和 NVML 积分。
没有调用 C³R-MPC 调度器，没有逐决策完整物理预测。历史 `c3r_*` 路径中的 RoutingState 复用不表示调用 C³R-MPC 算法。

GPU 封存配置：MAF1/MAF2，15 分钟（900000 ms），四轮日历，60 个内部检查点，每 15000 ms；报告每 60000 ms。
0.1 为固定过程权重，调度 CPU 3，worker CPU 5/7/9/11，单线程。
当前 native 入口固定使用这两套已准入部署与输入。它不自动将新 Stage I 输出接入 GPU；其他输入或部署须另行授权兼容适配。

## Algorithm 1 一致性

核对对象为 `figures/algorithm-pseudocode-gsdeploy-combined-20261206-v11/algorithm1-gsdeploy.tex`，原文件保持不变。

| 伪代码逻辑 | 实际实现 |
| --- | --- |
| Stage I 初始化与完整评价历史 | `initial.initialize`、`optimize.optimize`，16 次初始化计入 256 |
| Knapsack 刷新 | `Construct.build`、`global_pool`，每 32 次刷新 |
| 搜索中心、部署及路由编辑 | `common.centers`、`Physics.generate` |
| 新结构探索，WorkPrior 最小成本选择 | `selection.choose`；固定 S 开、SD 关 |
| 完整预测与 SelectBest | 原 Oracle、冻结 v6；返回已完整评价的最高效用合格解，无合格解为 NOT_FOUND |
| Stage II SWRR 初始计划 | `scripts/initial_plan.py:construct` |
| ObserveState、参照动作优先 | 原生 `Live.snapshot`、`Light.decide` |
| 只替换当前分配，保留后续计划 | `RetainedLight`、`FastLight.assignment` |
| 终点与 60 点均值，0.9/0.1 差值 | `FastAggregator`、`from_scores` |
| 改善阈值与 RR 入队 | `from_scores`、`Policy.select`、`Live.commit` |

两阶段的核心决策与 Algorithm 1 一致。伪代码是摘要，省略了前四次结构筛选、探索回退、有限候选生成失败、单模型捷径和数值边界复算，实际行为仍以封存源码为准。
其中 `Q_new` 按正文和 `selection.choose()` 的规则解释：探索槽先取全局新结构集合，若为空再取局部新结构集合；不是将二者无优先级地混合后取最小值。
正文 CPU 周期的 60 个一分钟检查点与 GPU 的 60 个 15 秒检查点属于不同窗口参数。

## 36 组 GPU 实验归属

36 = 两条负载 × 六种方法 × 三次重复，其中 Ours 为六次；30 次来自 repeats 批次，6 次为经兼容核验复用的 MAF2 第一次重复。
`gsdeploy_gpu_temporal_repeats_20261206/COMPLETION.json` 记录 `new_stage1=0`。
两套固定部署来自历史 Full WorkPrior，来源为
`experiments/formal_temporal_scheduling_comparison/stage_I/MAF1-540/result.json.gz` 的第 149 次评价和
`MAF2-540/result.json.gz` 的第 136 次评价，分别由
`experiments/formal_temporal_scheduling_lexicographic_full_20261203/DEPLOYMENT_FREEZE.json` 绑定。
部署字节与 GPU 使用的固定部署一致。Ours 的动态决策使用最终 GS-PGS / Path10-FastView。
因此部署对比证据与固定部署 GPU 调度证据分别归属，36 组不标为新 GS-KGS→GS-PGS 全链重跑。

## 历史身份及封存

- Full WorkPrior：历史完整部署搜索；保留其评分模块被后续算法复用的事实。
- 历史 GS-PGS：Generalist–Specialist Physics-Guided Search，历史 Stage I 名称；`scripts/run_gs_pgs.py` 不改名、不重定向。
- GS-KGS 的旧 candidate 状态和 GS-KGS-S / GS-KGS-SD 研发版本：保留原封存文字；2026-12-07 正式选定 S 开、SD 关的已验证实现。
- C³R-MPC：历史正式调度器；保留源码、旧配置、档案和结果，不作为当前动态选择。
- MILP/DFS、BO/MADS、其他研发版本及失败记录：保留对应历史身份。

新入口是选择/I/O 适配，不改原函数指令。已迁移的 current 文件与文档原字节保存在
`artifacts/official-algorithms-20261207/previous/`，映射与 SHA 在新 manifest 中。
历史校验明确读取绑定的旧快照，科学执行继续直接导入原封存源码；不把新 current 配置冒充旧字节。

## 核心源码 SHA256

| 源码 | SHA256 |
| --- | --- |
| `tools/gs_kgs_candidate_20261203/optimizer.py` | `e37bacee97209851f8510d5ccba36b125fcffddf49f81d14f8b9b5f148d9dfb9` |
| `tools/gs_kgs_selection_diversity_20261203/optimize.py` | `928695edb4032e35e86d26c58311799bb030898edf40fc0c5d0e0d6281669928` |
| `tools/gs_kgs_selection_diversity_20261203/selection.py` | `60afd6fc8e5d0ab6b092e83039686a1d83913dd12d43180358925c07bbf8baea` |
| `tools/gs_knapsack_global_search_20261203/global_search.py` | `a1e9e5f9586c140f842b8b8773989f4575e962c0a8298356712bc8c72fe4182c` |
| `tools/gs_knapsack_global_search_20261203/local.py` | `5a0774ed62df94f53f2bfd86edcd5aac083480d1877c103048c30ed5e4ab0e63` |
| `gsdeploy_gpu_temporal_repeats_20261206/scripts/policies.py` | `4c6202ff5ffa5fac4375589603d9d9187c1b051a0f3474f9fa4db427373c22fa` |
| `gsdeploy_gpu_temporal_repeats_20261206/scripts/run.py` | `7613c42270e3d7ff63f1bd0ecc4a7c676a1893fd27dcdd622b39d71e76cf78e1` |
| `gsdeploy_final_temporal_comparison/algorithms/retained_gs_aware/policy.py` | `eda2c11703c769e121b0395b3b93f651b3becca404b2c00c4d015997a0919c8e` |
| `gsdeploy_final_temporal_comparison/optimized_calendar/fast.py` | `efd75c2d9e7be56938ced59ddc3f117f72b2111eef00d7fc7653151dd0a43dd9` |
| `gsdeploy_final_temporal_comparison/aggregation_implementations/fast/aggregate.py` | `5c7e7a47f5506aa6f2b7d7fa036cac965cdd0b1f2b0cade60060e5c33593b623` |
| `gsdeploy_final_temporal_comparison/state_view_implementation/state_view.py` | `c316123f8ed4b2dd1c8f07909ddfea229c7856754f18e4b1fc9afce07109e006` |
| `gsdeploy_final_temporal_comparison/implementation/path_objective.py` | `cfba814516be8ee7d474f8e9395fb11d2c7ac20ec27853cbfe39dc1443c42432` |

完整新入口/文档绑定与历史证据锚点见 `artifacts/official-algorithms-20261207/manifest.json`。
核验命令及调用作业格式见 [复现说明](official-algorithms-reproduction-20261207.zh.md)。

## 用小餐馆理解

GS-KGS 是开门前摆厨房：空间有限，从空厨房开始，决定放多少个会做多种菜的厨师、多少个专做一种菜的厨师；先快速挑组合，再仔细检查有希望的方案。
GS-PGS 是开门后分订单：厨师已经固定，每来一张订单，看看队列，想一想交给谁会让整家店更好，明显更好才改原安排；其他订单的安排继续保留。
