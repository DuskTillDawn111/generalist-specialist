# 代码分类、算法命名与出图接口

> 正式主算法已整理至 `gsdeploy/algorithms/gs_kgs/` 和 `gsdeploy/algorithms/gs_pgs/`；统一入口为 `python -m gsdeploy.official`。复现说明：`gsdeploy/official/README.md`。本文下面的 dated 源码路径保留作历史来源对照，当前源码逐文件迁移关系见 `gsdeploy/official/provenance/source-map.json`。

## 当前正式选择（2026-12-07）

GSDeploy 是框架；GS-KGS（Generalist–Specialist Knapsack-Guided Search）是 Stage I；
GS-PGS（Generalist–Specialist Path-Guided Scheduling）是 Stage II，对应 Path10-FastView。
正式入口分别为 `scripts/run_gs_kgs_current.py`、`scripts/run_gs_pgs_current.py`，总入口为
`scripts/run_gsdeploy_current.py`。它们直接委托已封存的实验实现，不迁移或重写算法。
调用链、证据归属及完整 SHA 见[当前算法说明](official-algorithms-20261207.zh.md)。

下表为历史公共包分类；其中 BO/MADS、MILP/DFS 等名称不代表当前正式选择。

公共算法从 `gsdeploy.algorithms` 的分类模块导入；共享出图逻辑放在
`gsdeploy.plotting`；`scripts` 负责参数解析，`experiments` 负责实验编排。
研究目录保留当次版本和证据绑定，公共包不反向导入 `tools`。

## 算法入口与名称

| 分类 | 推荐导入 | 实际实现与用途 |
| --- | --- | --- |
| 离散部署／路由 | `gsdeploy.algorithms.discrete.DepthFirstGridOptimizer` | `gsdeploy.optimizer.UtilityOptimizer`；有限网格 DFS 与安全界剪枝 |
| 离散部署／路由 | `gsdeploy.algorithms.discrete.JointMilpOptimizer` | `gsdeploy.milp`；联合 MILP 与完整预测反馈 |
| 连续路由 | `gsdeploy.algorithms.continuous.DERoutingOptimizer` | `gsdeploy.continuous.de_optimizer`；差分进化 |
| 双层优化 | `gsdeploy.algorithms.continuous.ActivationAwareBilevelOptimizer` | `gsdeploy.continuous.activation_bilevel`；激活感知 BO/MADS 与渐进部署搜索 |
| 双层预算调度 | `gsdeploy.algorithms.continuous.BudgetScheduledBilevelOptimizer` | `gsdeploy.continuous.budget_scheduled_bilevel` |
| 候选池双层搜索 | `gsdeploy.algorithms.continuous.C1LiteOptimizer` | `gsdeploy.continuous.c1_lite` |
| 固定路由内层 | `gsdeploy.algorithms.continuous.FixedRouting{Enumeration,Milp,Bounded}Optimizer` | `gsdeploy.continuous.fixed_routing_*`；枚举、MILP 与界剪枝 |
| 结构化部署搜索 | `gsdeploy.algorithms.continuous.PaperStructuredOptimizer` | `gsdeploy.continuous.paper_structured` |
| 固定部署精修 | `gsdeploy.algorithms.refinement.JointMILPContinuousRefinement` | Joint MILP 初始解与连续路由精修 |
| 多候选部署精修 | `gsdeploy.algorithms.refinement.MultiCandidateContinuousRefinement` | 独立部署候选选择与共享预算的连续精修 |
| 候选选择与预算 | `gsdeploy.algorithms.refinement.AdaptiveCandidateRefinementOptimizer` | 候选安全界与自适应精修预算 |

分类模块直接导出已有类，保持构造参数、返回结构及原有导入兼容。
`DepthFirstGridOptimizer` 是 `UtilityOptimizer` 的描述性别名，类对象相同。
`FixedRouting{Enumeration,Milp,Bounded}Optimizer` 在表中表示三个独立类。
各算法使用已有的不同问题／预算接口，分类入口不隐式转换它们。

```python
from gsdeploy.algorithms.discrete import DepthFirstGridOptimizer, JointMilpOptimizer
from gsdeploy.algorithms.continuous import ActivationAwareBilevelOptimizer, Budget
from gsdeploy.algorithms.refinement import JointMILPContinuousRefinement
```

普通规划继续使用 `DeploymentSystem(config).plan()`；默认求解器和实验数值口径保持原配置。
旧的 `gsdeploy.continuous` 与 `gsdeploy.milp` 导入也继续可用。

## 出图模块

安装可选依赖：`python -m pip install -e '.[research-plots]'`。

| 内容 | 可复用接口 | 原命令入口 |
| --- | --- | --- |
| CPU 连续路由实验、收敛与内层成本 | `gsdeploy.plotting.continuous.render(source, output, inner=None, dimensions=None)` | `python scripts/plot_continuous_routing.py --help` |
| 独立确认、六项成本与部署路由 | `gsdeploy.plotting.confirmation.plot(report, output, *, allow_incomplete=False, cpu_fixture=False)` | `python scripts/plot_static_confirmation.py --help` |
| 校准观测、效用与时延分解 | `gsdeploy.plotting.observations.plot(report, output)` | `python scripts/plot_static_observations.py --help` |
| 独立确认收据校验 | `gsdeploy.plotting.confirmation.verify_report(report, *, allow_incomplete=False)` | 仅校验，可直接从 Python 调用 |

`common.plot_context()` 封装字体、坐标轴、矢量字体导出和图窗清理；退出时恢复调用方样式，
出错时也关闭本次新增的图窗。库函数保留调用方的 Matplotlib backend，命令行入口默认使用 Agg。
`common.save_figure()` 集中导出配置并在写入前检查已有文件。
确认与观测仍导出 PNG/SVG/PDF，连续路由保留原来的 PNG 文件名和格式。
所有入口要求新输出目录；报告校验、缺失数据标记和 CPU fixture 标记继续生效。
确认和观测的 manifest 记录出图模块及公共样式模块的 SHA256。

```python
from gsdeploy.plotting.confirmation import plot, verify_report

report, packet = verify_report("/absolute/path/report.json")
plot("/absolute/path/report.json", "/absolute/path/new-figures")
```

## 当前研究代码导航

| 主题 | 算法／预测 | 原生采集与工作流 | 分析与出图 |
| --- | --- | --- | --- |
| PWAS 完整实验 | `tools/pwas_full_20261112/`，见其 README | 同目录的执行与队列入口，见原协议 | 同目录分析模块与 `tools/pwas_paper_figures_20261113.py` |
| 新模型池 PWAS | `tools/pwas_newpool_20261115/methods.py` | 对应新模型池研究工作流 | `tools/pwas_newpool_document_analysis_20261115.py` |
| 任务多样性 MMS | `tools/task_diversity_mms_20261117/methods.py`、`predictor.py` | 同目录 calibration、native、temporal 模块 | 依对应课题脚本与报告 |
| G/S 结构与选择性执行 | `tools/gs_selective_20261117/analysis.py`、`prepare.py` | `native.py`、`confirmation.py`、`supervise.py` | `report.py`、`figures.py`、`b_figures.py` |
| 任务扩展机制与独立确认 | `tools/task_diversity_mechanism_20261118/confirmation_search.py`、`pair_predictor.py` | `study.py`、`confirmation_native.py`、`confirmation_workflow*.py` | `review.py`、`confirmation_report.py`、`pilot_figure.py`、`confirmation_figure_v1.py` |

这些是研究源码位置导航；具体运行条件和版本选择见各协议。
带日期的实现、源码快照及既有图表继续保留原路径。整理后的新代码要在新实验中重新生成源码清单，
历史收据继续按原冻结快照验证，不能将当前源码冒充原冻结版本。

## 后续命名与职责

- 公共模块使用 `snake_case`，类使用描述性的 `PascalCase`，算法类以 `Optimizer` 或 `Search` 结尾。
- 名称表达方法和对象，例如 `fixed_routing_milp`、`activation_bilevel`、`plot_confirmation`；
  新公共模块不使用日期或 `final`、`new`、`v2` 来表达职责。日期和版本放入实验配置与运行目录。
- 操作入口按动词命名：`prepare_` 准备输入、`fit_` 拟合、`solve_` 搜索、`run_` 执行、
  `audit_` 核验、`report_` 汇总、`plot_` 出图。一个入口承担一个主要阶段。
- 算法处理问题、预算与求解结果；实验编排提供配置、路径和种子；出图消费已有结果。
  新算法实现可以按分类放入 `gsdeploy/algorithms/`，原实现保留在原模块供已有实验引用。
- 输出统一进入 `artifacts/<topic>/<run-id>/`，图表位于该运行的 `figures/`；
  原始数据、汇总数据、图表及 manifest 分文件保存。

## 验证

```bash
python scripts/run_cpu_tests.py
MPLBACKEND=Agg python -m unittest tests.test_plotting tests.test_plot_static_confirmation -q
```

第一条为基础 CPU 回归，第二条需可选出图依赖，使用临时 fixture，验证收据拒绝、
缺失数据标记、三格式导出、公共样式隔离、异常图窗清理及原输出保护。
