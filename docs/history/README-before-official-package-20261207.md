# GSDeploy

## 当前正式算法（2026-12-07）

**GSDeploy** 是整体框架。Stage I 使用 **GS-KGS（Generalist–Specialist Knapsack-Guided Search）**，
Stage II 使用 **GS-PGS（Generalist–Specialist Path-Guided Scheduling）**。

| 阶段 | 正式选择 | 配置 | 入口 |
| --- | --- | --- | --- |
| Stage I：部署优化 | 400/800/1600 请求正式对比使用的封存 GS-KGS；`structure_exploration=True, diversity=False` | [stage1-optimizer-current.json](../../configs/stage1-optimizer-current.json) | `scripts/run_gs_kgs_current.py` |
| Stage II：动态请求调度 | 36 组 GPU 实验中 Ours 实际使用的 Path10-FastView | [dynamic-scheduler-current.json](../../configs/dynamic-scheduler-current.json) | `scripts/run_gs_pgs_current.py` |

以下命令只读配置、源码和封存 SHA，不执行搜索、预测或 GPU 服务：

```bash
python scripts/run_gsdeploy_current.py --show-config
python scripts/run_gsdeploy_current.py --verify
python scripts/run_gsdeploy_current.py --verify-history
```

Stage I 预算为 256 次完整评价（含 16 次初始化），使用冻结 v6、32 GiB 组件显存和统一总能量效用：
`U=(N/42778)*P-1.60*(N/42778)*D-0.05*energy_j/7466888.7-0.06*component_memory_mib/32768`。
Stage II 使用四轮轻量日历和固定 0.1 过程权重；GPU 封存条件为 15 分钟、60 个内部检查点、间隔 15 秒。

**实验归属：** 400/800/1600 请求的部署优化对比验证 GS-KGS。36 组 GPU 服务共含六种方法，
其中 Ours 为六次；它们使用历史 Full WorkPrior 得到的两套固定部署，Ours 动态调度使用最终 GS-PGS。
该 GPU 批次没有重新执行 Stage I，不能将其写为最新 GS-KGS→GS-PGS 两阶段的完整重跑。

完整调用链、Algorithm 1 核对和源码 SHA 见[当前算法说明](../../docs/official-algorithms-20261207.zh.md)；
命令、作业格式及历史校验方式见[复现说明](../../docs/official-algorithms-reproduction-20261207.zh.md)。
本次只更新选择、入口与文档，没有执行新实验。

历史 Full WorkPrior、原 **GS-PGS / Physics-Guided Search**、C³R-MPC、BO/MADS、MILP/DFS 等实现保留原名与封存身份。
`scripts/run_gs_pgs.py` 是历史 Stage I 搜索入口；当前 Stage II 使用带 `_current` 的新入口，二者不要混用。
旧 `configs/optimizer-current.json`、`configs/formal-deployment-current.json` 仍是历史兼容依赖；
当前框架以 `configs/gsdeploy-current.json` 及上述两个阶段指针为准。

## 历史实现与研究记录导航

以下按原研究版本保留；其中的默认入口、效用与算法选择适用于对应历史版本，当前选择以上节为准。

## 历史正式部署实验配置（2026-12-02）

正式默认权重已更新为 **(1.00, 1.60, 0.05, 0.06)**，显存归一化分母与完整部署硬上限均为 **32G**。
该历史版本使用 `scripts/run_formal_deployment.py`，配置指针为 `configs/formal-deployment-current.json`。
执行 `python scripts/run_formal_deployment.py --show-config` 可查看生效配置，无需运行实验。
详细公式和调用方式见 [正式配置说明](../../experiments/formal-deployment-20261202/README.md)。历史封存结果及入口保留原值。

单 GPU 上通用模型与专用模型的联合部署和请求路由系统。输入模型画像、任务流量与显存预算，输出模型/副本部署及路由，并使用同一套运行时记录和评估请求。

2026-11-27 正式数据版本：OCR启用32页修正版；语种识别保留原四语种48条，八语种和24语种实验仅留档。新数据、评分、模型画像及优化配置统一读取[当前数据版本入口](../../configs/current_dataset_revision.json)，确认记录见[正式启用记录](../../configs/current_dataset_activation_20261127.json)，调用方式见[OCR修正说明](../../docs/ocr_reference_correction_20261127.zh.md)。历史结果保留原答案版本。

2026-11-11 模型池重选规则：三个通用与 Whisper 固定，其余专用必须原生只支持单一任务，并在对应任务上精度、能耗严格高于全部三个通用，平均响应时延严格低于全部三个通用。当前尚无完整达标组合，见[当前配置](../../configs/model_pool_single_task_20261111.json)和[筛选实测报告](../../artifacts/model-pool-single-task-20261111/REPORT.zh.md)。

```text
configs → DeploymentSystem → optimizer + predictor → plan
                              ↓
samples + workers → runtime → request records → evaluation
```

## 历史效用口径（2026-11-03）

正式研究入口已切到 `six_term_reference_v2`：Q 使用冻结质量跨度，T 使用 deadline 有效吞吐损失，L/P 共用参考路径实测 e2e 的 2 倍，M 使用原始 owned 峰值/预算，E 使用完整启动至排空 GPU 能量/基准能量。六项仍各 `1/6`。

真实四任务配置为 [`configs/system_reference_v2_20261103.json`](../../configs/system_reference_v2_20261103.json)。独立延迟与完整基准能量尚待测量，当前返回 `NORMALIZATION_REFERENCES_PENDING`，不生成新排名。完整软件路径可用合成 CPU 样例验证：

```bash
python -m gsdeploy plan --config configs/paper_fifo_reference_v2_cpu_fixture.json
python -m gsdeploy.reference_freeze --config configs/system_reference_v2_20261103.json
```

六项来源、切换边界和参考冻结流程见[正式切换记录](../../docs/utility_normalization_switch_20261103.md)。历史配置与结果保留原版本身份。

## 历史公共包与 mock 示例

Python 3.10+，CPU 规划使用 NumPy 和 SciPy/HiGHS：

```bash
python -m pip install -e .
gsdeploy plan --config configs/demo.json --output artifacts/plan.json
gsdeploy predict --config configs/demo.json --plan artifacts/plan.json
gsdeploy run --config configs/demo.json --plan artifacts/plan.json \
  --samples examples/demo_samples.jsonl --duration 1 --warmup 0 \
  --output artifacts/run.json
gsdeploy evaluate --run artifacts/run.json
```

未安装命令行入口时，可将 `gsdeploy` 替换为 `python -m gsdeploy`。输出文件不覆盖已有实验记录；重新执行时使用新目录。

示例的 `mock` 后端使用真实进程通信和测量流程，但不加载模型、不使用 GPU，也不产生模型质量或真机性能证据。正式效用 `U` 保持为空，另给出诊断算术值。

## 项目结构

```text
gsdeploy/       可安装的核心包；含 backends、runtime、profiling、forecasting
configs/        模型池、研究协议、worker 配置与依赖锁
examples/       CPU mock 最小运行输入
experiments/    调用公开 API 的实验入口
scripts/        输入准备、校准、搜索、报告及测试入口
tools/          按日期和课题保留的研究实现与复核工具
tests/          可移植回归测试与需要本地证据的研究测试
docs/           架构、协议、研究记录与源码快照
artifacts/      本地实验产物（不进入 Git）
```

算法分类、可复用出图接口和命名约定见[代码整理导航](../../docs/code_organization.zh.md)。
目录职责与 Git 边界见[项目维护说明](../../docs/project_structure.md)；
[文档导航](../../docs/README.md)汇总研究入口与完整索引。
脚本、配置、研究工具和测试分别见各目录的 README。

核心包不导入编号实验目录，不从历史 `results/` 动态加载实现，也不依赖固定研究服务器路径。新增算法与功能在 `gsdeploy/` 中开发；实验调用公开接口。

J3O/USHER 适配算法与阶段共驻/FIFO 主搜索接线见[实现与小范围验证](../../docs/paper_mechanism_integration_20261102.md)。
进一步的数据转换、共享 FIFO 界、映射缓存、结构化部署搜索和资源配置选择见[CPU 阶段交付](../../docs/paper_structured_completion_20261103.md)。
`configs/paper_fifo_cpu_fixture.json` 提供可手算的纯 CPU 样例；其有限域结果不是 GPU 精度或收益证据。

## 资源控制研究：CPU 准备

逐 worker 资源配置、整请求并发准入及六项等权实验包已接入当前 v2 入口。
下列命令仅做 CPU 校验，不启动 GPU、MPS 或模型：

```bash
python -m gsdeploy resource-study prepare \
  --design configs/resource_spillover_study_reference_v2_20261103.json \
  --output artifacts/resource-control-reference-v2/experiment-packet.json
python -m gsdeploy resource-study validate \
  --packet artifacts/resource-control-reference-v2/experiment-packet.json
```

整请求准入已可用 CPU mock 验证；MPS 上限目前准备启动环境，静态 SM／Green Contexts
目前校验配置声明，均不代表已经验证硬件分区。新资源域的预测、原生运行与最优证书
仍待重新验证，详见[CPU 实现及接续说明](../../docs/resource_control_cpu_implementation_20261024.md)。

2026-10-27 已接入[全过程到达与执行段预测器](../../docs/full_horizon_predictor_20261027.md)：
完整未来负载情景、阶段／kernel 序列重叠、整请求 FIFO 准入仿真及六项效用评分。
入口为 `python -m gsdeploy.forecasting {forecast,fit,assess}`，只执行 CPU 计算。
真实共驻画像、联合 batch／权重合并后端及 GPU 准确率验证仍待完成。

## 历史四任务实验

当前研究范围为**上下文问答、图像分类、整页 OCR、ASR**。LID、VQA 已退出本轮实验。
七模型及其 16 条任务路径已冻结，配置池采用七模型全池与纯通、纯专结构控制。
质量、吞吐、平均时延、P95、显存、能耗进入六项效用，各占 1/6；取消绝对精度准入。

[`configs/study.json`](../../configs/study.json) 固定四任务、紧凑模型候选及不可变版本。
它是候选筛选协议，不是已有准入证据的运行 catalog。准备入口校验已有输入的任务、
数据版本及哈希，只冻结四任务清单，不加载 GPU，也不把未知指标补成旧画像：

```bash
python -m gsdeploy.profiling.study --config configs/study.json \
  --source EXISTING_CALIBRATION_DIRECTORY --output NEW_STUDY_DIRECTORY
```

本次静态部署研究使用 160 个唯一输入：QA 32、图像 64、OCR 32、ASR 32。
已记录 61 个成功副本画像和 6 个失败条件；缺测任务×副本状态仍为未知。
H600 校准与 H1800 独立确认分开，实际质量重评 worker 输出，能耗测量整张 GPU。
当前 GPU 串行校准与来源绑定见[GPU 推进记录](../../docs/static_joint_gpu_progress_20261022.md)。
早期候选筛选、输入准备和适配历史保存在[四任务协议](../../docs/compact_protocol.md)、
[CPU 准备记录](../../docs/cpu_preparation.md)及[GPU 实验记录](../../docs/gpu_experiments.md)。

## 规划与路由

默认联合 MILP 同时选择模型、副本数和任务分流，无须预先固定部署。K=1 为单路径，K>=2 使用分母 1..K 的嵌套分流网格。MILP 以有效成本下界选择候选，统一预测器计算完整效用并反馈；不会把服务时间代理最优当作完整效用最优。搜索、预测与运行共用请求轨迹和路由器，保留质量、实测副本域、显存及 `rho<=0.8` 约束。时间、迭代或列预算耗尽明确报告当前方案和界；有限域最优不代表真机或连续路由最优。

K>=2 默认补充由容量 MILP 求出的可行流量见证，具体点保存到计划；`--no-capacity-witness` 选择纯网格域。新研究 MILP/DFS 使用相同的分母 1..K 路由域与可选见证，首轮均关闭见证。DFS 支持独立完整枚举或有效界剪枝、六项评分及未知证据。共驻画像可通过 `performance_mode=profiled` 按完整部署和路由接入；缺画像保持未知。详见[同域 DFS 与 CPU 基准](../../docs/static_joint_dfs_benchmark_report_20261021.md)。

```bash
gsdeploy plan --config configs/low18.json --output artifacts/low18.json
gsdeploy plan --config configs/static_replicas.json --output artifacts/static-replicas.json
gsdeploy plan --config configs/asr32b.json --output artifacts/asr.json
python experiments/candidate_pool.py --config configs/holdout.json \
  --output artifacts/pool-comparison.json
```

`configs/catalogs/a.json`、`b.json`、`c.json` 保存三个历史嵌套候选池的单副本冻结参数。`c_replicas.json` 接入同模型已有双/三副本实测参数；`static_replicas.json` 的负载已缩减为四任务，但仍使用旧任务画像，仅作软件与历史基线对照，不能当成新问答/整页 OCR 的小模型池结果。代表任务容量转移仍是规划代理。K=1 的结果只覆盖声明的预测器和有限域，不代表任意连续路由或真实 GPU 上的全局最优。

## Python API

当前研究目标为[激活感知 BO–MADS 双层连续优化](../../docs/activation_bilevel_implementation_20261104.md)：外层 BO/网格局部轮询搜索连续路由及激活组合，内层共享候选池与按需 MILP 搜索部署和副本。`ActivationAwareBilevelOptimizer` 与单次求解/对照脚本已提供，旧 Joint MILP、DE 与 C1-Lite 保留基线。当前验证为 CPU 软件证据，真实预测和收益待 GPU 实验。
见[接口与复现](../../docs/continuous_routing_usage.md)、[Phase 1 结果](../../docs/continuous_routing_phase1.md)及[内层改进与消融](../../docs/continuous_routing_inner_improvement.md)。可选 `inner="bounded"` 默认启用安全界，热启动默认关闭。[已验证回放界与不可变缓存](../../docs/continuous_routing_validated_improvement.md)新增 `inner="milp_bounds"` 和私有 session 的真实数据校准回放消融；端到端仍落后旧 DFS/Joint，不替换旧默认规划器或宣称真实 GPU 收益。

[Joint 扩展性与连续精修](../../docs/joint_scalability_and_refinement.md)记录 K1–16、合法副本域与固定部署精修的236次实验。新增显式 `JointMILPContinuousRefinement`，可选DE、独立局部精修及部署邻域；当前未观察到高于Joint初始解的效用，原默认优化器保持不变。

[G/S 路由收益诊断](../../docs/routing_benefit_diagnosis.md)进一步发现合法固定Text部署中的非网格内部收益；新增驻留成本和轨迹敏感性使其仍未超过原Joint赢家。包含16条曲线、逐请求FIFO核验、完整数据及复现脚本，未更改主优化器或预测器。

[多候选部署与连续精修](../../docs/multi_candidate_continuous_refinement.md)完成独立候选生成、k=1/3/5/8和两种选择策略的同预算对照。观察到靠后部署升至第二名，但没有超过原Joint第一名；多候选增加成本。本轮未扩展部署邻域，提供51次有效运行、原始数据、对比图及显式API，原默认流程保留。

[候选安全筛选与自适应预算](../../docs/adaptive_candidate_refinement.md)新增覆盖固定部署整个连续路由域的乐观效用界，以及独立 `AdaptiveCandidateRefinementOptimizer`。区分安全删除、经验性暂停与预算中止，并提供同预测、同时间及同外层预算的消融；原Joint/DFS/DE、目标与预测器保留。

[优化难度诊断](../../docs/gsdeploy_optimization_difficulty_diagnosis.md)以完整小域枚举和逐轮Master证据解释一次预测认证；[路由与负载干扰审计](../../docs/route_load_interference_audit.md)区分共享FIFO变化与尚未实现的动态执行干扰。提供独立诊断、原始数据、覆盖表与九类图表，不改变原优化器。

```python
from gsdeploy import DeploymentSystem, SystemConfig

system = DeploymentSystem(SystemConfig.load("configs/low18.json"))
plan = system.plan()
winner = plan["winner"]
prediction = system.predict(winner["deployment"], winner["routing"])
```

原生 Qwen、Phi、MiniCPM、Whisper、分类器和 PARSeq 适配器在 `gsdeploy/backends/`，模型依赖及检查点由独立环境配置。见[原生后端与执行](../../docs/runtime.md)。

`experiments/native_acceptance.py` 按显式提供的 `--config` 中的已准入路径验收，默认只准备计划和预检报告。原生运行自动检查 GPU，正式效用还需通过检查点和质量记录核验；未提供证据时保留诊断结果。准备中的 `study.json` 不能传给运行接口冒充已准入配置。

新研究使用 `six_term_quality_v1`，T/L/P/M/E/Q 各 1/6，质量进入效用并移除绝对精度门槛。历史 `configs/static_replicas.json` 保留五项语义，demo 能耗为 synthetic fixture。缺质量或整方案能耗时完整 U 为空，不补零、不重新分配权重。见[效用规范](../../docs/utility_specification.md)。

2026-10-21 的七模型、四任务真实画像已冻结在 `artifacts/static-study-v6-20261021/inputs/`。
2026-10-22 已完成 GPU 校准、七模型联合搜索和 15/15 条独立确认。
选中方案为 MiniCPM-o、图像专用、OCR 专用各一副本；三个确认种子中均高于四个已测竞争方案。
最优证书覆盖冻结预测器及 K8 离散域；实测只覆盖预声明候选，三种子不支持显著性结论。
完整方法、实测表及限制见[研究说明](../../docs/static_study_methods_and_results_20261022.md)，
带来源凭据的最终汇总见[最终报告](../../artifacts/static-study-gpu-20261022/study-summary-final-v1/report.zh.md)。
当前运行与命令见[静态工作流](../../docs/static_study_workflow_v6.md)；
此前的 CPU 阶段记录见[CPU 工作流交付](../../docs/static_joint_cpu_delivery_20261021.md)。

计划保存时长、种子与到达过程。运行默认继承，显式改变时重新预测并标明原最优结论不再适用。可通过 `plan --solver milp --duration 120 --seed 42 --route-grid 4 --milp-seconds 30 --milp-iterations 1000 --search-policy nominal` 冻结搜索条件。`robust` 则比较同一请求轨迹的 1/1.25/2 倍服务时间。

## 验证与历史

```bash
python scripts/run_cpu_tests.py
```

该入口与 CI 一致，只需基础 Python 依赖和仓库内的 fixture。
需要本地实验产物、额外环境或硬件的研究测试另见[测试说明](../../tests/README.md)。

CPU 测试验证独立完整枚举一致性、请求守恒、任务顺序、网格嵌套、剪枝、预算状态、能耗缺失规则与真实 mock 子进程。历史输入继续验证合法性；旧分数保留为历史记录，修复后不再复现旧到达流错误。历史实现不会进入运行时依赖。原阶段目录、旧 V3 等基线和精选材料完整保留在 [archive/research-history](https://github.com/DuskTillDawn111/generalist-specialist/tree/archive/research-history)。原研究工作区的权重、数据和原始观测保持原样。

[系统架构](../../docs/architecture.md) · [迁移与版本边界](../../docs/history.md) · [源码来源](../../docs/source_provenance.json)
