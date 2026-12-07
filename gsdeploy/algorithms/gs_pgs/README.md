# GS-PGS：动态请求调度

**Generalist–Specialist Path-Guided Scheduling**，对应正式 GPU 实验的 **Path10-FastView / Ours**。模型部署固定后，决定每个新请求交给哪个模型。

| 代码 | 职责 |
| --- | --- |
| `policy.py:Policy.select` | 调度总入口；正式分支为 `method='Ours'` |
| `initial_plan.py:construct` | 用 Static SWRR 构造初始模型分配计划 |
| `retained.py:RetainedLight` | 保留后续请求的计划，仅尝试改变当前请求 |
| `light.py:Light.decide` | 比较合法候选动作、生成候选日历 |
| `calendar.py:FastLight.calendar` | 四轮 FIFO/干扰日历估算 |
| `engine.py` | 从候选日历计算过程指标 |
| `aggregation.py:FastAggregator` | 聚合 60 个检查点；保留临界数值回退 |
| `objective.py:from_scores` | 按 `0.9 × 终点增益 + 0.1 × 过程平均增益` 选模型 |
| `state_view.py:Path10StateView` | 只读当前实机状态，避免复制整份公共状态 |

通俗地说：每来一个新请求，就看看“交给通用模型会怎样、交给专用模型会怎样”。它既看这次请求，也看会不会堵住后面的请求。后面的分工先保持原计划，用同一套估算比较眼前的选择，再把请求交给得分最好的模型；该模型的多个副本轮流接活。

四轮日历、0.1 过程权重、60 检查点和 `1e-10` 容差均保留。GPU 条件为 900000 ms 窗口，内部检查点间隔 15000 ms。

`Policy` 保留历史对比方法分支以便逐函数核对；正式工厂 `gsdeploy.official.stage2.policy` 固定选择 `Ours`。历史 C³R 模块仍提供部分冻结状态/物理依赖，当前决策入口为这里的 `Policy.select`。

运行与复现见 [`../../official/README.md`](../../official/README.md)。
