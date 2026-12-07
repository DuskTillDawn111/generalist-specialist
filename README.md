# GSDeploy

单 GPU 上通用模型与专用模型的联合部署和动态请求调度。

- **GS-KGS**（Generalist–Specialist Knapsack-Guided Search）：Stage I，决定部署哪些模型、多少副本及初始路由。
- **GS-PGS**（Generalist–Specialist Path-Guided Scheduling）：Stage II，在固定部署上为每个新请求选择模型，对应 Path10-FastView。

## 主算法代码

```text
gsdeploy/
  algorithms/
    gs_kgs/
      optimizer.py       正式选择：structure_exploration=True, diversity=False
      search.py          部署搜索主循环
      knapsack.py        通专感知背包构造
      selection.py       结构探索
      local.py           副本与路由调整
      workprior.py       低成本物理评分
      oracle.py          冻结 v6 完整评价
    gs_pgs/
      policy.py          动态调度主入口 Policy.select / Ours
      retained.py        保留后续分配计划
      calendar.py        四轮 FIFO/干扰日历
      aggregation.py     60 检查点聚合
      objective.py       终点与过程效用联合选择
      state_view.py      实机状态只读视图
  official/
    configs/             正式配置
    reproduction/        400/800/1600 请求原始输入与环境记录
    provenance/          原源码快照、SHA 与迁移映射
```

[GS-KGS 代码说明](gsdeploy/algorithms/gs_kgs/README.md) · [GS-PGS 代码说明](gsdeploy/algorithms/gs_pgs/README.md) · **[复现指南](gsdeploy/official/README.md)**

## 快速核验

从项目根目录执行，检查过程不运行实验：

```bash
python -m gsdeploy.official info
python -m gsdeploy.official verify
python -m gsdeploy.official verify --history
```

实际运行使用冻结的 Python/NumPy/SciPy/BLAS 环境。复现指南给出 `doctor`、`deploy`、`schedule` 命令、输入、输出和文件系统复现包的用法。新包核对迁移前后的科学 AST，原科学封存与实验结果保留。

## 实验证据

最终部署优化对比为 400/800/1600 请求下的 GS-KGS。36 组 GPU 服务采用历史 Full WorkPrior 的固定部署，Ours 使用最终 GS-PGS 调度；Ours 为六次服务，该批次未重跑 Stage I。

## 历史实现与项目文档

历史 Full WorkPrior、旧 Stage I 的 GS-PGS / Physics-Guided Search、C³R-MPC 及研发版本留在原目录。旧命令 `scripts/run_gs_pgs.py` 属于历史部署搜索；当前正式两阶段统一使用 `python -m gsdeploy.official`。

[项目包导航](gsdeploy/README.md) · [文档导航](docs/README.md) · [历史研究与旧公共 API](docs/history/README-before-official-package-20261207.md) · [正式算法身份审计](docs/official-algorithms-20261207.zh.md)
