# 全部实验统一预测器：v6 封存版

2026-12-02（Asia/Shanghai），用户选定 v6 作为全部后续实验统一使用的预测器，并要求不再修改。版本号为 `gsdeploy-predictor-v6-sealed-20261202`，模型 SHA256 为：

```
aeeb00a18e5f4d2011e255436d40ab9f74e5e0454271a4bd2ddcc2f869bbe7d4
```

封存目录为 `artifacts/unified-predictor-v6-sealed-20261202/`，其中的 `predictor.json` 与原 v6 模型逐字节相同。模型参数、已知输入画像、FIFO/请求间隔时序方程、整卡状态功率方程以及运行依赖均由清单绑定。原文件和副本均保留 SHA 校验；封存副本设为只读。任何不匹配均报错，不切换到其他预测器。

## 统一入口

`configs/predictor-current.json` 指向封存清单。后续算法对比、时序负载、通专协同及其他适配实验都使用同一入口：

```python
from tools.unified_predictor_20261202.registry import load, verify
from tools.unified_predictor_20261202.runtime import physical

verify()  # 实验开始和结束均校验
model, seal = load()
prediction = physical(candidate, rows, horizon_ms, config)
```

CPU 解释器固定为 `/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python`，运行时设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。校验命令：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python -m tools.unified_predictor_20261202.registry
```

新正式部署搜索继续使用 `scripts/run_formal_deployment.py`；当前指针改为派生目录 `experiments/formal-deployment-v6-sealed-20261202/`。该入口每次计数评价均完整调用 v6，不缓存候选结果；优化器仍是原 `tools/pwas_maxeval_20261201/optimize.py`，从空评价历史开始，达到 `max_evaluations` 正常结束。

历史实验入口保持实际版本。新时序或算法比较应在新目录绑定统一接口，不能修改封存中的旧时序实现，不能仅替换最终报告公式就宣称完成新目标下的比较。本次没有启动搜索、拟合、GPU 实验或自动重跑。

## 实验计分和显存

统一入口沿用用户最新实验规则，预测器参数不因此改变：

- CV=1；模型及输入身份沿用既有画像覆盖。
- 部署显存为各副本组件成本之和，不另加历史 706 MiB 板级额度。组件成本本身不变，预算为完整 32768 MiB 组件空间，`M=memory_mib/32768`。
- 整卡总能耗包含到达窗口和必要排空，`E=energy_j/7466888.7`，不减固定基线。
- `A=N/42778`，`U=A*P-1.60*A*D-0.05*E-0.06*M`；质量评分、任务 P95 及其他归一化基准不变。

组件显存适配只改资源门控和显存报告，不改时序/功率方程。历史验证阶段保留原有含板级额度的显存标签，新适配不将它们改称新显存口径下的新 GPU 实测。

## 封存核验

`verification.json` 记录全部 23 个已有独立验证阶段、1472 个请求的 CPU 回归。新统一入口的每个请求响应时间、每任务 P95、每阶段整卡能耗与原 v6 保存值完全相同；新组件显存恰为对应旧报告值减去原来单独添加的 706 MiB。重复候选重新执行完整预测。超预算、旧板级额度、模型身份变化、未知输入、非 CV1 到达及错误模型 SHA 均被拒绝。

`formal-entry-verification.json` 核对 K1–K8 的派生配置，以及一个保留验证阶段在正式评分入口下的能耗、组件显存和统一效用；没有启动优化搜索。

历史冻结清单共有 236 项，其中 235 项仍匹配，旧 `experiments/max-evaluations-20261201/engine.py` 当前 SHA 与当时记录不一致。这项既存差异记录在 `manifest.json` 的 `historical_source_audit` 中，当前文件的观察副本也保留。新运行入口不导入它，直接使用原始 SHA 仍匹配的 FIFO/间隔/功率内核与独立适配层。未将该差异写成“全部历史文件校验通过”。

## 用户选定记录

原 v6 发布收据中的 `REJECTED_PRESERVED` 原样保留。本次以 `USER_SELECTED_FROZEN` 单独记录用户在排除服务时间误差后选定该版本，不改写原门槛结论。用户已停止的预测器研究和诊断不恢复，不再改预测器。

模型仍有原先的画像输入、模型池、预热及初始功率状态适用范围：ALBERT/DeBERTa 按既定全库预热流程完成准备，预测窗口前原定 60 秒空闲；封存不产生针对新输入、新硬件或新初始状态的独立测量证据。
