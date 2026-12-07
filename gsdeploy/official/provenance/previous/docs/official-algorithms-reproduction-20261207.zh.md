# 当前正式算法的复现与核验（2026-12-07）

## 当前入口

| 阶段 | 命令 | 配置 |
| --- | --- | --- |
| GSDeploy | `python scripts/run_gsdeploy_current.py --show-config` | `configs/gsdeploy-current.json` |
| GS-KGS / Stage I | `python scripts/run_gs_kgs_current.py --show-config` | `configs/stage1-optimizer-current.json` |
| GS-PGS / Stage II | `python scripts/run_gs_pgs_current.py --show-config` | `configs/dynamic-scheduler-current.json` |

从项目根目录执行。只读 SHA/配置检查只需 Python 标准库。
实际科学执行使用原正式比较环境 `/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python`，
并保留原 NumPy/SciPy/BLAS、输入画像及原生 worker 环境；本次不安装或修改依赖。
默认系统 Python 缺少 Stage I 依赖 sklearn，不能用它代替封存执行环境。

## 本轮执行的只读检查

```bash
python scripts/run_gsdeploy_current.py --verify
python scripts/run_gsdeploy_current.py --verify-history
python scripts/run_gs_kgs_current.py --show-config
python scripts/run_gs_pgs_current.py --show-config
```

这些命令只读 JSON、源码、封存文件与 SHA，既不调用完整预测器，也不构造候选或启动 GPU。
`--verify` 核对当前选择、封存科学源码/输入/快照和新文档；`--verify-history` 额外核对历史交付 manifest 的文件绑定。
文件 SHA 一致不等于重新进行了事件数值审计；本轮不会宣称新独立物理验证。
当前选择清单由三个 current 指针共同绑定；任一配置、源码或历史快照发生校验不符都显式失败。

## 后续另行授权时的运行格式（本轮没有执行）

Stage I 作业 JSON 必须恰含 `config`、`scene`、`seed`、`output`，例如：

```json
{
  "config": "experiments/gs-kgs-800-requests-20261205/configs/N800-SMALL.json",
  "scene": "experiments/gs-kgs-800-requests-20261205/scenes/N800-SMALL.json",
  "seed": 26120311,
  "output": "artifacts/official-algorithm-runs/NEW-stage1-run"
}
```

```bash
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python scripts/run_gs_kgs_current.py --job /absolute/path/to/stage1-job.json
```

调用原 `run_kgs`，固定 256（含 16 次初始化），保留全部原搜索逻辑及 v6；无消融开关、无旧评价历史输入。
输出目录必须不存在，且位于 `artifacts/official-algorithm-runs/` 下。
作业中的配置/场景必须是冻结 v6 兼容、使用统一效用与 32 GiB 组件计账的已授权输入。

Stage II 原生作业 JSON 必须恰含 `dataset`、`output`：

```json
{
  "dataset": "MAF1",
  "output": "artifacts/official-algorithm-runs/NEW-stage2-native-run"
}
```

```bash
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python scripts/run_gs_pgs_current.py --job /absolute/path/to/stage2-job.json
```

该入口仅支持现有 MAF1/MAF2、既定固定部署和 15 分钟 GPU 条件，固定选择 Ours。
原 GPU `run()` 使用同一 code object，仅显式替换输出根目录、worker 临时目录及新选择核验；决策、worker、Live、指标函数仍直接使用封存版本。
输入字节复制到新输出目录，原实验目录不写入新服务，也不覆盖/重试历史服务。
它不运行 Stage I、不启动 36 组 campaign、不自动将新部署转换成已准入 GPU worker。
通用服务集成可通过 `tools.official_algorithms_20261207.stage2.policy(dataset)` 取得原 Policy 实例，
`select(state,index)` 的输入需满足原生只读 Snapshot 契约；尚未授权的新输入或部署应先完成兼容适配。
两个阶段的原生运行命令仅为使用说明，需后续独立授权；本次没有运行。

框架入口也支持 `--stage-I-job FILE` 或 `--stage-II-job FILE`，仅分派其中一个显式作业，不自动串联或批量运行。

## 历史回溯

原 `scripts/run_gs_pgs.py` 是 Physics-Guided Search 部署搜索；原 `scripts/run_gs_kgs.py` 是 candidate 阶段入口；
`run_gsdeploy_no_q1.py` 等是 C³R-MPC 历史入口。保留其源文件及 dated 配置，不用它们启动当前默认算法。
`configs/optimizer-current.json` 及 `configs/formal-deployment-current.json` 保留旧字节，因为科学依赖仍按其历史 seal 解析。

旧 verifier 可能要求 `current` 仍等于旧 SHA；新选择后应使用 `--verify-history` 的显式快照映射，
不能通过修改旧 manifest、跳过 SHA 或覆盖当前配置来让旧 verifier 表面通过。
若要执行完整旧 launcher，应使用完整历史环境/快照；新核验工具不会修改历史 verifier 或重写原路径。

最终部署对比来源、36 组 GPU 使用历史 Full 固定部署的来源及完整核心源码 SHA，均见
[当前算法说明](official-algorithms-20261207.zh.md)。
