# 正式算法与复现

GSDeploy 包含两个阶段：**GS-KGS** 优化模型部署，**GS-PGS** 在固定部署上调度请求。

| 阶段 | 英文全称 | 主入口 | 正式配置 |
| --- | --- | --- | --- |
| I / GS-KGS | Generalist–Specialist Knapsack-Guided Search | [`../algorithms/gs_kgs/optimizer.py`](../algorithms/gs_kgs/optimizer.py) → `search.py` | [`configs/stage1.json`](configs/stage1.json) |
| II / GS-PGS | Generalist–Specialist Path-Guided Scheduling | [`../algorithms/gs_pgs/policy.py`](../algorithms/gs_pgs/policy.py) → `Policy.select` 的 Ours 分支 | [`configs/stage2.json`](configs/stage2.json) |

## 1. 查看与核验

从仓库根目录执行：

```bash
python -m gsdeploy.official info
python -m gsdeploy.official verify
python -m gsdeploy.official verify --history
```

`verify` 核对当前入口、原科学封存、输入和新源码。它逐文件比较迁移前后的 AST，只允许清单列出的导入/路径调整；格式、缩进不影响核对。`--history` 额外核对历史交付的结果文件。以上命令不构造候选、不预测、不启动模型。

源码、SHA 和原始位置的逐文件对应表：[`provenance/source-map.json`](provenance/source-map.json)。当前包清单：[`manifest.json`](manifest.json)。原科学 FREEZE/MANIFEST 保留原字节。

## 2. 检查运行环境

正式 CPU 搜索使用原环境：

```bash
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python -B -m gsdeploy.official doctor --stage I
```

环境要求：原 Python 3.10.8、NumPy 1.26.4、SciPy 1.14.1、scikit-learn 1.5.0、指定 BLAS 和冻结 v6。完整环境信息见 [`reproduction/environment.json`](reproduction/environment.json)。v6 会核对 Python 版本字符串和 BLAS SHA，普通 `pip install` 不能代替这一步。

新机器推荐使用下方的“文件系统复现包”，在容器内保留封存环境和绝对路径。直接 `git clone` 只获取代码；历史画像、封存依赖和原环境需由复现包补齐。

## 3. 复现一次 Stage I 搜索

下面是会开始新实验的命令；本次整理没有执行：

```bash
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python -B -m gsdeploy.official deploy \
  --requests 800 --pool small --seed 26120311 \
  --output artifacts/official-algorithm-runs/kgs-800-small-s26120311
```

- `--requests`：400 / 800 / 1600。
- `--pool`：small / medium / large；large 对应历史内部标签 FULL。
- `--seed`：26120311 / 26120312 / 26120313。
- 每次固定 256 次完整评价，包含 16 次初始化；空历史；`structure_exploration=True, diversity=False`。
- 输出必须是 `artifacts/official-algorithm-runs/` 下的新目录。

九组原始配置与场景已按字节复制到 [`reproduction/inputs/`](reproduction/inputs/)，只复用静态输入。输出包括 `initial.json`、`progress.jsonl`、完整 `events/*.npz`、背包/局部候选日志和 `result.json.gz`。结果含 `history`、`best`、`simulation_calls` 和前后 seal；比较历史结果时应按场景、种子、效用和实际完成状态逐项对照。

## 4. 复现一次 Stage II 实机服务

```bash
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python -B -m gsdeploy.official doctor --stage II
/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python -B -m gsdeploy.official schedule \
  --dataset MAF1 \
  --output artifacts/official-algorithm-runs/pgs-maf1-r1
```

可选 MAF1 / MAF2；固定 Path10-FastView / Ours、已有固定部署、15 分钟到达窗口与完整 drain。四轮日历、60 个内部检查点、0.1 过程权重和 `1e-10` 容差不变。模型家族共享 RR，副本内 FIFO。

GPU 运行还需要原模型权重、各模型 worker 环境、输入样本及原生扩展。具体 spec / interpreter / binding 在 `gsdeploy_gpu_temporal_repeats_20261206/native-admission.json`；原实机为 RTX 4090、450 W，运行代码保留原 CPU 亲和性与准入检查。`doctor` 只检查路径和依赖，不加载 GPU，也不能代替真正的模型准入。

输出位于新目录的 `services/MAF1-Ours-r1/`，保留逐请求输出、物理事件、调度记录、NVML 轨迹、结果与独立审计。该命令运行一次服务；重复使用新输出目录。

## 5. 给另一台机器的文件系统复现包

```bash
python -m gsdeploy.official bundle --plan --cpu-environment \
  --output artifacts/reproduction-distributions/gsdeploy-official.tar.gz
python -m gsdeploy.official bundle --cpu-environment \
  --output artifacts/reproduction-distributions/gsdeploy-official.tar.gz
```

导出会把符号链接指向的科学源码、封存输入和原 CPU 环境复制为实际文件，附逐文件 SHA 和 Dockerfile。**解压到新目录**，在容器里恢复原绝对路径；不用修改历史源码中的路径或改写旧 seal。

```bash
mkdir gsdeploy-reproduction
cd gsdeploy-reproduction
tar -xzf /path/to/gsdeploy-official.tar.gz
docker build -t gsdeploy-reproduction .
docker run --rm gsdeploy-reproduction verify
docker run --rm gsdeploy-reproduction doctor --stage I
```

在容器里运行 `deploy` 时，将宿主机新结果目录挂载到 `/root/autodl-tmp/generalist-specialist-project/artifacts/official-algorithm-runs`。可用 `bundle --history` 同时带上历史结果文件；默认包仅包含科学封存引用的证据，未包含全部运行档案。GPU 权重和 worker 环境需另行准备，不包含在 CPU 复现包内。

本次验证范围：源码/配置/依赖 SHA、37 个迁移模块的 AST 等价、9 项完整性测试，以及解压复现包后在隔离文件系统中核验和导入两个主算法。没有新实验，没有 Docker 镜像构建或端到端复跑记录。

## 实验归属与历史版本

400/800/1600 请求部署优化对比使用最终 GS-KGS。36 组 GPU 服务是六方法 × 两数据集 × 三重复；Ours 共六次，使用**历史 Full WorkPrior 的固定部署 + 最终 GS-PGS 调度**，`new_stage1=0`。这些 GPU 服务没有重新执行最终 GS-KGS。400 请求日志恢复/遥测限制，以及 1600 请求两次 BOute 部分失败均保留。

历史 Full WorkPrior、Generalist–Specialist Physics-Guided Search（旧 Stage I 的 GS-PGS）、C³R-MPC 和其他研发实现保留。`scripts/run_gs_pgs.py` 仍是历史部署搜索；新论文调度算法用本包的 `schedule`。

Algorithm 1 的原逐项核对保存在 [`provenance/algorithm1-audit.json`](provenance/algorithm1-audit.json)；本次仅迁移导入与路径，科学 AST 等价核验沿用该结论。更早的选择与历史校验说明见 [`provenance/selection-20261207.json`](provenance/selection-20261207.json) 和 `docs/official-algorithms-20261207.zh.md`。
