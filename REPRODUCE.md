# 下载正式算法复现包

这是新机器的入口。封存依赖和原 CPU 环境已经随 [GitHub 预发布](https://github.com/DuskTillDawn111/generalist-specialist/releases/tag/gsdeploy-official-20261207-r2) 提供，无需访问原实验机器。

## 下载与校验

在一个新工作目录执行：

```bash
curl -fL --retry 3 -O https://github.com/DuskTillDawn111/generalist-specialist/releases/download/gsdeploy-official-20261207-r2/gsdeploy-official.tar.gz
curl -fL --retry 3 -O https://github.com/DuskTillDawn111/generalist-specialist/releases/download/gsdeploy-official-20261207-r2/gsdeploy-official.tar.gz.sha256
curl -fL --retry 3 -O https://github.com/DuskTillDawn111/generalist-specialist/releases/download/gsdeploy-official-20261207-r2/verify_reproduction_bundle.py
sha256sum -c gsdeploy-official.tar.gz.sha256
python3 verify_reproduction_bundle.py \
  --archive gsdeploy-official.tar.gz \
  --sha256 2df96587b2675b172245b0976bff0c7a95d3df3aadff1df5e70d1152e889b200 \
  --extract-to gsdeploy-reproduction
```

压缩包为 **322200997 字节**，SHA256 为 `2df96587b2675b172245b0976bff0c7a95d3df3aadff1df5e70d1152e889b200`。校验脚本只使用 Python 3.10+ 标准库，核对压缩包及 **11043 个文件**的 SHA，拒绝覆盖已有目录；不导入主算法、不预测、不启动 GPU。也可从本仓库运行 `python3 scripts/verify_reproduction_bundle.py`。

## 在容器里检查两个阶段

需要 x86-64 Linux、Docker，以及构建基础 Ubuntu 镜像/系统库所需的网络。

```bash
cd gsdeploy-reproduction
docker build -t gsdeploy-reproduction .
docker run --rm gsdeploy-reproduction verify
docker run --rm gsdeploy-reproduction doctor --stage I
docker run --rm gsdeploy-reproduction info
```

这些命令只校验科学封存并导入两个主算法。完整历史结果没有全部包含在默认包中，因此默认包使用 `verify`；`verify --history` 需要另行提供完整历史档案。

包中保留原 Python 3.10.8、NumPy/SciPy/BLAS、画像和支持代码的实际字节，在容器里恢复原绝对路径。**使用整包独立目录，不要把它覆盖到现有 Git 检出上，也不要替换原封存支持文件。** 正式科学清单 SHA256 为 `191a6316525939e6aa3ef00007acee0ef2a3c93e49fb41550fca4a17277b95ec`，与本分支两个正式入口一致。Git 中后续的测试与交付文档不改变包内的科学版本。

## 实际运行命令

实际运行会开始新实验，以下仅提供复现步骤，本次交付未执行：

```bash
mkdir -p results
docker run --rm \
  -v "$PWD/results:/root/autodl-tmp/generalist-specialist-project/artifacts/official-algorithm-runs" \
  gsdeploy-reproduction deploy --requests 800 --pool small --seed 26120311 \
  --output artifacts/official-algorithm-runs/kgs-800-small-s26120311
```

Stage I 为 GS-KGS，固定 `structure_exploration=True, diversity=False`、256 次完整评价含 16 次初始化、32 GiB 组件显存和冻结 v6。400/800/1600 请求、small/medium/large 以及三个原种子的输入已包含在包中。

Stage II 为 GS-PGS（Path10-FastView）。包内 `doctor` 导入其实现；GPU 实机运行还需要原权重、各模型 worker 环境、NVIDIA 驱动和原准入条件。**这个 CPU 包不包含 GPU 权重或 GPU worker 环境。** 具体 `schedule` 命令及依赖见包内 `gsdeploy/official/README.md` 和 `gsdeploy_gpu_temporal_repeats_20261206/native-admission.json`。

36 组 GPU 服务使用历史 Full WorkPrior 的固定部署，Ours 的六次服务使用最终 GS-PGS，`new_stage1=0`。这些记录没有执行最终 GS-KGS。

r2 在 r1 的全部 11035 个原文件之外，补入原 CPU 环境中的 cloudpickle 3.1.2（8 个文件），修复容器中 joblib 的导入。原包、历史科学 seal 与结果保持原字节。下载交付记录见 [`docs/official-package-delivery-20261207.json`](docs/official-package-delivery-20261207.json)；自审记录见 [`docs/official-package-pr-review-20261207.zh.md`](docs/official-package-pr-review-20261207.zh.md)。本轮没有新实验、完整预测或 GPU 服务；Docker 构建未在本机执行，使用隔离文件系统核对原环境和导入。
