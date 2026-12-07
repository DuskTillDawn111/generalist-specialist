# 正式算法整理 PR 自审

审查范围：PR #10，将封存 GS-KGS、GS-PGS 整理进 `gsdeploy/` 的提交。没有运行正式搜索、完整预测或 GPU 服务。

## 已修复

1. **历史清单快照漏提交。** `provenance/previous/artifacts/official-algorithms-20261207/manifest.json` 被 `artifacts/` 忽略规则排除，导致本机验证通过、干净检出缺文件。现补交原字节，未修改清单或预期 SHA。
2. **CI 对封存包的检查契约不匹配。** 旧测试禁止整个 `gsdeploy/` 包含原机器绝对路径，而科学复现包必须保留这些路径及原源码快照。现保留普通公共 API 的原检查，对 `official/`、`algorithms/gs_kgs/`、`algorithms/gs_pgs/` 使用独立 SHA、入口绑定及科学 AST 校验，并加入 CI。

## 已解决：P1，远程封存依赖包缺少下载交付

初次自审发现：Git 中的主算法和九组静态输入仍需未入库的封存依赖，约 307 MiB 复现包仅保存在原机器，外部使用者无法获取完整执行环境。

现已发布 [封存复现包 r2](https://github.com/DuskTillDawn111/generalist-specialist/releases/tag/gsdeploy-official-20261207-r2)，同时提供 SHA 文件、独立校验脚本和下载指南。新机器按仓库根目录 [`REPRODUCE.md`](../REPRODUCE.md) 下载整包，无需原机器。Git 中保留原科学清单及其绑定文档的原字节；新的交付指南是当前下载入口。

已匿名从公开下载地址重新获取 r2，逐一核对 11043 个 payload SHA，再在新解压文件系统的 chroot 中运行 `verify`、`doctor --stage I` 和 `info`。封存校验、原 CPU 环境及两个主算法导入全部通过；未使用本地原包回退或挂载原项目。仅补入容器基础系统会提供的 OS 动态库。机器可读记录：[`official-package-delivery-20261207.json`](official-package-delivery-20261207.json)。

新增独立交付 CI，从公开地址下载并校验整包，在全新 GitHub runner 上构建 Docker 镜像，执行只读封存与导入检查。[r2 的独立容器检查已通过](https://github.com/DuskTillDawn111/generalist-specialist/actions/runs/47786528142)。最终 CI 的三个容器检查使用 `--network none`。Docker 构建不是正式算法实验。

容器 CI 发现 r1 漏打包原环境的 `cloudpickle`：本地 chroot 缺少 `/dev/shm` 时 joblib 禁用相关路径，未触发这项导入；全新容器触发了它。r2 只补入原环境 `cloudpickle 3.1.2` 的 8 个文件，保留 r1 全部 11035 个原文件的 SHA。回验现显式提供 POSIX 信号量目录。修订记录：[`official-package-revision-r2-20261207.json`](official-package-revision-r2-20261207.json)。r1 和原验证记录保留在原发布及 Git 历史中，并标明由 r2 替代。

r2 为 322200997 字节；SHA256：`2df96587b2675b172245b0976bff0c7a95d3df3aadff1df5e70d1152e889b200`。GPU 权重和 worker 环境是另行说明的前提，未包含在 CPU 包中。

## 核验结果

- 从 Git 暂存树导出干净目录，执行便携回归：415 项，414 项通过，1 项按原条件跳过；未读取当前工作区的未提交修改。
- 原环境完整性测试：9 项通过。
- r2 远程回归包含新增的 4 项分发测试，共 419 项：418 项通过、1 项按原条件跳过。
- 完整历史校验：45073 个绑定、43146 个文件通过，37 个迁移模块 AST 与声明导入/路径替换后的原快照相等。
- 检查源码迁移映射、实际导入绑定、两个阶段的正式参数、Algorithm 1 已记录的抽象及实验归属，未发现新的科学决策差异。Algorithm 1 核对仍保留原报告的抽象说明。
- 36 组 GPU 服务使用历史 Full WorkPrior 固定部署，Ours 的六次服务使用最终 GS-PGS；未重新执行最终 GS-KGS。

本轮补丁补齐远程附件、标准库校验脚本、下载指南及独立交付 CI；没有修改算法、预测器、科学 seal 或历史实验数据。本机没有 Docker，已完成下载文件的隔离文件系统验证；Docker 构建由新增 CI 验证。正式端到端实验未运行。
