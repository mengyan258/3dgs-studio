# 3DGS Studio

[![CI](https://github.com/mengyan258/3dgs-studio/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/mengyan258/3dgs-studio/actions/workflows/ci.yml)

3DGS Studio 是基于 Tauri 2、React、TypeScript 和 Rust 的桌面端 3D Gaussian Splatting 工作台，覆盖照片与视频素材管理、几何重建、Mask 遮罩、模型训练、预览、处理与导出。

训练采用内嵌的 Rust Brush 引擎，通过本机 GPU 运行。COLMAP 用于摄影测量重建，VGGT 和 SAM 2 通过独立 Python AI 运行时提供可选的几何估计与分割能力。

## 界面预览

以下截图来自实际运行的桌面应用。

| 项目首页 | 项目概览 |
| :---: | :---: |
| [![项目首页：新建项目、最近项目与工具链状态](docs/images/project-hub.png)](docs/images/project-hub.png) | [![项目概览：批次、图片、几何与模型状态](docs/images/project-overview.png)](docs/images/project-overview.png) |
| **素材管理** | **工具链与 AI 环境设置** |
| [![素材管理：按批次浏览照片缩略图并筛选保留](docs/images/assets.png)](docs/images/assets.png) | [![工具链与 AI 环境设置：Brush、FFmpeg、COLMAP 与 AI 环境检测结果](docs/images/toolchain-settings.png)](docs/images/toolchain-settings.png) |

## 功能

- 管理本地项目、素材批次、几何版本、Mask 集合与模型版本。
- 导入照片、视频，通过 FFmpeg 抽帧准备训练素材。
- 使用 COLMAP 重建相机与稀疏点云，支持补拍素材后的增量续建。
- 使用 VGGT 估计几何，导入外部 Mask 或通过 SAM 2 交互分割。
- 使用原生 Brush 训练，查看进度、指标、日志和模型预览。
- 主动停止时保存当前已完成训练步的模型，继续训练时复用同一模型版本。
- 预览与处理高斯模型，支持裁剪、保存初始视角和第一人称浏览。
- 导出 PLY、SPZ、KSplat 和 SPLAT，可按格式调整球谐阶数、压缩与透明度过滤。

## 开发环境

准备 Node.js、pnpm、Rust 和目标平台的 Tauri 2 编译依赖。仓库中的 CubeCL 声明最低 Rust 版本为 1.95，完整项目的编译要求还受锁定依赖约束。

- Windows 需要 C++ 构建工具及 WebView2。
- macOS 需要 Xcode 或 Xcode Command Line Tools。
- Linux 需要对应发行版的 WebKitGTK、编译工具和系统库。

各平台依赖安装步骤见 [Tauri 官方环境准备文档](https://v2.tauri.app/start/prerequisites/)。

训练需要可用的 GPU 后端和相应驱动，能否启用以应用中的原生引擎检测结果为准。VGGT、SAM 2 的可用性还取决于 AI-Pack、模型权重及其硬件环境。现有 AI 依赖清单主要面向 Windows 与 NVIDIA CUDA，其他平台需要准备匹配的运行时。

## 启动开发

在仓库根目录安装前端依赖并启动桌面应用。

```sh
pnpm install --frozen-lockfile
pnpm tauri dev
```

首次编译会获取 Cargo 依赖，包括锁定版本的 Git 依赖，并编译原生 GPU 引擎，所需时间和磁盘空间较多。

单独启动前端开发服务器使用以下命令。桌面文件访问、进程调度与训练通过 Tauri 后端提供，完整工作流请使用桌面入口。

```sh
pnpm dev
```

### Capture 手机采集

在 Android Capture 的「扫描」选择场景并开始拍摄。拍摄时可随时按手动快门。结束后点「完成」查看补拍建议并导出采集包。扫描页左上角与 Android 系统返回均回到当前项目详情。操作和 USB 联调见 [Capture 手机首版](docs/实现方案/CAP-离线采集与桌面训练/P2-离线手机首版.md)。

### Capture 手机采集

在 Android Capture 的「扫描」选择场景并开始拍摄。拍摄时可随时按手动快门。结束后点「完成」查看补拍建议并导出采集包。扫描页左上角与 Android 系统返回均回到当前项目详情。操作和 USB 联调见 [Capture 手机首版](docs/实现方案/CAP-离线采集与桌面训练/P2-离线手机首版.md)。

## 外部工具与 AI 环境

外部可执行文件、可迁移 Python 运行时和权重统一放入 `apps/studio/src-tauri/tools/`，并按目标操作系统与 CPU 架构准备对应文件。

- `colmap/` 存放 COLMAP 可执行文件及所需动态库。
- `ffmpeg/` 存放 FFmpeg 可执行文件。
- `ai_python/` 存放独立 Python 运行时及 PyTorch、VGGT、SAM 2、pycolmap 等依赖。
- `ai_cache/checkpoints/` 存放 VGGT、SAM 2 等模型权重。
- `brush/` 可存放外部 Brush 工具，当前默认训练引擎随 Rust 主程序编译。

这些大型资源已被 Git 忽略，需要另行准备。启动应用后，在工具设置中检查检测结果和路径。AI 引擎包支持本地离线导入与在线下载，可填写压缩包 SHA-256 校验值。

Windows 启动时会检查已安装的 COLMAP 和 NVIDIA 驱动，并从发布清单里优先推荐兼容的 CUDA 包。清单可登记多个经过验证的 CUDA 构建及各自的最低驱动。目前内置 COLMAP 4.2.1 的 CUDA 13.2 版（R595 或更新驱动）和 CPU 版。没有匹配的 CUDA 包时，界面会给出驱动要求和 CPU 版的下载选项。使用 CPU 仍需手动取消 GPU 加速。已启动任务的设备和失败信息记录在该次重建的 `logs/run.log`。

AI 适配器位于 `apps/studio/src-tauri/python/`，依赖清单见 [requirements-ai.txt](apps/studio/src-tauri/python/requirements-ai.txt)。准备依赖时应使用工具区内的独立运行时，再将运行时与权重一起交付。开发态从工具区探测资源，发布态同时支持安装资源目录。

## 使用流程

1. 创建或打开项目，导入照片或视频素材。
2. 如使用视频，先抽帧并检查素材质量。
3. 运行 COLMAP 或 VGGT 几何重建，检查相机注册与点云结果。已有 COLMAP 几何可通过增量续建处理补拍素材。
4. 按需导入或生成 Mask，并选择用于训练的 Mask 集合。
5. 进入训练模块，选择几何输入、总步数、分辨率和最大高斯点数，开始训练。
6. 预览模型，根据需要处理、裁剪或导出。

训练开始时，所选几何和 Mask 会冻结到模型目录的 `input-dataset/`，供当前训练及后续续训使用。

### 保存与继续训练

训练方式提供「新建版本训练」和「选择版本继续训练」。每个可恢复训练的版本只显示最新保存进度，续训沿用所选版本的冻结输入和模型版本。主动停止保存后，模型也会登记到版本列表，供场景预览和模型处理选择。

点击「保存并停止训练」后，程序在训练步完成边界读取当前模型，写入并校验快照，再停止训练并释放显存。保存成功后清理该次训练的旧快照，只保留最新进度。下次继续训练时自动读取保存的步数。

例如，停止时保存到第 3850 步，下次将总步数设为 5000，就会从第 3850 步继续训练至第 5000 步。总步数必须为大于已保存步数的整数。

普通原生训练在第 100 步、1,100 步、2,100 步等已完成步尝试滚动保存，最后一步交给最终导出。上一次仍在写入时可能跳过本次自动保存。新快照成功发布后才清理本会话上一份自动快照。闪退、断电或显存不足后，只能从仍可读取的有效进度续训，首次保存前中断可能没有恢复点。关闭应用时仅执行有时限的尽力保存，结束训练请等待「保存并停止训练」完成。

当前续训通过 PLY 恢复高斯参数和训练步数，Adam 动量与随机状态会重新初始化。LOD 训练暂不支持此续训流程。

### 最大高斯点数

这个参数限制训练时允许使用的高斯数量。实际点数由训练过程决定，数量增加会影响显存占用、模型体积和渲染成本。

新建训练时，检测到显存不超过 8 GiB 的设备建议填 150 万，其他情况初始值为 0，表示不设手动上限。分辨率、球谐阶数、增密和评估也会影响显存峰值。即使设了点数上限，仍可能显存不足。续训时手动上限须不小于已保存点数。续训会重新开放增密阶段，实际点数受训练误差、增密与裁剪共同影响，增加步数也可能只优化已有高斯参数。

## 目录结构

- `apps/studio/src/` 包含 React 界面、原生训练桥接和模型查看器。
- `apps/studio/src-tauri/src/` 包含 Tauri 命令、进程调度、环境检测、项目存储、几何与模型处理。
- `apps/studio/src-tauri/crates/brush-engine/` 包含内嵌 Brush 训练引擎、控制接口、预览与导出逻辑。
- `apps/studio/src-tauri/vendor/brush/` 与 `apps/studio/src-tauri/vendor/cubecl/` 包含项目使用的第三方源码及本地调整。
- `apps/studio/src-tauri/python/` 包含 AI 适配器和依赖清单。
- `apps/studio/src-tauri/tools/` 存放随应用交付的外部工具、AI 运行时和模型权重。
- `scripts/` 包含发布打包脚本。

每个用户项目在自己的目录中保存 `project.json`、`project.db`、`assets/`、`reconstruction/`、`masks/`、`training/`、`models/` 和 `exports/`。SQLite 保存项目记录，模型目录保存训练输入快照和成果。迁移或备份时应保留完整项目目录。

## 检查与测试

在仓库根目录运行以下命令。

```sh
pnpm --dir apps/studio exec tsc --noEmit
pnpm build
cargo check --manifest-path apps/studio/src-tauri/Cargo.toml
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib
```

GitHub Actions 的 `CI` 工作流在推送到 `master` 或提交拉取请求时执行前端检查和 Linux Rust 单元测试。`Release` 在推送版本标签或手动触发时运行四个目标的 Rust 测试、打包和签名检查。

停止保存与续训的 GPU 集成测试需要本机可用 GPU，可显式运行。

```sh
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml -p brush-engine test_native_checkpoint_continues_from_saved_model_and_iteration -- --ignored
```

## 打包发布

标题栏显示当前安装版本，旁边的「检查更新」按钮可以查询 GitHub 的正式版。发现新版本后，按钮会高亮并显示新版本号，点击后可以安装签名更新或打开 GitHub Releases。Windows x64 的 NSIS 安装版、macOS Intel 和 Apple Silicon 版、Linux x64 的 AppImage 和 DEB 都支持应用内更新。Linux DEB 安装需要系统管理员授权，也可通过 GitHub 下载新版后手动安装。

首次发布前，用 `pnpm tauri signer generate -w <安全位置的密钥文件>` 生成一套长期使用的更新签名密钥。在 GitHub 仓库的 **Settings → Secrets and variables → Actions** 中，把 `.pub` 文件的内容设置为变量 `TAURI_UPDATER_PUBLIC_KEY`，把私钥内容设置为 secret `TAURI_SIGNING_PRIVATE_KEY`。如果私钥设置了密码，再配置 secret `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`。将私钥及密码备份在仓库之外，后续版本继续使用同一套密钥。

1. 同步更新 `apps/studio/package.json`、`apps/studio/src-tauri/tauri.conf.json` 和 `apps/studio/src-tauri/Cargo.toml` 的版本，运行 `cargo check --manifest-path apps/studio/src-tauri/Cargo.toml` 更新锁文件并随版本提交。
2. 首次可在 GitHub Actions 手动运行 **Release**，下载 `release-candidate` 验证安装包、`.sig`、`latest.json` 和 `SHA256SUMS.txt`。手动运行只生成 Actions 产物。
3. 推送与应用版本一致的正式标签，例如 `v0.2.1`。工作流验证四个平台更新包的签名和版本，上传全部文件后再公开 Release 并标为 Latest。客户端直接从该 Release 检查和下载更新。

macOS 默认使用临时签名，首次打开时系统可能要求在「隐私与安全性」中批准。若有 Apple Developer ID，可设置 Actions 变量 `APPLE_SIGNING_IDENTITY`、`APPLE_TEAM_ID`，以及 secrets `APPLE_CERTIFICATE`、`APPLE_CERTIFICATE_PASSWORD`、`APPLE_ID`、`APPLE_PASSWORD`，让 Tauri 在打包时完成签名和公证。应用更新签名与操作系统的代码签名各自校验。

默认 Tauri 配置仅包含 `python/` 等轻量资源，日常开发和构建使用此配置。默认构建的外部工具与 AI 资源需要另外交付。

```sh
pnpm tauri build
```

Windows x64 正式版使用默认 NSIS 安装向导，界面为简体中文。它将官方完整 CPython 发行版随主程序释放到安装目录的 `tools/python/`。脚本可直接由此目录下的 `python.exe` 启动，安装过程无需下载 Python。发布构建首次准备资源时会下载并校验官方压缩包。

```powershell
pnpm studio:build:windows
```

完整资源构建通过覆盖配置将 `tools/` 和 `python/` 一并打包。

```sh
pnpm tauri:build:full
```

工具与模型较大时，采用 Core 主程序和独立 AI-Pack 分拆交付。Windows 发布脚本使用 PowerShell、robocopy 和 tar，输出到 `dist-release/`，包含 Core 暂存目录、AI-Pack 压缩包、权重校验清单和压缩包 SHA-256 文件。

```powershell
pwsh -File scripts/package_release.ps1
```

已有 Core 时可单独生成 AI-Pack。

```powershell
pwsh -File scripts/package_release.ps1 -SkipCoreBuild
```

macOS 与 Linux 应使用匹配平台的工具和 AI 运行时，通过 Tauri 配置构建，并单独归档分发 AI 资源。Windows NSIS 的单文件容量限制需要在大型离线资源交付时考虑。

## 协作约定

从[文档导航](docs/README.md)查找当前实现、需求与方案、分阶段任务和验收方法。

开发前阅读 [AGENTS.md](AGENTS.md)。路径处理、进程管理和构建逻辑需兼顾 Windows、macOS 与 Linux。文件处理与系统能力优先使用现有 Rust 模块，Python 仅用于需要相应 AI 生态的适配器。新增外部依赖时，同时考虑工具区布局、资源体积、校验和发布方式。

## 许可证

本项目自有代码采用 [MIT License](LICENSE)。`apps/studio/src-tauri/crates/brush-engine/`、`apps/studio/src-tauri/vendor/` 等带有单独许可证声明的组件继续遵循其各自许可证。
