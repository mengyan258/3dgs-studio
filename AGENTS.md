# AGENTS.md

本文件用于约束在本仓库中协作开发的 AI 与工程师，防止随意引入外部依赖、破坏跨平台兼容性或打乱打包发布结构。

## 1. 项目概览

- **项目名称**：3DGS Studio (`nerfstudio-3dgs-studio`)
- **架构栈**：Tauri 2 + React / TypeScript (`src/`) + Rust (`src-tauri/src/`)
- **核心能力**：基于 Brush / COLMAP / 外部 AI 模型的 3D Gaussian Splatting 重建、掩码处理与 WebGPU/WASM 可视化。

关键目录约定：
- `src/`：前端 React + TypeScript + Brush WASM 视图层。
- `src-tauri/src/`：Rust 核心后端（进程调度、环境探测、COLMAP/PLY 解析、掩码、静态服务、SQLite 项目存储等）。
- `src-tauri/python/`：必须通过 Python 调用的 AI 适配器脚本与依赖清单（如 `vggt_adapter.py`、`sam2_adapter.py`、`requirements-ai.txt`）。
- `src-tauri/tools/`：**工具区**，统一存放所有需随应用一起发布或分离打包的外部工具二进制、独立可迁移 Python 运行时及预置模型权重（Git 已忽略大型二进制，仅保留 `README.txt`）。
- `scripts/`：发布与打包脚本。

---

## 2. 核心开发原则（必须遵守）

### 原则一：跨平台优先（Cross-Platform First）
1. 所有功能设计、路径处理、子进程调用、环境探测和构建逻辑，必须优先保证在 **Windows / macOS / Linux** 上可移植与可编译。
2. 禁止硬编码特定操作系统的路径分隔符（如 `\`）、盘符、系统级绝对路径或单平台专属 Shell 命令。
   - Rust 侧统一使用 `std::path::{Path, PathBuf}` 与标准跨平台 API。
   - 必须存在平台差异的逻辑（例如 Windows Job Object、可执行文件 `.exe` 后缀、系统硬件/GPU 探测等），必须通过 `#[cfg(target_os = "...")]` / `#[cfg(windows)]` / `#[cfg(unix)]` 显式隔离，并保证其他目标平台有对应实现或安全降级。
3. 打包脚本与文档中新增平台逻辑时，不得假定用户环境仅限某单一 OS。

### 原则二：能用 Rust 写的就用 Rust 写
1. **Rust 优先**：数据解析（PLY、COLMAP）、图像/掩码处理、HTTP 静态服务、本地存储、文件校验与解压、进程生命周期管理等逻辑，凡是能用 Rust 原生实现的，一律在 `src-tauri/src/` 中用 Rust 实现。
2. **禁止滥用外部脚本**：不要为了图省事而新增 Node.js、Shell 或 Python 脚本去处理原本 Rust 可以直接完成的文件操作、格式转换或系统探测。
3. **控制依赖边界**：新增 Rust crate 前优先查看 `src-tauri/Cargo.toml` 是否已有同类能力（如 `image`、`zip`、`sha2`、`rusqlite`、`axum`、`tokio`），避免重复引入功能重叠的依赖。

### 原则三：外部工具与 Python 依赖集中放入工具区
1. **严格限制 Python 使用范围**：仅当功能**必须**依赖外部重型 Python / CUDA 生态（例如 PyTorch、VGGT、SAM2、pycolmap 等无成熟 Rust 替代的 AI 推理能力）时，才允许使用 Python。
2. **统一放在工具区，禁止依赖宿主机全局环境**：
   - 外部可执行文件与离线运行时必须统一归置到 **`src-tauri/tools/`**：
     - `src-tauri/tools/brush/`（Brush 可执行文件）
     - `src-tauri/tools/colmap/`（COLMAP 可执行文件与动态库）
     - `src-tauri/tools/ffmpeg/`（FFmpeg 可执行文件）
     - `src-tauri/tools/ai_python/`（独立可迁移 Python 运行时及相关依赖）
     - `src-tauri/tools/ai_cache/checkpoints/`（预置模型权重）
   - Python 适配器代码统一放在 **`src-tauri/python/`**，由 Rust 进程管理器统一拉起并注入工具区路径，**禁止**假设用户系统全局装有 Python、Conda、pip 或把依赖散落在项目根目录/临时目录。
3. **开发态与发布态路径一致**：Rust 环境探测（`env_detector.rs`）与进程调用（`process_manager.rs`）必须同时兼容开发态工作区 `src-tauri/tools/` 与发布态资源目录，保证打包后开箱即用。

### 原则四：打包与发布方式优先考虑
任何新功能或新外部依赖在设计阶段就必须回答“**将来怎么打包发布**”，禁止写出只能在开发机跑通的逻辑：
1. **轻量开发配置与完整打包配置分离**：
   - `src-tauri/tauri.conf.json` 默认仅打包 `python` 等轻量资源，避免日常 `pnpm tauri dev` 与 `cargo test` 反复镜像复制十余 GB 的工具与模型权重。
   - 通过 `pnpm tauri:build:full`（加载 `src-tauri/tauri.bundle.conf.json`）将 `tools` 与 `python` 一并打包。
2. **大体积 AI 运行时与权重的分拆发布**：
   - 当 `src-tauri/tools/` 中的 PyTorch CUDA 与模型权重超过单文件安装包上限（例如 Windows NSIS 的 2 GB 限制）时，应采用 **Core 主程序 + 独立 AI 资源包（AI-Pack）** 或支持多卷/外置分发的打包方案（参考 `scripts/package_release.ps1`）。
   - 新增任何外部依赖或模型文件时，必须同步考虑其体积控制、校验清单（manifest / SHA-256）以及打包脚本中的裁剪与归档规则。

---

## 3. 禁止 AI 随意发挥的红线

- **不要乱改目录职责**：不要在根目录、`src/` 或临时位置堆放新的外部二进制、模型文件或自定义脚本目录；必须外置的二进制与 Python 依赖一律进 `src-tauri/tools/`，Python 胶水脚本进 `src-tauri/python/`。
- **不要绕过现有架构**：新增后端能力请先阅读 `src-tauri/src/` 现有模块（如 `lib.rs`、`env_detector.rs`、`process_manager.rs`、`project_store.rs`、`masks.rs` 等），遵循现有的命令注册与进程管理方式。
- **不要引入无打包方案的依赖**：禁止引入需要运行时联网 `pip install`、依赖系统全局环境变量或无法打进安装包/资源包的方案（除非明确作为可选在线下载且有离线工具区兜底）。
- **不要擅自生成冗余文档**：除非用户明确要求，否则不要在 `docs/` 或其他目录下自动创建大量计划文档、实验记录或说明文档。
