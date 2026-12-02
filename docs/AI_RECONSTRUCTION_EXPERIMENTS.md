# AI 几何重建与 Mask 实验记录

- 记录日期：2026-12-01
- 代码基线：`brush-migration`

## 1. 机器配置与锁定工具基线 (P0)

### 1.1 硬件与系统环境

- **OS**：Windows 11 (`x86_64`)
- **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM)
- **NVIDIA 驱动 / CUDA UMD**：Driver `621.14`, CUDA `13.5` (via `nvidia-smi`)
- **独立 AI Python 环境**：`D:\cxkf\tools\ai_venv\Scripts\python.exe` (Python `3.12.16`)
- **VGGT 固定提交**：`a288dd0f14786c93483e45524328726ab7b1b4ce` (`https://github.com/facebookresearch/vggt`)
- **SAM 2 固定提交**：`2b90b9f5ceec907a1c18123530e92e794ad901a4` (`https://github.com/facebookresearch/sam2`)

### 1.2 锁定原版 Brush 与 COLMAP

- **Brush 可执行路径**：`src-tauri/target/debug/tools/brush/brush_app.exe`
- **Brush 版本**：`brush-cli 0.3.0` (`v0.3.0`)
- **Brush Release 下载 URL**：`https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip`
- **Brush ZIP SHA-256**：`b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6`
- **Brush EXE (`brush_app.exe`) SHA-256**：`37e46cbf808b9983dd15a5f9a25328dbe43e7e06d53c4f59fbeaeb10e3a5b34a`
- **COLMAP 版本**：`COLMAP 4.2.1 (Commit bd1fcf6 on 2026-09-29 with CUDA, boost hash maps)`

### 1.3 Brush CLI 与 Mask 契约验证

通过检查 `brush_app.exe --help` 以及 `ArthurBrussee/brush@v0.3.0` 的 `brush-dataset` 实现并实测验证：

1. 训练输入参数：`brush_app.exe <dataset_dir> --total-steps <N> --export-path <dir> --export-name scene_{iter}.ply --export-every <M> --max-resolution <R> --max-splats <S>`。
2. Mask 机制：Brush `v0.3.0` 在 `<dataset_dir>/images/<stem>.<ext>` 的同级目录 `<dataset_dir>/masks/<stem>.*` 查找对应 Mask；黑色像素（`0`）忽略损失，白色像素（`255`）保留学习。
3. 注意事项：`brush_app.exe v0.3.0` 不支持 `--invert-masks` CLI 参数，因此在 Studio 构造 `models/<version>/input-dataset/masks/` 时会先完成尺寸校验（最近邻缩放）并将极性反相直接烘焙进 8 位灰度 PNG 中。
4. 实机 GPU Mask 对照冒烟测试（`demo2` 前 20 帧 COLMAP 数据集，200 步，`seed=42`）：
   - 启用 `masks/`（第 1 帧左半区域置黑 0）：`scene_200.ply` SHA-256 = `75D58AD09ACB52DCABA60B6070DF9BDEC0D481D87BD3C3FCA395C9A32EB08CBA`（2,058,289 bytes）
   - 未启用 `masks/`：`scene_200.ply` SHA-256 = `B45957ACC28304DB69AC4B325B5D42747FCE6CF73498A00DAEE867F7AF4CAC2E`（2,058,289 bytes）
   - 结论：确认原版 Brush `v0.3.0` 真实读取 `masks/` 并影响 GPU 训练输出。

### 1.4 许可证与支持边界提示

- VGGT 代码与模型权重许可证分开记录：默认 `facebook/VGGT-1B` 权重为非商业研究许可；若用于商业场景，须在工具链设置中显式配置商业授权权重（如 `facebook/VGGT-1B-Commercial`）与对应 SHA-256。
- 重建尺度默认标记为相对尺度（`scaleStatus: relative`）。
- RTX 4060 Laptop (8 GB VRAM) 实测建议默认最大帧数上限为 **24 帧**（界面可手动调整，发生 CUDA OOM 时支持减半重试）。

## 2. VGGT → 原版 Brush PoC 与 SAM 2 实机实验记录 (P1 / P5)

- **测试素材**：`demo2` (`src-tauri/target/debug/projects/demo2/assets/extracted/batch_001`，共 150 帧，2160×3840 JPG)
- **已验证权重与校验值**：
  - VGGT-1B (`D:\cxkf\tools\ai_cache\checkpoints\vggt_1b_model.pt`)：`5,026,874,952` bytes，SHA-256 = `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`
  - SAM 2.1 Hiera Small (`D:\cxkf\tools\ai_cache\checkpoints\sam2.1_hiera_small.pt`)：`184,416,285` bytes，SHA-256 = `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`

### 2.1 VGGT 前馈重建 (无 BA，24 帧均匀采样)

- **实测问题与修复**：
  1. 8 GB 显存直接加载 FP32 VGGT 权重（~5 GB）会触发 Windows WDDM 共享内存交换，导致推理明显降速；在 `vggt_adapter.py` 中改为先于 CPU 转换 `bfloat16` 再移入 CUDA，并在推理后立即释放模型与激活，实测峰值显存控制在 `5863.65 MB`（顺利驻留 8 GB 物理显存）。
  2. `pycolmap 4.2.1` 采用了 COLMAP 4.x 的 `Rig / Frame` 数据模型，VGGT 上游 `np_to_pycolmap.py` 的 `Image(id=...)` 写法会报 `AttributeError`；在 `vggt_adapter.py` 内新增兼容层（使用 `add_camera_with_trivial_rig` + `add_image_with_trivial_frame`）后无需修改上游仓库即可导出完整二进制 COLMAP 稀疏模型。
- **运行命令**：
  ```powershell
  D:\cxkf\tools\ai_venv\Scripts\python.exe src-tauri/python/vggt_adapter.py run `
    --images-dir "$env:TEMP\3dgs_p1_poc\images" `
    --output-dir "$env:TEMP\3dgs_p1_poc\vggt_ff" `
    --project-id "demo2" --run-id "poc_ff" `
    --vggt-repo "D:\cxkf\tools\ai_repos\vggt" `
    --checkpoint "D:\cxkf\tools\ai_cache\checkpoints\vggt_1b_model.pt" `
    --checkpoint-sha256 "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0" `
    --cache-dir "D:\cxkf\tools\ai_cache"
  ```
- **实测指标**：
  - 退出码：`0`，脚本内部统计耗时 `53.932s`（总进程壁钟时间 `55.08s`）
  - 峰值已分配显存：`5863.65 MB`
  - 注册相机数：`24 / 24`（`coverageRatio = 1.0`）
  - 初始 3D 点云数：`32,116`（导出 `cameras.bin` 1,352 B、`frames.bin` 2,024 B、`images.bin` 772,904 B、`points3D.bin` 1,894,852 B、`rigs.bin` 392 B）
  - 质量诚实字段：`scaleStatus = "relative"`，`reprojErrorAvailable = false`，`reprojErrorSource = "unavailable_feedforward"`，`meanReprojError = null`

### 2.2 VGGT 输出导入原版 Brush `v0.3.0` 训练验证

- **运行命令**：
  ```powershell
  src-tauri\target\debug\tools\brush\brush_app.exe "$env:TEMP\3dgs_p1_poc\vggt_ff\dataset" `
    --total-steps 500 --export-every 500 --export-path "$env:TEMP\3dgs_p1_poc\brush_out" `
    --export-name "vggt_500.ply" --eval-every 500 --seed 42
  ```
- **实测结果**：
  - 退出码：`0`，总耗时 `28.61s`
  - 导出模型：`vggt_500.ply`（`7,609,246` bytes，`element vertex 32236`，`SH degree: 3`）
  - 文件 SHA-256：`978DB59CC695BE07F113049F0152EFFB56B32BC4E0AC2778CF1CFBE578473C6C`
  - 结论：VGGT 导出的 `dataset/images` + `dataset/sparse/0/*.bin` 可被原版 Brush `v0.3.0` 直接读取、训练并稳定导出 3DGS PLY。

### 2.3 VGGT `--use-ba` 可选依赖行为验证（8 帧）

- 当前 `ai_venv` 未安装可选 `lightglue`（`vggt_adapter.py probe` 返回 `"lightglueAvailable": false`）。
- 实测 `vggt_adapter.py run --use-ba --max-frames 8` 返回退出码 `1`，VGGT 原生依赖 `vggt.dependency.vggsfm_utils` 报 `No module named 'lightglue'`；已在 `vggt_adapter.py` 启动阶段增加前置检测，若未安装 `lightglue` 直接提示用户安装 LightGlue 或切换回前馈模式。

### 2.4 SAM 2.1 单帧掩码推理实机验证

- **运行命令**（针对 `frame_00001.jpg` [2160×3840] 中心正点击提示，开启 `--exclude-object`）：
  ```powershell
  D:\cxkf\tools\ai_venv\Scripts\python.exe src-tauri/python/sam2_adapter.py predict-frame `
    --image "$env:TEMP\3dgs_p1_poc\images\frame_00001.jpg" `
    --prompts-json "$env:TEMP\3dgs_p1_poc\sam2_prompt.json" `
    --output-mask "$env:TEMP\3dgs_p1_poc\sam2_mask.png" `
    --exclude-object `
    --checkpoint "D:\cxkf\tools\ai_cache\checkpoints\sam2.1_hiera_small.pt" `
    --checkpoint-sha256 "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38" `
    --cache-dir "D:\cxkf\tools\ai_cache"
  ```
- **实测结果**：
  - 退出码：`0`，耗时 `9.79s`
  - 预测分数 `0.9453125`，输出 `L` 单通道灰度 PNG（`2160×3840`，像素值仅含 `[0, 255]`），排除前景像素 `634,337`（占比 `7.65%`）。

## 3. `brush-js` WebGPU 训练迁移与端到端实机验收 (2026-12-02)

### 3.1 内置 WASM 制品与运行时校验基线

- **WASM 引擎清单**（[brush-wasm-manifest.json](file:///D:/cxkf/rust/project/3DGS/src/brush-wasm/brush-wasm-manifest.json)）：
  - Crate：`brush-js 1.0.0`（WebGPU），上游 `ArthurBrussee/brush` 提交 `d43bd1e6b232c4d85112bdf7ad1c317b3973915e`
  - 构建方式：`wasm-pack build apps/brush-js --target bundler --release --out-dir ../../src/brush-wasm`（`wasm-pack 0.15.1`、`rustc 1.99.1`、`wasm-opt -Oz --converge`）
  - `brush_js_bg.wasm`：`37,365,342` bytes，固定 SHA-256 = `821fa051509a7c79ca6e74325c9701513c117c2a88554c5465c72887b8ec388c`
  - `brush_js_bg.js`：`83,343` bytes，SHA-256 = `109e57c03bee5736eb4c9392c89831f2a3211523d3f61840bb202906a20a37c3`
  - `brush_js.js`：`373` bytes，SHA-256 = `ec95a8241b266d14348c007e25ccdb2bb256346a2d03fefb32e7173c8b32c84a`
- **校验行为**：
  - 开发态（`tauri::is_dev()`）直接对磁盘 `src/brush-wasm/brush_js_bg.wasm` 计算 SHA-256；发布包（非 `dev` 模式）通过 `AppHandle::asset_resolver()` 解压并计算内嵌 `brush_js_bg-*.wasm` 资产的真实 SHA-256；若运行时无法读取到 WASM 字节，返回 `brushSha256 = null`、`brushPinnedMatch = false`，不再通过比对编译期常量误报“已校验”。
  - `train_config.json` 持久化在准备阶段（`prepare_web_train`）、配置解析阶段（`update_web_train_config`）与完成阶段（`complete_web_train`）均严格传播 I/O 错误，前端不再吞掉配置保存失败异常。

### 3.2 `demo2` 完整 WebGPU 训练端到端实测结果 (`version_006` / `run_006`)

- **运行方式**：在 Tauri 2 WebView2 桌面端真实工作台界面打开项目 `demo2`（[demo2](file:///D:/cxkf/rust/project/3DGS/src-tauri/target/debug/projects/demo2)），基于几何版本 `geo_007_vggt`（24 帧，前馈 VGGT 重建）启动 WebGPU 训练至自然收敛并完成 PLY 导出与数据库落盘。
- **WebGPU 适配器与数据切分**：
  - `webGpuAdapter`：`vendor = "nvidia"`，`architecture = "lovelace"`（RTX 4060 Laptop GPU）
  - 数据集切分：`24` 帧 → `21` 训练视角 / `3` 验证视角（`eval-split-every = 10`）
- **训练参数**：
  - `total-train-iters = 1000`、`max-resolution = 1920`、`max-splats = 10000000`、`sh-degree = 3`、`eval-every = 500`、`eval-split-every = 10`、`seed = 42`
- **实测训练与评估指标**：
  - Eval @ Step `500`：`PSNR = 14.20 dB`，`SSIM = 0.801`
  - Eval @ Step `1000`：`PSNR = 15.79 dB`（精确值 `15.78815746307373`），`SSIM = 0.822`（精确值 `0.8217723369598389`）
  - 训练耗时：`532.58s`（~1.88 it/s，含 1920px 分辨率下 WebGPU/CubeCL 首轮着色器编译与每 200 步 Refine）
  - 最终高斯点数：`15,621`（`finalShDegree = 3`，`sceneScale = 0.23978564143180847`）
- **产物与配置落盘校验**：
  - 导出模型：`models/version_006/point_cloud.ply`（`format binary_little_endian 1.0`，`element vertex 15621`，`SH degree: 3`，大小 `3,688,139` bytes / `3.52 MB`）
  - 模型 SHA-256：`f65691f3aab4af3ad141418421947ac71fe0a483a3ee50cbfb96e2808af70954`
  - 训练配置：已同时写入 [training/run_006/train_config.json](file:///D:/cxkf/rust/project/3DGS/src-tauri/target/debug/projects/demo2/training/run_006/train_config.json) 与 [models/version_006/train_config.json](file:///D:/cxkf/rust/project/3DGS/src-tauri/target/debug/projects/demo2/models/version_006/train_config.json)（`status = "completed"`，完整记录 `initialBrushConfig`、`resolvedBrushConfig`、`requestedParams`、`brushWasm`、`webGpuAdapter`、`elapsedSecs`、`finalSplatCount`、`lastPsnr`、`lastSsim`、`plySha256`、`plySizeBytes`）
  - 项目数据库：`project.db` `model_versions` 表新增 `version_006`（`name = "V6"`，`engine = "brush-webgpu"`，`total_steps = 1000`，`geometry_run_id = "geo_007_vggt"`）。
