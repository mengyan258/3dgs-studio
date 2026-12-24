将需要随安装包一起发布的外部工具与离线 AI 运行时统一放入此目录（Git 已忽略大型二进制内容）：
- brush/                (brush_app.exe 或 brush.exe)
- ffmpeg/               (ffmpeg.exe)
- colmap/               (colmap.exe 及相关 DLL)
- ai_python/            (独立可迁移 Python 运行时 + PyTorch CUDA + vggt + sam2 + pycolmap)
- ai_cache/checkpoints/ (vggt_1b_model.pt, sam2.1_hiera_small.pt 等预打包权重)

MASt3R 可选研究环境（独立于常规 AI-Pack）
使用前核对 https://github.com/naver/mast3r 的 LICENSE 和 CHECKPOINTS_NOTICE。
仅在获得所需授权的本机准备，勿将该目录中的受限资源打入通用完整包。
工具区 mast3r/ 放可信的官方源码及递归子模块（含 dust3r），依赖按源码 requirements
预装进同一 ai_python/，使用 CUDA、PyTorch 及 pycolmap 4.x。ai_cache/checkpoints/
中放 MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth 和同名追加 .sha256 的
可信来源校验文件（首字段为 64 位十六进制）。仅在本机明确选择该引擎后加载权重。

开发态与打包说明：
1. 日常 `pnpm tauri dev` / `cargo test` 会直接读取本目录，主 `tauri.conf.json` 默认不再将本目录镜像复制到 `target/`，避免重复占用 11+ GB 磁盘空间。
2. 如需通过 Tauri 一并打包本目录，可使用 `pnpm tauri:build:full`（传入 `src-tauri/tauri.bundle.conf.json` 覆盖 `bundle.resources`）。
3. 注意：若本目录含 PyTorch CUDA 与 VGGT 权重超过 2 GB，Windows 标准 NSIS 安装器会受 2 GB 单文件上限限制，正式分发完整离线包时建议由 Inno Setup / WiX 多卷 CAB / 外置压缩包直接打包本目录。
