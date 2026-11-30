将需要随安装包一起发布的外部工具放入此目录：
- brush/  (brush_app.exe 或 brush.exe)
- ffmpeg/ (ffmpeg.exe)
- colmap/ (colmap.exe 及相关 DLL)

执行 `pnpm tauri build` 时，Tauri 会自动将本目录打包到最终安装目录的 tools/ 下。
