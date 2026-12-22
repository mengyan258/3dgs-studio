# 3DGS Studio 冒烟测试指南

更新日期为 2026-12-20。本文提供前端构建、Rust 回归、桌面主流程和场景验收的执行方法。各用例结果需另行记录。

## 1. 如何选择检查

| 改动范围 | 建议检查 |
|---|---|
| 页面、布局、快捷键 | 前端类型与构建，桌面用例 D01、D03、D08、D10，以及变更页面 |
| 项目、数据库、模型处理 | Rust 库测试，D02、D07–D09，旧项目重复打开 |
| 训练与冻结输入 | Rust 库测试、GPU 续训测试，D04–D07、D12 |
| LS 大场景分块 | 按[专项用例](../实现方案/LS-大场景/验收用例.md)分阶段执行，并回归普通训练及原生 LOD 边界 |
| 工具探测、资源与打包 | D01、D04、D05、D11，记录开发与发布环境差异 |
| 模型库和场景编辑 | 首先通过现有流程回归，再按第 5 节对照实际已实现阶段测试 |

## 2. 命令与覆盖边界

按[开发环境](../../README.md#开发环境)准备依赖，在仓库根目录执行。前端脚本来自 [package.json](../../apps/studio/package.json)，原生检查入口见 [Cargo.toml](../../apps/studio/src-tauri/Cargo.toml)。

```sh
pnpm --dir apps/studio exec tsc --noEmit
pnpm build
cargo check --manifest-path apps/studio/src-tauri/Cargo.toml
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib
```

按问题选择过滤用例。核对输出的实际运行数量，过滤结果为 0 项时检查测试名称。

```sh
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib test_db_migration_idempotent_and_legacy_registration
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib test_native_startup_recovery_and_idempotent_registration
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib checkpoint_resume_preserves_source_and_uses_frozen_inputs
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib failed_run_offers_latest_valid_autosave_and_effective_limits
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib checkpoint_list_skips_truncated_files_and_orders_latest_first
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml -p brush-engine rolling_checkpoint_schedule_avoids_eval_refine_and_final_steps
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib model_initial_view_persists_per_model_and_survives_project_move
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml --lib test_analyze_and_process_binary_ply
```

测试定义见[项目存储](../../apps/studio/src-tauri/src/project_store.rs)、[续训](../../apps/studio/src-tauri/src/training/checkpoints.rs)和 [PLY 处理](../../apps/studio/src-tauri/src/ply_processor.rs)。真实 GPU 续训测试在 [brush-engine](../../apps/studio/src-tauri/crates/brush-engine/src/engine.rs) 中默认忽略，需要可用的 GPU 和足够的空闲显存，单独执行。

```sh
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml -p brush-engine test_native_checkpoint_continues_from_saved_model_and_iteration -- --ignored
cargo test --manifest-path apps/studio/src-tauri/Cargo.toml -p brush-engine test_stage_b_minimal_native_training_and_ply_export -- --ignored
```

桌面交互用 `pnpm tauri dev`。`pnpm dev` 仅启动前端，适用于无需原生接口的页面检查。Tauri 文件框、SQLite、进程调度、GPU 与关闭恢复需在桌面环境实测。仓库现有脚本未提供 `test:e2e` 入口。

## 3. 测试数据

- 一份空测试目录、一份可丢弃的旧项目副本。确认副本中的外部引用、训练与输出路径指向测试数据。覆盖、删除和移动用例使用专门准备的副本。
- 一组已知可重建的重叠照片，另备少量补拍图、匹配尺寸的遮罩及一份缺图的遮罩集。按测试范围准备短视频、COLMAP、FFmpeg 和可选 AI-Pack。
- 一个可正常查看的高斯 PLY、一个截断文件、一个已完成训练且保留冻结输入的模型版本。记录原始点数、版本号、步数、来源和文件指纹。
- UI 使用长中文显示名、长路径、空列表、单条和多批次列表。涉及外部工具的路径遵循现有项目路径限制。

<a id="desktop"></a>

## 4. 桌面主流程

| ID | 操作 | 通过标准 |
|---|---|---|
| D01 | 启动、打开工具设置、查看版本、最小化和恢复 | 标题栏可拖动，窗口按钮可用，工具状态符合实际，缺失工具有明确入口 |
| D02 | 创建测试项目，关闭后重开，再连续打开旧项目两次 | 项目可识别，批次、几何、模型记录无重复，缺失历史绑定可辨认 |
| D03 | 导入照片，切换批次和筛选，打开大图，用方向键与空格修改保留状态 | 当前图和计数同步，返回列表后确认实际状态；原生选择框取消时无新增批次 |
| D04 | 运行 COLMAP，查看点云和照片注册报告，再基于已有几何增量续建 | 能区分基础与新版本，注册数与报告一致，切回旧版本仍可查看 |
| D05 | 导入不完整遮罩，查看覆盖率，编辑、保存并重新打开 | 缺失项可定位，编辑结果与选中图对应。配置 AI-Pack 后另测 SAM 2 和 VGGT |
| D06 | 启动短训练，暂停、继续，在目标步前执行「保存并停止训练」 | 记录实际保存步数，确认模型可打开且可被续训列表识别。预览失效时单独核对后端状态 |
| D07 | 修改素材保留选择，再选择原版本续训到更高总步数 | 原有冻结输入与版本沿用，步数从保存进度恢复，完成后仅保留一条该版本登记 |
| D08 | 切换两个模型，保存初始视角，框选删除、撤销、裁剪并另存为 | 视角跟随对应模型；重开输出核对点数和变换，另存操作后源文件指纹相同 |
| D09 | 分别导出 PLY、SPLAT、KSplat、SPZ，取消一次保存框，尝试读取截断文件 | 输出文件可用相应格式读取器核对；取消不产生新文件；坏文件明确报错，下一个正常文件能打开 |
| D10 | 在 1440 × 900、1280 × 720、1100 × 720 及高 DPI 下切页、输入中文、拖动视口、打开弹窗 | 主操作可达；无整页溢出；焦点可见；框选与指针吻合；编辑文本时不误删模型或移动相机 |
| D11 | 在目标平台启动安装后的应用，检查工具、打开旧项目、加载模型 | 记录平台和包类型，验证资源解析与用户目录写入；Core 与附加 AI 资源分别记录 |
| D12 | 在可丢弃的普通非 LOD 训练中设置总步数超过 1,100，等第 100 步快照写完，再观察下一次保存。用失败运行测试副本检查重开与续训 | 写入中的文件不充当成功快照。记录实际成功或跳过的步数。模拟存在有效文件和仅有损坏文件两种情况，只列有效进度。核对续训后的分辨率、点数上限和原始输入，原生 LOD 不进入该续训列表 |

<a id="scenes"></a>

## 5. 模型库与独立场景回归

工作台、模型库、场景保存和合并导出已有[代码入口](../开发指南/工作台与原生能力接入.md)。下列阶段沿用 WB 方案的历史分组，编号指向[第 9 节验收表](../实现方案/2026-12-18-工作台重构与跨项目模型拼接.md#acceptance)。先检查现有行为，按用例记录通过、缺口或未覆盖，不能根据阶段名称推断实现程度。

- P0 技术验证先记录双模型渲染与资源占用，核对 A09、A10、A13 的相关部分。
- P1 覆盖 A02、A04、A11、A12 中的索引、后台任务、布局和旧入口。
- P2 增加 A01、A03、A05–A08 的对象引用、重开、续训和中断恢复。P3 补齐编辑与导出后完整执行 A01–A13。
- P4 为对应点配准增加已知变换、三点共线、错误配对、取消预览与一次撤销。记录各点残差和预期变换，判定阈值随测试数据标定。

## 6. 记录方式

每次验证标明提交或构建版本、系统、GPU、缩放、数据规格、步骤、期望与实际结果。状态使用「通过」「失败」「未执行」「不适用」。缺少 GPU、工具或发布包时写明未覆盖范围。失败记录保留最短复现路径、对应日志和必要的截图，注明源文件、输出文件与项目记录是否一致。
