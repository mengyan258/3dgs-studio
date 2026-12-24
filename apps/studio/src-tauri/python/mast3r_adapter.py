"""Optional offline MASt3R inference. The model and its source are not bundled."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

from vggt_adapter import (
    build_parser,
    collect_input_images,
    compat_batch_np_matrix_to_pycolmap_wo_track,
    emit_event,
    sha256_file,
    validate_colmap_sparse,
)


def load_backend(repo: Path):
    # Never pass a missing filename to from_pretrained. Its other overload
    # accepts model IDs and can try to download files.
    if not (repo / "mast3r" / "model.py").is_file():
        raise FileNotFoundError("缺少本地 MASt3R 仓库")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(repo.resolve()))
    import pycolmap
    import torch
    from mast3r.model import AsymmetricMASt3R
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment

    if not torch.cuda.is_available() or not hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame"):
        raise RuntimeError("MASt3R 需要 CUDA 及 pycolmap 4.x")
    return AsymmetricMASt3R, sparse_global_alignment


def prepare_views(entries):
    """Preserve raw JPEG axes and the full field of view for reprojection."""
    import numpy as np
    import torch
    from PIL import Image

    views = []
    for index, item in enumerate(entries):
        w, h = item["width"], item["height"]
        scale = 512 / max(w, h)
        size = tuple(max(16, 16 * round(dim * scale / 16)) for dim in (w, h))
        with Image.open(item["path"]) as source:
            pixels = np.asarray(source.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
        views.append({
            "idx": index, "instance": item["path"],
            "img": torch.from_numpy(pixels / 127.5 - 1).permute(2, 0, 1)[None],
            "true_shape": np.array([[size[1], size[0]]], dtype=np.int32),
        })
    return views


def export_scene(scene, entries, threshold, budget, seed, output):
    import numpy as np

    points, depths, confidence = scene.get_dense_pts3d(clean_depth=True)
    rng = np.random.default_rng(seed)
    xyzs, xyfs, colors, cameras, calibrations = [], [], [], [], []
    if len(entries) != len(scene.imgs) or budget < len(entries):
        raise ValueError("请确保模型视图与输入一致，且点数上限不少于输入帧数")
    for i, entry in enumerate(entries):
        rgb = scene.imgs[i]
        h, w = rgb.shape[:2]
        sx, sy = entry["width"] / w, entry["height"] / h
        k = scene.intrinsics[i].detach().cpu().numpy().astype(np.float64)
        k[0] *= sx
        k[1] *= sy
        pose = scene.get_im_poses()[i].detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(pose).all() or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("MASt3R 输出的相机参数无效")
        cameras.append(np.linalg.inv(pose)[:3])
        calibrations.append(k)
        xyz = points[i].detach().cpu().numpy().reshape(-1, 3)
        depth = depths[i].detach().cpu().numpy().ravel()
        score = confidence[i].detach().cpu().numpy().ravel()
        good = (np.isfinite(xyz).all(axis=1) & np.isfinite(depth) & (depth > 0)
                & np.isfinite(score) & (score >= threshold))
        ids = np.flatnonzero(good)
        limit = budget // len(entries)
        if len(ids) > limit:
            ids = rng.choice(ids, limit, replace=False)
        xyzs.append(xyz[ids])
        colors.append(np.rint(255 * rgb.reshape(-1, 3)[ids]).clip(0, 255).astype(np.uint8))
        xyfs.append(np.column_stack((((ids % w) + 0.5) * sx, ((ids // w) + 0.5) * sy, np.full(len(ids), i))))
    if not any(len(x) for x in xyzs):
        raise ValueError("没有达到置信度阈值的有效点，请检查重叠区域或降低阈值")
    rec = compat_batch_np_matrix_to_pycolmap_wo_track(
        np.concatenate(xyzs), np.concatenate(xyfs), np.concatenate(colors),
        np.stack(cameras), np.stack(calibrations),
        (entries[0]["width"], entries[0]["height"]),
    )
    for idx, item in enumerate(entries, start=1):
        rec.images[idx].name = item["datasetFileName"]
        camera = rec.cameras[rec.images[idx].camera_id]
        camera.width, camera.height = item["width"], item["height"]
    output.mkdir(exist_ok=True, parents=True)
    rec.write(str(output))


def run(args, report):
    report("load_model", "校验本地 MASt3R 权重", 2)
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    if not checkpoint.is_file() or sha256_file(checkpoint) != args.checkpoint_sha256:
        raise ValueError("MASt3R 权重 SHA-256 不匹配")
    model_cls, align = load_backend(Path(args.repo))
    import pycolmap
    import torch

    torch.manual_seed(args.seed)
    entries = collect_input_images(Path(args.images_dir), Path(args.manifest), None)
    if len(entries) < 2:
        raise ValueError("需要至少两张可读取的照片")
    views = prepare_views(entries)
    # Bound memory for long sequences. Within a short sequence match all
    # pairs, otherwise include four neighbours on each side.
    pairs = [(a, b) for a in views for b in views
             if a is not b and (len(views) <= 10 or abs(a["idx"] - b["idx"]) <= 4)]
    root = Path(args.output_dir)
    model = model_cls.from_pretrained(str(checkpoint)).to("cuda").eval()
    report("infer", f"正在匹配 {len(entries)} 张照片并做全局对齐", 15)
    with tempfile.TemporaryDirectory(dir=root, prefix="mast3r-") as cache:
        scene = align([v["instance"] for v in views], pairs, cache, model, device="cuda",
                      lr1=0.07, niter1=300, lr2=0.01, niter2=150, opt_depth=True)
        report("export", "正在生成 COLMAP 稀疏模型", 85)
        sparse = root / "dataset" / "sparse" / "0"
        export_scene(scene, entries, args.conf_thres, args.max_points, args.seed, sparse)
    report("validate", "正在核对原图尺寸、相机和点云", 95)
    validate_colmap_sparse(sparse, entries)
    info = {
        "pythonVersion": platform.python_version(), "pytorchVersion": torch.__version__,
        "pycolmapVersion": pycolmap.__version__, "checkpointId": checkpoint.stem,
        "checkpointPath": str(checkpoint), "checkpointSha256": args.checkpoint_sha256,
        "checkpointLicense": "CC BY-NC-SA 4.0 and MASt3R CHECKPOINTS_NOTICE",
    }
    (root / "mast3r_meta.json").write_text(json.dumps({"toolInfo": info}), encoding="utf-8")
    report("done", "MASt3R 推理完成", 100, peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20)


def main():
    # Reuse the Studio geometry CLI and its progress protocol.
    parser = build_parser(mast3r=True)
    args = parser.parse_args()
    if args.command == "probe":
        try:
            with contextlib.redirect_stdout(sys.stderr):
                load_backend(Path(args.repo))
            print(json.dumps({"ready": True}))
        except Exception as exc:
            print(json.dumps({"ready": False, "error": str(exc)}))
        return 0

    def report(stage, message, progress, **kwargs):
        emit_event(project_id=args.project_id, run_id=args.run_id, stage=stage,
                   status="failed" if "error_code" in kwargs else "running",
                   message=message, progress=progress, extra={"type": "mast3r-event"}, **kwargs)

    try:
        run(args, report)
        return 0
    except Exception as exc:
        oom = "out of memory" in str(exc).lower()
        report("infer", str(exc), None, error_code="CUDA_OOM" if oom else "MAST3R_ERROR")
        return 2 if oom else 1


if __name__ == "__main__":
    sys.exit(main())
