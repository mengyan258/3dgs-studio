#!/usr/bin/env python3
"""
3DGS Studio - VGGT Geometry Reconstruction Adapter
Standalone & Tauri-managed CLI that exports validated COLMAP sparse datasets
from VGGT feed-forward predictions (with optional pycolmap Bundle Adjustment).

Emits structured JSON Lines events on stdout for Tauri ProcessManager.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VGGT_PINNED_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
DEFAULT_HF_REPO = "facebook/VGGT-1B"
DEFAULT_HF_FILENAME = "model.pt"
DEFAULT_LICENSE_NOTE = (
    "VGGT-1B default checkpoint is licensed for non-commercial research use; "
    "commercial deployments must configure an authorized commercial checkpoint (e.g. VGGT-1B-Commercial)."
)


def emit_event(
    *,
    project_id: str,
    run_id: str,
    stage: str,
    status: str,
    message: str,
    progress: Optional[float] = None,
    peak_vram_mb: Optional[float] = None,
    error_code: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "type": "vggt-event",
        "projectId": project_id,
        "runId": run_id,
        "stage": stage,
        "status": status,
        "message": message,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if progress is not None:
        payload["progress"] = round(float(progress), 2)
    if peak_vram_mb is not None:
        payload["peakVramMb"] = round(float(peak_vram_mb), 2)
    if error_code:
        payload["errorCode"] = error_code
    if extra:
        payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def probe_environment(
    checkpoint_path: Optional[str] = None,
    vggt_repo: Optional[str] = None,
) -> Dict[str, Any]:
    if vggt_repo and os.path.isdir(vggt_repo) and vggt_repo not in sys.path:
        sys.path.insert(0, vggt_repo)

    info: Dict[str, Any] = {
        "pythonVersion": sys.version.split()[0],
        "pythonExecutable": sys.executable,
        "pytorchVersion": None,
        "cudaAvailable": False,
        "cudaVersion": None,
        "gpuName": None,
        "vramTotalMb": None,
        "deviceCapability": None,
        "vggtAvailable": False,
        "vggtVersion": None,
        "vggtImportError": None,
        "vggtCommit": VGGT_PINNED_COMMIT,
        "pycolmapVersion": None,
        "lightglueAvailable": False,
        "checkpointPath": checkpoint_path,
        "checkpointExists": False,
        "checkpointSha256": None,
        "licenseNote": DEFAULT_LICENSE_NOTE,
    }

    try:
        import torch  # type: ignore

        info["pytorchVersion"] = getattr(torch, "__version__", None)
        info["cudaAvailable"] = bool(torch.cuda.is_available())
        info["cudaVersion"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpuName"] = props.name
            info["vramTotalMb"] = round(props.total_memory / (1024 * 1024), 1)
            cap = torch.cuda.get_device_capability(0)
            info["deviceCapability"] = f"{cap[0]}.{cap[1]}"
    except Exception as e:
        info["pytorchError"] = str(e)

    try:
        import pycolmap  # type: ignore

        info["pycolmapVersion"] = getattr(pycolmap, "__version__", "installed")
    except Exception as e:
        info["pycolmapError"] = str(e)

    try:
        from vggt.models.vggt import VGGT  # type: ignore  # noqa: F401

        info["vggtAvailable"] = True
    except Exception as e:
        info["vggtImportError"] = str(e)
    else:
        try:
            dist = distribution("vggt")
            installed = Path(dist.locate_file("vggt/models/vggt.py")).resolve()
            loaded = Path(sys.modules["vggt.models.vggt"].__file__).resolve()
            if installed == loaded:
                info["vggtVersion"] = dist.version
        except (PackageNotFoundError, OSError):
            pass

    try:
        import lightglue  # type: ignore  # noqa: F401

        info["lightglueAvailable"] = True
    except Exception:
        info["lightglueAvailable"] = False

    resolved_ckpt = resolve_existing_checkpoint(checkpoint_path)
    if resolved_ckpt is not None and resolved_ckpt.is_file():
        info["checkpointPath"] = str(resolved_ckpt)
        info["checkpointExists"] = True
        try:
            # Skip slow full SHA256 during quick probe unless file size < 6GB (5GB model takes ~4-5s; compute on run, report size on probe)
            info["checkpointSizeBytes"] = resolved_ckpt.stat().st_size
        except Exception:
            pass

    return info


def resolve_existing_checkpoint(
    checkpoint_arg: Optional[str], cache_dir: Optional[str] = None
) -> Optional[Path]:
    if checkpoint_arg:
        p = Path(checkpoint_arg)
        if p.is_file():
            return p

    # Check explicit cache_dir and bundled <install_dir>/tools/ai_cache/checkpoints/
    candidate_dirs: List[Path] = []
    if cache_dir:
        candidate_dirs.append(Path(cache_dir) / "checkpoints")
    script_dir = Path(__file__).resolve().parent
    candidate_dirs.extend(
        [
            script_dir.parent / "tools" / "ai_cache" / "checkpoints",
            script_dir.parent.parent / "tools" / "ai_cache" / "checkpoints",
            Path(sys.executable).resolve().parent.parent / "ai_cache" / "checkpoints",
        ]
    )
    for cdir in candidate_dirs:
        if cdir.is_dir():
            for name in ("vggt_1b_model.pt", "model.pt", "vggt_1b.pt"):
                cand = cdir / name
                if cand.is_file():
                    return cand

    # Check standard HF cache locations
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore

        cached = try_to_load_from_cache(repo_id=DEFAULT_HF_REPO, filename=DEFAULT_HF_FILENAME)
        if isinstance(cached, str) and os.path.isfile(cached):
            return Path(cached)
    except Exception:
        pass
    # Check torch hub cache
    hub_dir = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
    if hub_dir.is_dir():
        for name in ("model.pt", "vggt_1b.pt"):
            cand = hub_dir / name
            if cand.is_file():
                return cand
    return None


def download_or_load_checkpoint(
    checkpoint_arg: Optional[str],
    expected_sha256: Optional[str],
    cache_dir: Optional[str],
    project_id: str,
    run_id: str,
) -> Tuple[Path, str]:
    if checkpoint_arg:
        p = Path(checkpoint_arg)
        if not p.is_file():
            raise FileNotFoundError(f"指定的 VGGT 权重文件不存在: {checkpoint_arg}")
        ckpt_path = p
    else:
        existing = resolve_existing_checkpoint(None, cache_dir)
        if existing is not None:
            ckpt_path = existing
        else:
            emit_event(
                project_id=project_id,
                run_id=run_id,
                stage="load_model",
                status="running",
                message=f"正在从 HuggingFace ({DEFAULT_HF_REPO}) 下载 VGGT 权重...",
            )
            from huggingface_hub import hf_hub_download  # type: ignore

            dl_path = hf_hub_download(
                repo_id=DEFAULT_HF_REPO,
                filename=DEFAULT_HF_FILENAME,
                cache_dir=cache_dir or None,
            )
            ckpt_path = Path(dl_path)

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="load_model",
        status="running",
        message=f"正在校验 VGGT 权重 SHA-256: {ckpt_path.name}",
    )
    actual_sha = sha256_file(ckpt_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"VGGT 权重 SHA-256 校验失败: 期望 {expected_sha256}, 实际 {actual_sha}"
        )
    return ckpt_path, actual_sha


def collect_input_images(
    images_dir: Optional[Path],
    manifest_path: Optional[Path],
    max_frames: Optional[int],
) -> List[Dict[str, Any]]:
    from PIL import Image  # type: ignore

    entries: List[Dict[str, Any]] = []
    if manifest_path and manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_items = data if isinstance(data, list) else data.get("images", [])
        for item in raw_items:
            if images_dir is not None and item.get("datasetFileName"):
                # Use the exact materialized bytes that the run has hashed.
                p = images_dir / item["datasetFileName"]
                if p.resolve().parent != images_dir.resolve() or not p.is_file():
                    raise ValueError(f"缺少重建快照的图像文件: {p.name}")
            else:
                p = Path(item.get("datasetPath") or item.get("sourcePath") or item.get("path"))
                if not p.is_absolute() and images_dir is not None:
                    p = images_dir / p.name
            if p.is_file():
                entries.append(
                    {
                        "mediaId": item.get("mediaId"),
                        "batchId": item.get("batchId"),
                        "originalFileName": item.get("originalFileName", p.name),
                        "datasetFileName": item.get("datasetFileName", p.name),
                        "path": str(p),
                    }
                )
    elif images_dir and images_dir.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
        files = sorted(
            [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
            key=lambda x: x.name,
        )
        for p in files:
            entries.append(
                {
                    "mediaId": None,
                    "batchId": None,
                    "originalFileName": p.name,
                    "datasetFileName": p.name,
                    "path": str(p),
                }
            )
    else:
        raise ValueError("必须提供有效的 --images-dir 或 --manifest")

    if not entries:
        raise ValueError("输入目录中没有找到可用的图片")

    if max_frames and max_frames > 0 and len(entries) > max_frames:
        # Uniform temporal sampling preserving endpoints
        idxs = [
            round(i * (len(entries) - 1) / (max_frames - 1)) if max_frames > 1 else 0
            for i in range(max_frames)
        ]
        # Deduplicate while preserving order
        seen = set()
        sampled = []
        for idx in idxs:
            if idx not in seen:
                seen.add(idx)
                sampled.append(entries[idx])
        entries = sampled

    # Verify all images open cleanly & record true dimensions
    for item in entries:
        p = Path(item["path"])
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            w, h = im.size
        if w <= 0 or h <= 0:
            raise ValueError(f"无效的图片尺寸 ({w}x{h}): {p}")
        item["width"] = int(w)
        item["height"] = int(h)

    return entries


def validate_colmap_sparse(sparse_dir: Path, image_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    import pycolmap  # type: ignore
    import numpy as np  # type: ignore

    rec = pycolmap.Reconstruction(str(sparse_dir))
    expected_names = {item["datasetFileName"]: item for item in image_entries}

    if rec.num_reg_images() == 0:
        raise ValueError("导出的注册相机数为 0")

    reg_names = []
    cam_centers = []
    for img_id, img in rec.images.items():
        if img.name not in expected_names:
            raise ValueError(f"COLMAP 图像名不在输入清单中: {img.name}")
        reg_names.append(img.name)

        cam = rec.cameras[img.camera_id]
        exp_item = expected_names[img.name]
        if int(cam.width) != int(exp_item["width"]) or int(cam.height) != int(exp_item["height"]):
            raise ValueError(
                f"相机尺寸与原图不一致 ({img.name}): "
                f"camera=({cam.width}x{cam.height}) vs image=({exp_item['width']}x{exp_item['height']})"
            )
        if not np.all(np.isfinite(cam.params)):
            raise ValueError(f"相机内参存在非有限数值 (NaN/Inf): {img.name}")

        # Check world-to-camera pose finiteness
        pose = img.cam_from_world
        if callable(pose):
            pose = pose()
        mat = pose.matrix()
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"相机外参存在非有限数值 (NaN/Inf): {img.name}")

        # Camera center in world coordinates: -R^T * t
        R = mat[:3, :3]
        t = mat[:3, 3]
        center = -R.T @ t
        if not np.all(np.isfinite(center)):
            raise ValueError(f"相机世界坐标存在非有限数值: {img.name}")
        cam_centers.append(center)

    point_count = rec.num_points3D()
    if point_count == 0:
        raise ValueError("导出的初始点云数为 0")

    reproj_errors = []
    for pt_id, pt in rec.points3D.items():
        if not np.all(np.isfinite(pt.xyz)):
            raise ValueError(f"3D 点坐标存在非有限数值: point_id={pt_id}")
        if hasattr(pt, "error") and math.isfinite(float(pt.error)) and pt.track.length() > 0:
            reproj_errors.append(float(pt.error))

    # Check simple trajectory jump anomalies
    trajectory_warnings: List[str] = []
    if len(cam_centers) >= 3:
        dists = [
            float(np.linalg.norm(cam_centers[i] - cam_centers[i - 1]))
            for i in range(1, len(cam_centers))
        ]
        med = float(np.median(dists)) if dists else 0.0
        if med > 1e-8:
            spikes = [i for i, d in enumerate(dists, start=1) if d > med * 6.0]
            if spikes:
                trajectory_warnings.append(
                    f"检测到 {len(spikes)} 处相邻相机位姿间距突变（超过中位步长 6 倍），建议检查对应关键帧重叠度或启用 BA"
                )
        else:
            trajectory_warnings.append("相邻预测相机中心几乎重合（可能存在纯旋转或静止帧），建议检查素材视差")

    if len(reg_names) < len(image_entries):
        trajectory_warnings.append(
            f"输入 {len(image_entries)} 张图片，实际注册 {len(reg_names)} 张（{len(image_entries) - len(reg_names)} 张未注册）"
        )

    return {
        "registeredImages": int(len(reg_names)),
        "totalInputImages": int(len(image_entries)),
        "coverageRatio": float(len(reg_names) / max(1, len(image_entries))),
        "pointCount": int(point_count),
        "reprojErrors": reproj_errors,
        "trajectoryWarnings": trajectory_warnings,
    }


def _build_colmap_camera_params(intri: Any, camera_type: str) -> Any:
    import numpy as np  # type: ignore

    if camera_type == "PINHOLE":
        return np.array([intri[0, 0], intri[1, 1], intri[0, 2], intri[1, 2]], dtype=np.float64)
    if camera_type == "SIMPLE_PINHOLE":
        focal = (intri[0, 0] + intri[1, 1]) / 2.0
        return np.array([focal, intri[0, 2], intri[1, 2]], dtype=np.float64)
    if camera_type == "SIMPLE_RADIAL":
        focal = (intri[0, 0] + intri[1, 1]) / 2.0
        return np.array([focal, intri[0, 2], intri[1, 2], 0.0], dtype=np.float64)
    raise ValueError(f"不支持的相机模型: {camera_type}")


def compat_batch_np_matrix_to_pycolmap_wo_track(
    points3d: Any,
    points_xyf: Any,
    points_rgb: Any,
    extrinsics: Any,
    intrinsics: Any,
    image_size: Any,
    shared_camera: bool = False,
    camera_type: str = "PINHOLE",
) -> Any:
    """pycolmap 3.x / 4.x compatible reconstruction builder without tracks."""
    import numpy as np  # type: ignore
    import pycolmap  # type: ignore

    if not hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame"):
        from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track  # type: ignore

        return batch_np_matrix_to_pycolmap_wo_track(
            points3d,
            points_xyf,
            points_rgb,
            extrinsics,
            intrinsics,
            image_size,
            shared_camera=shared_camera,
            camera_type=camera_type,
        )

    rec = pycolmap.Reconstruction()
    num_frames = len(extrinsics)
    frame_indices = points_xyf[:, 2].astype(np.int32)
    width, height = int(image_size[0]), int(image_size[1])

    camera = None
    frame_pt_indices: List[Any] = []
    for fidx in range(num_frames):
        if camera is None or not shared_camera:
            params = _build_colmap_camera_params(intrinsics[fidx], camera_type)
            camera = pycolmap.Camera(
                model=camera_type,
                width=width,
                height=height,
                params=params,
                camera_id=fidx + 1,
            )
            rec.add_camera_with_trivial_rig(camera)

        pts_in_frame = np.nonzero(frame_indices == fidx)[0]
        frame_pt_indices.append(pts_in_frame)
        p2d_list = pycolmap.Point2DList(
            [pycolmap.Point2D(np.asarray(points_xyf[idx, :2], dtype=np.float64)) for idx in pts_in_frame]
        )
        cam_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.asarray(extrinsics[fidx][:3, :3], dtype=np.float64)),
            np.asarray(extrinsics[fidx][:3, 3], dtype=np.float64),
        )
        image = pycolmap.Image(
            image_id=fidx + 1,
            name=f"image_{fidx + 1}",
            camera_id=camera.camera_id,
            points2D=p2d_list,
        )
        rec.add_image_with_trivial_frame(image, cam_from_world=cam_from_world)

    for fidx, pts_in_frame in enumerate(frame_pt_indices):
        img_id = fidx + 1
        for p2d_idx, pt_idx in enumerate(pts_in_frame):
            track = pycolmap.Track([pycolmap.TrackElement(img_id, p2d_idx)])
            rec.add_point3D(
                np.asarray(points3d[pt_idx], dtype=np.float64),
                track,
                np.asarray(points_rgb[pt_idx], dtype=np.uint8),
            )

    return rec


def compat_batch_np_matrix_to_pycolmap(
    points3d: Any,
    extrinsics: Any,
    intrinsics: Any,
    tracks: Any,
    image_size: Any,
    masks: Any = None,
    max_reproj_error: float = 8.0,
    shared_camera: bool = False,
    camera_type: str = "PINHOLE",
    points_rgb: Any = None,
) -> Tuple[Any, Any]:
    """pycolmap 3.x / 4.x compatible reconstruction builder with multi-view tracks for BA."""
    import numpy as np  # type: ignore
    import pycolmap  # type: ignore

    if not hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame"):
        from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap  # type: ignore

        return batch_np_matrix_to_pycolmap(
            points3d,
            extrinsics,
            intrinsics,
            tracks,
            image_size,
            masks=masks,
            max_reproj_error=max_reproj_error,
            shared_camera=shared_camera,
            camera_type=camera_type,
            points_rgb=points_rgb,
        )

    num_frames = len(extrinsics)
    num_pts = len(points3d)
    if num_frames == 0 or num_pts == 0:
        return None, None

    if masks is None:
        valid_mask = np.ones((num_frames, num_pts), dtype=bool)
    else:
        valid_mask = np.asarray(masks, dtype=bool).copy()

    # Check reprojection consistency before inserting tracks into COLMAP
    for fidx in range(num_frames):
        R = np.asarray(extrinsics[fidx][:3, :3], dtype=np.float64)
        t = np.asarray(extrinsics[fidx][:3, 3], dtype=np.float64)
        K = np.asarray(intrinsics[fidx], dtype=np.float64)
        cam_pts = (R @ np.asarray(points3d, dtype=np.float64).T).T + t[None, :]
        z = cam_pts[:, 2]
        safe_z = np.where(z > 1e-6, z, 1.0)
        px = K[0, 0] * (cam_pts[:, 0] / safe_z) + K[0, 2]
        py = K[1, 1] * (cam_pts[:, 1] / safe_z) + K[1, 2]
        obs = np.asarray(tracks[fidx], dtype=np.float64)
        reproj = np.hypot(px - obs[:, 0], py - obs[:, 1])
        valid_mask[fidx] &= (z > 1e-6) & np.isfinite(reproj) & (reproj <= float(max_reproj_error))

    track_lengths = np.sum(valid_mask, axis=0)
    keep_pts = np.nonzero(track_lengths >= 2)[0]
    if len(keep_pts) == 0:
        return None, valid_mask

    rec = pycolmap.Reconstruction()
    width, height = int(image_size[0]), int(image_size[1])
    camera = None
    pt_to_track_elems: Dict[int, List[Any]] = {int(p): [] for p in keep_pts}

    for fidx in range(num_frames):
        if camera is None or not shared_camera:
            params = _build_colmap_camera_params(intrinsics[fidx], camera_type)
            camera = pycolmap.Camera(
                model=camera_type,
                width=width,
                height=height,
                params=params,
                camera_id=fidx + 1,
            )
            rec.add_camera_with_trivial_rig(camera)

        obs_pts = [int(p) for p in keep_pts if valid_mask[fidx, p]]
        p2d_list = pycolmap.Point2DList(
            [pycolmap.Point2D(np.asarray(tracks[fidx, p], dtype=np.float64)) for p in obs_pts]
        )
        for p2d_idx, p in enumerate(obs_pts):
            pt_to_track_elems[p].append(pycolmap.TrackElement(fidx + 1, p2d_idx))

        cam_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.asarray(extrinsics[fidx][:3, :3], dtype=np.float64)),
            np.asarray(extrinsics[fidx][:3, 3], dtype=np.float64),
        )
        image = pycolmap.Image(
            image_id=fidx + 1,
            name=f"image_{fidx + 1}",
            camera_id=camera.camera_id,
            points2D=p2d_list,
        )
        rec.add_image_with_trivial_frame(image, cam_from_world=cam_from_world)

    for p in keep_pts:
        elems = pt_to_track_elems[int(p)]
        if len(elems) < 2:
            continue
        rgb = (
            np.asarray(points_rgb[p], dtype=np.uint8)
            if points_rgb is not None
            else np.array([128, 128, 128], dtype=np.uint8)
        )
        rec.add_point3D(
            np.asarray(points3d[p], dtype=np.float64),
            pycolmap.Track(elems),
            rgb,
        )

    return rec, valid_mask


def rescale_and_rename_reconstruction(
    reconstruction: Any,
    base_names: List[str],
    original_coords_np: Any,
    img_size: int,
    shift_point2d_to_original_res: bool,
    shared_camera: bool,
) -> Any:
    import numpy as np  # type: ignore

    # Map image_id -> index in base_names (1-based in VGGT pycolmap conversion)
    rescaled_cam_ids = set()
    for pyimageid in sorted(reconstruction.images.keys()):
        idx = pyimageid - 1
        if idx < 0 or idx >= len(base_names):
            raise ValueError(f"pyimageid={pyimageid} 超出输入图片范围 (0..{len(base_names)})")

        pyimage = reconstruction.images[pyimageid]
        pycamera = reconstruction.cameras[pyimage.camera_id]
        pyimage.name = base_names[idx]

        real_image_size = original_coords_np[idx, -2:]  # [W, H]
        resize_ratio = float(max(real_image_size)) / float(img_size)

        if not shared_camera or pyimage.camera_id not in rescaled_cam_ids:
            pred_params = copy.deepcopy(pycamera.params)
            pred_params = pred_params * resize_ratio
            real_pp = real_image_size / 2.0
            pred_params[-2:] = real_pp
            pycamera.params = pred_params
            pycamera.width = int(round(float(real_image_size[0])))
            pycamera.height = int(round(float(real_image_size[1])))
            rescaled_cam_ids.add(pyimage.camera_id)

        if shift_point2d_to_original_res and len(pyimage.points2D) > 0:
            top_left = original_coords_np[idx, :2]
            for point2D in pyimage.points2D:
                point2D.xy = (np.asarray(point2D.xy) - top_left) * resize_ratio

    return reconstruction


def run_reconstruction(args: argparse.Namespace) -> int:
    start_time = time.time()
    project_id = args.project_id or "standalone"
    run_id = args.run_id or f"vggt_{int(start_time)}"

    if args.vggt_repo and os.path.isdir(args.vggt_repo) and args.vggt_repo not in sys.path:
        sys.path.insert(0, args.vggt_repo)

    output_dir = Path(args.output_dir).resolve()
    dataset_dir = output_dir / "dataset"
    dataset_images_dir = dataset_dir / "images"
    sparse_zero_dir = dataset_dir / "sparse" / "0"
    raw_dir = output_dir / "raw"
    logs_dir = output_dir / "logs"
    for d in (dataset_images_dir, sparse_zero_dir, raw_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="prepare",
        status="running",
        message="正在校验输入图片清单与硬件环境...",
        progress=2.0,
    )

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    import trimesh  # type: ignore
    import pycolmap  # type: ignore

    # Seed everything deterministically
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    images_dir_arg = Path(args.images_dir).resolve() if args.images_dir else None
    manifest_arg = Path(args.manifest).resolve() if args.manifest else None
    image_entries = collect_input_images(images_dir_arg, manifest_arg, args.max_frames)

    # Materialize images into dataset/images if not already there (guard against NTFS hardlinks!)
    materialized_paths: List[str] = []
    base_names: List[str] = []
    for item in image_entries:
        src = Path(item["path"])
        dst = dataset_images_dir / item["datasetFileName"]
        already_same = dst.exists() and (
            src.resolve() == dst.resolve() or os.path.samefile(src, dst)
        )
        if not already_same:
            if dst.exists():
                dst.unlink()
            shutil.copy2(src, dst)
        materialized_paths.append(str(dst))
        base_names.append(item["datasetFileName"])

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("未检测到可用 NVIDIA CUDA GPU，VGGT 首版仅支持 Windows + NVIDIA CUDA")

    if args.use_ba:
        import importlib.util

        if importlib.util.find_spec("lightglue") is None:
            raise RuntimeError(
                "VGGT 光束法平差需要工具区的 LightGlue。请关闭 BA 使用前馈模式，或使用带 LightGlue 的 AI 资源包。"
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        cap = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    else:
        dtype = torch.float32

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="load_model",
        status="running",
        message=f"正在加载 VGGT 模型 (device={device}, dtype={dtype})...",
        progress=10.0,
    )

    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.load_fn import load_and_preprocess_images_square  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore
    from vggt.utils.geometry import unproject_depth_map_to_point_map  # type: ignore
    from vggt.utils.helper import create_pixel_coordinate_grid, randomly_limit_trues  # type: ignore

    ckpt_path, ckpt_sha256 = download_or_load_checkpoint(
        args.checkpoint,
        args.checkpoint_sha256,
        args.cache_dir,
        project_id,
        run_id,
    )

    model = VGGT()
    state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict
    model.eval()
    if device == "cuda":
        model = model.to(dtype=dtype)
    model = model.to(device)

    vggt_fixed_resolution = 518
    img_load_resolution = 1024 if args.use_ba else 518

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="infer",
        status="running",
        message=f"正在运行 VGGT 几何推理 ({len(materialized_paths)} 张图片)...",
        progress=28.0,
    )

    images_tensor, original_coords = load_and_preprocess_images_square(
        materialized_paths, img_load_resolution
    )
    images_tensor = images_tensor.to(device)
    original_coords = original_coords.to(device)

    infer_images = F.interpolate(
        images_tensor,
        size=(vggt_fixed_resolution, vggt_fixed_resolution),
        mode="bilinear",
        align_corners=False,
    )

    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=dtype):
                batched = infer_images[None]
                aggregated_tokens_list, ps_idx = model.aggregator(batched)
                pose_enc = model.camera_head(aggregated_tokens_list)[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(
                    pose_enc, batched.shape[-2:]
                )
                depth_map, depth_conf = model.depth_head(
                    aggregated_tokens_list, batched, ps_idx
                )
        else:
            batched = infer_images[None]
            aggregated_tokens_list, ps_idx = model.aggregator(batched)
            pose_enc = model.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                pose_enc, batched.shape[-2:]
            )
            depth_map, depth_conf = model.depth_head(
                aggregated_tokens_list, batched, ps_idx
            )

    extrinsic_np = extrinsic.squeeze(0).cpu().numpy()
    intrinsic_np = intrinsic.squeeze(0).cpu().numpy()
    depth_map_np = depth_map.squeeze(0).cpu().numpy()
    depth_conf_np = depth_conf.squeeze(0).cpu().numpy()

    # Free VGGT weights and transformer activations immediately so downstream BA / tracking fits in 8GB VRAM
    del model, aggregated_tokens_list, ps_idx, batched, infer_images, pose_enc, extrinsic, intrinsic, depth_map, depth_conf
    if not args.use_ba:
        images_tensor = images_tensor.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()

    points_3d = unproject_depth_map_to_point_map(depth_map_np, extrinsic_np, intrinsic_np)

    # Optionally save diagnostic depth maps into raw/
    if args.save_depth_diag:
        np.savez_compressed(
            raw_dir / "depth_diagnostics.npz",
            depth_map=depth_map_np.astype(np.float16),
            depth_conf=depth_conf_np.astype(np.float16),
        )

    shared_camera = False
    if args.use_ba:
        emit_event(
            project_id=project_id,
            run_id=run_id,
            stage="ba",
            status="running",
            message="正在预测特征轨迹并运行 pycolmap 光束法平差 (BA)...",
            progress=60.0,
        )
        from vggt.dependency.track_predict import predict_tracks  # type: ignore

        image_size = np.array(images_tensor.shape[-2:])
        scale = float(img_load_resolution) / float(vggt_fixed_resolution)
        shared_camera = bool(args.shared_camera)

        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=dtype):
                pred_tracks, pred_vis_scores, pred_confs, points_3d_ba, points_rgb = predict_tracks(
                    images_tensor,
                    conf=depth_conf_np,
                    points_3d=points_3d,
                    masks=None,
                    max_query_pts=args.max_query_pts,
                    query_frame_num=args.query_frame_num,
                    keypoint_extractor="aliked+sp",
                    fine_tracking=True,
                )
        else:
            pred_tracks, pred_vis_scores, pred_confs, points_3d_ba, points_rgb = predict_tracks(
                images_tensor,
                conf=depth_conf_np,
                points_3d=points_3d,
                masks=None,
                max_query_pts=args.max_query_pts,
                query_frame_num=args.query_frame_num,
                keypoint_extractor="aliked+sp",
                fine_tracking=True,
            )

        if device == "cuda":
            torch.cuda.empty_cache()

        intrinsic_np[:, :2, :] *= scale
        track_mask = pred_vis_scores > args.vis_thresh

        reconstruction, _valid_track_mask = compat_batch_np_matrix_to_pycolmap(
            points_3d_ba,
            extrinsic_np,
            intrinsic_np,
            pred_tracks,
            image_size,
            masks=track_mask,
            max_reproj_error=args.max_reproj_error,
            shared_camera=shared_camera,
            camera_type=args.camera_type,
            points_rgb=points_rgb,
        )
        if reconstruction is None:
            raise ValueError("BA 模式未能建立有效稀疏重建（轨迹跟踪或重投影过滤后无有效结构）")

        ba_options = pycolmap.BundleAdjustmentOptions()
        pycolmap.bundle_adjustment(reconstruction, ba_options)
        reconstruction_resolution = img_load_resolution
        export_pts = points_3d_ba
        export_rgb = points_rgb
    else:
        emit_event(
            project_id=project_id,
            run_id=run_id,
            stage="export",
            status="running",
            message="正在过滤置信度点云并导出 COLMAP 格式...",
            progress=72.0,
        )
        image_size = np.array([vggt_fixed_resolution, vggt_fixed_resolution])
        num_frames, height, width, _ = points_3d.shape

        rgb_tensor = F.interpolate(
            images_tensor,
            size=(vggt_fixed_resolution, vggt_fixed_resolution),
            mode="bilinear",
            align_corners=False,
        )
        points_rgb = (rgb_tensor.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        points_rgb = points_rgb.transpose(0, 2, 3, 1)

        points_xyf = create_pixel_coordinate_grid(num_frames, height, width)
        conf_mask = depth_conf_np >= float(args.conf_thres)
        if int(np.sum(conf_mask)) == 0:
            # Fallback to top 20% confidence pixels if threshold was too strict
            q80 = float(np.quantile(depth_conf_np, 0.8))
            conf_mask = depth_conf_np >= q80
        conf_mask = randomly_limit_trues(conf_mask, int(args.max_points))

        export_pts = points_3d[conf_mask]
        export_xyf = points_xyf[conf_mask]
        export_rgb = points_rgb[conf_mask]

        reconstruction = compat_batch_np_matrix_to_pycolmap_wo_track(
            export_pts,
            export_xyf,
            export_rgb,
            extrinsic_np,
            intrinsic_np,
            image_size,
            shared_camera=False,
            camera_type="PINHOLE",
        )
        reconstruction_resolution = vggt_fixed_resolution

    reconstruction = rescale_and_rename_reconstruction(
        reconstruction,
        base_names=base_names,
        original_coords_np=original_coords.cpu().numpy(),
        img_size=reconstruction_resolution,
        shift_point2d_to_original_res=True,
        shared_camera=shared_camera,
    )

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="export",
        status="running",
        message=f"正在写入 COLMAP 稀疏模型到 {sparse_zero_dir}...",
        progress=85.0,
    )

    reconstruction.write(str(sparse_zero_dir))
    # Save raw point cloud outside dataset/ so Brush uses sparse/0/points3D.bin consistently
    trimesh.PointCloud(export_pts, colors=export_rgb).export(str(raw_dir / "points.ply"))

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="validate",
        status="running",
        message="正在校验输出相机尺寸、有限位姿与初始点云...",
        progress=93.0,
    )

    val_stats = validate_colmap_sparse(sparse_zero_dir, image_entries)
    elapsed_secs = round(time.time() - start_time, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device == "cuda"
        else None
    )

    reproj_available = bool(args.use_ba and len(val_stats["reprojErrors"]) > 0)
    mean_reproj = (
        round(float(np.mean(val_stats["reprojErrors"])), 4) if reproj_available else None
    )
    reproj_source = "pycolmap_ba" if reproj_available else "unavailable_feedforward"

    quality_report = {
        "schemaVersion": 1,
        "runId": run_id,
        "engine": "vggt",
        "usedBa": bool(args.use_ba),
        "scaleStatus": "relative",
        "registeredImages": val_stats["registeredImages"],
        "totalInputImages": val_stats["totalInputImages"],
        "coverageRatio": round(val_stats["coverageRatio"], 4),
        "pointCount": val_stats["pointCount"],
        "meanReprojError": mean_reproj,
        "reprojErrorAvailable": reproj_available,
        "reprojErrorSource": reproj_source,
        "elapsedSecs": elapsed_secs,
        "peakVramMb": peak_vram_mb,
        "trajectoryWarnings": val_stats["trajectoryWarnings"],
        "validationStatus": "passed",
    }
    (output_dir / "quality.json").write_text(
        json.dumps(quality_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta_out = {
        "toolInfo": {
            "engineCommit": VGGT_PINNED_COMMIT,
            "pythonVersion": sys.version.split()[0],
            "pytorchVersion": getattr(torch, "__version__", None),
            "pycolmapVersion": getattr(pycolmap, "__version__", "installed"),
            "checkpointId": DEFAULT_HF_REPO,
            "checkpointPath": str(ckpt_path),
            "checkpointSha256": ckpt_sha256,
            "checkpointLicense": DEFAULT_LICENSE_NOTE,
        },
        "cameraModel": args.camera_type if args.use_ba else "PINHOLE",
        "distortionStatus": "pinhole_assumed_no_distortion_params",
        "usedBa": bool(args.use_ba),
        "images": [
            {
                "mediaId": item.get("mediaId"),
                "batchId": item.get("batchId"),
                "originalFileName": item.get("originalFileName"),
                "datasetFileName": item.get("datasetFileName"),
                "width": item["width"],
                "height": item["height"],
            }
            for item in image_entries
        ],
    }
    (output_dir / "vggt_meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Free remaining tensors explicitly before Brush or next stage runs
    del images_tensor
    if device == "cuda":
        torch.cuda.empty_cache()

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="validate",
        status="completed",
        message=(
            f"VGGT 重建完成: {val_stats['registeredImages']}/{val_stats['totalInputImages']} 张相机, "
            f"{val_stats['pointCount']} 个初始点, 耗时 {elapsed_secs:.1f}s"
            + (f", 峰值显存 {peak_vram_mb:.0f} MB" if peak_vram_mb is not None else "")
        ),
        progress=100.0,
        peak_vram_mb=peak_vram_mb,
        extra={"quality": quality_report},
    )
    return 0


def build_parser(*, mast3r: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3DGS Studio AI Geometry Adapter")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Probe the AI geometry environment")
    p_probe.add_argument("--checkpoint", type=str, default=None)
    p_probe.add_argument("--vggt-repo", type=str, default=None)

    p_run = sub.add_parser("run", help="Run reconstruction and export COLMAP dataset")
    if mast3r:
        p_probe.add_argument("--repo", required=True)
        p_run.add_argument("--repo", required=True)
    p_run.add_argument("--images-dir", type=str, default=None)
    p_run.add_argument("--manifest", type=str, default=None)
    p_run.add_argument("--output-dir", type=str, required=True)
    p_run.add_argument("--project-id", type=str, default="standalone")
    p_run.add_argument("--run-id", type=str, default=None)
    p_run.add_argument("--use-ba", action="store_true", default=False)
    p_run.add_argument("--max-frames", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--conf-thres", type=float, default=5.0)
    p_run.add_argument("--max-points", type=int, default=100000)
    p_run.add_argument("--max-reproj-error", type=float, default=8.0)
    p_run.add_argument("--vis-thresh", type=float, default=0.2)
    p_run.add_argument("--query-frame-num", type=int, default=8)
    p_run.add_argument("--max-query-pts", type=int, default=4096)
    p_run.add_argument("--shared-camera", action="store_true", default=False)
    p_run.add_argument("--camera-type", type=str, default="SIMPLE_PINHOLE")
    p_run.add_argument("--checkpoint", type=str, default=None)
    p_run.add_argument("--checkpoint-sha256", type=str, default=None)
    p_run.add_argument("--cache-dir", type=str, default=None)
    p_run.add_argument("--vggt-repo", type=str, default=None)
    p_run.add_argument("--save-depth-diag", action="store_true", default=False)
    p_run.add_argument("--allow-cpu", action="store_true", default=False)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "probe":
        result = probe_environment(args.checkpoint, args.vggt_repo)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0

    project_id = args.project_id or "standalone"
    run_id = args.run_id or "vggt"
    try:
        return run_reconstruction(args)
    except Exception as exc:
        msg = str(exc)
        is_oom = "out of memory" in msg.lower() or "cuda error: out of memory" in msg.lower()
        peak_vram = None
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                torch.cuda.empty_cache()
        except Exception:
            pass

        emit_event(
            project_id=project_id,
            run_id=run_id,
            stage="failed",
            status="failed",
            message=msg,
            peak_vram_mb=peak_vram,
            error_code="CUDA_OOM" if is_oom else "VGGT_ERROR",
        )
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 2 if is_oom else 1


if __name__ == "__main__":
    sys.exit(main())
