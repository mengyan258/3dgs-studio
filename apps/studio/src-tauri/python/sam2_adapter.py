#!/usr/bin/env python3
"""
3DGS Studio - SAM 2 Interactive Segmentation & Video Propagation Adapter

Conventions:
- Brush mask convention: 0 (black) = ignored during training, 255 (white) = kept.
- For interactive object exclusion (e.g. removing moving person/car), the selected
  foreground object mask can be exported as black (0) on white (255) background
  when `exclude_object=True` (default for dynamic object removal), or kept as
  white (255) foreground when `exclude_object=False`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Dict, List, Optional

SAM2_PINNED_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
DEFAULT_SAM2_HF_REPO = "facebook/sam2.1-hiera-small"
DEFAULT_SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
DEFAULT_SAM2_CKPT = "sam2.1_hiera_small.pt"


def emit_event(
    *,
    project_id: str,
    run_id: str,
    stage: str,
    status: str,
    message: str,
    progress: Optional[float] = None,
    peak_vram_mb: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "type": "sam2-event",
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


def resolve_sam2_checkpoint(
    ckpt_arg: Optional[str], cache_dir: Optional[str] = None
) -> Optional[Path]:
    if ckpt_arg:
        p = Path(ckpt_arg)
        if p.is_file():
            return p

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
            for name in (
                "sam2.1_hiera_small.pt",
                "sam2.1_hiera_tiny.pt",
                "sam2.1_hiera_base_plus.pt",
                "sam2.1_hiera_large.pt",
            ):
                cand = cdir / name
                if cand.is_file():
                    return cand
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore

        for repo, fname in [
            ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt"),
            ("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt"),
            ("facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt"),
            ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"),
        ]:
            cached = try_to_load_from_cache(repo_id=repo, filename=fname)
            if isinstance(cached, str) and os.path.isfile(cached):
                return Path(cached)
    except Exception:
        pass
    return None


def download_or_load_sam2_checkpoint(
    ckpt_arg: Optional[str],
    model_cfg_arg: Optional[str],
    expected_sha256: Optional[str],
    cache_dir: Optional[str],
) -> tuple[Path, str, str]:
    model_cfg = model_cfg_arg or DEFAULT_SAM2_CFG
    if ckpt_arg:
        p = Path(ckpt_arg)
        if not p.is_file():
            raise FileNotFoundError(f"指定的 SAM 2 权重文件不存在: {ckpt_arg}")
        ckpt_path = p
    else:
        existing = resolve_sam2_checkpoint(None, cache_dir)
        if existing is not None:
            ckpt_path = existing
        else:
            from huggingface_hub import hf_hub_download  # type: ignore

            dl_path = hf_hub_download(
                repo_id=DEFAULT_SAM2_HF_REPO,
                filename=DEFAULT_SAM2_CKPT,
                cache_dir=cache_dir or None,
            )
            ckpt_path = Path(dl_path)

    actual_sha = sha256_file(ckpt_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"SAM 2 权重 SHA-256 校验失败: 期望 {expected_sha256}, 实际 {actual_sha}"
        )
    return ckpt_path, model_cfg, actual_sha


def probe_sam2(ckpt_arg: Optional[str] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "pythonVersion": sys.version.split()[0],
        "sam2Available": False,
        "sam2Version": None,
        "sam2ImportError": None,
        "sam2Commit": SAM2_PINNED_COMMIT,
        "cudaAvailable": False,
        "checkpointPath": ckpt_arg,
        "checkpointExists": False,
        "checkpointSizeBytes": None,
    }
    try:
        import torch  # type: ignore

        info["cudaAvailable"] = bool(torch.cuda.is_available())
    except Exception:
        pass

    try:
        from sam2.build_sam import build_sam2, build_sam2_video_predictor  # type: ignore  # noqa: F401

        info["sam2Available"] = True
    except Exception as e:
        info["sam2ImportError"] = str(e)
    else:
        try:
            dist = distribution("SAM-2")
            installed = Path(dist.locate_file("sam2/build_sam.py")).resolve()
            loaded = Path(sys.modules["sam2.build_sam"].__file__).resolve()
            if installed == loaded:
                info["sam2Version"] = dist.version
        except (PackageNotFoundError, OSError):
            pass

    resolved = resolve_sam2_checkpoint(ckpt_arg)
    if resolved is not None and resolved.is_file():
        info["checkpointPath"] = str(resolved)
        info["checkpointExists"] = True
        info["checkpointSizeBytes"] = resolved.stat().st_size

    return info


def save_mask_png(fg_bool_mask: Any, out_path: Path, exclude_object: bool) -> None:
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    fg = np.asarray(fg_bool_mask).astype(bool)
    if fg.ndim == 3:
        fg = fg[0]
    if exclude_object:
        # Brush: 0 = ignore (object), 255 = keep (background)
        arr = np.where(fg, 0, 255).astype(np.uint8)
    else:
        arr = np.where(fg, 255, 0).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(out_path, format="PNG")


def cmd_predict_frame(args: argparse.Namespace) -> int:
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from sam2.build_sam import build_sam2  # type: ignore
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

    prompts = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    image_path = Path(args.image)
    out_path = Path(args.output_mask)

    ckpt_path, model_cfg, ckpt_sha = download_or_load_sam2_checkpoint(
        args.checkpoint, args.model_cfg, args.checkpoint_sha256, args.cache_dir
    )
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    sam2_model = build_sam2(model_cfg, str(ckpt_path), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"))

    points = prompts.get("points", [])
    box = prompts.get("box", None)

    point_coords = (
        np.array([[float(p["x"]), float(p["y"])] for p in points], dtype=np.float32)
        if points
        else None
    )
    point_labels = (
        np.array([int(p.get("label", 1)) for p in points], dtype=np.int32)
        if points
        else None
    )
    box_arr = np.array(box, dtype=np.float32) if box else None

    with torch.inference_mode():
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16):
                predictor.set_image(rgb)
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box_arr,
                    multimask_output=True,
                )
        else:
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_arr,
                multimask_output=True,
            )

    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx] > 0.0
    save_mask_png(best_mask, out_path, exclude_object=bool(args.exclude_object))

    del predictor, sam2_model
    if device == "cuda":
        torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "ok": True,
                "outputMask": str(out_path),
                "score": float(scores[best_idx]),
                "checkpointSha256": ckpt_sha,
                "foregroundPixels": int(np.sum(best_mask)),
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def cmd_propagate_video(args: argparse.Namespace) -> int:
    start_time = time.time()
    project_id = args.project_id or "standalone"
    run_id = args.run_id or f"sam2_{int(start_time)}"

    import numpy as np  # type: ignore
    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from sam2.build_sam import build_sam2_video_predictor  # type: ignore

    spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
    frames: List[Dict[str, Any]] = spec["frames"]
    # Ensure strict frame order by frameIndex -> timestampSecs -> original order
    frames_sorted = sorted(
        enumerate(frames),
        key=lambda kv: (
            kv[1].get("frameIndex") if kv[1].get("frameIndex") is not None else kv[0],
            kv[1].get("timestampSecs") if kv[1].get("timestampSecs") is not None else float(kv[0]),
        ),
    )
    ordered_frames = [kv[1] for kv in frames_sorted]
    if not ordered_frames:
        raise ValueError("视频传播帧列表为空")

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="load_model",
        status="running",
        message="正在加载 SAM 2 视频分割模型...",
        progress=5.0,
    )

    ckpt_path, model_cfg, ckpt_sha = download_or_load_sam2_checkpoint(
        args.checkpoint, args.model_cfg, args.checkpoint_sha256, args.cache_dir
    )
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    predictor = build_sam2_video_predictor(model_cfg, str(ckpt_path), device=device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # SAM 2 video predictor expects a directory of JPEG frames named 00000.jpg, 00001.jpg ...
    with tempfile.TemporaryDirectory(prefix="sam2_frames_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        id_to_idx: Dict[str, int] = {}
        for idx, f in enumerate(ordered_frames):
            src = Path(f["sourcePath"])
            dst = tmp_dir / f"{idx:06d}.jpg"
            if src.suffix.lower() in (".jpg", ".jpeg"):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                with Image.open(src) as im:
                    im.convert("RGB").save(dst, format="JPEG", quality=95)
            id_to_idx[str(f.get("mediaId", f["datasetStem"]))] = idx

        emit_event(
            project_id=project_id,
            run_id=run_id,
            stage="infer",
            status="running",
            message=f"正在初始化 SAM 2 视频状态 ({len(ordered_frames)} 帧)...",
            progress=15.0,
        )

        with torch.inference_mode():
            inference_state = predictor.init_state(video_path=str(tmp_dir))
            predictor.reset_state(inference_state)

            prompt_frames = spec.get("promptFrames", [])
            if not prompt_frames:
                raise ValueError("未提供任何关键帧点击/框选提示 (promptFrames)")

            for pf in prompt_frames:
                key = str(pf.get("mediaId", pf.get("datasetStem", "")))
                if key in id_to_idx:
                    f_idx = id_to_idx[key]
                elif pf.get("orderedIndex") is not None:
                    f_idx = int(pf["orderedIndex"])
                else:
                    raise ValueError(f"提示帧无法映射到视频序列: {pf}")

                obj_id = int(pf.get("objectId", 1))
                pts = pf.get("points", [])
                box = pf.get("box", None)
                pt_coords = (
                    np.array([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float32)
                    if pts
                    else None
                )
                pt_labels = (
                    np.array([int(p.get("label", 1)) for p in pts], dtype=np.int32)
                    if pts
                    else None
                )
                box_arr = np.array(box, dtype=np.float32) if box else None
                predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=f_idx,
                    obj_id=obj_id,
                    points=pt_coords,
                    labels=pt_labels,
                    box=box_arr,
                )

            emit_event(
                project_id=project_id,
                run_id=run_id,
                stage="propagate",
                status="running",
                message="正在跨帧传播分割 Mask...",
                progress=30.0,
            )

            # Support optional range restriction (for affected interval recomputation)
            range_start = spec.get("rangeStart", None)
            range_end = spec.get("rangeEnd", None)

            frame_masks: Dict[int, np.ndarray] = {}
            total_frames = len(ordered_frames)
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                inference_state
            ):
                if range_start is not None and out_frame_idx < int(range_start):
                    continue
                if range_end is not None and out_frame_idx > int(range_end):
                    continue
                combined = None
                for i in range(len(out_obj_ids)):
                    m = (out_mask_logits[i] > 0.0).cpu().numpy()
                    if m.ndim == 3:
                        m = m[0]
                    combined = m if combined is None else np.logical_or(combined, m)
                if combined is not None:
                    frame_masks[int(out_frame_idx)] = combined

                if (out_frame_idx + 1) % 10 == 0 or out_frame_idx + 1 == total_frames:
                    pct = 30.0 + 60.0 * ((out_frame_idx + 1) / max(1, total_frames))
                    emit_event(
                        project_id=project_id,
                        run_id=run_id,
                        stage="propagate",
                        status="running",
                        message=f"已传播 {out_frame_idx + 1}/{total_frames} 帧...",
                        progress=pct,
                    )

            # Also propagate backwards from earliest prompt if needed
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                inference_state, reverse=True
            ):
                if range_start is not None and out_frame_idx < int(range_start):
                    continue
                if range_end is not None and out_frame_idx > int(range_end):
                    continue
                combined = None
                for i in range(len(out_obj_ids)):
                    m = (out_mask_logits[i] > 0.0).cpu().numpy()
                    if m.ndim == 3:
                        m = m[0]
                    combined = m if combined is None else np.logical_or(combined, m)
                if combined is not None:
                    if int(out_frame_idx) in frame_masks:
                        frame_masks[int(out_frame_idx)] = np.logical_or(
                            frame_masks[int(out_frame_idx)], combined
                        )
                    else:
                        frame_masks[int(out_frame_idx)] = combined

        written = 0
        for idx, frame in enumerate(ordered_frames):
            if range_start is not None and idx < int(range_start):
                continue
            if range_end is not None and idx > int(range_end):
                continue
            stem = frame["datasetStem"]
            mask_out = out_dir / f"{stem}.png"
            if idx in frame_masks:
                save_mask_png(
                    frame_masks[idx],
                    mask_out,
                    exclude_object=bool(args.exclude_object),
                )
            else:
                # Fallback all-white if object not present in frame
                with Image.open(frame["sourcePath"]) as im:
                    w, h = im.size
                save_mask_png(
                    np.zeros((h, w), dtype=bool),
                    mask_out,
                    exclude_object=True,
                )
            written += 1

    elapsed = round(time.time() - start_time, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device == "cuda"
        else None
    )

    del predictor
    if device == "cuda":
        torch.cuda.empty_cache()

    emit_event(
        project_id=project_id,
        run_id=run_id,
        stage="done",
        status="completed",
        message=f"SAM 2 传播完成：已生成 {written} 帧 Mask，耗时 {elapsed:.1f}s",
        progress=100.0,
        peak_vram_mb=peak_vram_mb,
        extra={
            "writtenCount": written,
            "checkpointSha256": ckpt_sha,
            "sam2Commit": SAM2_PINNED_COMMIT,
            "elapsedSecs": elapsed,
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3DGS Studio SAM 2 Adapter")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--checkpoint", type=str, default=None)

    p_pred = sub.add_parser("predict-frame")
    p_pred.add_argument("--image", type=str, required=True)
    p_pred.add_argument("--prompts-json", type=str, required=True)
    p_pred.add_argument("--output-mask", type=str, required=True)
    p_pred.add_argument("--exclude-object", action="store_true", default=True)
    p_pred.add_argument("--keep-object", dest="exclude_object", action="store_false")
    p_pred.add_argument("--checkpoint", type=str, default=None)
    p_pred.add_argument("--model-cfg", type=str, default=None)
    p_pred.add_argument("--checkpoint-sha256", type=str, default=None)
    p_pred.add_argument("--cache-dir", type=str, default=None)
    p_pred.add_argument("--cpu", action="store_true", default=False)

    p_prop = sub.add_parser("propagate-video")
    p_prop.add_argument("--spec-json", type=str, required=True)
    p_prop.add_argument("--output-dir", type=str, required=True)
    p_prop.add_argument("--project-id", type=str, default="standalone")
    p_prop.add_argument("--run-id", type=str, default=None)
    p_prop.add_argument("--exclude-object", action="store_true", default=True)
    p_prop.add_argument("--keep-object", dest="exclude_object", action="store_false")
    p_prop.add_argument("--checkpoint", type=str, default=None)
    p_prop.add_argument("--model-cfg", type=str, default=None)
    p_prop.add_argument("--checkpoint-sha256", type=str, default=None)
    p_prop.add_argument("--cache-dir", type=str, default=None)
    p_prop.add_argument("--cpu", action="store_true", default=False)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "probe":
        print(json.dumps(probe_sam2(args.checkpoint), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.command == "predict-frame":
        return cmd_predict_frame(args)

    project_id = getattr(args, "project_id", "standalone") or "standalone"
    run_id = getattr(args, "run_id", "sam2") or "sam2"
    try:
        return cmd_propagate_video(args)
    except Exception as exc:
        emit_event(
            project_id=project_id,
            run_id=run_id,
            stage="failed",
            status="failed",
            message=str(exc),
        )
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
