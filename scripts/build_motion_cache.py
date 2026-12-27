#!/usr/bin/env python3
"""Offline full-resolution motion cache builder for K.A.T.E.

Processes EVERY frame of EVERY clip (16 clips x 145 frames = 2,320 chronological records at
544x544, 24 fps) with zero frame skipping, zero keyframe reduction, and zero temporal compression.

Usage:
  .venv/bin/python -m scripts.build_motion_cache \
    --videos-dir /home/scott/Desktop/kate-test \
    --motion-dir /path/to/extracted/KATE-Motion \
    --output .app-data/recorded_motion/motion_cache.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/fast-float"))

from app.animation.recorded_motion import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CACHE_REL,
    MAX_RELIABLE_YAW_DEG,
    NATIVE_FPS,
    PREPROCESS_VERSION,
    TARGET_FPS,
    file_sha256,
    split_reliable_intervals,
)
from app.config import settings


def detect_fixed_crop_box(rgb: np.ndarray, fa) -> tuple[int, int, int]:
    """Compute Fast-FLOAT's DataProcessor.process_img crop box on one anchor frame."""
    mult = 360.0 / rgb.shape[0]
    resized = cv2.resize(
        rgb,
        dsize=(0, 0),
        fx=mult,
        fy=mult,
        interpolation=cv2.INTER_AREA if mult < 1.0 else cv2.INTER_CUBIC,
    )
    bboxes = fa.face_detector.detect_from_image(resized)
    bboxes = [
        (int(x1 / mult), int(y1 / mult), int(x2 / mult), int(y2 / mult), score)
        for (x1, y1, x2, y2, score) in bboxes
        if score > 0.95
    ]
    if not bboxes:
        raise RuntimeError("No face detected with confidence > 0.95 on take anchor frame.")
    x1, y1, x2, y2, _ = bboxes[0]
    bsy = int((y2 - y1) / 2)
    bsx = int((x2 - x1) / 2)
    my = int((y1 + y2) / 2)
    mx = int((x1 + x2) / 2)
    bs = int(max(bsy, bsx) * 1.6)
    return mx, my, bs


def apply_fixed_crop(rgb: np.ndarray, box: tuple[int, int, int], input_size: int = 512) -> np.ndarray:
    mx, my, bs = box
    padded = cv2.copyMakeBorder(rgb, bs, bs, bs, bs, cv2.BORDER_CONSTANT, value=0)
    my_p, mx_p = my + bs, mx + bs
    crop = padded[my_p - bs : my_p + bs, mx_p - bs : mx_p + bs]
    interp = cv2.INTER_AREA if crop.shape[0] > input_size else cv2.INTER_CUBIC
    return cv2.resize(crop, dsize=(input_size, input_size), interpolation=interp)


def to_tensor_norm(rgb512: np.ndarray) -> torch.Tensor:
    arr = (rgb512.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def select_neutral_frame(valid: np.ndarray, scores: np.ndarray, names: list[str], euler_deg: np.ndarray) -> int:
    def col(n: str) -> np.ndarray:
        return scores[:, names.index(n)]

    eye_terms = (
        col("eyeBlinkLeft") + col("eyeBlinkRight")
        + col("eyeLookDownLeft") + col("eyeLookDownRight")
        + col("eyeLookUpLeft") + col("eyeLookUpRight")
        + col("eyeLookInLeft") + col("eyeLookInRight")
        + col("eyeLookOutLeft") + col("eyeLookOutRight")
    )
    brow_terms = (
        col("browInnerUp")
        + col("browOuterUpLeft") + col("browOuterUpRight")
        + col("browDownLeft") + col("browDownRight")
    )
    mouth_terms = (
        2.0 * col("jawOpen")
        + col("mouthSmileLeft") + col("mouthSmileRight")
        + col("mouthFrownLeft") + col("mouthFrownRight")
        + col("mouthFunnel") + col("mouthPucker")
    )
    pose_terms = np.abs(euler_deg).sum(axis=1) / 30.0
    cost = eye_terms + brow_terms + mouth_terms + pose_terms
    cost[~valid] = 1e9
    return int(np.argmin(cost))


def build_cache(
    *,
    videos_dir: Path,
    motion_dir: Path | None = None,
    source_cache: Path | None = None,
    output_path: Path,
    portrait_path: Path | None = None,
    checkpoint_path: Path | None = None,
    held_out_clip_ids: tuple[int, ...] = (5, 14),
    batch_size: int = 4,
) -> dict[str, Any]:
    from fast_float.core.data_processor import DataProcessor
    from fast_float.core.options import InferenceOptions
    from app.animation.stateful_float import StatefulFLOAT

    if motion_dir is None and source_cache is None:
        raise ValueError("Provide either --motion-dir or --source-cache to rebuild the motion cache.")

    t_start = time.perf_counter()
    cfg = settings()
    p_path = portrait_path if portrait_path is not None else (ROOT / cfg["animation"]["portrait"])
    c_path = checkpoint_path if checkpoint_path is not None else (ROOT / "models/float/float.pth")
    if not p_path.is_file():
        raise FileNotFoundError(f"Portrait not found: {p_path}")
    if not c_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {c_path}")

    existing_payload: dict[str, Any] | None = None
    existing_meta: dict[str, Any] | None = None
    if motion_dir is not None:
        sources_path = motion_dir / "raw/sources.json"
        sources = json.loads(sources_path.read_text(encoding="utf-8"))
        video_sources = [s for s in sources if s["fps"] is not None]
        ref16_source = next((s for s in sources if s["id"] == 16), None)
    else:
        assert source_cache is not None
        with np.load(source_cache, allow_pickle=False) as d_prev:
            existing_payload = {k: d_prev[k] for k in d_prev.files}
        existing_meta = json.loads(str(existing_payload["meta_json"].item()))
        video_sources = [
            {
                "id": int(c["id"]),
                "file": c.get("zip_file") or c["local_file"],
                "local_file": c["local_file"],
                "sha256": c["sha256"],
                "fps": NATIVE_FPS,
            }
            for c in existing_meta["clips"]
        ]
        ref16_source = None
    assert len(video_sources) == 16, f"Expected 16 video sources, found {len(video_sources)}"

    # Index local media files strictly by SHA-256
    local_by_sha: dict[str, list[Path]] = {}
    for p in sorted(videos_dir.iterdir()):
        if p.is_file():
            local_by_sha.setdefault(file_sha256(p), []).append(p)

    mismatches: list[dict[str, Any]] = []
    matched_videos: list[tuple[dict[str, Any], Path]] = []
    for s in video_sources:
        matches = local_by_sha.get(s["sha256"], [])
        if not matches:
            mismatches.append({"id": s["id"], "file": s["file"], "sha256": s["sha256"], "reason": "missing_sha256"})
            raise FileNotFoundError(f"Source SHA-256 not found in {videos_dir}: id={s['id']} ({s['file']})")
        # Prefer filename stem match when duplicates share SHA-256 (e.g. kate-vowls.mp4 and vowels.mp4)
        want_stem = Path(s.get("local_file") or s["file"].split("(")[0].strip()).stem.lower()
        chosen = next((m for m in matches if m.stem.lower() == want_stem), matches[0])
        matched_videos.append((s, chosen))

    portrait_sha = file_sha256(p_path)
    checkpoint_sha = file_sha256(c_path)
    if ref16_source is not None and ref16_source["sha256"] != portrait_sha:
        mismatches.append({
            "id": 16,
            "zip_file": ref16_source["file"],
            "zip_sha256": ref16_source["sha256"],
            "local_portrait": str(p_path),
            "local_portrait_sha256": portrait_sha,
            "reason": "format_reencoded_webp_vs_png_or_jpg_preserved_existing_portrait",
        })

    # Verify quarantined profile retry archive without mixing into primary tracks
    if motion_dir is not None:
        retry_path = motion_dir / "raw/profile_retry.npz"
        if retry_path.is_file():
            retry_npz = np.load(retry_path, allow_pickle=False)
            retry_indices = np.asarray(retry_npz["index"], dtype=np.int32)
        else:
            retry_indices = np.empty(0, dtype=np.int32)
    else:
        assert existing_payload is not None
        retry_indices = np.asarray(existing_payload["profile_retry_indices"], dtype=np.int32)

    # Set up Fast-FLOAT DataProcessor (for reference crop + fixed take anchor crop)
    opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(c_path)
    opt.wav2vec_model_path = str(ROOT / "models/float/wav2vec2-base-960h")
    opt.audio2emotion_path = str(ROOT / "models/float/wav2vec-english-speech-emotion-recognition")
    opt.optimization_mode = "none"
    opt.use_fp16 = True
    torch.hub.set_dir(str(ROOT / "models/face-alignment"))

    dp = DataProcessor(opt)
    portrait_bgr = cv2.imread(str(p_path))
    if portrait_bgr is None:
        raise RuntimeError(f"Unreadable portrait image: {p_path}")
    portrait_rgb = cv2.cvtColor(portrait_bgr, cv2.COLOR_BGR2RGB)
    ref_crop = dp.process_img(portrait_rgb)
    ref_t = to_tensor_norm(ref_crop).unsqueeze(0)

    # Arrays for all 16 clips x 145 frames = 2,320 chronological records
    all_timestamps = np.zeros((16, 145), dtype=np.float64)
    all_valid = np.zeros((16, 145), dtype=bool)
    all_euler = np.full((16, 145, 3), np.nan, dtype=np.float32)
    all_blink = np.full((16, 145), np.nan, dtype=np.float32)
    all_blink_vel = np.full((16, 145), np.nan, dtype=np.float32)
    all_jaw = np.full((16, 145), np.nan, dtype=np.float32)
    all_smile = np.full((16, 145), np.nan, dtype=np.float32)
    all_brow = np.full((16, 145), np.nan, dtype=np.float32)
    all_scores_full = np.full((16, 145, 52), np.nan, dtype=np.float32)
    all_alpha = np.zeros((16, 145, 20), dtype=np.float32)
    all_delta_alpha = np.zeros((16, 145, 20), dtype=np.float32)
    neutral_indices = np.zeros(16, dtype=np.int32)
    crop_boxes: list[list[int]] = []
    clip_reports: list[dict[str, Any]] = []
    cropped_takes: list[list[np.ndarray]] = []
    score_names: list[str] | None = None

    for s, vid_path in matched_videos:
        cid = int(s["id"])
        if motion_dir is not None:
            npz_path = motion_dir / f"raw/{cid:02d}.npz"
            d = np.load(npz_path, allow_pickle=False)
            ts = np.asarray(d["timestamps"], dtype=np.float64)
            valid = np.asarray(d["valid"], dtype=bool)
            scores = np.asarray(d["scores"], dtype=np.float32)
            mats = np.asarray(d["matrices"], dtype=np.float32)
            names = d["names"].tolist()
            if score_names is None:
                score_names = names
            assert score_names == names
            assert len(ts) == 145 and np.allclose(ts, np.arange(145) / NATIVE_FPS, atol=1e-6)
            euler = np.full((145, 3), np.nan, dtype=np.float32)
            euler[valid] = Rotation.from_matrix(mats[valid, :3, :3]).as_euler("xyz", degrees=True).astype(np.float32)
            ni = select_neutral_frame(valid, scores, names, euler)
            bl = 0.5 * (scores[:, names.index("eyeBlinkLeft")] + scores[:, names.index("eyeBlinkRight")])
            bl_vel = np.full(145, np.nan, dtype=np.float32)
            bl_vel[1:] = np.diff(bl) / np.diff(ts)
            jaw = scores[:, names.index("jawOpen")]
            smile = 0.5 * (scores[:, names.index("mouthSmileLeft")] + scores[:, names.index("mouthSmileRight")])
            brow = scores[:, names.index("browInnerUp")]
            all_scores_full[cid] = scores
        else:
            assert existing_payload is not None
            ts = np.asarray(existing_payload["timestamps"][cid], dtype=np.float64)
            valid = np.asarray(existing_payload["valid"][cid], dtype=bool)
            euler = np.asarray(existing_payload["euler_deg"][cid], dtype=np.float32)
            ni = int(existing_payload["neutral_indices"][cid])
            bl = np.asarray(existing_payload["blink_avg"][cid], dtype=np.float32)
            bl_vel = np.asarray(existing_payload["blink_vel"][cid], dtype=np.float32)
            jaw = np.asarray(existing_payload["jaw_open"][cid], dtype=np.float32)
            smile = np.asarray(existing_payload["smile_avg"][cid], dtype=np.float32)
            brow = np.asarray(existing_payload["brow_up"][cid], dtype=np.float32)
            assert len(ts) == 145 and np.allclose(ts, np.arange(145) / NATIVE_FPS, atol=1e-6)

        # Prefer extracted PNG frames in videos_dir/frames/<stem>/ when all 145 exist, else decode MP4
        extracted_dir = videos_dir / "frames" / vid_path.stem
        extracted_pngs = sorted(extracted_dir.glob("frame_*.png")) if extracted_dir.is_dir() else []
        frames: list[np.ndarray] = []
        if len(extracted_pngs) == 145:
            for fp in extracted_pngs:
                bgr = cv2.imread(str(fp))
                if bgr is None:
                    raise RuntimeError(f"Unreadable extracted frame {fp}")
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            frame_source = f"frames/{vid_path.stem}"
        else:
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video {vid_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            while True:
                ret, bgr = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            assert abs(fps - NATIVE_FPS) < 1e-2, f"Clip {cid}: unexpected fps {fps}"
            frame_source = vid_path.name
        assert len(frames) == 145, f"Clip {cid}: expected 145 decoded frames, got {len(frames)}"
        assert frames[0].shape[:2] == (544, 544), f"Clip {cid}: unexpected shape {frames[0].shape}"

        box = detect_fixed_crop_box(frames[ni], dp.fa)
        cropped = [apply_fixed_crop(fr, box, 512) for fr in frames]

        all_timestamps[cid] = ts
        all_valid[cid] = valid
        all_euler[cid] = euler
        all_blink[cid] = bl
        all_blink_vel[cid] = bl_vel
        all_jaw[cid] = jaw
        all_smile[cid] = smile
        all_brow[cid] = brow
        neutral_indices[cid] = ni
        crop_boxes.append(list(box))
        cropped_takes.append(cropped)

        reliable_ivs = split_reliable_intervals(valid, euler[:, 1], max_abs_yaw_deg=MAX_RELIABLE_YAW_DEG)
        missing_idx = np.where(~valid)[0].tolist()
        occluded_idx = np.where(valid & (np.abs(euler[:, 1]) > MAX_RELIABLE_YAW_DEG))[0].tolist()
        clip_reports.append({
            "id": cid,
            "name": vid_path.stem,
            "local_file": vid_path.name,
            "frame_source": frame_source,
            "zip_file": s["file"],
            "sha256": s["sha256"],
            "held_out": cid in held_out_clip_ids,
            "frames_decoded": len(frames),
            "frames_processed": len(frames),
            "tracked_first_pass": int(valid.sum()),
            "tracking_failures": len(missing_idx),
            "missing_frame_indices": missing_idx,
            "side_view_occluded_frames_gt22deg": len(occluded_idx),
            "quarantined_retry_indices": retry_indices.tolist() if cid == 10 else [],
            "neutral_anchor_frame": ni,
            "fixed_crop_box_mx_my_bs": list(box),
            "reliable_intervals_24hz": [[int(a), int(b)] for a, b in reliable_ivs],
            "fallback": "split_at_gaps_and_profile_occlusion_fallback_to_native_kate" if (missing_idx or occluded_idx) else "none",
        })

    # Release face_alignment from GPU before loading Fast-FLOAT
    del dp.fa
    torch.cuda.empty_cache()

    # Load UNCONVERTED StatefulFLOAT with real checkpoint weights BEFORE optimized basis conversion
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st_raw = StatefulFLOAT(opt)
    ckpt = torch.load(str(c_path), map_location="cpu", weights_only=True)
    missing_k, unexpected_k = st_raw.load_state_dict(ckpt, strict=False)
    bad = [k for k in missing_k if "wav2vec2" not in k]
    assert not bad and not unexpected_k, (bad[:5], unexpected_k[:5])
    del ckpt
    st_raw.to(device).eval()

    with torch.no_grad():
        s_r, r_s_lambda, _ = st_raw.encode_image_into_latent(ref_t.to(device))
        r_s = st_raw.motion_autoencoder.dec.direction(r_s_lambda)
        direction_Q = st_raw.motion_autoencoder.dec.direction(None).detach().cpu().numpy().astype(np.float32)  # [512, 20]
        portrait_r_s = r_s[0].detach().cpu().numpy().astype(np.float32)
        portrait_r_s_lambda = r_s_lambda[0].detach().cpu().numpy().astype(np.float32)

        # Encode EVERY frame of EVERY clip (bypassing _ref_image_cache completely)
        for cid in range(16):
            tensors = torch.stack([to_tensor_norm(fr) for fr in cropped_takes[cid]], dim=0)
            # Assert encoder genuinely sees distinct driving inputs across frames
            in_diff = float((tensors[1:] - tensors[:-1]).abs().mean().item())
            assert in_diff > 1e-4, f"Clip {cid}: duplicate inputs detected (diff={in_diff})"
            parts = []
            for i in range(0, 145, batch_size):
                b = tensors[i : i + batch_size].to(device)
                parts.append(st_raw.motion_autoencoder.enc.enc_motion(b).cpu())
                del b
            alpha = torch.cat(parts, dim=0).numpy().astype(np.float32)  # [145, 20]
            ni = int(neutral_indices[cid])
            all_alpha[cid] = alpha
            all_delta_alpha[cid] = alpha - alpha[ni : ni + 1]
            clip_reports[cid]["mean_input_frame_diff"] = round(in_diff, 5)
            clip_reports[cid]["delta_alpha_rms"] = round(float(np.sqrt(np.mean(all_delta_alpha[cid] ** 2))), 5)
            del tensors

    del st_raw
    torch.cuda.empty_cache()

    # Fit 20-D mouth-nullspace projector STRICTLY on non-held-out clips (excluding held_out_clip_ids)
    if score_names is not None:
        mouth_cols = [i for i, n in enumerate(score_names) if n.startswith(("jaw", "mouth"))]
        X_rows, Ym_rows = [], []
        for cid in range(16):
            if cid in held_out_clip_ids:
                continue
            v = all_valid[cid]
            X_rows.append(all_delta_alpha[cid, v])
            Ym_rows.append(all_scores_full[cid, v][:, mouth_cols])
        X = np.vstack(X_rows)
        Ym = np.vstack(Ym_rows)
        Wm = np.linalg.solve(X.T @ X + 1e-2 * np.eye(20), X.T @ Ym)
        U_m, S_m, _ = np.linalg.svd(Wm, full_matrices=True)
        mouth_null_P = (U_m[:, 8:] @ U_m[:, 8:].T).astype(np.float32)  # drops top-8 mouth dirs (~99.4% variance)
        mouth_svals = [round(float(x), 5) for x in S_m[:10]]
    else:
        assert existing_payload is not None and existing_meta is not None
        mouth_null_P = np.asarray(existing_payload["mouth_null_P"], dtype=np.float32)
        mouth_svals = list(existing_meta.get("mouth_jacobian_singular_values", []))

    # Assert complete 2,320-record timestamp representation
    total_frames = int(all_timestamps.size)
    total_valid = int(all_valid.sum())
    total_missing = total_frames - total_valid
    assert total_frames == 2320, total_frames
    assert total_valid == 2280 and total_missing == 40, (total_valid, total_missing)

    meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "native_fps": NATIVE_FPS,
        "target_fps": TARGET_FPS,
        "portrait_path": str(p_path),
        "portrait_sha256": portrait_sha,
        "checkpoint_path": str(c_path),
        "checkpoint_sha256": checkpoint_sha,
        "total_clips": 16,
        "frames_per_clip": 145,
        "total_frames": total_frames,
        "total_valid": total_valid,
        "total_missing": total_missing,
        "held_out_clip_ids": list(held_out_clip_ids),
        "max_reliable_yaw_deg": MAX_RELIABLE_YAW_DEG,
        "mouth_nullspace_dropped_dims": 8,
        "mouth_jacobian_singular_values": mouth_svals,
        "source_videos_dir": str(videos_dir),
        "source_mismatches": mismatches,
        "quarantined_profile_retry": {
            "clip_id": 10,
            "indices": retry_indices.tolist(),
            "status": "quarantined_excluded_from_live_tracks",
        },
        "clips": clip_reports,
        "build_seconds": round(time.perf_counter() - t_start, 2),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        meta_json=np.array(json.dumps(meta)),
        direction_Q=direction_Q,
        mouth_null_P=mouth_null_P,
        portrait_r_s=portrait_r_s,
        portrait_r_s_lambda=portrait_r_s_lambda,
        timestamps=all_timestamps,
        valid=all_valid,
        alpha=all_alpha,
        delta_alpha=all_delta_alpha,
        euler_deg=all_euler,
        blink_avg=all_blink,
        blink_vel=all_blink_vel,
        jaw_open=all_jaw,
        smile_avg=all_smile,
        brow_up=all_brow,
        neutral_indices=neutral_indices,
        crop_boxes=np.asarray(crop_boxes, dtype=np.int32),
        profile_retry_indices=retry_indices,
    )
    report_path = output_path.with_name(output_path.stem + "_report.json")
    report_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build K.A.T.E.'s offline full-resolution recorded motion cache.")
    parser.add_argument("--videos-dir", type=Path, required=True, help="Directory containing source MP4 videos (and optional frames/<stem>/frame_*.png).")
    parser.add_argument("--motion-dir", type=Path, default=None, help="Extracted KATE-Motion directory (raw/sources.json, raw/00..16.npz).")
    parser.add_argument("--source-cache", type=Path, default=None, help="Existing verified motion_cache.npz supplying tracking telemetry when --motion-dir is omitted.")
    parser.add_argument("--output", type=Path, default=ROOT / DEFAULT_CACHE_REL, help="Output .npz cache path (kept outside Git).")
    parser.add_argument("--portrait", type=Path, default=None, help="Override portrait image path (defaults to settings.toml).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override float.pth path.")
    args = parser.parse_args()

    meta = build_cache(
        videos_dir=args.videos_dir,
        motion_dir=args.motion_dir,
        source_cache=args.source_cache,
        output_path=args.output,
        portrait_path=args.portrait,
        checkpoint_path=args.checkpoint,
    )
    print(
        f"Built recorded motion cache: {args.output} "
        f"({meta['total_clips']} clips, {meta['total_frames']} frames, "
        f"{meta['total_valid']} valid, {meta['total_missing']} gaps) in {meta['build_seconds']}s"
    )
    if meta["source_mismatches"]:
        print("Source mismatches reported:", json.dumps(meta["source_mismatches"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
