#!/usr/bin/env python3
"""Build motion codes for every frame of each original and locally tracked take."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/fast-float"))

from app.animation.recorded_motion import (
    NATIVE_FPS,
    PREPROCESS_VERSION,
    TARGET_FPS,
    file_sha256,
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


def ordered_pngs(folder: Path) -> list[Path]:
    paths = {}
    for path in folder.glob("*.png"):
        match = re.fullmatch(r"frame_(\d+)\.png", path.name)
        if not match or int(match[1]) in paths:
            raise ValueError(f"Invalid or duplicate frame number: {path}")
        paths[int(match[1])] = path
    if sorted(paths) not in (list(range(145)), list(range(1, 146))):
        raise ValueError(f"Expected 145 contiguous PNGs in {folder}")
    return [paths[i] for i in sorted(paths)]


def verified_frames(video: Path, folder: Path) -> list[np.ndarray]:
    """FFmpeg honors the BT.709 tag, unlike OpenCV VideoCapture on this footage."""
    paths = ordered_pngs(folder)
    frames = []
    with subprocess.Popen([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
        "-map", "0:v:0", "-vsync", "0", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"
    ], stdout=subprocess.PIPE) as decoder:
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (544, 544, 3) or image.dtype != np.uint8:
                raise ValueError(f"Invalid PNG: {path}")
            if decoder.stdout.read(image.nbytes) != image.tobytes():
                raise ValueError(f"Frame does not match {video}: {path}")
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if decoder.stdout.read(1) or decoder.wait():
            raise ValueError(f"Extra frames or decode error: {video}")
    return frames


def select_neutral_frame(valid: np.ndarray, scores: np.ndarray, names: list[str],
                         euler_deg: np.ndarray, lip_gap_px: np.ndarray,
                         shape: np.ndarray | None = None) -> int:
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
    # These takes start from the same portrait. Avoid a tightly pursed or
    # compressed vowel as the origin even when the lips actually touch.
    if shape is not None and valid[0]:
        cost += np.linalg.norm((shape - shape[0]) / [4., 2.], axis=1)
        cost += np.linalg.norm(euler_deg - euler_deg[0], axis=1) / 12.
    closed = valid & (lip_gap_px <= 0.5) & np.isfinite(cost)
    if not closed.any():
        raise ValueError("No reliable closed-mouth anchor")
    cost[~closed] = np.inf
    return int(np.argmin(cost))


def measurements(videos_dir: Path, motion_dir: Path, corpus: Path):
    """Read measured geometry from the verified corpus. No previous cache is required."""
    from scripts.encode_kate import inventory

    bundle = json.loads((motion_dir / "raw/sources.json").read_text())
    sources = json.loads((corpus / "sources.json").read_text())
    count = len(sources)
    if (sources[:len(bundle)] != bundle or len(bundle) < 16
            or [s["id"] for s in sources] != list(range(count))
            or any(s.get("role") != "rotation" for s in sources[len(bundle):])
            or any(s["fps"] != NATIVE_FPS or s["frames"] != 145 for s in sources)):
        raise ValueError("Missing or inconsistent tracking records")
    videos = sorted(p.relative_to(videos_dir).as_posix() for p in videos_dir.rglob("*")
                    if p.suffix.lower() in (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"))
    if videos != sorted(s["local_file"] for s in sources):
        raise ValueError("Untracked or missing footage. Check the manifest and add new videos before fitting.")
    portrait = ROOT / settings()["animation"]["portrait"]
    checkpoint = ROOT / "models/float/float.pth"
    image = cv2.imread(str(videos_dir/"main-portait.jpg"))
    if image is None or not np.array_equal(image, cv2.imread(str(portrait))):
        raise ValueError("Portrait does not match the training corpus")
    meta = dict(preprocess_version=PREPROCESS_VERSION, native_fps=NATIVE_FPS, target_fps=TARGET_FPS,
                portrait_path=str(portrait), portrait_sha256=file_sha256(portrait),
                checkpoint_path=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint),
                source_videos_dir=str(videos_dir.resolve()), clips=sources, total_clips=count,
                frames_per_clip=145, total_frames=count*145)
    rows = inventory(corpus, meta)
    data = dict(alpha=np.empty((count, 145, 20), np.float32),
                delta_alpha=np.empty((count, 145, 20), np.float32),
                crop_boxes=np.empty((count, 3), np.int32))
    labels = []
    for i, src in enumerate(sources):
        video = videos_dir / src["local_file"]
        track = corpus / f"tracks/{i:02}.npz"
        if (file_sha256(video) != src["sha256"] or
                (i < len(bundle) and file_sha256(motion_dir/f"raw/{i:02}.npz") != src["tracks_sha256"])):
            raise ValueError(f"Wrong source or tracking data for {video}")
        if i < len(bundle):
            images = verified_frames(video, videos_dir/"frames"/video.stem)
        else:
            from scripts.add_rotation import decode
            images = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for bgr in decode(video))
        for j, rgb in enumerate(images):
            digest = hashlib.sha256(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).hexdigest()
            if digest != rows[i*145+j]["decoded_bgr_sha256"]:
                raise ValueError(f"Source mismatch in {video} frame {j}")
        with np.load(track, allow_pickle=False) as f:
            ts, valid = f["timestamps"], f["valid"]
            scores, names = f["scores"].astype(np.float32), f["names"].tolist()
            mats = f["matrices"].astype(np.float32)
            xy = f["keypoints"][:, :, :2] * 544
        if i == 0:
            data["score_names"] = np.asarray(names)
        if (not np.array_equal(data["score_names"], names) or scores.shape != (145, 52)
                or valid.sum() != src["tracked"] or valid.shape != (145,) or valid.dtype != bool or xy.shape != (145, 478, 2)
                or ts.shape != (145,) or not np.allclose(ts, np.arange(145)/NATIVE_FPS, atol=1.e-6)):
            raise ValueError(f"Invalid tracking schema or timebase in {track}")
        euler = np.full((145, 3), np.nan, dtype=np.float32)
        euler[valid] = Rotation.from_matrix(mats[valid, :3, :3]).as_euler("xyz", degrees=True)
        gap = np.linalg.norm(xy[:, 13]-xy[:, 14], axis=1)
        width = np.linalg.norm(xy[:, 61]-xy[:, 291], axis=1)
        lift = (xy[:, 13, 1]+xy[:, 14, 1]-xy[:, 61, 1]-xy[:, 291, 1])/2
        iris = np.mean([(xy[:, mid, 0]-xy[:, a, 0])/(xy[:, b, 0]-xy[:, a, 0])
                        for a, mid, b in ((33, 468, 133), (362, 473, 263))], axis=0)
        lid = np.mean([xy[:, b, 1]-xy[:, a, 1] for a, b in ((159, 145), (386, 374))], axis=0)
        geometry = np.stack([gap, width, lift, iris, lid], axis=-1).astype(np.float32)
        geometry[~valid] = np.nan
        anchor = select_neutral_frame(valid, scores, names, euler, gap, geometry[:, 1:3])

        def pair(key):
            return .5*(scores[:, names.index(key+"Left")]+scores[:, names.index(key+"Right")])

        labels.append(dict(timestamps=ts.astype(np.float64), valid=valid, scores=scores,
                           euler_deg=euler, neutral_indices=np.int32(anchor), geometry=geometry,
                           blink_avg=pair("eyeBlink"), smile_avg=pair("mouthSmile"),
                           brow_up=scores[:, names.index("browInnerUp")]))
        src.update(name=video.stem, frames_processed=145, neutral_anchor_frame=anchor,
                   lip_gap_px=float(gap[anchor]), missing_frame_indices=np.flatnonzero(~valid).tolist())
    data.update({key: np.stack([row[key] for row in labels]) for key in labels[0]})
    meta.update(total_valid=int(data["valid"].sum()), total_missing=int((~data["valid"]).sum()))
    data["meta_json"] = np.array(json.dumps(meta))
    return data


def build_cache(videos_dir: Path, motion_dir: Path, corpus: Path, output: Path):
    from scripts.extract_kate_training import extract
    from scripts.encode_kate import prepare
    if any(output.resolve().is_relative_to(p.resolve()) for p in (videos_dir, motion_dir, corpus)):
        raise ValueError("Keep the working files separate from the corpus")
    if not corpus.exists():
        extract(videos_dir, motion_dir, corpus)
    prepare(corpus, measurements(videos_dir, motion_dir, corpus), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("videos-dir", "motion-dir", "corpus", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    build_cache(**vars(parser.parse_args()))
