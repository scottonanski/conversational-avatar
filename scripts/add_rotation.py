"""Add a complete local turntable take to the training folder, outside Git.

Run with MediaPipe in an isolated environment. Use image mode so each
orientation is independently detected, including after the face reappears.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(video):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate:frame=pts_time", "-of", "json", str(video)]))
    stream = info["streams"][0]
    clock = np.array([float(f["pts_time"]) for f in info["frames"]])
    if ((stream["width"], stream["height"], stream["r_frame_rate"]) != (544, 544, "24/1")
            or len(clock) != 145 or not np.allclose(clock, np.arange(145)/24., atol=1e-6)):
        raise ValueError("Expected one complete 544px KATE take at 24 fps")
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
        "-map", "0:v:0", "-vsync", "0", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(len(clock), 544, 544, 3)


def track(frames, task, names):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(task)), num_faces=1,
        min_face_detection_confidence=.6, min_face_presence_confidence=.6,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True)
    n = len(frames)
    points = np.full((n, 478, 3), np.nan, np.float32)
    scores = np.full((n, len(names)), np.nan, np.float32)
    matrices = np.full((n, 4, 4), np.nan, np.float32)
    valid = np.zeros(n, bool)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for i, frame in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks:
                continue
            pts = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
            labels = {x.category_name: x.score for x in result.face_blendshapes[0]}
            matrix = result.facial_transformation_matrixes[0]
            if pts.shape != (478, 3) or set(names) != set(labels):
                raise ValueError("Landmark schema differs from the original tracks")
            # Limit supervision to front and three-quarter views. A detector
            # can estimate a hidden eye on profiles, but cannot measure it.
            yaw = np.degrees(np.arcsin(np.clip(-matrix[2, 0], -1., 1.)))
            if abs(yaw) > 45. or not np.isfinite(pts).all():
                continue
            points[i] = pts
            matrices[i] = matrix
            scores[i] = [labels[k] for k in names]
            valid[i] = True
    return dict(timestamps=np.arange(n)/24., keypoints=points, scores=scores,
                matrices=matrices, valid=valid, names=names)


def add(video: Path, corpus: Path, task: Path):
    sources = json.loads((corpus/"sources.json").read_text())
    with (corpus/"manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    digest = sha(video)
    if any(s["sha256"] == digest or s["local_file"] == video.name for s in sources):
        raise ValueError("This take is already in the corpus")
    i = len(sources)
    if len(rows) != 145*i or i < 16:
        raise ValueError("Extract the complete original recordings first")
    frames = decode(video)
    with np.load(corpus/"tracks/00.npz", allow_pickle=False) as f:
        names = f["names"]
    with TemporaryDirectory(dir=corpus) as temp:
        stage = Path(temp)
        outputs = []
        for j, bgr in enumerate(frames):
            name = f"{i:02}_{j:04}.png"
            png = stage/name
            if (not cv2.imwrite(str(png), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    or not np.array_equal(cv2.imread(str(png), cv2.IMREAD_UNCHANGED), bgr)):
                raise RuntimeError(f"Lossy extraction at {j}")
            outputs.append((png, corpus/"frames"/name))
            rows.append(dict(file=name, clip=i, video=video.name, frame_0=j, seconds=j/24.,
                             tracked=0, weight=1., decoded_bgr_sha256=hashlib.sha256(bgr).hexdigest(),
                             png_sha256=sha(png)))
        print(f"{video.name}: verified all {len(frames)} individually decoded PNGs", flush=True)
        labels = track(frames, task, names)
        valid = labels["valid"]
        if not valid[:15].any() or not valid[-15:].any():
            raise ValueError("Need a measured entry and return")
        for row, ok in zip(rows[-len(frames):], valid):
            row["tracked"] = int(ok)
        track_path = stage/f"{i:02}.npz"
        np.savez_compressed(track_path, **labels)
        outputs.append((track_path, corpus/"tracks"/track_path.name))
        audio = stage/f"{i:02}.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
                        "-map", "0:a:0", "-c:a", "pcm_f32le", str(audio)], check=True)
        outputs.append((audio, corpus/"audio"/audio.name))
        sources.append(dict(id=i, file=video.name, local_file=video.name, sha256=digest,
                            width=544, height=544, fps=24., frames=len(frames),
                            tracked=int(valid.sum()), tracks_sha256=sha(track_path),
                            detector_sha256=sha(task), role="rotation"))
        with (stage/"manifest.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (stage/"sources.json").write_text(json.dumps(sources, indent=2)+"\n")
        if sha(video) != digest or any(target.exists() for _, target in outputs):
            raise ValueError("Source changed or output would replace a file")
        for src, target in outputs:
            src.rename(target)
        for name in ("manifest.csv", "sources.json"):
            (stage/name).replace(corpus/name)
    print("Total frames", len(rows), "new face measurements", int(valid.sum()),
          "rotation-only frames", int((~valid).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "corpus", "task"):
        p.add_argument(name, type=Path)
    add(**vars(p.parse_args()))
