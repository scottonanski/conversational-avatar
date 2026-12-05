#!/usr/bin/env python3
"""bench_components.py — baseline component costs for the hybrid experiment.

Reads ONLY existing artifacts. Writes hybrid/bench.json (new file).
Answers: landmark detect ms/frame, head-motion magnitude (static base OK?),
mouth-motion range, build_maps+remap ms @800^2 vs 11.25ms/frame budget,
landmark jitter (smoothing need?).
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FDIR = Path("/home/scott/Development/facial-animation-research/facial-animation")
sys.path.insert(0, str(FDIR / "app"))
TASK = FDIR / "models" / "face_landmarker.task"
NEURAL512 = BASE / "outputs" / "flash512_speech.mp4"
PORTRAIT = BASE / "assets_portrait.png"
STABLE = [33, 263, 168, 6, 197]


def make_landmarker():
    import mediapipe as mp
    M = mp.tasks.vision
    opts = M.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TASK)),
        running_mode=M.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3)
    return M.FaceLandmarker.create_from_options(opts)


def detect(det, bgr):
    import mediapipe as mp
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = bgr.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])


def lips_hull(lm):
    try:
        from mediapipe.python.solutions import face_mesh as fm
        idx = sorted({i for pair in fm.FACEMESH_LIPS for i in pair})
    except Exception:
        idx = list(range(61, 81)) + list(range(291, 311))
    hull = cv2.convexHull(lm[idx].astype(np.float32))
    return hull


def main():
    det = make_landmarker()
    cap = cv2.VideoCapture(str(NEURAL512))
    frames, lms, dts = [], [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        lm = detect(det, fr)
        dts.append((time.perf_counter() - t) * 1000)
        if lm is not None:
            frames.append(fr)
            lms.append(lm)
    cap.release()
    L = np.array(lms)  # N,478,2 @512
    n = len(L)
    cent = L[:, STABLE, :].mean(axis=1)
    head_std = float(np.abs(cent - cent.mean(0)).max())
    jitter = float(np.abs(np.diff(L, axis=0)).mean())
    areas, mouth_c = [], []
    for lm in L:
        hull = lips_hull(lm)
        areas.append(float(cv2.contourArea(hull)))
        mouth_c.append(hull.reshape(-1, 2).mean(0).tolist())
    mouth_c = np.array(mouth_c)

    # warp cost @800: portrait lm -> neural lm, t=1
    plm = detect(det, cv2.imread(str(PORTRAIT)))
    assert plm is not None, "no face in portrait"
    s = 800.0 / 512.0
    import morph_continuous as mc
    photo800 = (plm * (800.0 / max(cv2.imread(str(PORTRAIT)).shape[:2]))).astype(np.float64)
    neu800 = (L[n // 2] * s).astype(np.float64)
    shape = (800, 800, 3)
    t0 = time.perf_counter()
    for _ in range(3):
        mA, _ = mc.build_maps(photo800, neu800, 1.0, shape)
    build_ms = (time.perf_counter() - t0) / 3 * 1000
    img = np.zeros((800, 800, 3), np.uint8)
    t0 = time.perf_counter()
    for _ in range(10):
        cv2.remap(img, mA, None, cv2.INTER_LINEAR)
    remap_ms = (time.perf_counter() - t0) / 10 * 1000

    out = {
        "frames_detected": n,
        "detect_ms_mean": round(float(np.mean(dts)), 2),
        "detect_ms_p95": round(float(np.percentile(dts, 95)), 2),
        "head_centroid_maxdev_px512": round(head_std, 2),
        "landmark_jitter_mean_px512": round(jitter, 3),
        "mouth_area_min": round(float(min(areas)), 1),
        "mouth_area_max": round(float(max(areas)), 1),
        "mouth_center_range_px512": [round(float(np.ptp(mouth_c[:, 0])), 2),
                                     round(float(np.ptp(mouth_c[:, 1])), 2)],
        "build_maps_ms_800": round(build_ms, 1),
        "remap_ms_800": round(remap_ms, 2),
        "budget_ms_per_frame": 11.25,
        "warp_over_budget": bool(build_ms + remap_ms > 11.25),
    }
    (HERE / "bench.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
