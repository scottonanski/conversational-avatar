#!/usr/bin/env python3
"""02_landmarks.py — MediaPipe Face Landmarker analysis (IMAGE mode, bounded memory).

Uses the task's EXISTING outputs, does not reinvent them:
- 478 facial landmarks (x,y,z normalized)
- 52 facial blendshape coefficients
- 4x4 facial transformation matrix (head pose proxy)

Reads: library/frames/*.jpg + library/frames.jsonl + models/face_landmarker.task
Writes: library/landmarks/*.npz (raw), library/metrics.csv (raw+derived),
        library/thumbnails/overlay_*.jpg (audit), measurements/landmarks.json

One frame in RAM at a time. No GPU. No RIFE/torch.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "face_landmarker.task"
FRAMES = ROOT / "library" / "frames"
LMDIR = ROOT / "library" / "landmarks"
THUMBS = ROOT / "library" / "thumbnails"
MEAS = ROOT / "measurements"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def free_mb() -> float:
    try:
        out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if line.startswith("Mem:"):
                return float(line.split()[2])
    except Exception:
        pass
    return -1.0


def main() -> int:
    assert MODEL.exists(), f"missing model {MODEL}"
    LMDIR.mkdir(parents=True, exist_ok=True)
    rows_meta = [json.loads(l) for l in open(ROOT / "library" / "frames.jsonl")]
    # portrait reference excluded from motion stats but still landmarked once
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    t0 = time.time()
    ram0 = free_mb()
    n_ok, n_miss = 0, 0
    metrics_rows = []
    overlay_done = set()
    with FaceLandmarker.create_from_options(options) as landmarker:
        for m in rows_meta:
            p = FRAMES / m["derived"]
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                metrics_rows.append({**m, "face": 0, "note": "unreadable"})
                n_miss += 1
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            res = landmarker.detect(mp_img)
            if not res.face_landmarks:
                metrics_rows.append({**m, "face": 0})
                n_miss += 1
                continue
            n_ok += 1
            lm = np.array([[pt.x, pt.y, pt.z] for pt in res.face_landmarks[0]], dtype=np.float32)
            bs_names = [c.category_name for c in res.face_blendshapes[0]]
            bs_scores = np.array([c.score for c in res.face_blendshapes[0]], dtype=np.float32)
            mat = np.array(res.facial_transformation_matrixes[0], dtype=np.float32)
            stem = Path(m["derived"]).stem
            np.savez_compressed(LMDIR / f"{stem}.npz", xyz=lm,
                                bs_names=np.array(bs_names), bs=bs_scores, matrix=mat)
            d = dict(zip(bs_names, bs_scores.tolist()))
            # Derived compatibility indicators (NOT identity proof — per authorization).
            mouth_open = float(d.get("jawOpen", 0) * 0.7 + d.get("mouthFunnel", 0) * 0.3)
            smile = float((d.get("mouthSmileLeft", 0) + d.get("mouthSmileRight", 0)) / 2)
            blink = float(max(d.get("eyeBlinkLeft", 0), d.get("eyeBlinkRight", 0)))
            brow_up = float(max(d.get("browInnerUp", 0), d.get("browOuterUpLeft", 0),
                                d.get("browOuterUpRight", 0)))
            # speaking-like proxy: mouth meaningfully open (threshold validated visually later)
            speaking_like = int(mouth_open > 0.15)
            metrics_rows.append({**m, "face": 1,
                                 "jawOpen": d.get("jawOpen", 0), "mouthFunnel": d.get("mouthFunnel", 0),
                                 "mouthPucker": d.get("mouthPucker", 0),
                                 "smile": smile, "blink": blink, "browUp": brow_up,
                                 "mouthOpen_proxy": mouth_open, "speaking_like": speaking_like,
                                 "tx": float(mat[0, 3]), "ty": float(mat[1, 3]), "tz": float(mat[2, 3])})
            # audit overlays: first/mid/last per source only (bounded)
            key, idx = m["source"], m["frame_index"]
            want = {"conversation_30s": {0, 360, 721}, "gemini_generated": {0, 120, 239},
                    "vaxNU": {0, 72, 144}, "listening_30s": {0, 360, 361, 721},
                    "listening_30s_new": {0, 360, 721}}.get(key, set())
            if idx in want and (key, idx) not in overlay_done:
                overlay_done.add((key, idx))
                h, w = img_bgr.shape[:2]
                pts = (lm[:, :2] * [w, h]).astype(int)
                ov = img_bgr.copy()
                for (x, y) in pts[::4]:
                    cv2.circle(ov, (int(x), int(y)), 2, (0, 255, 0), -1)
                cv2.imwrite(str(THUMBS / f"overlay_{key}_{idx:06d}.jpg"), ov)
            # free per-iteration refs explicitly (bounded RAM)
            del img_bgr, img_rgb, mp_img, lm, bs_scores, mat
    import csv as _csv
    keys = []
    for r in metrics_rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(ROOT / "library" / "metrics.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(metrics_rows)
    return _write_metrics_tail(metrics_rows, n_ok, n_miss, t0, ram0)


def detect_cuts():
    """Automatic source-discontinuity detection (MAD spikes + landmark jumps).

    Rule: MAD > 8.0 gray levels AND > 5x local median (±24f) at 272×272, OR
    landmark RMS jump > 5x local median. Cuts split sequences; no natural
    motion may cross them. Writes library/cuts.json. Bounded: one pair at a time.
    """
    import collections
    metas = [json.loads(l) for l in open(ROOT / "library" / "frames.jsonl")]
    by_src = collections.defaultdict(list)
    for m in metas:
        if m["source"] != "portrait":
            by_src[m["source"]].append(m["frame_index"])
    cuts = {}
    for src, idxs in sorted(by_src.items()):
        idxs = sorted(idxs)
        mads, jumps = [], []
        prev_g, prev_lm = None, None
        for i in idxs:
            g = cv2.imread(str(FRAMES / f"{src}_f{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            g = cv2.resize(g, (272, 272))
            lm = np.load(LMDIR / f"{src}_f{i:06d}.npz")["xyz"][:, :2].astype(np.float64)
            if prev_g is not None:
                mads.append(float(np.abs(g.astype(int) - prev_g.astype(int)).mean()))
                jumps.append(float(np.sqrt(((lm - prev_lm) ** 2).sum(axis=1).mean())))
            else:
                mads.append(0.0)
                jumps.append(0.0)
            prev_g, prev_lm = g, lm
        mads = np.array(mads)
        jumps = np.array(jumps)
        found = []
        for k in range(1, len(idxs)):
            lo, hi = max(0, k - 24), min(len(idxs), k + 25)
            lmed = float(np.median(mads[lo:hi])) + 1e-9
            ljmed = float(np.median(jumps[lo:hi])) + 1e-9
            # Absolute floors stop blinks/tracking-jitter tripping the ratio arm:
            # MAD arm needs a visible pixel break; landmark arm needs a real
            # geometric break (0.010 normalized units). Blinks fail both.
            if (mads[k] > 8.0 and mads[k] > 5 * lmed) or \
               (jumps[k] > 5 * ljmed and jumps[k] > 0.010):
                found.append({"between": [idxs[k - 1], idxs[k]],
                              "mad": round(float(mads[k]), 2),
                              "local_median_mad": round(lmed, 2),
                              "lm_jump": round(float(jumps[k]), 5)})
        cuts[src] = found
        print(f"  cuts {src}: {[(c['between'], c['mad']) for c in found] or 'none'}", flush=True)
    with open(ROOT / "library" / "cuts.json", "w") as f:
        json.dump(cuts, f, indent=2)
    return cuts


def _write_metrics_tail(metrics_rows, n_ok, n_miss, t0, ram0):
    print("--- source-discontinuity scan ---", flush=True)
    detect_cuts()
    wall = time.time() - t0
    total_npz = sum(p.stat().st_size for p in LMDIR.glob("*.npz"))
    result = {"wall_seconds": round(wall, 1),
              "fps_landmark": round(n_ok / wall, 1) if wall else 0,
              "frames_ok": n_ok, "frames_missed": n_miss,
              "landmarks_MB": round(total_npz / 1e6, 2),
              "ram_used_delta_MB": round(free_mb() - ram0, 1),
              "blendshapes": 52, "landmark_points": 478,
              "note": "Blendshape/SSIM scores are compatibility indicators, not identity proof."}
    with open(MEAS / "landmarks.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    # quick idle vs speaking split for the report (threshold 0.15, to be validated visually)
    import collections
    per_src = collections.Counter()
    speak = collections.Counter()
    for r in metrics_rows:
        if r.get("face"):
            per_src[r["source"]] += 1
            speak[r["source"]] += r.get("speaking_like", 0)
    print("speaking-like frames (mouthOpen_proxy>0.15):", dict(speak), "of", dict(per_src))
    return 0


if __name__ == "__main__":
    sys.exit(main())
