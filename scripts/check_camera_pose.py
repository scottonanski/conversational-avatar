"""Check deployed GNM pose against actual source tracks and rendered listening frames.

Use .venv-gnm and the landmark output of scripts.track_kate_pairs and measure_motion.
No camera or other devices are opened.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"app/vision"))
from gnm_worker import GNMFaceAnalyzer


def check(source, model, folder):
    cv2.setNumThreads(1)
    analyzer = GNMFaceAnalyzer()
    xy = np.load(source)["xy"]
    m = np.load(model, allow_pickle=False)
    pose = m["euler_deg"][..., [1, 0]]
    valid = m["valid"] & np.isfinite(xy).all(axis=(-1, -2))
    frontal = valid & (abs(pose[..., 0]) <= 22.)
    side = valid & (abs(pose[..., 0]) >= 36.)
    results = np.full_like(pose, np.nan)
    for i, j in zip(*np.where(valid)):
        results[i, j] = analyzer._estimate_pose(xy[i, j], 512, 512)[:2]
    # Compare the change in pose. The two 3-D templates have different axes
    # and a constant offset. Do not use the offset to hide a missed turn.
    reference = pose[frontal] * [1., -1.]
    errors = results[frontal]-reference
    bias = np.median(errors, axis=0)
    corrected = np.abs(errors-bias)
    within = frontal[:, 1:] & frontal[:, :-1]
    jumps = np.abs(np.diff(results, axis=1)[within])
    print("frontal frames", len(errors), "yaw/pitch offset", bias.round(2),
          "p95 residual", np.percentile(corrected, 95, axis=0).round(2),
          "steps >8 degrees", (jumps > 8).sum(0), "extreme", (abs(results[frontal]) > 40).any(1).sum())
    print("true side views", side.sum(), "detected beyond 26 degrees", (abs(results[side, 0]) >= 26.).sum())
    # Keep separate counts for real side turns and near-frontal jitter.
    assert np.isfinite(results[valid]).all()
    assert np.max(abs(results[frontal])) < 40.
    assert np.mean(abs(results[side, 0]) >= 26.) > .85
    assert (jumps > 8).mean() < .005
    seen = []
    for key, scene in json.loads((folder/"metrics.json").read_text()).items():
        points = np.load(folder/f"{key}.face.npz")["xy"][:scene["listening"]]
        seen.extend(analyzer._estimate_pose(p, 512, 512) for p in points)
    angles = np.asarray(seen)
    print("rendered listening", len(seen), "absolute maximum", abs(angles).max(0).round(2),
          "extreme", (abs(angles[:, :2]) > 40).any(1).sum())
    assert abs(angles[:, :2]).max() < 40.


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "model", "folder"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    check(args.source, args.model, args.folder)
