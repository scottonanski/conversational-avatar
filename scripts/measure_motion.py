"""Measure decoded RGB, independent of the motion model. Run in .venv-gnm."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/vision"))
from gnm_worker import GNMFaceAnalyzer


def measure(model, frames):
    model._last_roi = None
    points, poses, jumps = [], [], []
    prev = None
    for frame in frames:
        xy = model._detect_landmarks(frame)
        if xy is None or xy.shape != (729, 2):
            raise ValueError(f"GNM v4 tracking failed at {len(points)}")
        points.append(xy)
        poses.append(model._estimate_pose(xy, 512, 512))
        gray = cv2.cvtColor(frame[140:406, 110:402], cv2.COLOR_RGB2GRAY)
        jumps.append(0. if prev is None else cv2.absdiff(prev, gray).mean())
        prev = gray
    p = np.asarray(points)
    # Roll compensation from the two outer eye corners. GNM v4 HEAD
    # EDGE_XXS uses two eight-point rings at the iris boundaries.
    axis = p[:, 175] - p[:, 546]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    xy = np.stack([np.einsum("ntd,nd->nt", p, v) for v in
                   (axis, axis[:, ::-1]*[-1,1])], axis=-1)
    gaze = []
    for a, b, first in ((186,175,291), (546,557,647)):
        center = xy[:, first:first+8].mean(1)
        gaze.append((center-(xy[:, a]+xy[:, b])/2) / (xy[:, b, :1]-xy[:, a, :1]))
    # Center of inner lip edges and paired eyelid margins in source pixels.
    y = xy[:, :, 1]
    gap = ((y[:,233]-y[:,226]) + (y[:,320]-y[:,311]))/2
    lid = (y[:, [178,179,549,550]]-y[:, [171,170,542,541]]).mean(1)
    corners = [model.mouth_corner_a, model.mouth_corner_b]
    lift = y[:, [226,233]].mean(1)-y[:, corners].mean(1)
    brow = y[:, [175,546]].mean(1)-y[:, model.mid_brow].mean(1)
    return dict(gap=gap, lift=lift, lid=lid, brow=brow, gaze=np.mean(gaze, axis=0),
                pose=np.asarray(poses), jump=np.array(jumps), xy=p)


def worker_init():
    global model
    cv2.setNumThreads(1)
    model = GNMFaceAnalyzer()


def analyze(job):
    root, key = job
    frames = np.load(root / f"{key}.npy", mmap_mode="r")
    data = measure(model, frames)
    np.savez(root / f"{key}.face.npz", **data)
    print(root.name, key, len(frames), "lid gap jump min/50/95", *[
        np.round(np.percentile(data[k], [0,50,95]), 2) for k in ("lid", "gap", "jump")],
        flush=True)


if __name__ == "__main__":
    from multiprocessing import get_context
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    jobs = [(root, key) for root in args.folders
            for key in json.loads((root / "metrics.json").read_text())]
    with get_context("spawn").Pool(args.jobs, initializer=worker_init) as pool:
        pool.map(analyze, jobs, chunksize=1)
