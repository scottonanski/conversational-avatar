"""Independent 729-point measurements on the source images and their reconstructions."""
import argparse
from multiprocessing import get_context
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/vision"))
from gnm_worker import GNMFaceAnalyzer


def initialize():
    global model
    cv2.setNumThreads(1)
    model = GNMFaceAnalyzer()


def track(job):
    file, take = job
    frames = np.load(file, mmap_mode="r")[take*145:(take+1)*145]
    if frames.shape != (145, 512, 512, 3) or frames.dtype != np.uint8:
        raise ValueError(file)
    model._last_roi = None
    output = np.full((145, 729, 2), np.nan, np.float32)
    for j, image in enumerate(frames):
        xy = model._detect_landmarks(image)
        if xy is not None and np.isfinite(xy).all():
            output[j] = xy
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.jobs, initializer=initialize) as pool:
        for src in args.inputs:
            n = len(np.load(src, mmap_mode="r"))
            if not n or n % 145:
                raise ValueError("Expect complete takes")
            xy = np.stack(pool.map(track, [(src, i) for i in range(n//145)], chunksize=1))
            valid = np.isfinite(xy).all(axis=(2, 3))
            np.savez(src.with_suffix(".gnm.npz"), xy=xy, valid=valid)
            print(src, int(valid.sum()), "tracked, by take", valid.sum(1), flush=True)
