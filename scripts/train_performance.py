"""Learn motion and dense face-to-FLOAT regression for live performance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.animation.performance import SCHEMA
from scripts.encode_kate import inventory
from scripts.train_motion import HOLDOUT, ridge, train, weights


def landmarks(tracks, anchors, valid):
    """Keep rigid movement and expression separate in the *measurements*.

    The eyes, bridge of the nose, temples and forehead give an approximate
    rigid frame. Never transform or resample the underlying RGB image.
    """
    points = np.where(valid[..., None, None], tracks, 0.).astype(np.float64)*544
    reference = points[np.arange(len(points)), anchors][:, None]
    rigid = [10, 151, 168, 6, 33, 133, 362, 263, 127, 356, 234, 454]
    cur, ref = points[:, :, rigid], reference[:, :, rigid]
    c0, c1 = cur.mean(-2, keepdims=True), ref.mean(-2, keepdims=True)
    x, y = cur-c0, ref-c1
    u, _, vt = np.linalg.svd(x.swapaxes(-2, -1) @ y)
    u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    scale = np.sqrt(np.sum(y*y, axis=(-1, -2)) / np.maximum(1., np.sum(x*x, axis=(-1, -2))))
    aligned = ((points - c0) @ (u @ vt))*scale[..., None, None] + c1

    def displacements(p):
        d = (p - reference)[..., :2]
        return np.where(valid[..., None, None], d, 0.).reshape(*valid.shape, -1)

    return displacements(points), displacements(aligned)


def fit_landmarks(data, raw, aligned, omit):
    weight = weights(data["valid"], omit)[2]
    inverse = ridge(raw, data["delta_alpha"].astype(float), weight, 1800.)
    return raw @ inverse, aligned @ inverse


def train_performance(source, corpus, output, omit=()):
    if source.resolve() == output.resolve() or output.suffix != ".npz":
        raise ValueError("Keep training data separate from the runtime cache")
    with np.load(source, allow_pickle=False) as f:
        data = dict(f)
    meta = json.loads(str(data["meta_json"]))
    inventory(corpus, meta)
    if output.resolve().is_relative_to(Path(meta["source_videos_dir"]).resolve()):
        raise ValueError("Write outside the source footage directory")
    if meta["corpus_sha256"] != hashlib.sha256((corpus / "manifest.csv").read_bytes()).hexdigest():
        raise ValueError("Wrong training corpus")
    tracks = []
    for i in range(len(meta["clips"])):
        with np.load(corpus / f"tracks/{i:02}.npz", allow_pickle=False) as f:
            if not np.array_equal(f["valid"], data["valid"][i]):
                raise ValueError("Mismatch in valid observations")
            tracks.append(f["keypoints"])
    raw, aligned = landmarks(np.stack(tracks), data["neutral_indices"], data["valid"])
    held = [i for i in HOLDOUT if i not in omit]
    estimate, _ = fit_landmarks(data, raw, aligned, (*held, *omit))
    true = data["delta_alpha"][held]
    errors = dict(withheld=held, rmse=float(np.mean((true-estimate[held])**2)**.5),
                  neutral_rmse=float(np.mean(true**2)**.5))
    print("Dense landmark inverse on withheld takes", errors)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        path = Path(scratch) / "dynamics.npz"
        train(source, path, omit)
        with np.load(path, allow_pickle=False) as f:
            arrays = dict(f)
        meta = json.loads(str(arrays.pop("meta_json")))
        dense, facial = fit_landmarks(data, raw, aligned, omit)
        meta.update(schema_version=SCHEMA, dense_validation=errors, landmarks=478)
        final = Path(scratch) / "performance.npz"
        np.savez_compressed(final, meta_json=json.dumps(meta), dense=dense.astype(np.float32),
                            facial=facial.astype(np.float32), **arrays)
        path.with_suffix(".csv").replace(output.with_suffix(".csv"))
        final.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--omit", nargs="+", type=int, default=())
    args = p.parse_args()
    train_performance(args.source, args.corpus, args.output, args.omit)
