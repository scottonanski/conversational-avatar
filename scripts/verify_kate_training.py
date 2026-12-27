"""Reconcile every original video, extracted PNG, encoder input and fitted motion weight."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from app.animation.recorded_motion import file_sha256, load_performance
from scripts.add_rotation import decode
from scripts.build_motion_cache import apply_fixed_crop, verified_frames
from scripts.encode_kate import inventory, source_image
from scripts.train_motion import weights
from scripts.train_performance import train_performance


def verify(corpus, encoded, cache, output):
    lib = load_performance(cache)
    if lib is None:
        raise ValueError("No matching trained model")
    clips = lib.meta["clips"]
    assert lib.enabled == set(range(len(clips)))
    manifest = inventory(corpus, lib.meta)
    assert lib.meta["corpus_sha256"] == file_sha256(corpus/"manifest.csv")
    assert lib.meta["training_weight"] == float(lib.fit_weight.sum())
    assert lib.meta["excluded"] == [] and not any(c["held_out"] for c in clips)
    with cache.with_suffix(".csv").open() as f:
        motion = list(csv.DictReader(f))
    assert len(motion) == len(manifest) == lib.meta["total_frames"]
    images = np.load(encoded/"source.npy", mmap_mode="r")
    assert images.shape == (len(manifest), 512, 512, 3) and images.dtype == np.uint8
    assert hashlib.sha256(images).hexdigest() == lib.meta["input_sha256"]
    with np.load(encoded/"motion.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["delta_alpha"], lib.delta_alpha)
        np.testing.assert_array_equal(source["valid"], lib.valid)
        reference = source["alpha"][np.arange(len(clips)), source["neutral_indices"]]
        np.testing.assert_array_equal(source["alpha"]-reference[:, None], lib.delta_alpha)
        assert np.isfinite(source["alpha"]).all()
    w, edge, labels = weights(lib.valid)
    np.testing.assert_array_equal(lib.fit_weight, w)
    assert not np.any(lib.dense[~lib.valid]) and not np.any(lib.facial[~lib.valid])
    with TemporaryDirectory() as scratch:
        refit = Path(scratch)/"refit.npz"
        train_performance(encoded/"motion.npz", corpus, refit)
        with np.load(cache, allow_pickle=False) as fitted, np.load(refit, allow_pickle=False) as check:
            assert set(fitted.files) == set(check.files)
            for key in fitted.files:
                if key == "meta_json":
                    assert json.loads(str(fitted[key])) == json.loads(str(check[key]))
                elif fitted[key].dtype.kind == "f":
                    np.testing.assert_allclose(fitted[key], check[key], atol=1.e-6, equal_nan=True)
                else:
                    np.testing.assert_array_equal(fitted[key], check[key])
    root = Path(lib.meta["source_videos_dir"])
    rows = []
    for i, clip in enumerate(clips):
        video = root / clip["local_file"]
        assert file_sha256(video) == clip["sha256"]
        if clip.get("role") == "rotation":
            frames = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for bgr in decode(video))
        else:
            frames = verified_frames(video, root/"frames"/video.stem)
        for j, rgb in enumerate(frames):
            k = len(rows)
            entry = manifest[k]
            assert (int(motion[k]["clip"]), int(motion[k]["frame_0"])) == (i, j)
            assert bool(int(entry["tracked"])) == lib.valid[i, j]
            assert np.array_equal(source_image(corpus, entry), rgb)
            assert np.array_equal(images[k], apply_fixed_crop(rgb, lib.meta["crop_544"]))
            assert float(motion[k]["code_weight"]) == w[i, j] == float(entry["weight"]) > 0
            assert float(motion[k]["incoming_velocity_weight"]) == edge[i, j]
            assert float(motion[k]["tracking_weight"]) == labels[i, j]
            assert int(motion[k]["anchor"]) == int(clip["neutral_anchor_frame"] == j)
            rows.append({**entry, **motion[k], "face_points": int(lib.valid[i, j])*478,
                         "encoded_input_sha256": hashlib.sha256(images[k]).hexdigest(),
                         "motion_code_norm": float(np.linalg.norm(lib.delta_alpha[i, j]))})
    assert len(rows) == len(manifest)
    assert max(float(row["lip_gap_px"]) for row in rows if int(row["anchor"])) <= .5
    assert clips[8]["sha256"] == clips[15]["sha256"]
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(files=len(rows), videos=len(clips), tracked=int(lib.valid.sum()),
                          untracked=int((~lib.valid).sum()), code_weight=float(w.sum()),
                          edge_weight=float(edge.sum()), tracking_weight=float(labels.sum()),
                          motion_sha256=file_sha256(cache), coverage=file_sha256(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "encoded", "cache", "output"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
