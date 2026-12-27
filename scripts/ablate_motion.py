"""Leave-one-take-out retraining and paired Coordinator RGB comparisons."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from app.animation.learned_motion import ARTICULATION, ATTENTION
from scripts.render_motion_review import replay
from scripts.train_performance import train_performance

def trial(i):
    if i in ATTENTION:
        return "listening", (155, 358, 130, 345)
    if i in ARTICULATION:
        return "neutral", (294, 404, 170, 355)
    if i in (7, 13):
        return ("effort" if i == 7 else "tension"), (144, 250, 133, 369)
    if i == 2:
        return "humour", (145, 408, 128, 375)
    return "thinking", (148, 371, 120, 392)


def difference(root, reference, variant, i):
    key, (top, bottom, left, right) = trial(i)
    before, after = [json.loads((root / name / "metrics.json").read_text())[key]
                     for name in (reference, variant)]
    assert before["audio_sha256"] == after["audio_sha256"]
    if key in ("listening", "thinking"):
        indices = [j for j, (_, clip, _) in enumerate(before["events"])
                   if clip and clip.startswith(f"learned_{i:02}_")]
        assert not any(clip and clip.startswith(f"learned_{i:02}_")
                       for _, clip, _ in after["events"]) or variant.name == "repeat"
    else:
        assert any(event["clip"] == i for event in before["trace"])
        assert not any(event["clip"] == i for event in after["trace"]) or variant.name == "repeat"
        indices = range(before["speech"])
        if i in (2, 7, 13):
            indices = [j for j in indices if any(
                event["clip"] == i and abs(event["slot"]-j) <= (14 if i == 2 else 7)
                for event in before["trace"])]
    assert len(indices)
    a, b = [np.load(root / name / f"{key}.npy", mmap_mode="r") for name in (reference, variant)]
    assert a.shape == b.shape
    diff = np.array([np.abs(a[j, top:bottom, left:right].astype(float)
                            - b[j, top:bottom, left:right]).mean() for j in indices])
    return len(indices), float(diff.mean()), float(diff.max()), int(indices[diff.argmax()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--corpus", type=Path, required=True, help="Refit the dense performance controller")
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ["KATE_LAUNCH_BACKEND"] = "echo"
    torch.manual_seed(15)
    with np.load(args.source, allow_pickle=False) as data:
        count = len(data["valid"])
    groups = [(8, 15) if i == 8 else (i,) for i in range(count) if i != 15]
    selected = groups[args.start:args.stop]
    if not selected:
        parser.error("Select at least one source")
    cases = {trial(i)[0] for i, *_ in selected}
    fields = ("removed", "scenario", "frames", "repeat_mae", "removed_mae", "peak_mae", "peak_slot")
    with TemporaryDirectory(dir=root) as scratch, (root / f"ablate-{args.start}.csv").open("w") as f, \
            ExitStack() as resources:
        writer = csv.writer(f)
        writer.writerow(fields)
        cache = Path(scratch)/"fit.npz"
        def fit(omit=()):
            train_performance(args.source, args.corpus, cache, omit)

        fit()
        # Use one resident engine and the exact same TTS WAVs. Discard
        # intermediate uncompressed movies once paired differences are saved.
        reference = Path(scratch)/"reference"
        engine = replay(root, reference, cache, cases=cases)
        resources.callback(engine.close)
        with TemporaryDirectory(dir=scratch) as folder:
            repeat = Path(folder)/"repeat"
            replay(root, repeat, cache, engine, cases)
            floor = {i: difference(root, reference, repeat, i)[1] for i, *_ in selected}
        for group in selected:
            i = group[0]
            key = trial(i)[0]
            fit(group)
            with TemporaryDirectory(dir=scratch) as folder:
                variant = Path(folder)/"without"
                replay(root, variant, cache, engine, {key})
                n, mean, peak, slot = difference(root, reference, variant, i)
                row = ["+".join(f"{c:02}" for c in group), key, n, floor[i], mean, peak, slot]
                if not mean > floor[i]:
                    raise RuntimeError(f"No measurable effect above repeat noise: {row}")
                writer.writerow(row)
                f.flush()
                print("Ablation", row, flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
