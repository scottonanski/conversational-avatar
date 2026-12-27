"""Materialize the complete KATE corpus, preserving duplicate takes and timing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts.build_motion_cache import verified_frames, file_sha256, ROOT


def extract(source: Path, bundle: Path, output: Path) -> None:
    source, bundle, output = source.resolve(), bundle.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(bundle):
        raise ValueError("Choose a new folder outside the original data")
    meta = json.loads((bundle / "raw/sources.json").read_text())
    with (bundle / "frames.csv").open(newline="") as f:
        index = list(csv.DictReader(f))
    videos = sorted(p.relative_to(source).as_posix() for p in source.rglob("*")
                    if p.suffix.lower() in (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"))
    if ([s["id"] for s in meta] != list(range(16)) or len(index) != 2320
            or not {s["local_file"] for s in meta}.issubset(videos)):
        raise ValueError("The video inventory must match the complete tracking manifest")
    extra = sorted(set(videos) - {s["local_file"] for s in meta})
    if extra:
        print("Additional footage needs local tracking before training:", extra)
    portrait = cv2.imread(str(source / "main-portait.jpg"))
    if portrait is None or not np.array_equal(portrait, cv2.imread(str(ROOT / "assets/portrait.png"))):
        raise ValueError("Wrong portrait")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "corpus"
        for sub in ("frames", "audio", "tracks"):
            (dest / sub).mkdir(parents=True)
        rows = []
        for s in meta:
            i = s["id"]
            video = source / s["local_file"]
            track = bundle / f"raw/{i:02}.npz"
            if file_sha256(video) != s["sha256"] or file_sha256(track) != s["tracks_sha256"]:
                raise ValueError(f"Source or track mismatch for {video}")
            with np.load(track, allow_pickle=False) as t:
                valid = t["valid"]
                if (valid.shape != (145,) or valid.sum() != s["tracked"]
                        or not np.allclose(t["timestamps"], np.arange(145)/24)):
                    raise ValueError(f"Invalid timebase in {track}")
            shutil.copyfile(track, dest / f"tracks/{i:02}.npz")
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(video),
                            "-map", "0:a:0", "-c:a", "pcm_f32le", str(dest / f"audio/{i:02}.wav")],
                           check=True)
            frames = verified_frames(video, source / "frames" / video.stem)
            for j, rgb in enumerate(frames):
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ref = index[len(rows)]
                digest = hashlib.sha256(bgr).hexdigest()
                if ((int(ref["clip"]), int(ref["frame_0"]), int(ref["tracked"])) != (i, j, int(valid[j]))
                        or digest != ref["decoded_bgr_sha256"]):
                    raise ValueError(f"Mismatched reference at {i:02}/{j}")
                name = f"{i:02}_{j:04}.png"
                frame = dest / "frames" / name
                if not cv2.imwrite(str(frame), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(frame)
                if not np.array_equal(cv2.imread(str(frame), cv2.IMREAD_UNCHANGED), bgr):
                    raise ValueError(f"Lossy extraction at {frame}")
                rows.append(dict(file=name, clip=i, video=video.name, frame_0=j, seconds=j/24,
                                 tracked=int(valid[j]), weight=.5 if i in (8, 15) else 1.,
                                 decoded_bgr_sha256=digest, png_sha256=file_sha256(frame)))
            print(i, video.name, len(frames), "lossless frames", flush=True)
        if len(rows) != 2320:
            raise ValueError("Incomplete extraction")
        with (dest / "manifest.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (dest / "sources.json").write_text(json.dumps(meta, indent=2) + "\n")
        dest.rename(output)
    print("Verified", len(rows), "frames in", output / "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.source, args.bundle, args.output)
