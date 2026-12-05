#!/usr/bin/env python3
"""01_extract.py — lossless-preserving frame extraction (derived assets are LOSSY JPG).

Reads: assets/*.mp4 (NEVER modified) + configs/settings.yaml
Writes: library/frames/*.jpg (derived, lossy), library/frames.jsonl, library/thumbnails/*, measurements/extraction.json

Constraints honored:
- Originals untouched; exact source timestamps preserved as frame_index/24.
- Bounded memory: ffmpeg streams to disk; Python holds one row at a time.
- No GPU. Measures wall time, output bytes, baseline vs post free RAM.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
LIB = ROOT / "library"
FRAMES = LIB / "frames"
THUMBS = LIB / "thumbnails"
MEAS = ROOT / "measurements"

SOURCES = [
    # (key, filename, fps, native_w, native_h, ffmpeg_filter_or_None, category)
    ("conversation_30s", "conversation_30s.mp4", 24, 960, 960, None, "speaking"),
    # 1280x720 pillarboxed → center 720x720 crop then lanczos to 960
    ("gemini_generated", "gemini_generated_video_a689f19c.mp4", 24, 1280, 720,
     "crop=720:720:280:0,scale=960:960:flags=lanczos", "smiling"),
    # 544 square → lanczos upscale for ANALYSIS copy only (native retained in assets)
    ("vaxNU", "vaxNU.mp4", 24, 544, 544, "scale=960:960:flags=lanczos", "smiling"),
    # purpose-generated listening: native 544 kept; 960 copy is analysis/derivative only.
    # Resolution-mixing evaluated explicitly in Checkpoint 4 (E2 vs E3).
    ("listening_30s", "listening_30s.mp4", 24, 544, 544,
     "scale=960:960:flags=lanczos", "listening"),
    ("listening_30s_new", "listening_30s_new.mp4", 24, 544, 544,
     "scale=960:960:flags=lanczos", "listening"),
]

PORTRAIT = ("portrait", "portrait.png", 1254, 1254,
            "scale=960:960:flags=lanczos")  # analysis copy; native PNG kept in assets/


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def free_snapshot() -> str:
    try:
        out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
        return out.strip()
    except Exception as e:
        return f"free unavailable: {e}"


def extract_video(key: str, filename: str, fps: int, nw: int, nh: int, vf: str | None,
                  category: str, rows: list[dict], t0: float) -> int:
    src = ASSETS / filename
    assert src.exists(), f"missing source {src}"
    # count frames via ffprobe (fast, no decode to RAM)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True)
    n = int(probe.stdout.strip())
    pattern = str(FRAMES / f"{key}_f%06d.jpg")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if vf:
        cmd += ["-vf", vf]
    # NOTE: mjpeg q:v 3 ≈ q95 — LOSSY by design. Provenance kept via frames.jsonl.
    # -start_number 0 keeps derived filenames 0-indexed to match frame_index/timestamp.
    cmd += ["-start_number", "0", "-q:v", "3", pattern]
    run(cmd)
    for i in range(n):
        rows.append({
            "source": key, "src_file": filename,
            "frame_index": i, "timestamp_s": round(i / fps, 6),
            "fps": fps, "native_w": nw, "native_h": nh,
            "derived": f"{key}_f{i:06d}.jpg",
            "derived_w": 960, "derived_h": 960,
            "lossy": True, "filter": vf, "category": category,
        })
    print(f"  {key}: {n} frames", flush=True)
    return n


def main() -> int:
    FRAMES.mkdir(parents=True, exist_ok=True)
    THUMBS.mkdir(parents=True, exist_ok=True)
    MEAS.mkdir(parents=True, exist_ok=True)
    baseline_free = free_snapshot()
    print("Baseline RAM:\n" + baseline_free, flush=True)
    t_start = time.time()
    rows: list[dict] = []
    counts = {}
    for key, fn, fps, nw, nh, vf, category in SOURCES:
        counts[key] = extract_video(key, fn, fps, nw, nh, vf, category, rows, t_start)
    # portrait analysis copy (lossy JPG @960) + native reference row
    run(["ffmpeg", "-y", "-v", "error", "-i", str(ASSETS / PORTRAIT[1]),
         "-vf", PORTRAIT[4], "-q:v", "3", str(FRAMES / "portrait_960.jpg")])
    rows.append({"source": "portrait", "src_file": PORTRAIT[1], "frame_index": 0,
                 "timestamp_s": 0.0, "fps": None, "native_w": 1254, "native_h": 1254,
                 "derived": "portrait_960.jpg", "derived_w": 960, "derived_h": 960,
                 "lossy": True, "filter": PORTRAIT[4],
                 "note": "reference still, not a motion frame"})
    with open(LIB / "frames.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # contact sheets: every 24th frame (1/sec) per source → visual audit strip
    for key in ["conversation_30s", "gemini_generated", "vaxNU"]:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(FRAMES / f"{key}_f%06d.jpg"),
             "-vf", "select='not(mod(n\\,24))',scale=240:240,tile=8x4",
             "-frames:v", "1", str(THUMBS / f"contact_{key}.jpg")])
    # per-source first/mid/last full-size audit thumbs
    audit = {"conversation_30s": [0, 360, 721], "gemini_generated": [0, 120, 239],
             "vaxNU": [0, 72, 144]}
    for key, idxs in audit.items():
        for i in idxs:
            src = FRAMES / f"{key}_f{i:06d}.jpg"
            dst = THUMBS / f"audit_{key}_{i:06d}.jpg"
            if src.exists():
                run(["cp", str(src), str(dst)])
    wall = time.time() - t_start
    total_bytes = sum(p.stat().st_size for p in FRAMES.glob("*.jpg"))
    result = {
        "wall_seconds": round(wall, 2),
        "frames_total": len(rows),
        "counts": counts,
        "frames_dir_MB": round(total_bytes / 1e6, 1),
        "baseline_free": baseline_free,
        "post_free": free_snapshot(),
        "note": "Derived JPGs are LOSSY. Originals in assets/ unmodified.",
    }
    with open(MEAS / "extraction.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
