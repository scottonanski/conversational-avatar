#!/usr/bin/env python3
"""04_preview.py — assemble 30s silent-idle loop (Levels 1 + 2a only, photographic).

Shuffles listening clips to >=720f (30s @24fps), joins with N-frame crossfades.
Writes measurements/preview_idle_30s.mp4 (H.264, 960x960, 24fps) + preview_idle.json.
No morphing, no flow, no RIFE. Tests whether Level 1/2a alone can sustain presence.
"""
import cv2
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from renderer import crossfade, load_bgr

ROOT = Path(__file__).resolve().parents[1]
XF = 6
TARGET = 720

def main(seed=7):
    random.seed(seed)
    clips = [c for c in json.load(open(ROOT / "library" / "clips.json"))["clips"] if c["kind"] == "listening"]
    random.shuffle(clips)
    # repeat shuffled pool until >= TARGET frames (notes repetition for honesty)
    seq, i = [], 0
    total = 0
    while total < TARGET + XF * 8:
        c = clips[i % len(clips)]
        seq.append(c)
        total += c["n"]
        i += 1
    repeats = len(seq) - len(clips)
    t0 = time.time()
    out = ROOT / "measurements" / "preview_idle_30s.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 24, (960, 960))
    assert vw.isOpened(), "VideoWriter failed"
    prev_tail = None
    written = 0
    for c in seq:
        paths = [ROOT / "library" / "frames" / f"{c['source']}_f{k:06d}.jpg"
                 for k in range(c["entry"], c["exit"] + 1)]
        for j, p in enumerate(paths):
            if written >= TARGET:
                break
            frame = load_bgr(str(p))
            if prev_tail is not None and j < XF:
                frame = crossfade(prev_tail, frame, (j + 1) / (XF + 1))
            vw.write(frame)
            written += 1
            if written >= TARGET:
                prev_tail = frame
                break
        prev_tail = load_bgr(str(paths[-1]))
        if written >= TARGET:
            break
    vw.release()
    wall = time.time() - t0
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height,r_frame_rate,duration,nb_frames",
                            "-of", "default=noprint_wrappers=1", str(out)],
                           capture_output=True, text=True, check=True).stdout
    meta = {"seed": seed, "clips_used": [c["id"] for c in seq], "n_clips": len(seq),
            "pool": len(clips), "repeats_needed": max(0, repeats),
            "frames": written, "wall_s": round(wall, 2),
            "file_MB": round(out.stat().st_size / 1e6, 2),
            "ffprobe": probe.strip(),
            "method": f"Level1 shuffle + Level2a crossfade {XF}f",
            "note": "Photographic only. Repetition disclosed: 23.5s pool stretched to 30s."}
    json.dump(meta, open(ROOT / "measurements" / "preview_idle.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))
    # re-encode to H.264 for universal playback (still photographic)
    h264 = ROOT / "measurements" / "preview_idle_30s_h264.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(h264)], check=True)
    print(f"h264: {h264.stat().st_size/1e6:.2f} MB")

if __name__ == "__main__":
    main()
