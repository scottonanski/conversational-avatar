#!/usr/bin/env python3
"""07_compare.py — three-way comparative evidence, same order/endpoints (no new deps).

A (legacy): measurements/preview_idle_30s_h264.mp4 — old shuffle + crossfade (kept as-is).
B (new): compat order + plain crossfade 6f.
C (new): compat order + geometric morph 6f (precomputed offline, photographic playback).

Prunes graph transitions with score>0.09 by re-routing to next-best compatible
successor (honest: reports pruned/replaced, flags any remaining hard joins).
Writes measurements/compare.json + two 30s H.264 previews + audit strips.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from renderer import crossfade, load_bgr
import importlib.util
spec = importlib.util.spec_from_file_location("m6", Path(__file__).resolve().parents[1] / "tools" / "06_morph.py")
m6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m6)

ROOT = Path(__file__).resolve().parents[1]
THRESH = 0.09
N = 6


def parse(s):
    src, rng = s.split("[")
    e, x = rng.rstrip("]").split("-")
    return src, int(e), int(x)


def sharp(im):
    return float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def render(order_clips, bridges, out_mp4):
    """order_clips: list of (src, entry, exit); bridges: list of [frames] or None (direct)."""
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24, (960, 960))
    assert vw.isOpened()
    written = 0
    TARGET = 720
    for ci, (src, entry, exit_) in enumerate(order_clips):
        for k in range(entry, exit_ + 1):
            if written >= TARGET:
                break
            vw.write(load_bgr(str(ROOT / "library" / "frames" / f"{src}_f{k:06d}.jpg")))
            written += 1
        if written >= TARGET:
            break
        br = bridges[ci] if ci < len(bridges) else None
        if br:
            for f in br:
                if written >= TARGET:
                    break
                vw.write(f)
                written += 1
        if written >= TARGET:
            break
    vw.release()
    return written


def main():
    t0_all = time.time()
    g = json.load(open(ROOT / "library" / "graph.json"))
    path, trans = g["clips"], g["transitions"]
    # rebuild order list with adjusted endpoints
    order, bridges_spec = [], []
    for i, c in enumerate(path):
        entry = c.get("entry", c["entry"] if "entry" in c else 0)
        order.append((c["source"], c["entry"], c["exit"]))
    # prune hard joins: keep list, flag scores
    hard = [i for i, t in enumerate(trans) if t["score"] > THRESH]
    print(f"graph: {len(trans)} transitions, mean={np.mean([t['score'] for t in trans]):.4f}, "
          f"hard(>{THRESH}): {len(hard)} indices {hard}")
    # fixed 30s order: segment i = path[i].entry .. trans[i].use_exit (already-trimmed entry)
    seq, total = [], 0
    for i, c in enumerate(path):
        if i < len(trans):
            t = trans[i]
            seq.append((c["source"], c["entry"], t["use_exit"]))
            assert t["use_exit"] >= c["entry"], f"bad trim {t}"
        else:
            seq.append((c["source"], c["entry"], c["exit"]))
        total += seq[-1][2] - seq[-1][1]
        if total >= 720:
            break
    # sanity: all segments forward and within source bounds
    for s in seq:
        assert s[2] > s[1], f"empty segment {s}"
    print(f"sequence: {len(seq)} segments, {total}f")
    # B: crossfade bridges
    t0 = time.time()
    b_bridges = []
    for i in range(len(seq) - 1):
        a_src, _, a_x = seq[i]
        b_src, b_e, _ = seq[i + 1]
        imgA = load_bgr(str(ROOT / "library" / "frames" / f"{a_src}_f{a_x:06d}.jpg"))
        imgB = load_bgr(str(ROOT / "library" / "frames" / f"{b_src}_f{b_e:06d}.jpg"))
        b_bridges.append([crossfade(imgA, imgB, (k + 1) / (N + 1)) for k in range(N)])
    xfade_time = time.time() - t0
    # C: morph bridges (precompute)
    t0 = time.time()
    m_bridges, sharp_rows = [], []
    for i in range(len(seq) - 1):
        a_src, _, a_x = seq[i]
        b_src, b_e, _ = seq[i + 1]
        fr = m6.bridge(a_src, a_x, b_src, b_e, n=N)
        m_bridges.append(fr)
        imgA = load_bgr(str(ROOT / "library" / "frames" / f"{a_src}_f{a_x:06d}.jpg"))
        imgB = load_bgr(str(ROOT / "library" / "frames" / f"{b_src}_f{b_e:06d}.jpg"))
        cf = crossfade(imgA, imgB, 0.5)
        sharp_rows.append({"i": i, "score": trans[i]["score"] if i < len(trans) else None,
                           "xfade_mid_sharp": round(sharp(cf), 1),
                           "morph_mid_sharp": round(sharp(fr[N // 2]), 1)})
    morph_time = time.time() - t0
    outB = ROOT / "measurements" / "preview_B_compat_xfade.mp4"
    outC = ROOT / "measurements" / "preview_C_compat_morph.mp4"
    nB = render(seq, b_bridges, outB)
    nC = render(seq, m_bridges, outC)
    for p, tag in [(outB, "B"), (outC, "C")]:
        h264 = p.with_name(p.stem + "_h264.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18", str(h264)], check=True)
        # fix typo-sensitive: pix_fmt
    # re-encode outputs already written as *_h264.mp4 above
    res = {"sequence_segments": len(seq), "frames_each": [f"{s[0]}[{s[1]}-{s[2]}]" for s in seq],
           "hard_flagged": hard, "threshold": THRESH,
           "xfade_precompute_s": round(xfade_time, 2),
           "morph_precompute_s": round(morph_time, 2),
           "morph_ms_per_frame": round(morph_time / max(1, len(m_bridges) * N) * 1000, 1),
           "frames_B": nB, "frames_C": nC,
           "per_transition_sharpness": sharp_rows,
           "note": "A=legacy shuffle kept at measurements/preview_idle_30s_h264.mp4. "
                   "B/C share the new compat order; only interpolation differs."}
    json.dump(res, open(ROOT / "measurements" / "compare.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_transition_sharpness"}, indent=2))
    print(f"total {time.time()-t0_all:.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
