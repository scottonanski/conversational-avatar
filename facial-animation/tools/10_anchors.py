#!/usr/bin/env python3
"""10_anchors.py — behavior anchors + offline bridge bank (no new deps).

Anchors (measured, not assumed):
  neutral: longest relaxed windows
  smile:   top smile-score windows (subtle; max 0.67 in pool)
  blink:   windows holding the most blink frames
  thinking: max-brow windows (limited: no gaze aversion in assets)
Unsupported by assets (no buttons will fake them): look-left/right (gaze span 0.03),
talking (dialogue-only bursts), surprise (no asset).

Precomputes 6f continuous-morph bridges for anchor pairs with jump>=9px into
library/bridges/<A>_to_<B>/. Compatible pairs use instant crossfade at runtime
(no precompute needed). Sequence selection stays runtime.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from morph_continuous import morph_pair
import importlib.util
spec = importlib.util.spec_from_file_location("m6", Path(__file__).resolve().parents[1] / "tools" / "06_morph.py")
m6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m6)

ROOT = Path(__file__).resolve().parents[1]
N = 6
GATE = 9.0

ANCHORS = [
    ("neutral-1", "listening_30s_new", 544, 639),
    ("neutral-2", "listening_30s", 518, 613),
    ("smile-1", "listening_30s_new", 96, 191),
    ("smile-2", "listening_30s", 614, 709),
    ("blink-1", "listening_30s_new", 544, 639),
    ("blink-2", "listening_30s_new", 0, 95),
    ("think-1", "listening_30s_new", 361, 456),
    ("think-2", "listening_30s", 288, 359),
]


def jump(a_src, a_i, b_src, b_i):
    la = m6.load_frame(a_src, a_i)[1]
    lb = m6.load_frame(b_src, b_i)[1]
    return float(np.sqrt(((la - lb) ** 2).sum(axis=1).mean()))


def main():
    bank = ROOT / "library" / "bridges"
    t0 = time.time()
    edges, skipped = [], []
    for an, asrc, ae0, ae1 in ANCHORS:
        for bn, bsrc, be0, be1 in ANCHORS:
            if an == bn:
                continue
            j = jump(asrc, ae1, bsrc, be0)
            if j < GATE:
                skipped.append(f"{an}->{bn} xfade-instant jump={j:.1f}")
                continue
            d = bank / f"{an}_to_{bn}"
            if (d / "f000.jpg").exists() and len(list(d.glob("*.jpg"))) == N:
                edges.append(f"{an}->{bn} cached")
                continue
            d.mkdir(parents=True, exist_ok=True)
            ia, la = m6.load_frame(asrc, ae1)
            ib, lb = m6.load_frame(bsrc, be0)
            for k in range(N):
                f = morph_pair(ia, ib, la, lb, (k + 1) / (N + 1))
                cv2.imwrite(str(d / f"f{k:03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            edges.append(f"{an}->{bn} morph-precomputed jump={j:.1f}")
            print(f"  {edges[-1]}", flush=True)
    meta = {"anchors": [{"name": n, "source": s, "entry": e, "exit": x} for n, s, e, x in ANCHORS],
            "gate_px": GATE, "bridge_frames": N,
            "unsupported": {"look-left": "gaze-x span 0.03 in pool — below perceptual threshold",
                            "look-right": "same",
                            "talking": "only dialogue-specific bursts; no neutral speech asset",
                            "surprise": "no asset in any category yet"}}
    json.dump(meta, open(bank / "anchors.json", "w"), indent=2)
    print(f"{len(edges)} morph edges banked, {len(skipped)} crossfade-instant, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
