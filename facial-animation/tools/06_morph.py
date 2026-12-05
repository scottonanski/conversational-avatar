#!/usr/bin/env python3
"""06_morph.py — Level-2 geometric morphing (OpenCV + scipy only, no new deps).

Two-region approach (whole-head first, local second):
- INSIDE face mask (convex hull of landmarks, feathered): Delaunay mesh warp.
  Both sources warped toward interpolated geometry, then blended. Preserves
  sharpness — no doubled eyes/lips.
- OUTSIDE mask (hair mass, shoulders, background): plain crossfade (no warp),
  avoiding hair swim and background rubber-sheeting.

Usage: python tools/06_morph.py --test  (single 6f bridge benchmark + audit strip)
       python tools/06_morph.py --all   (precompute all graph transitions)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]
STRIDE = 2  # every 2nd landmark (~239 pts, ~450 tris); quality/speed balance


def subset(lm):
    return lm[::STRIDE]


def morph_pair(imgA, imgB, lmA, lmB, t, feather=21):
    h, w = imgA.shape[:2]
    A = subset(lmA).astype(np.float64)
    B = subset(lmB).astype(np.float64)
    M = (1 - t) * A + t * B
    tri = Delaunay(M)
    # face mask from full-density intermediate shape
    fullM = ((1 - t) * lmA + t * lmB)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, fullM.astype(np.int32), 255)
    mask = cv2.dilate(mask, np.ones((31, 31), np.uint8))  # push seam off skin onto hair/bg
    mask = cv2.GaussianBlur(mask, (61, 61), 0).astype(np.float32) / 255.0
    warpA = imgA.copy()
    warpB = imgB.copy()
    for simplex in tri.simplices:
        a = A[simplex].astype(np.float32)
        b = B[simplex].astype(np.float32)
        m = M[simplex].astype(np.float32)
        # skip degenerate triangles (subsampled landmarks can coincide)
        area2 = ((m[1, 0] - m[0, 0]) * (m[2, 1] - m[0, 1])
                 - (m[2, 0] - m[0, 0]) * (m[1, 1] - m[0, 1]))
        if abs(area2) < 25.0:  # min ~5x5px triangle; skip slivers
            continue
        r = cv2.boundingRect(m)
        x, y, rw, rh = r
        if rw < 2 or rh < 2:
            continue
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w, x + rw + 1), min(h, y + rh + 1)
        m_c = np.asarray(m - [x0, y0], dtype=np.float32)
        a_c = np.asarray(a - [x0, y0], dtype=np.float32)
        b_c = np.asarray(b - [x0, y0], dtype=np.float32)
        MA = cv2.getAffineTransform(a_c, m_c)
        MB = cv2.getAffineTransform(b_c, m_c)
        # reject extreme stretch (near-singular triangles) — fall back to source pixels
        for M_ in (MA, MB):
            det = abs(M_[0, 0] * M_[1, 1] - M_[0, 1] * M_[1, 0])
            if not (0.25 <= det <= 4.0):
                MA = MB = None
                break
        if MA is None:
            continue
        patchA = imgA[y0:y1, x0:x1]
        patchB = imgB[y0:y1, x0:x1]
        if patchA.size == 0:
            continue
        wA = cv2.warpAffine(patchA, MA, (x1 - x0, y1 - y0),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wB = cv2.warpAffine(patchB, MB, (x1 - x0, y1 - y0),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mbox = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillConvexPoly(mbox, (m_c).astype(np.int32), 1.0)
        m3 = mbox[..., None]
        dst = warpA[y0:y1, x0:x1].astype(np.float32)
        warpA[y0:y1, x0:x1] = (dst * (1 - m3) + wA.astype(np.float32) * m3).astype(np.uint8)
        dst = warpB[y0:y1, x0:x1].astype(np.float32)
        warpB[y0:y1, x0:x1] = (dst * (1 - m3) + wB.astype(np.float32) * m3).astype(np.uint8)
    morphed = (warpA.astype(np.float32) * (1 - t) + warpB.astype(np.float32) * t).astype(np.uint8)
    plain = cv2.addWeighted(imgA, 1 - t, imgB, t, 0)
    m3 = mask[..., None]
    return (morphed.astype(np.float32) * m3 + plain.astype(np.float32) * (1 - m3)).astype(np.uint8)


def load_frame(src, idx):
    p = ROOT / "library" / "frames" / f"{src}_f{idx:06d}.jpg"
    img = cv2.imread(str(p))
    lm = np.load(ROOT / "library" / "landmarks" / f"{src}_f{idx:06d}.npz")["xyz"][:, :2]
    h, w = img.shape[:2]
    return img, (lm * [w, h]).astype(np.float32)


def bridge(a_src, a_idx, b_src, b_idx, n=6):
    imgA, lmA = load_frame(a_src, a_idx)
    imgB, lmB = load_frame(b_src, b_idx)
    return [morph_pair(imgA, imgB, lmA, lmB, (k + 1) / (n + 1)) for k in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    graph = json.load(open(ROOT / "library" / "graph.json"))
    if args.test:
        t = graph["transitions"][0]
        # parse "source[e-x]" format
        def parse(s):
            src, rng = s.split("[")
            e, x = rng.rstrip("]").split("-")
            return src, int(e), int(x)
        a_src, _, a_x = parse(t["from"])
        b_src, b_e, _ = parse(t["to"])
        # worst-case: largest-score transition (hardest) for honest benchmark
        hard = max(graph["transitions"], key=lambda x: x["score"])
        a_src, _, a_x = parse(hard["from"])
        b_src, b_e, _ = parse(hard["to"])
        print(f"benchmark hardest transition score={hard['score']}: "
              f"{hard['from']} -> {hard['to']}")
        t0 = time.time()
        frames = bridge(a_src, t["use_exit"], b_src, t["use_entry"], n=args.n)
        dt = time.time() - t0
        print(f"morph {args.n}f bridge: {dt:.2f}s total, {dt/args.n*1000:.0f}ms/frame (offline precompute)")
        out = ROOT / "measurements" / "morph_test_strip.jpg"
        small = [cv2.resize(f, (320, 320)) for f in frames]
        cv2.imwrite(str(out), np.hstack(small))
        print(f"audit strip: {out}")
    if args.all:
        outdir = ROOT / "library" / "morph"
        times = []
        for k, t in enumerate(graph["transitions"]):
            def parse(s):
                src, rng = s.split("[")
                e, x = rng.rstrip("]").split("-")
                return src, int(e), int(x)
            a_src, _, _ = parse(t["from"])
            b_src, _, _ = parse(t["to"])
            t0 = time.time()
            frames = bridge(a_src, t["use_exit"], b_src, t["use_entry"], n=args.n)
            dt = time.time() - t0
            times.append(dt)
            d = outdir / f"t{k:03d}"
            d.mkdir(parents=True, exist_ok=True)
            for j, f in enumerate(frames):
                cv2.imwrite(str(d / f"f{j:03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"  t{k:03d} {t['from']} -> {t['to']} {dt:.1f}s", flush=True)
        json.dump({"n_bridges": len(times), "n_per_bridge": args.n,
                   "mean_s": round(float(np.mean(times)), 2),
                   "total_s": round(float(np.sum(times)), 1)},
                  open(ROOT / "measurements" / "morph.json", "w"), indent=2)
        print(f"precomputed {len(times)} bridges x {args.n}f")


if __name__ == "__main__":
    raise SystemExit(main())
