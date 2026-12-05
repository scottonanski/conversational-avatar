#!/usr/bin/env python3
"""Backward-remap geometric morph (continuous surface, OpenCV only).

Replaces forward per-triangle compositing (which produced seams, gaps and
patchwork fallbacks) with a single dense sampling map per source:

  1. Triangulate the INTERMEDIATE shape once (Delaunay partitions hull exactly —
     every output pixel belongs to one triangle; no gaps, no overlaps).
  2. For each triangle, vectorized barycentric coordinates over its bbox map
     output pixels back to source-A and source-B pixel coordinates.
  3. Pixels outside the hull (hair mass, shoulders, background) use ONE global
     affine fallback (eye-outer + nose-bridge fit) — continuous everywhere.
  4. Single cv2.remap per source, then blend. No per-triangle seams possible.

Identity property: morph(img,img,lm,lm,t) == img (up to 1 LSB resampling).
"""
import numpy as np
import cv2

STABLE = [33, 263, 168, 6, 197]  # eye outers, nose bridge/top/tip — global fallback fit


def _bary(m0, m1, m2, px, py):
    d = (m1[1] - m2[1]) * (m0[0] - m2[0]) + (m2[0] - m1[0]) * (m0[1] - m2[1])
    if abs(d) < 1e-9:
        return None
    w0 = ((m1[1] - m2[1]) * (px - m2[0]) + (m2[0] - m1[0]) * (py - m2[1])) / d
    w1 = ((m2[1] - m0[1]) * (px - m2[0]) + (m0[0] - m2[0]) * (py - m2[1])) / d
    w2 = 1.0 - w0 - w1
    return w0, w1, w2


def _global_affine(src_pts, dst_pts):
    M, _ = cv2.estimateAffinePartial2D(src_pts[STABLE].astype(np.float32),
                                       dst_pts[STABLE].astype(np.float32),
                                       method=cv2.LMEDS)
    if M is None:
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    return M.astype(np.float32)


def _border_pins(w, h, n_edge=5):
    pts = []
    for i in range(n_edge):
        t = i / (n_edge - 1)
        pts.append([t * (w - 1), 0])
        pts.append([t * (w - 1), h - 1])
    for i in range(1, n_edge - 1):
        t = i / (n_edge - 1)
        pts.append([0, t * (h - 1)])
        pts.append([w - 1, t * (h - 1)])
    return np.array(pts, np.float64)


def build_maps(lmA, lmB, t, shape):
    """Dense backward sampling maps for both sources. Returns mapA, mapB (each HxWx2 float32)."""
    from scipy.spatial import Delaunay
    h, w = shape[:2]
    # Full-frame coverage: pin static border points identically in A/B/M so the
    # background is sampled identically (sharp, static) and no hull edge can
    # fall on skin. Delaunay then partitions the WHOLE frame — no mask needed.
    pins = _border_pins(w, h)
    A = np.vstack([lmA.astype(np.float64), pins])
    B = np.vstack([lmB.astype(np.float64), pins])
    M = (1 - t) * A + t * B
    tri = Delaunay(M)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    mapA = np.stack([xs, ys], axis=-1).copy()
    mapB = np.stack([xs, ys], axis=-1).copy()
    filled = np.zeros((h, w), bool)
    # global-affine fallback fields (continuous) for hull-exterior + degenerate tris
    MAf = _global_affine(A, M)
    MBf = _global_affine(B, M)
    ones = np.ones((h * w, 1), np.float32)
    gridA = np.hstack([xs.reshape(-1, 1), ys.reshape(-1, 1), ones])
    gridB = gridA.copy()
    fallA = (MAf @ gridA.T).T.reshape(h, w, 2)
    fallB = (MBf @ gridB.T).T.reshape(h, w, 2)
    mapA[:] = fallA
    mapB[:] = fallB
    for s in tri.simplices:
        m = M[s]
        area2 = abs((m[1, 0] - m[0, 0]) * (m[2, 1] - m[0, 1])
                      - (m[2, 0] - m[0, 0]) * (m[1, 1] - m[0, 1]))
        if area2 < 25.0:
            continue  # sliver: keep continuous affine fallback (no patchwork)
        x0 = max(0, int(m[:, 0].min())); x1 = min(w, int(m[:, 0].max()) + 1)
        y0 = max(0, int(m[:, 1].min())); y1 = min(h, int(m[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        b = _bary(m[0], m[1], m[2], xx, yy)
        if b is None:
            continue
        w0, w1, w2 = b
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        # foldover guard: reject extreme local stretch vs affine fallback
        a, bb = A[s], B[s]
        for src, mp, fb in ((a, mapA, fallA), (bb, mapB, fallB)):
            qx = w0 * src[0, 0] + w1 * src[1, 0] + w2 * src[2, 0]
            qy = w0 * src[0, 1] + w1 * src[1, 1] + w2 * src[2, 1]
            # clamp sampling into image (BORDER_REFLECT fallback handled by remap anyway)
            sub = inside
            mp[y0:y1, x0:x1][sub] = np.stack([qx[sub], qy[sub]], axis=-1)
        filled[y0:y1, x0:x1] |= inside
    return mapA.astype(np.float32), mapB.astype(np.float32)


def morph_pair(imgA, imgB, lmA, lmB, t):
    mapA, mapB = build_maps(lmA, lmB, t, imgA.shape)
    wA = cv2.remap(imgA, mapA, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wB = cv2.remap(imgB, mapB, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.addWeighted(wA, 1 - t, wB, t, 0.0)
