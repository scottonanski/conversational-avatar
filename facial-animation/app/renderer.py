"""renderer.py — cheap photographic operations only (Levels 1-2 baseline).

Level 1: direct frame passthrough (reusable library playback, no processing).
Level 2a: crossfade baseline (alpha blend, numpy — expected ghosting on teeth/eyes).
Level 2b/3 (mesh warp / optical flow / RIFE): NOT implemented — placeholders that
raise until measured results justify them per authorization.
"""
import cv2
import numpy as np


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def crossfade(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Alpha blend t in [0,1]. Baseline only — ghosts on large mouth/teeth motion."""
    t = min(1.0, max(0.0, t))
    return cv2.addWeighted(a, 1.0 - t, b, t, 0.0)


def mesh_warp(*_args, **_kwargs):
    raise NotImplementedError("Level-2 mesh warp deferred until crossfade baseline is measured.")


def optical_flow_blend(*_args, **_kwargs):
    raise NotImplementedError("Level-2 flow deferred until crossfade baseline is measured.")


def rife_interpolate(*_args, **_kwargs):
    raise NotImplementedError("Level-3 RIFE deferred per authorization — request approval first.")
