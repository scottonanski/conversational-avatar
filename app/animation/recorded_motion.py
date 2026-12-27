"""Timebase, integrity checks and local storage for the trained KATE model."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from app.config import ROOT, settings

LOG = logging.getLogger("her")
NATIVE_FPS = 24.
TARGET_FPS = 25.
DEFAULT_CACHE_REL = ".app-data/recorded_motion/performance_v2.npz"
PREPROCESS_VERSION = "take_fixed_crop_fa160_modeB_rel_rs_v1"
# Frontal regression training limit. Displayed turns use the smaller
# performance.YAW_LIMIT, independent of the available training examples.
MAX_RELIABLE_YAW_DEG = 22.


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_performance(cache_path=None, *, portrait_path=None, checkpoint_path=None):
    """Load only the trained model matching this portrait and frozen decoder."""
    from app.animation.performance import PerformanceMotion, SCHEMA

    cfg = settings()["animation"]
    path = ROOT / Path(cache_path or cfg.get("recorded_motion_cache") or DEFAULT_CACHE_REL).expanduser()
    if not path.is_file():
        LOG.warning("Trained motion is unavailable at %s", path)
        return None
    try:
        # Own the stream even if NumPy rejects a truncated ZIP before returning an archive.
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
            payload = dict(data)
        meta = json.loads(str(payload["meta_json"].item()))
        if (meta["schema_version"] != SCHEMA or meta["preprocess_version"] != PREPROCESS_VERSION
                or meta["native_fps"] != NATIVE_FPS or meta["target_fps"] != TARGET_FPS):
            raise ValueError("Wrong model format or clock")
        portrait = portrait_path or ROOT / cfg["portrait"]
        checkpoint = checkpoint_path or ROOT / "models/float/float.pth"
        if (file_sha256(portrait) != meta["portrait_sha256"]
                or file_sha256(checkpoint) != meta["checkpoint_sha256"]):
            raise ValueError("Portrait or Fast-FLOAT checkpoint changed")
        return PerformanceMotion(path, payload, meta)
    except (OSError, BadZipFile, KeyError, ValueError, TypeError, IndexError, EOFError,
            np.linalg.LinAlgError) as exc:
        LOG.warning("Unable to load KATE performance from %s (%s)", path, exc)
        return None
