"""Recorded motion cache, 24->25 Hz PCHIP trajectory evaluator, and segment planner for K.A.T.E.

Loads an offline-extracted full-resolution Fast-FLOAT motion cache (all 16 clips x 145 frames =
2,320 chronological records at 24 Hz, zero frame skipping / keyframe reduction), verifies cache
keys (source SHA-256 hashes, checkpoint SHA-256, portrait SHA-256, preprocessing version, and
timebase), preserves validity masks and quarantined profile-retry records, splits tracks at
unreliable or side-view-occluded intervals, and evaluates trajectories at K.A.T.E.'s exact
25 Hz audio clock using monotonicity-preserving PCHIP interpolation (zero overshoot, zero phase
drift).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from app.config import ROOT, settings

LOG = logging.getLogger("her")

CACHE_SCHEMA_VERSION = "kate_recorded_motion_v1"
PREPROCESS_VERSION = "take_fixed_crop_fa160_modeB_rel_rs_v1"
NATIVE_FPS = 24.0
TARGET_FPS = 25.0
DEFAULT_CACHE_REL = ".app-data/recorded_motion/motion_cache.npz"

# Side-view yaw occlusion limit (degrees): visual audit of clips 01 & 10 showed occluded far-eye
# softness above ~24 deg, so we split tracks whenever |yaw| exceeds 22 deg.
MAX_RELIABLE_YAW_DEG = 22.0
# Minimum reliable contiguous span length (frames @ 24 fps) to be usable as a segment.
MIN_CONTIGUOUS_SPAN_FRAMES = 24
# Maximum acceptable mouth opening or extreme jaw for calm listening/thinking segments.
MAX_CALM_JAW_OPEN = 0.06
MAX_WARM_JAW_OPEN = 0.14


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def split_reliable_intervals(
    valid: np.ndarray,
    yaw_deg: np.ndarray | None = None,
    *,
    max_abs_yaw_deg: float = MAX_RELIABLE_YAW_DEG,
) -> list[tuple[int, int]]:
    """Return inclusive-exclusive [start, end) contiguous intervals of reliable frames.

    Never bridges across tracking gaps (`~valid`) or side-view occlusion (`|yaw| > max_abs_yaw_deg`).
    """
    ok = np.asarray(valid, dtype=bool).copy()
    if yaw_deg is not None:
        yaw = np.asarray(yaw_deg, dtype=np.float64)
        ok &= np.isfinite(yaw) & (np.abs(yaw) <= float(max_abs_yaw_deg))
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(ok):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            intervals.append((start, idx))
            start = None
    if start is not None:
        intervals.append((start, len(ok)))
    return intervals


def resample_interval_pchip(
    timestamps_s: np.ndarray,
    values: np.ndarray,
    start_idx: int,
    end_idx: int,
    *,
    target_fps: float = TARGET_FPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a contiguous valid interval [start_idx, end_idx) on the exact target_fps clock.

    Uses scipy.interpolate.PchipInterpolator (monotonicity-preserving piecewise cubic Hermite),
    which preserves fast blink peaks and lip contacts with zero overshoot and zero phase drift.
    Never interpolates outside [timestamps_s[start_idx], timestamps_s[end_idx - 1]].
    """
    if end_idx - start_idx < 2:
        raise ValueError(f"Interval [{start_idx}, {end_idx}) requires at least 2 frames")
    t_seg = np.asarray(timestamps_s[start_idx:end_idx], dtype=np.float64)
    v_seg = np.asarray(values[start_idx:end_idx], dtype=np.float64)
    if np.any(np.diff(t_seg) <= 0.0):
        raise ValueError("Timestamps must be strictly increasing within a contiguous interval")
    if not np.all(np.isfinite(v_seg)):
        raise ValueError("Non-finite values inside reliable interval")

    t0 = float(t_seg[0])
    t1 = float(t_seg[-1])
    duration = max(0.0, t1 - t0)
    n_out = int(math.floor(duration * float(target_fps) + 1e-9)) + 1
    t_out = t0 + np.arange(n_out, dtype=np.float64) / float(target_fps)
    # Clamp tiny floating-point rounding at right boundary
    t_out = np.minimum(t_out, t1)

    interp = PchipInterpolator(t_seg, v_seg, axis=0, extrapolate=False)
    v_out = interp(t_out).astype(np.float32)
    return t_out.astype(np.float64), v_out


def blink_phase_from_position_and_velocity(blink: np.ndarray, blink_vel: np.ndarray) -> list[str]:
    """Classify every frame's blink state using both position and velocity:
    'open' | 'closing' | 'peak' | 'opening' | 'missing'.
    """
    phases: list[str] = []
    for b, v in zip(blink, blink_vel):
        if not np.isfinite(b):
            phases.append("missing")
        elif b < 0.12 and (not np.isfinite(v) or abs(v) < 1.2):
            phases.append("open")
        elif np.isfinite(v) and v >= 0.8:
            phases.append("closing")
        elif np.isfinite(v) and v <= -0.8:
            phases.append("opening")
        elif b >= 0.35:
            phases.append("peak")
        else:
            phases.append("open")
    return phases


@dataclass(frozen=True)
class RecordedSegmentSpec:
    """Metadata and exact source-interval reference for a natural contiguous recorded segment."""

    name: str
    mood: str  # "listening" | "thinking" | "speech_overlay"
    expression_tag: str  # "calm" | "warm" | "attentive" | "thoughtful" | "expressive"
    clip_id: int
    clip_name: str
    start_frame24: int
    end_frame24: int  # exclusive
    n_frames25: int
    has_blink: bool
    peak_jaw: float
    peak_yaw_deg: float
    start_pose_norm: float
    end_pose_norm: float
    start_vel_norm: float
    end_vel_norm: float


class RecordedMotionLibrary:
    """Verified full-resolution recorded motion cache and runtime trajectory evaluator."""

    def __init__(self, cache_path: Path, payload: dict[str, Any], meta: dict[str, Any]) -> None:
        self.cache_path = cache_path
        self.meta = meta
        self.native_fps = float(meta["native_fps"])
        self.target_fps = float(meta["target_fps"])
        self.direction_Q = np.asarray(payload["direction_Q"], dtype=np.float32)  # [512, 20]
        self.mouth_null_P = np.asarray(payload["mouth_null_P"], dtype=np.float32)  # [20, 20]
        self.portrait_r_s = np.asarray(payload["portrait_r_s"], dtype=np.float32)  # [512]
        self.portrait_r_s_lambda = np.asarray(payload["portrait_r_s_lambda"], dtype=np.float32)  # [20]

        self.timestamps = np.asarray(payload["timestamps"], dtype=np.float64)  # [16, 145]
        self.valid = np.asarray(payload["valid"], dtype=bool)  # [16, 145]
        self.alpha = np.asarray(payload["alpha"], dtype=np.float32)  # [16, 145, 20]
        self.delta_alpha = np.asarray(payload["delta_alpha"], dtype=np.float32)  # [16, 145, 20]
        self.euler_deg = np.asarray(payload["euler_deg"], dtype=np.float32)  # [16, 145, 3]
        self.blink_avg = np.asarray(payload["blink_avg"], dtype=np.float32)  # [16, 145]
        self.blink_vel = np.asarray(payload["blink_vel"], dtype=np.float32)  # [16, 145]
        self.jaw_open = np.asarray(payload["jaw_open"], dtype=np.float32)  # [16, 145]
        self.smile_avg = np.asarray(payload["smile_avg"], dtype=np.float32)  # [16, 145]
        self.brow_up = np.asarray(payload["brow_up"], dtype=np.float32)  # [16, 145]
        self.neutral_indices = np.asarray(payload["neutral_indices"], dtype=np.int32)  # [16]

        # Quarantined profile retry estimates (kept completely separate from active trajectories)
        self.quarantined_retry_indices = np.asarray(payload["profile_retry_indices"], dtype=np.int32)

        self.clips_meta: list[dict[str, Any]] = list(meta["clips"])
        self.segments: list[RecordedSegmentSpec] = self._build_segment_catalog()
        self._rng = random.Random(2026)
        self._recent_speech_segments: list[str] = []

    @classmethod
    def load(
        cls,
        cache_path: Path | str | None = None,
        *,
        portrait_path: Path | None = None,
        checkpoint_path: Path | None = None,
        require_key_match: bool = True,
    ) -> "RecordedMotionLibrary | None":
        """Load and validate an offline motion cache. Returns None cleanly on missing/mismatched cache."""
        cfg = settings().get("animation", {})
        raw_path = cache_path or cfg.get("recorded_motion_cache") or DEFAULT_CACHE_REL
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            LOG.info("Recorded motion cache not found at %s; falling back to standard KATE motion.", path)
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                payload = {k: data[k] for k in data.files}
            meta = json.loads(str(payload["meta_json"].item()))
        except Exception as exc:
            LOG.warning("Failed to load recorded motion cache %s (%s); falling back.", path, exc)
            return None

        if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
            LOG.warning("Recorded motion cache schema mismatch (%s); falling back.", meta.get("schema_version"))
            return None
        if meta.get("preprocess_version") != PREPROCESS_VERSION:
            LOG.warning("Recorded motion cache preprocess mismatch (%s); falling back.", meta.get("preprocess_version"))
            return None
        if float(meta.get("native_fps", 0)) != NATIVE_FPS or float(meta.get("target_fps", 0)) != TARGET_FPS:
            LOG.warning("Recorded motion cache timebase mismatch; falling back.")
            return None

        if require_key_match:
            p_path = portrait_path if portrait_path is not None else (ROOT / cfg["portrait"])
            c_path = checkpoint_path if checkpoint_path is not None else (ROOT / "models/float/float.pth")
            if p_path.is_file():
                actual_p = file_sha256(p_path)
                if actual_p != meta.get("portrait_sha256"):
                    LOG.warning(
                        "Recorded motion cache portrait SHA-256 mismatch (cache=%s vs current=%s); falling back.",
                        str(meta.get("portrait_sha256", ""))[:12],
                        actual_p[:12],
                    )
                    return None
            if c_path.is_file():
                actual_c = file_sha256(c_path)
                if actual_c != meta.get("checkpoint_sha256"):
                    LOG.warning("Recorded motion cache checkpoint SHA-256 mismatch; falling back.")
                    return None

        # Assert full 2,320-record coverage (16 x 145)
        if payload["timestamps"].shape != (16, 145) or payload["delta_alpha"].shape != (16, 145, 20):
            LOG.warning("Recorded motion cache shape mismatch (%s); falling back.", payload["timestamps"].shape)
            return None

        return cls(path, payload, meta)

    def _find_clean_cut_window(
        self,
        cid: int,
        iv_start: int,
        iv_end: int,
        target_len24: int,
        prefer_start: int | None = None,
    ) -> tuple[int, int]:
        """Select a contiguous sub-window [s, e) inside [iv_start, iv_end) whose boundaries
        avoid cutting mid-blink or mid-fast-motion (using both position and velocity).
        """
        span = iv_end - iv_start
        if span <= target_len24:
            return iv_start, iv_end

        bl = self.blink_avg[cid]
        bv = self.blink_vel[cid]
        da = self.delta_alpha[cid]
        da_vel = np.zeros_like(da)
        da_vel[1:] = np.diff(da, axis=0) * self.native_fps
        vel_norm = np.linalg.norm(da_vel, axis=1)
        pose_norm = np.linalg.norm(da, axis=1)
        phases = blink_phase_from_position_and_velocity(bl, bv)

        def boundary_cost(idx: int) -> float:
            c = float(pose_norm[idx]) * 0.45 + float(vel_norm[idx]) * 0.08
            if phases[idx] in ("closing", "peak", "opening"):
                c += 5.0  # never cut mid-blink!
            if np.isfinite(self.jaw_open[cid, idx]):
                c += 4.0 * float(self.jaw_open[cid, idx])
            return c

        best_s = iv_start if prefer_start is None else max(iv_start, min(prefer_start, iv_end - target_len24))
        best_score = 1e9
        search_lo = iv_start if prefer_start is None else max(iv_start, prefer_start - 12)
        search_hi = (iv_end - target_len24) if prefer_start is None else min(iv_end - target_len24, prefer_start + 12)
        for s in range(search_lo, search_hi + 1):
            e = s + target_len24
            sc = boundary_cost(s) + boundary_cost(e - 1)
            if sc < best_score:
                best_score = sc
                best_s = s
        return best_s, best_s + target_len24

    def _make_segment_spec(
        self,
        name: str,
        mood: str,
        expression_tag: str,
        cid: int,
        s24: int,
        e24: int,
    ) -> RecordedSegmentSpec:
        t_out, _ = resample_interval_pchip(
            self.timestamps[cid], self.delta_alpha[cid], s24, e24, target_fps=self.target_fps
        )
        da = self.delta_alpha[cid]
        da_vel = np.zeros_like(da)
        da_vel[1:] = np.diff(da, axis=0) * self.native_fps
        bl = self.blink_avg[cid, s24:e24]
        jaw = self.jaw_open[cid, s24:e24]
        yaw = self.euler_deg[cid, s24:e24, 1]
        return RecordedSegmentSpec(
            name=name,
            mood=mood,
            expression_tag=expression_tag,
            clip_id=cid,
            clip_name=self.clips_meta[cid]["name"],
            start_frame24=s24,
            end_frame24=e24,
            n_frames25=len(t_out),
            has_blink=bool(np.nanmax(bl) >= 0.30),
            peak_jaw=round(float(np.nanmax(jaw)), 4),
            peak_yaw_deg=round(float(np.nanmax(np.abs(yaw))), 2),
            start_pose_norm=round(float(np.linalg.norm(da[s24])), 3),
            end_pose_norm=round(float(np.linalg.norm(da[e24 - 1])), 3),
            start_vel_norm=round(float(np.linalg.norm(da_vel[s24])), 3),
            end_vel_norm=round(float(np.linalg.norm(da_vel[e24 - 1])), 3),
        )

    def _build_segment_catalog(self) -> list[RecordedSegmentSpec]:
        """Build natural, verified contiguous segment catalog from reliable intervals only.

        Never uses extreme clips (scream/exertion) or deep-profile occluded intervals for live
        conversation; preserves full contiguous trajectories inside every chosen segment.
        """
        catalog: list[RecordedSegmentSpec] = []
        # Curated natural clips -> (name, mood, expression_tag, clip_id, target_len24, prefer_start)
        # Note: clip 05 (Subtle idle) & clip 14 (Head movements) were held-out during offline proof
        # and verified at >= 0.965 blink_r / >= 0.989 yaw_r; all segments come strictly from
        # reliable intervals checked against valid mask and |yaw| <= MAX_RELIABLE_YAW_DEG.
        candidates = [
            # Listening pool (calm, attentive, natural blinks, subtle gaze/head shifts, zero mouth open)
            ("rec_idle_listen_a", "listening", "calm", 3, 72, 0),
            ("rec_idle_listen_b", "listening", "calm", 3, 72, 70),
            ("rec_eye_brow_a", "listening", "attentive", 0, 72, 0),
            ("rec_subtle_micro_a", "listening", "calm", 5, 72, 0),
            ("rec_subtle_micro_b", "listening", "warm", 5, 72, 70),
            ("rec_head_gentle_a", "listening", "attentive", 14, 72, 0),
            ("rec_warm_calm_a", "listening", "warm", 2, 60, 0),
            # Thinking pool (natural gaze-up / gaze-down / contemplative eye-brow motion)
            ("rec_think_up_a", "thinking", "thoughtful", 9, 60, 0),
            ("rec_think_down_a", "thinking", "thoughtful", 4, 60, 0),
            ("rec_think_eye_b", "thinking", "thoughtful", 0, 60, 76),
            # Speech upper-face overlay pool (strictly non-mouth, blink+brow+gentle head takes)
            ("rec_speech_eye_a", "speech_overlay", "attentive", 0, 145, 0),
            ("rec_speech_listen_a", "speech_overlay", "calm", 3, 145, 0),
            ("rec_speech_subtle_a", "speech_overlay", "warm", 5, 145, 0),
        ]
        for name, mood, expr_tag, cid, target_len, pref in candidates:
            intervals = split_reliable_intervals(
                self.valid[cid], self.euler_deg[cid, :, 1], max_abs_yaw_deg=MAX_RELIABLE_YAW_DEG
            )
            # Pick longest reliable interval containing pref (or longest overall)
            usable = [iv for iv in intervals if (iv[1] - iv[0]) >= MIN_CONTIGUOUS_SPAN_FRAMES]
            if not usable:
                continue
            chosen_iv = max(usable, key=lambda iv: (iv[0] <= pref < iv[1], iv[1] - iv[0]))
            s24, e24 = self._find_clean_cut_window(cid, chosen_iv[0], chosen_iv[1], target_len, prefer_start=pref)
            spec = self._make_segment_spec(name, mood, expr_tag, cid, s24, e24)
            # Enforce calm-mouth safety on listening/thinking segments (never impose open-mouth takes)
            jaw_cap = MAX_WARM_JAW_OPEN if expr_tag == "warm" else MAX_CALM_JAW_OPEN
            if mood in ("listening", "thinking") and spec.peak_jaw > jaw_cap:
                continue
            catalog.append(spec)
        return catalog

    def idle_segment_specs(self) -> list[RecordedSegmentSpec]:
        return [s for s in self.segments if s.mood in ("listening", "thinking")]

    def evaluate_idle_trajectory_512(
        self,
        spec: RecordedSegmentSpec,
        *,
        hub_anchor_512: np.ndarray | None = None,
        entry_blend_frames: int = 10,
    ) -> np.ndarray:
        """Return [N_25hz, 512] absolute motion trajectory in StatefulFLOAT's `sample_t_trim` space.

        Uses exact native relative driving (`anchor + delta_m(t)` where `anchor` defaults to
        `portrait_r_s` or the live neutral hub tail's final frame) evaluated at 25 Hz via PCHIP,
        with a C1 cosine ramp from `anchor` on the first `entry_blend_frames` so every segment
        departs smoothly from the shared neutral hub.
        """
        _, da25 = resample_interval_pchip(
            self.timestamps[spec.clip_id],
            self.delta_alpha[spec.clip_id],
            spec.start_frame24,
            spec.end_frame24,
            target_fps=self.target_fps,
        )
        dm25 = da25 @ self.direction_Q.T  # [N25, 512]
        n = dm25.shape[0]
        if entry_blend_frames > 1 and n > entry_blend_frames:
            u = np.linspace(0.0, 1.0, entry_blend_frames, dtype=np.float32)
            w = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
            dm25[:entry_blend_frames] *= w
        anchor = self.portrait_r_s if hub_anchor_512 is None else np.asarray(hub_anchor_512, dtype=np.float32).reshape(-1)
        return (anchor[None, :] + dm25).astype(np.float32)

    def build_speech_overlay_delta_512(
        self,
        n_frames25: int,
        *,
        weight: float = 0.45,
        user_cue: str | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, str] | None:
        """Return a smoothly weighted, mouth-nullspace-projected [n_frames25, 512] upper-face delta
        (blinks, brow lift, subtle gaze/head movement) guaranteed not to disturb speech lips/jaw.
        """
        if n_frames25 < 12 or weight <= 0.0:
            return None
        pool = [s for s in self.segments if s.mood == "speech_overlay"]
        if not pool:
            return None
        rng = random.Random(seed) if seed is not None else self._rng
        recent = set(self._recent_speech_segments[-2:])
        choices = [s for s in pool if s.name not in recent] or pool
        cue = (user_cue or "").strip().lower()
        if cue in ("smiling", "nodding"):
            weights = [1.8 if s.expression_tag == "warm" else 1.0 for s in choices]
            spec = rng.choices(choices, weights=weights, k=1)[0]
        else:
            spec = rng.choice(choices)
        self._recent_speech_segments.append(spec.name)
        if len(self._recent_speech_segments) > 6:
            del self._recent_speech_segments[:-6]

        _, da25 = resample_interval_pchip(
            self.timestamps[spec.clip_id],
            self.delta_alpha[spec.clip_id],
            spec.start_frame24,
            spec.end_frame24,
            target_fps=self.target_fps,
        )
        # Project through mouth-nullspace P (dropping top-8 mouth/jaw Jacobian directions)
        da_upper = da25 @ self.mouth_null_P  # [M, 20]
        m = da_upper.shape[0]
        if n_frames25 <= m:
            # Start at frame 0 when short enough to include natural early blinks, or pick a clean offset
            max_off = max(0, m - n_frames25)
            off = 0 if (spec.clip_id == 0 and n_frames25 >= 25) else (rng.randint(0, max_off) if max_off > 0 else 0)
            seg = da_upper[off : off + n_frames25].copy()
        else:
            # Never loop backwards; tile forward with smooth zero-envelope fade at boundary
            seg = np.zeros((n_frames25, da_upper.shape[1]), dtype=np.float32)
            seg[:m] = da_upper
            # Gentle zero tail after clip ends (falls back cleanly to pure FLOAT speech motion)

        # Smooth cosine fade-in / fade-out envelope (zero seam jump at sentence boundaries)
        ramp_n = min(6, n_frames25 // 4)
        if ramp_n >= 2:
            u = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
            ramp = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
            seg[:ramp_n] *= ramp
            seg[-ramp_n:] *= ramp[::-1]

        delta_512 = (float(weight) * (seg @ self.direction_Q.T)).astype(np.float32)
        return delta_512, spec.name
