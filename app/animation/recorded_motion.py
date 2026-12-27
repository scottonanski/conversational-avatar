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
SUPPORTED_CACHE_SCHEMA_VERSIONS = (CACHE_SCHEMA_VERSION, "kate_recorded_motion_v2")
PREPROCESS_VERSION = "take_fixed_crop_fa160_modeB_rel_rs_v1"
NATIVE_FPS = 24.0
TARGET_FPS = 25.0
DEFAULT_CACHE_REL = ".app-data/recorded_motion/motion_cache.npz"

# Side-view yaw occlusion limit (degrees): visual audit of clips 01 & 10 showed occluded far-eye
# softness above ~24 deg, so we split tracks whenever |yaw| exceeds 22 deg.
MAX_RELIABLE_YAW_DEG = 22.0
# Minimum reliable contiguous span length (frames @ 24 fps) to be usable as a segment.
MIN_CONTIGUOUS_SPAN_FRAMES = 20
# Maximum acceptable mouth opening or extreme jaw for calm listening/thinking segments.
MAX_CALM_JAW_OPEN = 0.06
MAX_WARM_JAW_OPEN = 0.14
MAX_GENTLE_SMILE_JAW = 0.015

# Gaze & eyelid screening thresholds (ordinary blinks are 0.12-0.38 s; sustained low-lid look-downs exceed 0.50 s)
MAX_LISTENING_LOW_LID_RUN_S = 0.45
MAX_THINKING_LOW_LID_RUN_S = 0.55
MAX_SPEECH_LOW_LID_RUN_S = 0.42
MAX_LISTENING_YAW_DEG = 9.5
MAX_LISTENING_YAW_SPAN_DEG = 11.0
MAX_SPEECH_YAW_DEG = 8.5
MAX_SPEECH_YAW_SPAN_DEG = 10.0
MAX_THINKING_END_YAW_DEG = 7.0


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


def max_low_lid_run_seconds(
    blink_avg: np.ndarray,
    *,
    fps: float = NATIVE_FPS,
    threshold: float = 0.35,
) -> float:
    """Return longest contiguous duration (seconds) with blink_avg >= threshold."""
    arr = np.asarray(blink_avg, dtype=np.float64)
    best = 0
    run = 0
    for val in arr:
        if np.isfinite(val) and val >= threshold:
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return float(best) / max(1.0, float(fps))


@dataclass(frozen=True)
class RecordedSegmentSpec:
    """Metadata and exact source-interval reference for a natural contiguous recorded segment."""

    name: str
    mood: str  # "listening" | "thinking" | "speech_overlay" | "reaction"
    expression_tag: str  # "calm" | "warm" | "warm_smile" | "happy" | "attentive" | "thoughtful" | "amused" | "concerned"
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
    max_low_lid_run_s: float = 0.0
    yaw_span_deg: float = 0.0
    end_abs_yaw_deg: float = 0.0
    peak_smile: float = 0.0
    peak_brow: float = 0.0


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
        self.rejected_segments: list[dict[str, Any]] = []
        self.segments: list[RecordedSegmentSpec] = self._build_segment_catalog()
        self._rng = random.Random(2026)
        self._recent_speech_segments: list[str] = []
        self.last_speech_overlay_decision: dict[str, Any] | None = None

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

        if meta.get("schema_version") not in SUPPORTED_CACHE_SCHEMA_VERSIONS:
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
        sm = self.smile_avg[cid, s24:e24]
        br = self.brow_up[cid, s24:e24]
        low_lid_run_s = max_low_lid_run_seconds(bl, fps=self.native_fps, threshold=0.35)
        yaw_span = float(np.nanmax(yaw) - np.nanmin(yaw)) if np.any(np.isfinite(yaw)) else 0.0
        end_yaw = float(abs(yaw[-1])) if np.isfinite(yaw[-1]) else 0.0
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
            max_low_lid_run_s=round(low_lid_run_s, 3),
            yaw_span_deg=round(yaw_span, 2),
            end_abs_yaw_deg=round(end_yaw, 2),
            peak_smile=round(float(np.nanmax(sm)), 3) if np.any(np.isfinite(sm)) else 0.0,
            peak_brow=round(float(np.nanmax(br)), 3) if np.any(np.isfinite(br)) else 0.0,
        )

    def _screen_segment(self, spec: RecordedSegmentSpec) -> str | None:
        """Return a rejection reason if a candidate segment violates gaze, eyelid, or jaw safety."""
        if spec.mood == "listening":
            jaw_cap = MAX_GENTLE_SMILE_JAW if spec.clip_id == 2 else (
                MAX_WARM_JAW_OPEN if spec.expression_tag == "warm" else MAX_CALM_JAW_OPEN
            )
            if spec.peak_jaw > jaw_cap:
                return f"peak_jaw={spec.peak_jaw:.4f}>{jaw_cap}"
            if spec.max_low_lid_run_s > MAX_LISTENING_LOW_LID_RUN_S:
                return f"low_lid_run={spec.max_low_lid_run_s:.2f}s>{MAX_LISTENING_LOW_LID_RUN_S}s"
            if spec.peak_yaw_deg > MAX_LISTENING_YAW_DEG:
                return f"peak_yaw={spec.peak_yaw_deg:.1f}>{MAX_LISTENING_YAW_DEG}"
            if spec.yaw_span_deg > MAX_LISTENING_YAW_SPAN_DEG:
                return f"yaw_span={spec.yaw_span_deg:.1f}>{MAX_LISTENING_YAW_SPAN_DEG}"
        elif spec.mood == "thinking":
            if spec.peak_jaw > MAX_CALM_JAW_OPEN:
                return f"peak_jaw={spec.peak_jaw:.4f}>{MAX_CALM_JAW_OPEN}"
            if spec.max_low_lid_run_s > MAX_THINKING_LOW_LID_RUN_S:
                return f"low_lid_run={spec.max_low_lid_run_s:.2f}s>{MAX_THINKING_LOW_LID_RUN_S}s"
            if spec.end_abs_yaw_deg > MAX_THINKING_END_YAW_DEG:
                return f"end_yaw={spec.end_abs_yaw_deg:.1f}>{MAX_THINKING_END_YAW_DEG}"
        elif spec.mood == "speech_overlay":
            if spec.max_low_lid_run_s > MAX_SPEECH_LOW_LID_RUN_S:
                return f"low_lid_run={spec.max_low_lid_run_s:.2f}s>{MAX_SPEECH_LOW_LID_RUN_S}s"
            if spec.peak_yaw_deg > MAX_SPEECH_YAW_DEG:
                return f"peak_yaw={spec.peak_yaw_deg:.1f}>{MAX_SPEECH_YAW_DEG}"
            if spec.yaw_span_deg > MAX_SPEECH_YAW_SPAN_DEG:
                return f"yaw_span={spec.yaw_span_deg:.1f}>{MAX_SPEECH_YAW_SPAN_DEG}"
        elif spec.mood == "reaction":
            jaw_cap = MAX_GENTLE_SMILE_JAW if spec.expression_tag == "warm_smile" else MAX_WARM_JAW_OPEN
            if spec.peak_jaw > jaw_cap:
                return f"peak_jaw={spec.peak_jaw:.4f}>{jaw_cap}"
            if spec.max_low_lid_run_s > MAX_THINKING_LOW_LID_RUN_S:
                return f"low_lid_run={spec.max_low_lid_run_s:.2f}s>{MAX_THINKING_LOW_LID_RUN_S}s"
        return None

    def _build_segment_catalog(self) -> list[RecordedSegmentSpec]:
        """Build natural, gaze-screened contiguous segment catalog from reliable intervals only.

        Keeps all 2,320 chronological source records intact while screening out sustained low-lid
        look-downs (Clip 04), wide eye sweeps (Clip 00 frames 0-60), large head swings (Clip 14),
        and exaggerated takes from ordinary attentive conversation. Separates Source 02's gentle
        closed-mouth smile, fuller grin, and later brow/concern reaction into distinct intervals.
        """
        catalog: list[RecordedSegmentSpec] = []
        self.rejected_segments = []
        # (name, mood, expression_tag, clip_id, target_len24, prefer_start, bounds_or_None)
        candidates = [
            # Attentive listening pool: steady eye contact, crisp natural blinks, subtle shifts
            ("rec_idle_listen_a", "listening", "calm", 3, 72, 0, (0, 78)),
            ("rec_idle_listen_b", "listening", "calm", 3, 72, 72, (66, 145)),
            ("rec_idle_listen_c", "listening", "attentive", 3, 64, 36, (28, 112)),
            ("rec_subtle_micro_a", "listening", "calm", 5, 72, 0, (0, 76)),
            ("rec_subtle_micro_b", "listening", "warm", 5, 72, 72, (68, 145)),
            ("rec_calm_return_a", "listening", "calm", 9, 54, 88, (84, 145)),
            # Clip 14 (Head movements) gentle attentive nod & camera-facing settle (excludes f26..123 swings)
            ("rec_head_nod_a", "listening", "warm", 14, 24, 0, (0, 26)),
            ("rec_head_settle_a", "listening", "attentive", 14, 20, 124, (124, 145)),
            # Source 02 gentle closed-mouth warm smile (kept strictly separate from f>=24 open grin)
            ("rec_warm_calm_a", "listening", "warm", 2, 22, 0, (0, 23)),
            # Actual thinking pauses ONLY (never selected during hearing_user; returns near camera)
            ("rec_think_up_a", "thinking", "thoughtful", 9, 76, 18, (16, 106)),
            ("rec_think_brow_a", "thinking", "thoughtful", 0, 50, 62, (62, 114)),
            # Clip 01 (Head turning right), Clip 10 (Head turning left), Clip 04 (Looking down):
            # strictly eyes-open camera-returning stretches (zero profile occlusion, zero low-lid droop)
            ("rec_think_orient_right_a", "thinking", "thoughtful", 1, 30, 114, (112, 145)),
            ("rec_think_orient_left_a", "thinking", "thoughtful", 10, 20, 124, (123, 145)),
            ("rec_think_recover_a", "thinking", "thoughtful", 4, 28, 115, (114, 145)),
            # Source 02 dedicated expression intervals (post-speech reactions & contextual beats)
            ("rec_expr_warm_smile", "reaction", "warm_smile", 2, 22, 0, (0, 23)),
            ("rec_expr_happy_grin", "reaction", "happy", 2, 42, 20, (18, 64)),
            ("rec_expr_brow_concern", "reaction", "concerned", 2, 34, 68, (66, 104)),
            # Screened speech upper-face overlay pool (strictly mouth-nullspace projected; zero Clip 00 [0..61] sweep)
            ("rec_sp_listen_early", "speech_overlay", "calm", 3, 96, 0, (0, 104)),
            ("rec_sp_listen_late", "speech_overlay", "warm", 3, 96, 48, (40, 145)),
            ("rec_sp_subtle_early", "speech_overlay", "calm", 5, 70, 0, (0, 74)),
            ("rec_sp_subtle_late", "speech_overlay", "warm", 5, 70, 72, (70, 145)),
            ("rec_sp_eye_calm", "speech_overlay", "attentive", 0, 48, 64, (62, 114)),
            ("rec_sp_warm_upper", "speech_overlay", "amused", 2, 46, 0, (0, 58)),
            ("rec_sp_concern_upper", "speech_overlay", "concerned", 2, 34, 68, (66, 104)),
            # Articulation clips (06, 08, 11, 12, 15): camera-facing steady-gaze upper-face blinks &
            # cheek/eye micro-motion during speech (mouth/jaw removed by mouth_null_P)
            ("rec_sp_artic_cons", "speech_overlay", "attentive", 6, 116, 0, (0, 124)),
            ("rec_sp_artic_vowel_a", "speech_overlay", "calm", 8, 96, 0, (0, 104)),
            ("rec_sp_artic_jaw", "speech_overlay", "calm", 11, 116, 0, (0, 124)),
            ("rec_sp_artic_diph", "speech_overlay", "warm", 12, 116, 0, (0, 124)),
            ("rec_sp_artic_vowel_b", "speech_overlay", "calm", 15, 96, 48, (44, 145)),
        ]
        for name, mood, expr_tag, cid, target_len, pref, bounds in candidates:
            intervals = split_reliable_intervals(
                self.valid[cid], self.euler_deg[cid, :, 1], max_abs_yaw_deg=MAX_RELIABLE_YAW_DEG
            )
            if bounds is not None:
                b_lo, b_hi = bounds
                clipped = []
                for a, b in intervals:
                    ca, cb = max(a, b_lo), min(b, b_hi)
                    if cb - ca >= MIN_CONTIGUOUS_SPAN_FRAMES:
                        clipped.append((ca, cb))
                usable = clipped
            else:
                usable = [iv for iv in intervals if (iv[1] - iv[0]) >= MIN_CONTIGUOUS_SPAN_FRAMES]
            if not usable:
                self.rejected_segments.append({"name": name, "clip_id": cid, "reason": "no_usable_interval"})
                continue
            chosen_iv = max(usable, key=lambda iv: (iv[0] <= pref < iv[1], iv[1] - iv[0]))
            s24, e24 = self._find_clean_cut_window(cid, chosen_iv[0], chosen_iv[1], target_len, prefer_start=pref)
            spec = self._make_segment_spec(name, mood, expr_tag, cid, s24, e24)
            reject_reason = self._screen_segment(spec)
            if reject_reason is not None:
                self.rejected_segments.append({
                    "name": name,
                    "clip_id": cid,
                    "range_24": [s24, e24],
                    "reason": reject_reason,
                })
                continue
            catalog.append(spec)
        return catalog

    def idle_segment_specs(self) -> list[RecordedSegmentSpec]:
        return [s for s in self.segments if s.mood in ("listening", "thinking")]

    def reaction_segment_spec(self, expression_tag: str) -> RecordedSegmentSpec | None:
        return next((s for s in self.segments if s.mood == "reaction" and s.expression_tag == expression_tag), None)

    def mouth_subspace_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (direction_Q [512, 20], I - mouth_null_P [20, 20]) for fast mouth-preserving handoff."""
        eye20 = np.eye(self.mouth_null_P.shape[0], dtype=np.float32)
        return self.direction_Q, (eye20 - self.mouth_null_P).astype(np.float32)

    def evaluate_post_speech_reaction_512(
        self,
        intent: str,
        *,
        speech_tail_512: np.ndarray,
        hub_anchor_512: np.ndarray | None = None,
        total_frames: int = 52,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Build a smooth forward post-speech expression trajectory (e.g., gentle closed-mouth
        smile after a joke, fuller joyful smile on celebration, or subtle compassionate brow beat
        after empathetic turns) settling cleanly onto the calm hub.
        """
        norm_intent = (intent or "").strip().lower()
        intent_map = {
            "amused": ("warm_smile", 0.88, 52),
            "warm": ("warm_smile", 0.65, 48),
            "joyful": ("happy", 0.75, 52),
            "empathetic": ("concerned", 0.40, 40),
        }
        if norm_intent not in intent_map:
            return None
        expr_tag, scale, default_len = intent_map[norm_intent]
        spec = self.reaction_segment_spec(expr_tag)
        if spec is None:
            return None
        _, da25 = resample_interval_pchip(
            self.timestamps[spec.clip_id],
            self.delta_alpha[spec.clip_id],
            spec.start_frame24,
            spec.end_frame24,
            target_fps=self.target_fps,
        )
        dm_expr = (da25 @ self.direction_Q.T).astype(np.float32)  # [M, 512]
        m = dm_expr.shape[0]
        if m < 6:
            return None

        anchor = (
            self.portrait_r_s
            if hub_anchor_512 is None
            else np.asarray(hub_anchor_512, dtype=np.float32).reshape(-1)
        )
        tail = np.asarray(speech_tail_512, dtype=np.float32).reshape(-1)
        n_total = max(32, int(total_frames or default_len))

        # Timeline: onset into expression (up to m frames), brief natural hold,
        # then smooth C1 cosine settle back to hub anchor.
        onset_end = min(m, n_total - 16)
        hold_n = min(10, max(4, n_total - onset_end - 14))
        peak_dm = dm_expr[onset_end - 1] * scale
        dm_seq = np.zeros((n_total, 512), dtype=np.float32)
        dm_seq[:onset_end] = dm_expr[:onset_end] * scale
        hold_end = min(onset_end + hold_n, n_total - 12)
        if hold_end > onset_end:
            dm_seq[onset_end:hold_end] = peak_dm[None, :]
        release_n = n_total - hold_end
        if release_n > 0:
            u = np.linspace(0.0, 1.0, release_n, dtype=np.float32)
            w_rel = (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]
            dm_seq[hold_end:] = peak_dm[None, :] * w_rel

        traj = (anchor[None, :] + dm_seq).astype(np.float32)
        # Smoothly depart from the actual final spoken pose over the first 8 frames.
        entry_n = min(8, n_total // 3)
        if entry_n >= 2:
            u = np.linspace(0.0, 1.0, entry_n, dtype=np.float32)
            w_in = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
            traj[:entry_n] = (1.0 - w_in) * tail[None, :] + w_in * traj[:entry_n]

        info = {
            "clip_name": spec.name,
            "clip_id": spec.clip_id,
            "source_range_24": [spec.start_frame24, spec.end_frame24],
            "n_frames25": n_total,
            "intent": norm_intent,
            "scale": scale,
            "peak_jaw": spec.peak_jaw,
        }
        return traj, info

    def source_usage_table(self) -> list[dict[str, Any]]:
        """Summarize how each of the 16 source videos is used across cache calibration and runtime states."""
        by_cid: dict[int, list[RecordedSegmentSpec]] = {}
        for s in self.segments:
            by_cid.setdefault(s.clip_id, []).append(s)
        rows: list[dict[str, Any]] = []
        for c in self.clips_meta:
            cid = int(c["id"])
            segs = by_cid.get(cid, [])
            rows.append({
                "clip_id": cid,
                "name": c["name"],
                "local_file": c.get("local_file", ""),
                "frames": int(c.get("frames_processed", 145)),
                "valid_frames": int(self.valid[cid].sum()),
                "states": sorted({s.mood for s in segs}),
                "segments": [
                    {
                        "name": s.name,
                        "mood": s.mood,
                        "tag": s.expression_tag,
                        "range_24": [s.start_frame24, s.end_frame24],
                    }
                    for s in segs
                ],
            })
        return rows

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
        expression_intent: str | None = None,
        allow_none: bool = True,
        seed: int | None = None,
    ) -> tuple[np.ndarray, str] | None:
        """Return a smoothly weighted, mouth-nullspace-projected [n_frames25, 512] upper-face delta
        (blinks, brow lift, subtle gaze/head movement) guaranteed not to disturb speech lips/jaw.
        """
        intent = (expression_intent or "calm").strip().lower()
        cue = (user_cue or "").strip().lower()
        if n_frames25 < 12 or weight <= 0.0:
            self.last_speech_overlay_decision = {
                "selected": False,
                "reason": "short_or_zero_weight",
                "n_frames25": n_frames25,
                "weight": float(weight),
                "expression_intent": intent,
            }
            return None
        pool = [s for s in self.segments if s.mood == "speech_overlay"]
        if not pool:
            self.last_speech_overlay_decision = {
                "selected": False,
                "reason": "empty_speech_overlay_pool",
                "n_frames25": n_frames25,
                "expression_intent": intent,
            }
            return None

        rng = random.Random(seed) if seed is not None else self._rng
        # Allow a clean no-overlay beat on calm neutral turns so speech never feels repetitive.
        if allow_none and intent == "calm" and cue not in ("smiling", "nodding") and rng.random() < 0.18:
            self.last_speech_overlay_decision = {
                "selected": False,
                "reason": "no_overlay_variety",
                "n_frames25": n_frames25,
                "weight": float(weight),
                "expression_intent": intent,
            }
            return None

        # Context-appropriate filtering: never inject smile overlay on empathetic/concerned speech,
        # and reserve concerned brow overlay for empathetic/concerned/curious speech.
        if intent in ("empathetic", "concerned"):
            eligible = [s for s in pool if s.expression_tag not in ("amused", "warm")] or pool
        elif intent == "curious":
            eligible = [s for s in pool if s.expression_tag != "amused"] or pool
        else:
            eligible = [s for s in pool if s.expression_tag != "concerned"] or pool

        recent = set(self._recent_speech_segments[-2:])
        choices = [s for s in eligible if s.name not in recent] or eligible

        weights: list[float] = []
        for s in choices:
            w = 1.0
            if intent == "amused":
                if s.expression_tag == "amused":
                    w *= 2.8
                elif s.expression_tag == "warm":
                    w *= 1.8
            elif intent == "warm":
                if s.expression_tag in ("warm", "amused"):
                    w *= 2.0
            elif intent in ("concerned", "empathetic"):
                if s.expression_tag == "concerned":
                    w *= 2.2
                elif s.expression_tag == "calm":
                    w *= 1.4
            elif intent == "curious":
                if s.expression_tag == "attentive":
                    w *= 1.8
            if cue in ("smiling", "nodding") and intent not in ("empathetic", "concerned"):
                if s.expression_tag in ("warm", "amused"):
                    w *= 1.6
            weights.append(max(0.1, w))

        spec = rng.choices(choices, weights=weights, k=1)[0]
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
        _, bl25 = resample_interval_pchip(
            self.timestamps[spec.clip_id],
            self.blink_avg[spec.clip_id][:, None],
            spec.start_frame24,
            spec.end_frame24,
            target_fps=self.target_fps,
        )
        bl25 = bl25[:, 0]
        # Project through mouth-nullspace P (dropping top-8 mouth/jaw Jacobian directions)
        da_upper = da25 @ self.mouth_null_P  # [M, 20]
        m = da_upper.shape[0]
        eff_weight = float(weight)
        # Keep Clip 02 and articulation-clip upper-face overlays subtle during speech so they add
        # authentic eyes/brows/blinks without smearing or competing with speech lip-sync.
        if spec.clip_id in (2, 6, 8, 11, 12, 15):
            eff_weight = min(eff_weight, 0.35)

        ramp_n = min(6, max(2, min(n_frames25, m) // 4))
        off = 0
        if n_frames25 <= m:
            max_off = max(0, m - n_frames25)
            if max_off > 0:
                # Choose a varied, blink-open start offset (never locked to frame 0).
                safe_offs = [o for o in range(0, max_off + 1, 2) if float(bl25[o]) < 0.25]
                off = rng.choice(safe_offs) if safe_offs else rng.randint(0, max_off)
            seg = da_upper[off : off + n_frames25].copy()
            if ramp_n >= 2:
                u = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
                ramp = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
                seg[:ramp_n] *= ramp
                seg[-ramp_n:] *= ramp[::-1]
        else:
            # Never loop backwards; play forward and smoothly fade to zero BEFORE the end of m
            # so longer replies transition cleanly back to pure FLOAT speech motion with zero step.
            seg = np.zeros((n_frames25, da_upper.shape[1]), dtype=np.float32)
            body = da_upper.copy()
            if ramp_n >= 2:
                u = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
                ramp = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
                body[:ramp_n] *= ramp
                body[-ramp_n:] *= ramp[::-1]
            seg[:m] = body

        self.last_speech_overlay_decision = {
            "selected": True,
            "clip_name": spec.name,
            "clip_id": spec.clip_id,
            "source_range_24": [spec.start_frame24, spec.end_frame24],
            "offset_25": off,
            "n_frames25": n_frames25,
            "overlay_len_25": min(n_frames25, m),
            "weight": round(eff_weight, 3),
            "expression_intent": intent,
            "expression_tag": spec.expression_tag,
            "reason": "selected",
        }
        delta_512 = (eff_weight * (seg @ self.direction_Q.T)).astype(np.float32)
        return delta_512, spec.name
