"""Focused headless regression tests for K.A.T.E.'s offline recorded-motion pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from app.animation.idle_bank import IDLE_CLIP_SPECS, IdleClip, IdleMotionBank
from app.animation.recorded_motion import (
    CACHE_SCHEMA_VERSION,
    MAX_RELIABLE_YAW_DEG,
    NATIVE_FPS,
    PREPROCESS_VERSION,
    TARGET_FPS,
    RecordedMotionLibrary,
    RecordedSegmentSpec,
    blink_phase_from_position_and_velocity,
    file_sha256,
    resample_interval_pchip,
    split_reliable_intervals,
)
from app.animation.stateful_float import StatefulFLOAT
from app.animation.visual import MotionTrack
from app.config import ROOT, load_settings, settings
from app.main import Coordinator
from scripts.build_motion_cache import apply_fixed_crop, to_tensor_norm


def _make_synthetic_cache(
    cache_path: Path,
    *,
    portrait_sha: str,
    checkpoint_sha: str,
    schema_version: str = CACHE_SCHEMA_VERSION,
    preprocess_version: str = PREPROCESS_VERSION,
    native_fps: float = NATIVE_FPS,
    target_fps: float = TARGET_FPS,
) -> Path:
    rng = np.random.default_rng(123)
    ts = np.tile(np.arange(145, dtype=np.float64) / 24.0, (16, 1))
    valid = np.ones((16, 145), dtype=bool)
    # Mirror real clip 10 40-frame gap pattern
    gaps10 = [59, 62, 65, 67, 70] + list(range(72, 107))
    valid[10, gaps10] = False

    alpha = rng.normal(0.0, 0.25, size=(16, 145, 20)).astype(np.float32)
    # Inject a realistic blink pulse in clip 00 at frame 15 (0.625 s), reopening by frame 21 (0.875 s)
    blink_curve = np.exp(-0.5 * ((np.arange(145) - 15.0) / 1.4) ** 2).astype(np.float32) * 0.72
    alpha[0, :, 0] += blink_curve * 2.0
    delta_alpha = alpha - alpha[:, 0:1, :]
    euler = np.zeros((16, 145, 3), dtype=np.float32)
    euler[1, 45:100, 1] = 35.0  # side-view occlusion right turn
    euler[10, 45:115, 1] = -40.0  # side-view occlusion left turn
    euler[~valid] = np.nan

    blink = np.full((16, 145), 0.03, dtype=np.float32)
    for c in range(16):
        blink[c] += blink_curve
    blink[~valid] = np.nan
    blink_vel = np.full((16, 145), np.nan, dtype=np.float32)
    blink_vel[:, 1:] = np.diff(blink, axis=1) * 24.0

    jaw = np.full((16, 145), 0.002, dtype=np.float32)
    jaw[~valid] = np.nan
    smile = np.full((16, 145), 0.05, dtype=np.float32)
    smile[~valid] = np.nan
    brow = np.full((16, 145), 0.04, dtype=np.float32)
    brow[~valid] = np.nan

    q_mat, _ = np.linalg.qr(rng.normal(size=(512, 20)).astype(np.float32))
    p_null = np.eye(20, dtype=np.float32)
    p_null[:8, :8] = 0.0

    meta = {
        "schema_version": schema_version,
        "preprocess_version": preprocess_version,
        "native_fps": native_fps,
        "target_fps": target_fps,
        "portrait_sha256": portrait_sha,
        "checkpoint_sha256": checkpoint_sha,
        "total_clips": 16,
        "frames_per_clip": 145,
        "total_frames": 2320,
        "total_valid": int(valid.sum()),
        "total_missing": int((~valid).sum()),
        "clips": [{"id": i, "name": f"clip_{i:02d}"} for i in range(16)],
    }
    np.savez_compressed(
        cache_path,
        meta_json=np.array(json.dumps(meta)),
        direction_Q=q_mat.astype(np.float32),
        mouth_null_P=p_null,
        portrait_r_s=np.ones(512, dtype=np.float32) * 0.25,
        portrait_r_s_lambda=np.ones(20, dtype=np.float32) * 0.1,
        timestamps=ts,
        valid=valid,
        alpha=alpha,
        delta_alpha=delta_alpha,
        euler_deg=euler,
        blink_avg=blink,
        blink_vel=blink_vel,
        jaw_open=jaw,
        smile_avg=smile,
        brow_up=brow,
        neutral_indices=np.zeros(16, dtype=np.int32),
        profile_retry_indices=np.array([59, 62, 65, 67, 70, 106], dtype=np.int32),
    )
    return cache_path


class RecordedMotionTests(unittest.TestCase):
    def test_gap_and_side_view_occlusion_splitting_never_bridges_or_zeroes(self):
        valid = np.ones(145, dtype=bool)
        gaps = [59, 62, 65, 67, 70] + list(range(72, 107))
        valid[gaps] = False
        yaw = np.zeros(145, dtype=np.float32)
        yaw[50:112] = -32.0
        yaw[~valid] = np.nan

        ivs = split_reliable_intervals(valid, yaw, max_abs_yaw_deg=MAX_RELIABLE_YAW_DEG)
        self.assertEqual(ivs, [(0, 50), (112, 145)])
        # Verify NO gap frame or occluded frame appears in any interval
        for a, b in ivs:
            self.assertTrue(np.all(valid[a:b]))
            self.assertTrue(np.all(np.abs(yaw[a:b]) <= MAX_RELIABLE_YAW_DEG))

        # Resampling across a non-finite gap must fail fast rather than silently zeroing or bridging
        vals = np.ones((145, 2), dtype=np.float32)
        vals[75] = np.nan
        with self.assertRaises(ValueError):
            resample_interval_pchip(np.arange(145) / 24.0, vals, 0, 145, target_fps=25.0)

    def test_pchip_24_to_25hz_zero_overshoot_blink_timing_and_phase(self):
        ts24 = np.arange(145, dtype=np.float64) / 24.0
        # Fast blink peaking at frame 15 (0.625 s) and reopening by frame 21 (0.875 s)
        blink24 = np.full(145, 0.03, dtype=np.float32)
        blink24[14] = 0.45
        blink24[15] = 0.75
        blink24[16] = 0.52
        blink24[17] = 0.28
        blink24[18] = 0.11
        blink24[19] = 0.05
        blink24[20] = 0.035
        blink24[21] = 0.030

        vel24 = np.full(145, np.nan, dtype=np.float32)
        vel24[1:] = np.diff(blink24) * 24.0
        phases = blink_phase_from_position_and_velocity(blink24, vel24)
        self.assertEqual(phases[14], "closing")
        self.assertEqual(phases[15], "closing")
        self.assertEqual(phases[16], "opening")
        self.assertEqual(phases[21], "open")

        t25, b25 = resample_interval_pchip(ts24, blink24[:, None], 0, 145, target_fps=25.0)
        b25 = b25[:, 0]
        # Exact 6.0 s boundary -> 151 frames at 25 Hz (t=0.00..6.00 s)
        self.assertEqual(len(t25), 151)
        self.assertAlmostEqual(t25[0], 0.0, places=6)
        self.assertAlmostEqual(t25[-1], 6.0, places=6)
        # Strict monotonicity-preserving zero overshoot
        self.assertLessEqual(float(b25.max()), float(blink24.max()) + 1e-6)
        self.assertGreaterEqual(float(b25.min()), float(blink24.min()) - 1e-6)
        # Peak stays right on the 0.625 s event (slot 15=0.60s or 16=0.64s) and reopens by slot 22 (0.88s)
        peak_slot = int(np.argmax(b25[:30]))
        self.assertIn(peak_slot, (15, 16))
        self.assertGreater(float(b25[peak_slot]), 0.65)
        self.assertLess(float(b25[22]), 0.06)

    def test_fixed_take_crop_preserves_distinct_inputs_without_ref_cache(self):
        frame_a = np.full((544, 544, 3), 40, dtype=np.uint8)
        frame_b = np.full((544, 544, 3), 180, dtype=np.uint8)
        box = (272, 272, 180)
        t_a = to_tensor_norm(apply_fixed_crop(frame_a, box, 512))
        t_b = to_tensor_norm(apply_fixed_crop(frame_b, box, 512))
        self.assertEqual(tuple(t_a.shape), (3, 512, 512))
        self.assertGreater(float((t_b - t_a).abs().mean().item()), 0.5)

    def test_sample_t_vs_sample_t_trim_chunk_continuity_and_single_sr_add(self):
        """Prove chunk t+1 receives actual emitted hist_x (after recorded_motion_delta + seam blend),
        MotionTrack.at() matches emitted frames, and s_r is added exactly once."""
        captured_prev_x: list[torch.Tensor] = []

        class _StubAudioEnc:
            def inference(self, a, seq_len):
                return torch.ones(a.shape[0], seq_len, 4, dtype=torch.float32)

        class _StubEmoEnc:
            label2id = {"neutral": 4}

        class _StubFMT:
            def forward_with_cfv(self, *, t, x, wa, wr, we, prev_x, prev_wa, **_kw):
                # Record prev_x on first ODE step of each chunk
                if float(t.item()) == 0.0:
                    captured_prev_x.append(prev_x.detach().clone())
                # Return constant zero velocity so odeint returns x0 deterministically
                return torch.zeros(x.shape[0], prev_x.shape[1] + x.shape[1], x.shape[2], device=x.device)

        st = StatefulFLOAT.__new__(StatefulFLOAT)
        torch.nn.Module.__init__(st)
        st.opt = SimpleNamespace(rank=0, fps=25.0, sampling_rate=16000, dim_w=4, dim_e=7, nfe=2)
        st.stream_encode = None
        st.num_frames_for_clip = 50
        st.num_prev_frames = 10
        st.audio_encoder = _StubAudioEnc()
        st.emotion_encoder = _StubEmoEnc()
        st.fmt = _StubFMT()
        st.odeint_kwargs = {"method": "euler"}

        def fake_odeint(fn, y0, times, **_kw):
            # Evaluate at t=0 so prev_x is captured, return deterministic zeros as raw sample_t
            fn(times[0], y0)
            return torch.stack([y0, torch.zeros_like(y0)], dim=0)

        s_r = torch.full((1, 4), 10.0, dtype=torch.float32)
        r_s = torch.full((1, 4), 1.0, dtype=torch.float32)
        # 70 frames @ 25 Hz -> chunk 0 = 50 frames, chunk 1 = 20 frames
        audio = torch.zeros(1, 70 * 640, dtype=torch.float32)
        delta = torch.zeros(70, 4, dtype=torch.float32)
        delta[40:50] = 3.5  # distinct signature on chunk 0 tail!

        st._motion_chunks = []
        st._recorded_motion_delta = delta
        with patch("app.animation.stateful_float.odeint", side_effect=fake_odeint), \
             patch("torch.cuda.is_available", return_value=False):
            emitted = list(st.sample({"a": audio, "r_s": r_s}, emo="neutral", nfe=2, seed=15, s_r=s_r))

        self.assertEqual(len(emitted), 2)
        self.assertEqual(tuple(emitted[0].shape), (50, 4))
        self.assertEqual(tuple(emitted[1].shape), (20, 4))
        # Verify s_r (10.0) was added EXACTLY ONCE to sample_t_trim (3.5) -> 13.5, never 23.5
        self.assertTrue(torch.allclose(emitted[0][45], torch.full((4,), 13.5)))
        # CRITICAL: Chunk 1's prev_x MUST equal chunk 0's actual emitted tail (3.5), NOT raw sample_t (0.0)!
        self.assertEqual(len(captured_prev_x), 2)
        self.assertTrue(torch.allclose(captured_prev_x[1], torch.full((1, 10, 4), 3.5)))
        # MotionTrack.at(49) for interruption recovery matches exact emitted tail
        track = MotionTrack(st._motion_chunks)
        carry49 = track.at(49)
        self.assertTrue(torch.allclose(carry49["prev_x"], torch.full((1, 10, 4), 3.5)))
        self.assertTrue(torch.allclose(st._last_tails["prev_x"][:, -1], emitted[1][-1] - 10.0))

    def test_missing_or_mismatched_cache_falls_back_cleanly(self):
        with TemporaryDirectory() as td:
            td_p = Path(td)
            p_file = td_p / "portrait.png"
            c_file = td_p / "float.pth"
            p_file.write_bytes(b"portrait-bytes-v1")
            c_file.write_bytes(b"ckpt-bytes-v1")
            p_sha = file_sha256(p_file)
            c_sha = file_sha256(c_file)

            # 1. Missing cache -> None
            self.assertIsNone(RecordedMotionLibrary.load(td_p / "missing.npz", portrait_path=p_file, checkpoint_path=c_file))

            # 2. Valid cache -> loads all 16 clips x 145 frames = 2,320 records
            good = _make_synthetic_cache(td_p / "good.npz", portrait_sha=p_sha, checkpoint_sha=c_sha)
            lib = RecordedMotionLibrary.load(good, portrait_path=p_file, checkpoint_path=c_file)
            self.assertIsNotNone(lib)
            self.assertEqual(lib.timestamps.shape, (16, 145))
            self.assertEqual(int(lib.valid.sum()), 2280)
            self.assertEqual(lib.quarantined_retry_indices.tolist(), [59, 62, 65, 67, 70, 106])

            # 3. Portrait hash mismatch -> None
            p_file.write_bytes(b"portrait-bytes-changed")
            self.assertIsNone(RecordedMotionLibrary.load(good, portrait_path=p_file, checkpoint_path=c_file))

            # 4. Checkpoint hash mismatch -> None
            p_file.write_bytes(b"portrait-bytes-v1")
            c_file.write_bytes(b"ckpt-bytes-changed")
            self.assertIsNone(RecordedMotionLibrary.load(good, portrait_path=p_file, checkpoint_path=c_file))

            # 5. Wrong timebase -> None
            c_file.write_bytes(b"ckpt-bytes-v1")
            bad_tb = _make_synthetic_cache(td_p / "bad_tb.npz", portrait_sha=p_sha, checkpoint_sha=c_sha, target_fps=30.0)
            self.assertIsNone(RecordedMotionLibrary.load(bad_tb, portrait_path=p_file, checkpoint_path=c_file))

    def test_feature_off_parity_and_non_repeating_recorded_idle_selection(self):
        # Default config MUST keep recorded_motion disabled (opt-in)
        cfg = load_settings()
        self.assertFalse(cfg["animation"].get("recorded_motion", False))
        with TemporaryDirectory() as td, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}):
            co = Coordinator(td)
            try:
                self.assertIsNone(co._recorded_motion)
                self.assertIsNone(co._speech_overlay_delta(50))
                self.assertEqual(co._idle_bank.next_missing_spec(), IDLE_CLIP_SPECS[0])
                self.assertIsNone(co._idle_bank.next_missing_recorded_spec())
            finally:
                co.shutdown()

        # With recorded clips loaded in IdleMotionBank, verify forward-only & non-repeating across clip_ids
        bank = IdleMotionBank(seed=99)
        bank.add_clip(IdleClip("rec_a", "listening", [("a", i) for i in range(4)], None, clip_id=3, recorded=True))
        bank.add_clip(IdleClip("rec_b", "listening", [("b", i) for i in range(4)], None, clip_id=5, recorded=True))
        bank.add_clip(IdleClip("rec_c", "listening", [("c", i) for i in range(4)], None, clip_id=14, recorded=True))
        bank.add_clip(IdleClip("rec_t", "thinking", [("t", i) for i in range(4)], None, clip_id=9, recorded=True))

        played = []
        for c in range(4):
            seq = [bank.frame_at(c * 4 + j, state="listening")[0] for j in range(4)]
            self.assertEqual([x[1] for x in seq], [0, 1, 2, 3])
            played.append(seq[0][0])
        for i in range(len(played) - 1):
            self.assertNotEqual(played[i], played[i + 1])
        think_seq = [bank.frame_at(16 + j, state="thinking")[0] for j in range(4)]
        self.assertEqual([x[0] for x in think_seq], ["t", "t", "t", "t"])

    def test_real_built_cache_if_present_covers_all_2320_timestamps(self):
        cache_p = ROOT / ".app-data/recorded_motion/motion_cache.npz"
        if not cache_p.is_file():
            self.skipTest("Offline motion cache not built in this environment")
        lib = RecordedMotionLibrary.load(cache_p)
        self.assertIsNotNone(lib)
        self.assertEqual(lib.timestamps.shape, (16, 145))
        self.assertEqual(int(lib.valid.sum()), 2280)
        self.assertEqual(int((~lib.valid).sum()), 40)
        self.assertGreaterEqual(len(lib.idle_segment_specs()), 6)
        delta_res = lib.build_speech_overlay_delta_512(75, weight=0.45, seed=15)
        self.assertIsNotNone(delta_res)
        delta, name = delta_res
        self.assertEqual(delta.shape, (75, 512))
        self.assertTrue(np.all(np.isfinite(delta)))


if __name__ == "__main__":
    unittest.main()
