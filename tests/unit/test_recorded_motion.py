"""Headless tests for K.A.T.E.'s frame and motion contracts."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from app.animation.idle_bank import IDLE_CLIP_SPECS, IdleClip, IdleMotionBank
from app.animation.recorded_motion import load_performance
from app.animation.stateful_float import StatefulFLOAT
from app.animation.visual import MotionTrack
from app.config import load_settings
from app.main import Coordinator
from scripts.build_motion_cache import apply_fixed_crop, to_tensor_norm


class RecordedMotionTests(unittest.TestCase):
    def test_fixed_take_crop_preserves_distinct_inputs_without_ref_cache(self):
        frame_a = np.full((544, 544, 3), 40, dtype=np.uint8)
        frame_b = np.full((544, 544, 3), 180, dtype=np.uint8)
        box = (272, 272, 180)
        t_a = to_tensor_norm(apply_fixed_crop(frame_a, box, 512))
        t_b = to_tensor_norm(apply_fixed_crop(frame_b, box, 512))
        self.assertEqual(tuple(t_a.shape), (3, 512, 512))
        self.assertGreater(float((t_b - t_a).abs().mean().item()), 0.5)

    def test_sample_t_vs_sample_t_trim_chunk_continuity_and_single_sr_add(self):
        """Prove chunk t+1 receives actual emitted hist_x (after speech correction and seam blend),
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
        offsets = []

        def refine(samples, offset):
            offsets.append((offset, samples.shape[1]))
            return samples + 2.

        refine.cues = []
        st._motion_chunks = []
        st._motion_refiner = refine
        with patch("app.animation.stateful_float.odeint", side_effect=fake_odeint), \
             patch("torch.cuda.is_available", return_value=False):
            emitted = list(st.sample({"a": audio, "r_s": r_s}, emo="neutral", nfe=2, seed=15, s_r=s_r))
        self.assertEqual(offsets, [(0, 50), (50, 20)])
        self.assertEqual([tuple(c.shape) for c in emitted], [(50, 4), (20, 4)])
        torch.testing.assert_close(emitted[0][45], torch.full((4,), 12.))
        torch.testing.assert_close(st._last_tails["prev_x"][0, -1], emitted[1][-1]-s_r[0])
        self.assertTrue(torch.equal(captured_prev_x[1], torch.full((1, 10, 4), 2.)))
        track = MotionTrack(st._motion_chunks)
        for j in (0, 49, 50, 69):
            self.assertTrue(torch.equal(track.at(j)["seam"][0, -1] + s_r[0], emitted[j//50][j%50]))

    def test_missing_corrupt_and_wrong_version_models_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model.npz"
            self.assertIsNone(load_performance(path))
            path.write_bytes(b"damaged")
            self.assertIsNone(load_performance(path))
            np.savez(path, meta_json='{"schema_version":"unknown"}')
            self.assertIsNone(load_performance(path))
            path.write_bytes(path.read_bytes()[:-24])  # Partial NPZ with an intact ZIP header.
            with path.open("rb") as stream, patch.object(Path, "open", return_value=stream):
                self.assertIsNone(load_performance(path))
                self.assertTrue(stream.closed)

    def test_feature_off_parity_and_non_repeating_recorded_idle_selection(self):
        cfg = load_settings()
        cfg["animation"]["recorded_motion"] = False
        with TemporaryDirectory() as td, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}), \
                patch("app.main.settings", return_value=cfg), \
                patch("app.animation.recorded_motion.load_performance") as loader:
            co = Coordinator(td)
            try:
                self.assertIsNone(co._recorded_motion)
                loader.assert_not_called()
                self.assertEqual(co._speech_motion(50, "A joke", None, "amused"), {})
                self.assertEqual(co._idle_bank.next_missing_spec(), IDLE_CLIP_SPECS[0])
                self.assertIsNone(co._idle_bank.next_missing_recorded_spec())
            finally:
                co.shutdown()

        # With recorded clips loaded in IdleMotionBank, verify forward-only & non-repeating across clip_ids
        bank = IdleMotionBank(seed=99)
        bank.add_clip(IdleClip("rec_a", "listening", [("a", i) for i in range(4)], None, clip_id=3))
        bank.add_clip(IdleClip("rec_b", "listening", [("b", i) for i in range(4)], None, clip_id=5))
        bank.add_clip(IdleClip("rec_c", "listening", [("c", i) for i in range(4)], None, clip_id=14))
        bank.add_clip(IdleClip("rec_t", "thinking", [("t", i) for i in range(4)], None, clip_id=9))

        played = []
        for c in range(4):
            seq = [bank.frame_at(c * 4 + j, state="listening")[0] for j in range(4)]
            self.assertEqual([x[1] for x in seq], [0, 1, 2, 3])
            played.append(seq[0][0])
        for i in range(len(played) - 1):
            self.assertNotEqual(played[i], played[i + 1])
        think_seq = [bank.frame_at(16 + j, state="thinking")[0] for j in range(4)]
        self.assertEqual([x[0] for x in think_seq], ["t", "t", "t", "t"])

    def test_thinking_cycle_uses_all_sources_before_repeating(self):
        bank = IdleMotionBank(seed=11)
        bank.transition_cost = lambda seam, clip: clip.clip_id / 10
        for i in (0, 1, 4, 9, 10, 14):
            bank.add_clip(IdleClip(str(i), "thinking", list(range(6)), None, clip_id=i))
        choices = []
        for i in range(12):
            bank.frame_at(6*i, state="thinking")
            choices.append(bank.last_decision["clip_id"])
        for half in (choices[:6], choices[6:]):
            self.assertEqual(set(half), {0, 1, 4, 9, 10, 14})
        self.assertNotEqual(choices[5], choices[6])
