"""Focused regression tests for natural gaze, speech boundary continuity, interruption recovery,
and contextually routed recorded expressions.
"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from app.animation.emotion import EMOTION_LABELS, EmotionController
from app.animation.idle_bank import IdleClip, IdleMotionBank
from app.animation.recorded_motion import RecordedMotionLibrary
from app.animation.stateful_float import StatefulFLOAT
from app.animation.visual import MotionTrack
from app.config import ROOT
from app.main import Coordinator


class GazeAndIdlePriorityTests(unittest.TestCase):
    def _build_full_bank(self) -> IdleMotionBank:
        bank = IdleMotionBank(seed=2026)
        for name, cid, tag in [
            ("rec_idle_listen_a", 3, "calm"),
            ("rec_idle_listen_b", 3, "calm"),
            ("rec_subtle_micro_a", 5, "calm"),
            ("rec_subtle_micro_b", 5, "warm"),
            ("rec_warm_calm_a", 2, "warm"),
        ]:
            bank.add_clip(IdleClip(name, "listening", [(name, 0)], None, clip_id=cid, expression_tag=tag, recorded=True))
        for name, cid in [
            ("rec_think_up_a", 9),
            ("rec_think_brow_a", 0),
        ]:
            bank.add_clip(IdleClip(name, "thinking", [(name, 0)], None, clip_id=cid, expression_tag="thoughtful", recorded=True))
        return bank

    def test_hearing_user_never_selects_thinking_even_with_stale_thinking_state_or_smile(self):
        bank = self._build_full_bank()
        for state in ("listening", "thinking"):
            picks = []
            for slot in range(100):
                frame, _, _ = bank.frame_at(slot, state=state, user_cue="smiling", hearing_user=True)
                picks.append(frame[0])
            thinking_picks = [p for p in picks if "think" in p]
            self.assertEqual(thinking_picks, [], f"Expected 0 thinking picks while hearing_user=True in state={state}")
            warm_picks = [p for p in picks if p in ("rec_warm_calm_a", "rec_subtle_micro_b")]
            self.assertGreater(len(warm_picks), 20, "Smiling cue should still influence listening selection")

    def test_actual_thinking_selects_thinking_and_avoids_back_to_back_repeats(self):
        bank = self._build_full_bank()
        picks = []
        for slot in range(20):
            frame, _, _ = bank.frame_at(slot, state="thinking", user_cue=None, hearing_user=False)
            picks.append(frame[0])
        self.assertTrue(any("think" in p for p in picks), "Actual thinking pause should allow thinking clips")
        # Never repeat the exact same thinking clip consecutively when multiple options exist
        for a, b in zip(picks, picks[1:]):
            self.assertNotEqual(a, b)

    def test_partially_populated_and_empty_bank_safety(self):
        empty = IdleMotionBank(seed=1)
        self.assertIsNone(empty.frame_at(0, state="listening", hearing_user=True))

        only_think = IdleMotionBank(seed=1)
        only_think.add_clip(IdleClip("t1", "thinking", [("t1", 0), ("t1", 1)], None))
        picked = only_think.frame_at(0, state="listening", hearing_user=True)
        self.assertIsNotNone(picked)
        self.assertEqual(picked[0], ("t1", 0))

        only_listen = IdleMotionBank(seed=1)
        only_listen.add_clip(IdleClip("l1", "listening", [("l1", 0), ("l1", 1)], None))
        picked = only_listen.frame_at(0, state="thinking", hearing_user=False)
        self.assertIsNotNone(picked)
        self.assertEqual(picked[0], ("l1", 0))

    def test_mid_clip_thinking_detects_state_change_for_clean_exit(self):
        bank = IdleMotionBank(seed=5)
        bank.add_clip(IdleClip("rec_idle_listen_a", "listening", [("l", i) for i in range(10)], None, clip_id=3))
        bank.add_clip(IdleClip("rec_think_up_a", "thinking", [("t", i) for i in range(20)], None, clip_id=9))
        # Start thinking clip at slot 0
        f0, _, _ = bank.frame_at(0, state="thinking", hearing_user=False)
        self.assertEqual(f0, ("t", 0))
        self.assertTrue(bank.active_is_thinking())
        # If user speaks immediately on slot 1 (still at hub), bank can swap cleanly to listening
        f1, _, _ = bank.frame_at(1, state="listening", hearing_user=True)
        self.assertEqual(f1[0], "l")
        self.assertFalse(bank.active_is_thinking())


class RecordedMotionScreeningAndRoutingTests(unittest.TestCase):
    def setUp(self):
        self.cache_path = ROOT / ".app-data/recorded_motion/motion_cache.npz"
        if not self.cache_path.is_file():
            self.skipTest("Real motion cache not present")
        self.lib = RecordedMotionLibrary.load(self.cache_path)
        self.assertIsNotNone(self.lib)

    def test_listening_and_thinking_segments_screen_out_low_lids_and_sweeps(self):
        listening = [s for s in self.lib.segments if s.mood == "listening"]
        thinking = [s for s in self.lib.segments if s.mood == "thinking"]
        self.assertGreaterEqual(len(listening), 4)
        self.assertGreaterEqual(len(thinking), 1)

        # Clip 04's low-lid droop (frames 22..113) must NEVER enter listening or thinking;
        # only eyes-open recovery (>=114) is allowed in thinking.
        for seg in listening + thinking:
            self.assertLessEqual(seg.max_low_lid_run_s, 0.55, f"Sustained low-lid run in {seg}")
            if seg.clip_id == 4:
                self.assertEqual(seg.mood, "thinking")
                self.assertGreaterEqual(seg.start_frame24, 114, f"Clip 04 low-lid droop included: {seg}")

        # Listening segments must stay grounded in calm/steady gaze (no clip 00 sweep, no clip 14 swings)
        for seg in listening:
            self.assertLessEqual(seg.max_low_lid_run_s, 0.45, f"Low-lid run too long for listening: {seg}")
            self.assertLessEqual(seg.peak_yaw_deg, 9.5, f"Yaw too large for listening: {seg}")
            if seg.clip_id == 0:
                self.assertGreaterEqual(seg.start_frame24, 62, f"Clip 00 eye sweep included in listening: {seg}")
            if seg.clip_id == 14:
                # Only gentle nod [0..26) or camera settle [121..145), never the +/-13.8 deg swings [26..121)
                self.assertTrue(
                    seg.end_frame24 <= 26 or seg.start_frame24 >= 121,
                    f"Clip 14 wide head swing included in listening: {seg}",
                )

        # All 14 usable clips (00,01,02,03,04,05,06,08,09,10,11,12,14,15) are routed to runtime states,
        # while extreme clips (07 exertion, 13 scream) remain preserved in the 2,320-frame cache only.
        routed_cids = {s.clip_id for s in self.lib.segments}
        self.assertEqual(routed_cids, {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15})
        self.assertEqual(len(self.lib.source_usage_table()), 16)

    def test_source_02_separates_gentle_smile_grin_and_brow_frown_reactions(self):
        c02 = [s for s in self.lib.segments if s.clip_id == 2]
        by_tag = {s.expression_tag: s for s in c02}
        # Gentle closed-mouth warm smile kept separate from open grin
        gentle = next((s for s in c02 if s.expression_tag in ("warm_smile", "warm") and s.peak_jaw <= 0.02), None)
        self.assertIsNotNone(gentle, f"Missing gentle closed-mouth smile from Clip 02: {c02}")
        self.assertLessEqual(gentle.end_frame24, 26)
        # Brow/concerned reaction from later half (frames ~68..105) kept in its own reviewed interval
        brow_concern = next((s for s in c02 if s.expression_tag == "concerned"), None)
        self.assertIsNotNone(brow_concern, f"Missing separate brow/concern interval from Clip 02: {c02}")
        self.assertGreaterEqual(brow_concern.start_frame24, 65)
        self.assertNotEqual(brow_concern.mood, "listening", "Concerned brow/frown must not play in ordinary listening")

    def test_speech_overlay_pool_diversity_safe_offsets_long_tail_and_intent_routing(self):
        sp_pool = [s for s in self.lib.segments if s.mood == "speech_overlay"]
        self.assertGreater(len(sp_pool), 3, "Speech overlay pool must not be a 3-clip cycle")
        for seg in sp_pool:
            self.assertLessEqual(seg.max_low_lid_run_s, 0.45)
            if seg.clip_id == 0:
                self.assertGreaterEqual(seg.start_frame24, 62, "Clip 00 eye sweep must not enter speech overlays")

        # Long reply (> 6s = 180 frames @ 25 Hz) must fade smoothly to 0 before segment end (no step)
        res = self.lib.build_speech_overlay_delta_512(
            180, weight=0.45, expression_intent="amused", allow_none=False, seed=42
        )
        self.assertIsNotNone(res)
        delta, name = res
        self.assertEqual(delta.shape, (180, 512))
        diffs = np.linalg.norm(np.diff(delta, axis=0), axis=1)
        # No abrupt drop anywhere in the trajectory or tail
        self.assertLess(float(diffs.max()), 1.5, f"Abrupt delta jump in long speech overlay {name}")

        # Structured decision metadata recorded without sensitive content
        dec = self.lib.last_speech_overlay_decision
        self.assertIsInstance(dec, dict)
        self.assertEqual(dec.get("clip_name"), name)
        self.assertIn("source_range_24", dec)
        self.assertIn("offset_25", dec)
        self.assertEqual(dec.get("expression_intent"), "amused")

        # No-overlay option works when neutral calm
        none_seen = False
        for s in range(40):
            r = self.lib.build_speech_overlay_delta_512(
                50, weight=0.45, expression_intent="calm", allow_none=True, seed=s
            )
            if r is None:
                none_seen = True
                break
        self.assertTrue(none_seen, "Expected a no-overlay option to be selectable for calm speech")


class EmotionIntentAndJokeTests(unittest.TestCase):
    def test_exact_and_paraphrased_jokes_maintain_amusement_and_post_speech_smile(self):
        happy_idx = EMOTION_LABELS.index("happy")
        for user_q, lines in [
            (
                "Okay, can you tell me a joke?",
                [
                    "Sure thing. Why don't skeletons fight?",
                    "They don't have the guts.",
                    "Hope that made you chuckle.",
                ],
            ),
            (
                "Can you make me laugh with a quick riddle?",
                [
                    "What has lots of keys but can't open a single door?",
                    "A piano.",
                    "Not bad, right?",
                ],
            ),
        ]:
            ctrl = EmotionController()
            plans = [
                ctrl.plan_speech(line, user_text=user_q, user_cue=None, now=100.0 + i * 2.5)
                for i, line in enumerate(lines)
            ]
            # Every joke sentence carries amused intent and warmth does NOT collapse by the punchline
            for p in plans:
                self.assertEqual(p.intent, "amused", f"Expected amused intent for {user_q!r} -> {p}")
            self.assertGreaterEqual(plans[-1].vector[happy_idx], 0.25)
            self.assertGreaterEqual(plans[1].vector[happy_idx], plans[0].vector[happy_idx] - 0.05)
            self.assertEqual(plans[-1].post_speech_intent, "amused")

    def test_ordinary_neutral_reply_stays_calm_with_neutral_post_speech(self):
        ctrl = EmotionController()
        plan = ctrl.plan_speech(
            "I checked the setting and it is currently turned on.",
            user_text="Can you check that setting for me?",
            user_cue=None,
            now=50.0,
        )
        self.assertEqual(plan.intent, "calm")
        self.assertEqual(plan.post_speech_intent, "neutral")


class SpeechBoundaryAndInterruptionContinuityTests(unittest.TestCase):
    def test_stateful_float_reconciles_entry_carry_pre_decode_and_updates_motion_track(self):
        captured_prev_x: list[torch.Tensor] = []

        class _StubAudioEnc:
            def inference(self, a, seq_len):
                return torch.ones(a.shape[0], seq_len, 4, dtype=torch.float32)

        class _StubEmoEnc:
            label2id = {"neutral": 4}

        class _StubFMT:
            def forward_with_cfv(self, *, t, x, wa, wr, we, prev_x, prev_wa, **_kw):
                if float(t.item()) == 0.0:
                    captured_prev_x.append(prev_x.detach().clone())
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
            fn(times[0], y0)
            # Raw ODE outputs constant 0.0 (matching stale initial carry)
            return torch.stack([y0, torch.zeros_like(y0)], dim=0)

        stale_carry = {
            "prev_x": torch.zeros(1, 10, 4),
            "prev_wa": torch.zeros(1, 10, 4),
            "seam": torch.zeros(1, 2, 4),
        }
        # By the time ODE finishes, idle moved to pose=4.0 with velocity=+0.2!
        fresh_prev = torch.full((1, 10, 4), 4.0)
        fresh_prev[:, -2] = 3.8
        fresh_prev[:, -1] = 4.0
        fresh_carry = {
            "prev_x": fresh_prev,
            "prev_wa": torch.zeros(1, 10, 4),
            "seam": fresh_prev[:, -2:].clone(),
        }

        s_r = torch.full((1, 4), 10.0)
        r_s = torch.full((1, 4), 1.0)
        audio = torch.zeros(1, 60 * 640, dtype=torch.float32)

        st._carry_state = stale_carry
        st._motion_chunks = []
        st._reconcile_entry_carry = lambda: fresh_carry
        with patch("app.animation.stateful_float.odeint", side_effect=fake_odeint), \
             patch("torch.cuda.is_available", return_value=False):
            emitted = list(st.sample({"a": audio, "r_s": r_s}, emo="neutral", nfe=2, seed=15, s_r=s_r))

        # Frame 0 (minus s_r=10) MUST meet fresh pose (4.0) smoothly — no jump back to 0.0!
        f0_motion = emitted[0][0] - 10.0
        self.assertLess(float((f0_motion - 4.0).abs().max().item()), 0.6,
                        f"Frame 0 jumped away from reconciled outgoing pose: {f0_motion}")
        # By frame 12 it smoothly converges back to ODE speech motion (0.0)
        f12_motion = emitted[0][12] - 10.0
        self.assertLess(float(f12_motion.abs().max().item()), 0.05)
        # MotionTrack records reconciled history starting from fresh_carry
        track = MotionTrack(st._motion_chunks)
        c0 = track.at(0)
        self.assertTrue(torch.allclose(c0["prev_x"][:, -2], torch.full((1, 4), 4.0)))

    def test_interruption_with_cached_bank_holds_displayed_frame_and_invalidates_stale_bridge(self):
        with TemporaryDirectory() as td, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}):
            co = Coordinator(td)
            try:
                # Populate cached idle bank + stale end-of-reply bridge
                hub_frame = np.zeros((4, 4, 3), dtype=np.uint8)
                stale_bridge_frame = np.full((4, 4, 3), 200, dtype=np.uint8)
                motion_idle = torch.zeros(1, 12, 4)
                track_idle = MotionTrack([(0, 2, motion_idle, motion_idle)])
                co._idle_bank.set_hub_carry(track_idle.at(5))
                co._idle_bank.add_clip(IdleClip("rec_idle_listen_a", "listening", [hub_frame] * 10, track_idle, clip_id=3))
                co._idle_bank.queue_bridge(IdleClip("speech_return", "bridge", [stale_bridge_frame] * 5, track_idle))

                # Active speaking turn mid-sentence (frame 2 painted, lips open, pose=7.0)
                motion_sp = torch.full((1, 12, 4), 7.0)
                track_sp = MotionTrack([(0, 2, motion_sp, motion_sp)])
                sp_frame = np.full((4, 4, 3), 77, dtype=np.uint8)
                co._turn = turn = SimpleNamespace(
                    id="turn-int",
                    cancel=threading.Event(),
                    player=SimpleNamespace(stop=lambda: None),
                    text="hi",
                    reply="Wait—",
                    wav=None,
                    pmm_recorded=False,
                    files=TemporaryDirectory(dir=td),
                )
                co.audio = SimpleNamespace(echo_route=object(), close=lambda: None, close_synthesis=lambda: None)
                co.vis = SimpleNamespace()
                co.state = "speaking"
                co.mark_painted((sp_frame, track_sp, 2))

                co.cancel_turn()
                self.assertEqual(co.state, "listening")
                # Must NOT jump to hub_frame (0) or stale_bridge_frame (200) on the next frame!
                next_frame, mode, _ = co.current_frame()
                self.assertIs(next_frame, sp_frame, "Interruption must hold displayed speech frame until recovery bridge arrives")
                self.assertIsNotNone(co._interrupt_return_carry)
                self.assertTrue(torch.allclose(co._interrupt_return_carry["prev_x"][:, -1], torch.full((1, 4), 7.0)))
                turn.files.cleanup()
            finally:
                co.shutdown()

    def test_staggered_render_latencies_reconcile_to_actual_outgoing_idle_pose(self):
        """Exercise fast (0.08s), typical (0.35-0.67s), and slow (0.90s) render delays:
        reconcile_entry_carry must reserve the exact upcoming idle handoff frame rather than
        snapping back to the earlier seed pose captured at _start_speech_render.
        """
        for delay_s in (0.08, 0.35, 0.50, 0.67, 0.90):
            with self.subTest(delay_s=delay_s), TemporaryDirectory() as td, \
                 patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}):
                co = Coordinator(td)
                try:
                    n = 40
                    # Distinct monotonically moving pose at every idle frame (0.0 .. 39.0)
                    motion = torch.arange(n + 2, dtype=torch.float32).reshape(1, n + 2, 1).expand(1, n + 2, 4).clone()
                    track = MotionTrack([(0, 2, motion, motion)])
                    frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(n)]
                    co._idle_bank.set_hub_carry(track.at(0))
                    co._idle_bank.add_clip(IdleClip("rec_idle_listen_a", "listening", frames, track, clip_id=3))
                    co.state = "listening"
                    slot_ref = [0]
                    with patch.object(co, "_session_slot", side_effect=lambda: slot_ref[0]):
                        # Paint frame 0 before speech render starts
                        f0, _, _ = co.current_frame()
                        co.mark_painted(co._candidate)
                        turn = co._begin_turn()
                        seed_carry = co._start_speech_render(turn)
                        self.assertAlmostEqual(float(seed_carry["seam"][0, -1, 0].item()), 2.0, places=3)

                        # Idle continues advancing smoothly while ODE runs for delay_s seconds!
                        advance_slots = max(1, int(round(delay_s * 25)))
                        for s in range(1, advance_slots + 1):
                            slot_ref[0] = s
                            co.current_frame()
                            co.mark_painted(co._candidate)

                        # Pre-decode reconciler runs now (before StyleGAN2 decodes batch 0)
                        reconcile = co._make_entry_reconciler(turn, None)
                        fresh = reconcile()
                        self.assertIsNotNone(fresh)
                        self.assertIsNotNone(turn.idle_bridge_frame)
                        self.assertIsNotNone(turn.handoff_slot)

                        # Advance smoothly into the exact reserved handoff slot
                        for s in range(advance_slots + 1, turn.handoff_slot + 1):
                            slot_ref[0] = s
                            co.current_frame()
                            co.mark_painted(co._candidate)

                        # Painted frame immediately before speech matches reconciled handoff carry!
                        actual_carry = co._painted_carry()
                        diff = float((actual_carry["seam"][:, -1] - fresh["seam"][:, -1]).abs().max().item())
                        self.assertLess(diff, 1e-5, f"Handoff mismatch at delay={delay_s}s: {diff}")
                        # And differs from the stale seed captured delay_s earlier!
                        stale_diff = float((actual_carry["seam"][:, -1] - seed_carry["seam"][:, -1]).abs().max().item())
                        self.assertGreater(stale_diff, 1.0)
                finally:
                    co.shutdown()

    def test_feature_off_speech_off_and_post_speech_reaction_continuity(self):
        cache_p = ROOT / ".app-data/recorded_motion/motion_cache.npz"
        if cache_p.is_file():
            lib = RecordedMotionLibrary.load(cache_p)
            self.assertIsNotNone(lib)
            tail = lib.portrait_r_s + 0.35
            res = lib.evaluate_post_speech_reaction_512(
                "amused", speech_tail_512=tail, hub_anchor_512=lib.portrait_r_s, total_frames=52
            )
            self.assertIsNotNone(res)
            traj, info = res
            self.assertEqual(traj.shape, (52, 512))
            self.assertEqual(info["clip_id"], 2)
            self.assertLessEqual(info["peak_jaw"], 0.015)
            # Starts right on speech tail and finishes cleanly on hub anchor
            self.assertLess(float(np.linalg.norm(traj[0] - tail)), 1e-3)
            self.assertLess(float(np.linalg.norm(traj[-1] - lib.portrait_r_s)), 1e-3)
            # Heavy context triggers subtle empathetic brow beat (never warm smile or grin)
            emp_res = lib.evaluate_post_speech_reaction_512(
                "empathetic", speech_tail_512=tail, hub_anchor_512=lib.portrait_r_s, total_frames=40
            )
            self.assertIsNotNone(emp_res)
            self.assertEqual(emp_res[1]["clip_name"], "rec_expr_brow_concern")
            self.assertEqual(emp_res[1]["clip_id"], 2)
            # Neutral intent produces no extra post-speech reaction
            self.assertIsNone(
                lib.evaluate_post_speech_reaction_512(
                    "neutral", speech_tail_512=tail, hub_anchor_512=lib.portrait_r_s
                )
            )

        # Feature-off and speech-overlay-off paths stay cleanly disabled
        from app.config import load_settings
        base_cfg = load_settings()
        off_cfg = {**base_cfg, "animation": {**base_cfg["animation"], "recorded_motion": False}}
        sp_off_cfg = {**base_cfg, "animation": {**base_cfg["animation"], "recorded_motion": True, "recorded_motion_speech": False}}
        with TemporaryDirectory() as td, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}):
            with patch("app.main.settings", return_value=off_cfg):
                co = Coordinator(td)
                try:
                    self.assertIsNone(co._recorded_motion)
                    self.assertIsNone(co._speech_overlay_delta(60, expression_intent="amused"))
                finally:
                    co.shutdown()
            with patch("app.main.settings", return_value=sp_off_cfg):
                co = Coordinator(td)
                try:
                    self.assertIsNone(co._speech_overlay_delta(60, expression_intent="amused"))
                finally:
                    co.shutdown()


if __name__ == "__main__":
    unittest.main()
