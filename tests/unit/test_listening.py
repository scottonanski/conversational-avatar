"""Timing decisions, motion continuity and gating of real-time reactions."""
import unittest

import numpy as np

from app.animation.idle_bank import IdleClip, IdleMotionBank
from app.animation.listening import Beat, Listener, VoiceProsody


class ListeningTests(unittest.TestCase):
    def test_noise_silence_and_inactive_microphone(self):
        meter = VoiceProsody()
        rng = np.random.default_rng(18)
        for _ in range(60):
            self.assertIsNone(meter.feed(rng.normal(0, .01, 512).astype(np.float32), True))
        self.assertIsNone(meter.feed(np.ones(1200, np.float32), False))
        self.assertEqual(len(meter.tail), 0)
        self.assertEqual(len(meter.voiced), 0)
        for _ in range(55):
            self.assertIsNone(meter.feed(np.zeros(512, np.float32), True))

    def test_pitch_and_pause_are_causal_and_independent_of_read_size(self):
        def simulate(change, block_size):
            p = VoiceProsody()
            tone = lambda f: np.sin(2*np.pi*f*np.arange(512*24)/16000).astype(np.float32)
            x = np.concatenate((tone(160), tone(change), np.zeros(512*12, np.float32)))
            beats = []
            for i in range(0, len(x), block_size):
                b = p.feed(x[i:i+block_size], True)
                if b:
                    beats.append(b.kind)
            return beats
        self.assertEqual(simulate(160, 512), [])
        self.assertEqual(simulate(123, 512), ["nod"])
        self.assertEqual(simulate(210, 512), ["brow"])
        self.assertEqual(simulate(210, 400), ["brow"])
        self.assertEqual(simulate(320, 512), [])

    def test_competing_pause_defers_to_a_stable_camera_cue(self):
        listener = Listener()
        listener.observe(10, "surprised", True, None, True)
        listener.voice(12, Beat("nod", .7))
        self.assertIsNone(listener.take(12, True))
        listener.observe(15, "surprised", True, None, True)
        self.assertEqual(listener.take(15, True).kind, "brow")

    def test_camera_debounce_refractory_and_no_stale_retry(self):
        p = Listener()
        for t in range(4):
            p.observe(t, "smiling", True, None, True)
        p.observe(4, None, True, None, True)
        self.assertIsNone(p.take(4, True))
        for t in range(5, 11):
            p.observe(t, "smiling", True, None, True)
        self.assertEqual(p.take(10, True).kind, "smile")
        for t in range(11, 350):
            p.observe(t, "smiling", True, None, True)
        self.assertIsNone(p.take(349, True))
        p.voice(350, Beat("nod", 1.))
        p.observe(351, "shaking head", True, None, True)
        self.assertIsNone(p.take(351, True))
        p.voice(370, Beat("brow", .8))
        self.assertIsNone(p.take(371, False))
        self.assertIsNone(p.take(390, True))
        p.voice(410, Beat("nod", .88))
        p.observe(410, "smiling", False, None, False)
        self.assertIsNone(p.pending)

    def test_mind_activity_is_read_only_and_attention_takes_precedence(self):
        import threading
        from app.chat import ChatSession
        from pmm.mind.cognition import MerkleMindRuntime
        chat = ChatSession(backend="pmm")
        self.assertIsNone(chat.mind_activity())
        self.assertIsNone(chat._mind)
        mind = object.__new__(MerkleMindRuntime)
        mind._busy_s1 = threading.Event()
        mind._cognition_state = "reflecting"
        chat._mind = mind
        p = Listener()
        for t in range(26):
            p.observe(t, None, False, chat.mind_activity(), True)
        self.assertTrue(p.glance(25))
        p.glanced(25)
        self.assertFalse(p.glance(26))
        self.assertTrue(p.glance(26, True))
        p.observe(27, None, True, chat.mind_activity(), True)
        self.assertFalse(p.glance(27, True))
        mind._busy_s1.set()
        self.assertEqual(chat.mind_activity(), "responding")

    @staticmethod
    def bank():
        import torch
        from app.animation.visual import MotionTrack
        bank = IdleMotionBank()
        x = torch.arange(100.).view(1, 100, 1)
        track = MotionTrack([(0, 10, x, x)])
        clip = IdleClip("listen", "listening", list(range(90)), track)
        bank.add_clip(clip)
        bank.frame_at(30)
        p = Listener()
        p.voice(34, Beat("nod", .9))
        window = bank.response_window(34, p)
        edited = torch.cat([track.at(window.start-1)["prev_x"], x[:, :20]+1000], 1)
        return bank, window, MotionTrack([(0, 10, edited, edited)])

    def test_only_active_instance_changes_and_handoff_tracks_actual_history(self):
        bank, window, track = self.bank()
        self.assertTrue(bank.accept_response(window, list(range(100, 120)), track, window.slot))
        self.assertEqual(bank.clips["listen"].frames, list(range(90)))
        self.assertEqual(bank.frame_at(window.slot-1)[0], window.start-1)
        handoff = bank.reserve_handoff(window.slot, 3)
        self.assertEqual(handoff["frame"], 103)
        self.assertEqual(handoff["carry"]["seam"][0, -1, 0].item(), 1003)
        _, actual, local = bank.frame_at(window.slot+20)
        carry = actual.at(local)
        self.assertEqual(carry["seam"][0, -2, 0].item(), 1019)
        self.assertEqual(carry["seam"][0, -1, 0].item(), window.start+30)
        self.assertEqual(bank.frame_at(30+90)[0], 0)
        self.assertEqual(bank.frame_at(30+90+window.start)[0], window.start)

    def test_prebuffered_response_keeps_history_with_each_published_batch(self):
        bank, window, track = self.bank()
        frames = list(range(100, 120))
        self.assertFalse(bank.accept_response(window, frames[:8], track, window.slot, streaming=True))
        self.assertIsNone(window.inserted)
        self.assertTrue(bank.accept_response(window, frames[:10], track, window.slot, streaming=True))
        frame, history, idx = bank.frame_at(window.slot+3)
        self.assertEqual(frame, 103)
        self.assertEqual(history.at(idx)["seam"][0, -1, 0].item(), 1003)
        self.assertTrue(bank.accept_response(window, frames, track, window.slot+4))
        frame, history, idx = bank.frame_at(window.slot+18)
        self.assertEqual(frame, 118)
        self.assertEqual(history.at(idx)["seam"][0, -1, 0].item(), 1018)
        self.assertEqual(bank.clips["listen"].frames, list(range(90)))
        bank.reset_playback()
        self.assertFalse(bank.accept_response(window, frames, track, window.slot+19))

    def test_thoughtful_return_uses_the_future_pose_and_cannot_cut_a_later_look(self):
        bank, _, track = self.bank()
        clip = IdleClip("thought", "thinking", list(range(60)), bank.clips["listen"].track)
        bank.add_clip(clip)
        bank.reset_playback()
        bank.frame_at(100, state="thinking")
        window = bank.plan_return(110, 12)
        self.assertEqual(window.start, 17)
        self.assertEqual(window.carry["seam"][0, -1, 0].item(), 26)
        self.assertIsNone(bank.plan_return(145, 12))
        self.assertTrue(bank.accept_return(window, list(range(70, 82)), track, 115))
        self.assertEqual(bank.frame_at(116)[0], 16)
        self.assertEqual(bank.frame_at(117)[0], 70)
        self.assertEqual(bank.frame_at(128)[0], 81)
        self.assertEqual(bank.frame_at(129)[0], 0)
        self.assertEqual(clip.frames, list(range(60)))
        bank.reset_playback()
        bank.frame_at(131, state="thinking")
        self.assertFalse(bank.accept_return(window, [88]*12, track, 132))

    def test_late_frame_or_interrupted_look_cannot_replace_new_pose(self):
        for action in ("late", "interrupt", "reused"):
            bank, window, track = self.bank()
            if action == "interrupt":
                bank.queue_bridge(IdleClip("return", "bridge", [None], None))
            if action == "reused":
                bank.reset_playback()
                bank.frame_at(38)
            self.assertFalse(bank.accept_response(window, [100]*20, track,
                                                  window.slot + int(action == "late")))
            self.assertEqual(bank.clips["listen"].frames, list(range(90)))
