"""Unit tests for K.A.T.E.'s latency, streaming prebuffer, idle motion bank, and emotional continuity."""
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

from app.animation.emotion import EMOTION_LABELS, EmotionController
from app.animation.idle_bank import IdleClip, IdleMotionBank
from app.audio.audio import AudioSystem
from app.main import Coordinator
from pmm.mind.cognition import MerkleMindRuntime
from pmm.mind.merkle_graph import MerkleMemeGraph


class EmotionControllerTests(unittest.TestCase):
    def test_soft_emotion_vectors_avoid_binary_extremes_and_preserve_continuity(self):
        ctrl = EmotionController(inertia=0.35)
        p1 = ctrl.plan_speech("Good to see you! I'm so glad we can talk!", now=100.0)
        self.assertAlmostEqual(sum(p1.vector), 1.0, places=5)
        happy_idx = EMOTION_LABELS.index("happy")
        sad_idx = EMOTION_LABELS.index("sad")
        # Soft calibrated smile (not harsh 1.0 one-hot)
        self.assertGreater(p1.vector[happy_idx], 0.30)
        self.assertLess(p1.vector[happy_idx], 0.80)

        # Next sentence shifts toward empathy: continuity carries prior warmth cleanly without snapping
        p2 = ctrl.plan_speech("I'm really sorry this morning felt so heavy.", now=102.0)
        self.assertEqual(p2.prev_vector, p1.vector)
        self.assertGreater(p2.vector[sad_idx], 0.25)
        self.assertGreater(p2.vector[happy_idx], 0.05)

    def test_prevents_inappropriate_smile_mirroring_on_heavy_context(self):
        ctrl = EmotionController()
        plan = ctrl.plan_speech(
            "Let's take a breath and talk through what happened.",
            user_text="I had a really rough morning and feel overwhelmed.",
            user_cue="smiling",
            now=200.0,
        )
        happy_idx = EMOTION_LABELS.index("happy")
        sad_idx = EMOTION_LABELS.index("sad")
        # Polite/nervous user smile during heavy disclosure must NOT trigger a big grin
        self.assertLess(plan.vector[happy_idx], 0.25)
        self.assertGreater(plan.vector[sad_idx], 0.05)

    def test_light_context_applies_gentle_contextual_gnm_nudge(self):
        c_plain = EmotionController()
        c_smile = EmotionController()
        p_plain = c_plain.plan_speech("Let's look at the next part.", user_text="Sounds good.", user_cue=None, now=10.0)
        p_smile = c_smile.plan_speech("Let's look at the next part.", user_text="Sounds good.", user_cue="smiling", now=10.0)
        happy_idx = EMOTION_LABELS.index("happy")
        self.assertGreater(p_smile.vector[happy_idx], p_plain.vector[happy_idx])
        self.assertLess(p_smile.vector[happy_idx], 0.45)


class IdleMotionBankTests(unittest.TestCase):
    def test_forward_only_non_repeating_and_thinking_aware(self):
        bank = IdleMotionBank(seed=7)
        bank.add_clip(IdleClip("calm_a", "listening", [("a", i) for i in range(4)], None))
        bank.add_clip(IdleClip("warm_a", "listening", [("w", i) for i in range(4)], None))
        bank.add_clip(IdleClip("calm_b", "listening", [("b", i) for i in range(4)], None))
        bank.add_clip(IdleClip("thinking", "thinking", [("t", i) for i in range(4)], None))
        bank.queue_bridge(IdleClip("speech_return", "bridge", [("br", i) for i in range(3)], None))

        # First 3 slots play the return bridge strictly forward
        seq_bridge = [bank.frame_at(s, state="listening")[0] for s in range(3)]
        self.assertEqual(seq_bridge, [("br", 0), ("br", 1), ("br", 2)])

        # Next 12 slots play 3 listening clips, each strictly forward 0->1->2->3, never repeating consecutively
        clip_names = []
        for c in range(3):
            base = 3 + c * 4
            frames = [bank.frame_at(base + j, state="listening")[0] for j in range(4)]
            self.assertEqual([f[1] for f in frames], [0, 1, 2, 3])
            clip_names.append(frames[0][0])
        self.assertNotEqual(clip_names[0], clip_names[1])
        self.assertNotEqual(clip_names[1], clip_names[2])

        # Thinking state selects the attentive thinking clip at next boundary
        think_frames = [bank.frame_at(15 + j, state="thinking")[0] for j in range(4)]
        self.assertEqual(think_frames, [("t", 0), ("t", 1), ("t", 2), ("t", 3)])


class StreamingPrebufferAndPriorityTests(unittest.TestCase):
    def test_streaming_part0_becomes_ready_after_prebuffer_before_render_completes(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "ollama"}):
            co = Coordinator(directory)
            co.audio = AudioSystem()
            co.audio._out_stream = SimpleNamespace(active=True, time=0.0)
            co.state = "listening"
            ready_observed = threading.Event()
            release_tail = threading.Event()
            total_frames = 20

            def fake_synth(text, path):
                sf.write(path, np.full(total_frames * 960, 0.2, np.float32), 24000)
                return path, "fixture"

            def streaming_render(wav, *, limit, cancel, on_frames=None, on_track_ready=None, **kwargs):
                track = SimpleNamespace(at=lambda idx: {"idx": idx})
                if on_track_ready is not None:
                    on_track_ready(track)
                out = []
                for idx in range(0, limit, 2):
                    batch = [np.full((4, 4, 3), idx + k, dtype=np.uint8) for k in range(min(2, limit - idx))]
                    out.extend(batch)
                    if on_frames is not None:
                        on_frames(idx, batch)
                    if idx == 8:
                        # Pause mid-render to prove Coordinator already transitioned to ready/speaking!
                        if co.state == "ready":
                            ready_observed.set()
                        release_tail.wait(3.0)
                return out, 0.01, 0.05, track

            co.vis = SimpleNamespace(render_frames=streaming_render)
            with patch.object(co.chat, "sentences", return_value=iter(["Hello there, nice to see you."])), \
                 patch.object(co.A, "synthesize", side_effect=fake_synth):
                self.assertTrue(co.submit_turn("hi"))
                try:
                    self.assertTrue(ready_observed.wait(3.0), "Expected state=='ready' after 8-frame prebuffer")
                    co.start_playback()
                    self.assertEqual(co.state, "speaking")
                    self.assertGreaterEqual(len(co._turn.frames), 8)
                finally:
                    release_tail.set()
                co._turn_worker.join(timeout=3.0)
                self.assertEqual(len(co._turn.frames), total_frames)
            co.shutdown()

    def test_mind_status_cached_and_system2_yields_when_interaction_busy(self):
        class _DummyEngine:
            engine_id = "dummy:test"
            calls = 0

            def supports_vision(self):
                return False

            def warmup(self):
                pass

            def close(self):
                pass

            def stream_dialogue(self, *_a, **_kw):
                yield "Hello."

            def complete_json(self, *_a, **_kw):
                self.calls += 1
                return {
                    "reflection": "Reflected cleanly.",
                    "concepts": ["presence.calm"],
                    "commitment_action": "none",
                    "identity_action": "none",
                }

        busy = [True]
        eng = _DummyEngine()
        graph = MerkleMemeGraph(":memory:")
        mind = MerkleMindRuntime(
            graph=graph,
            engine=eng,
            async_cognition=True,
            is_interaction_busy=lambda: busy[0],
        )
        try:
            # Repeated status_summary() reads must not hit SQLite graph.stats()
            with patch.object(graph, "stats", side_effect=AssertionError("SQLite polled on GUI tick!")):
                s1 = mind.status_summary()
                s2 = mind.status_summary()
            self.assertEqual(s1, s2)

            mind.commit_turn("Hi", "Hello there.")
            time.sleep(0.55)
            self.assertEqual(eng.calls, 0, "System 2 must yield while live interaction is busy")

            busy[0] = False
            self.assertTrue(mind.flush_cognition(timeout=5.0))
            self.assertEqual(eng.calls, 1)
            self.assertIn("1/0ref", mind.status_summary())
        finally:
            mind.close()
            graph.close()


if __name__ == "__main__":
    unittest.main()
