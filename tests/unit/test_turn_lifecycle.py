"""Run with .venv/bin/python -m unittest tests.unit.test_turn_lifecycle from the Kate app directory."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.main import Coordinator
from app.audio.audio import AudioSystem


class TurnLifecycle(unittest.TestCase):
    def setUp(self):
        backend = patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"})
        backend.start()
        self.addCleanup(backend.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.co = Coordinator(self.tmp.name)
        self.addCleanup(self.co.shutdown)
        self.co.audio = AudioSystem()
        self.co.audio._out_stream = SimpleNamespace(active=True, time=0.0)
        self.co.state = "listening"

    def test_playback_uses_turn_wav_and_finishes_fractional_frame(self):
        path = Path(self.tmp.name)
        wav = path / "utt_100.wav"
        sf.write(wav, np.full(24240, 0.25, np.float32), 24000)
        sf.write(path / "utt_101.wav", np.full(24240, 0.75, np.float32), 24000)
        self.co.vis = SimpleNamespace(render_frames=lambda *a, **kw: (list(range(26)), 0.05, 0.1, None))
        with patch.object(self.co.A, "synthesize", return_value=(wav, "fixture")):
            result = self.co.turn_text("hello")
        self.assertEqual(result["frames"], 26)
        self.co.start_playback()
        data, got = self.co.audio._drain(24240)
        self.assertEqual(got, 24240)
        self.assertTrue(np.all(data == 0.25))
        self.co.current_frame()
        self.assertEqual(self.co.state, "listening")

    def test_long_pmm_reply_plays_once_in_order_over_the_pending_audio_limit(self):
        self.co.chat.backend = "pmm"
        sentence = "Here is a longer sentence that tests the managed dialogue playback."
        reply = " ".join([sentence] * 10)
        segments = []
        segment_samples = 4 * self.co.A.TTS_SR

        def synthesize(segment, path):
            segments.append(segment)
            sf.write(path, np.full(segment_samples, len(segments) / 16, np.float32), self.co.A.TTS_SR)
            return path, "fixture"

        track = SimpleNamespace(at=lambda index: index)
        self.co.vis = SimpleNamespace(
            render_frames=lambda *args, limit, **kwargs: (list(range(limit)), 0, 0, track),
        )
        with patch.object(self.co.chat, "generate", return_value=reply) as generate, \
             patch.object(self.co.A, "synthesize", side_effect=synthesize):
            self.assertNotIn("error", self.co.turn_text("tell me more"))

        generate.assert_called_once_with("tell me more")
        self.assertGreater(len(reply), self.co.A.MAX_TTS_CHARACTERS)
        self.assertEqual(segments, [sentence] * 10)
        self.assertIn(("PMM recorded", reply), self.co.transcript)
        self.assertNotIn(("sys", "PMM playback completed."), self.co.transcript)
        self.co.start_playback()
        self.assertLess(self.co._turn.queued_parts, len(segments))
        for index in range(len(segments)):
            data, got = self.co.audio._drain(segment_samples)
            self.assertEqual(got, segment_samples)
            self.assertTrue(np.all(data == (index + 1) / 16))
            self.co.current_frame()
        self.assertEqual(self.co.state, "listening")
        self.assertIn(("sys", "PMM playback completed."), self.co.transcript)

    def test_partial_pcm_is_invalidated(self):
        audio = self.co.audio
        audio.play_array(np.ones(8, np.float32), 24000)
        audio._drain(3)
        audio.stop_output()
        _, got = audio._drain(8)
        self.assertEqual(got, 0)

    def test_busy_turn_rejects_mic_and_cancelled_producer_cannot_publish(self):
        entered, release = threading.Event(), threading.Event()

        def read_reply(text):
            entered.set()
            release.wait(3)
            return "late response"

        with patch.object(self.co.chat, "generate", side_effect=read_reply), \
             patch.object(self.co.A, "synthesize") as synth:
            try:
                self.assertTrue(self.co.submit_turn("hello"))
                self.assertTrue(entered.wait(2))
                self.assertFalse(self.co.submit_turn())
                self.co.cancel_turn()
            finally:
                release.set()
            self.assertTrue(self.co.shutdown())
            synth.assert_not_called()
        self.assertNotIn(("her", "late response"), self.co.transcript)

    def test_partial_render_is_rejected_and_next_turn_can_run(self):
        wav = Path(self.tmp.name) / "speech.wav"
        sf.write(wav, np.full(9600, 0.25, np.float32), 24000)
        self.co.vis = SimpleNamespace(render_frames=lambda *a, **kw: ([0], 0.05, 0.1, None))
        with patch.object(self.co.A, "synthesize", return_value=(wav, "fixture")):
            self.assertIn("error", self.co.turn_text("first"))
            self.assertEqual(self.co.state, "listening")
            self.co.vis.render_frames = lambda *a, **kw: (list(range(10)), 0.05, 0.1, None)
            self.assertEqual(self.co.turn_text("second")["frames"], 10)

    def test_pcm_clock_ignores_other_requests_and_idle_silence(self):
        audio = self.co.audio
        speech = audio.play_array(np.ones(8, np.float32), 24000)
        audio._drain(16)
        audio.play_array(np.ones(16, np.float32), 24000)
        audio._drain(16)
        audio._drain(16)
        self.assertEqual(speech.consumed, 8)
        self.assertTrue(speech.completed)
        self.assertEqual(audio.underruns, 0)


    def test_close_waits_for_boot_and_does_not_open_renderer_after_shutdown(self):
        entered, release = threading.Event(), threading.Event()

        def open_audio():
            entered.set()
            release.wait(3)

        with patch.object(self.co, "ensure_audio", side_effect=open_audio), \
             patch.object(self.co, "ensure_visual") as visual:
            self.co.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(self.co.shutdown(timeout=0))
            finally:
                release.set()
            self.assertTrue(self.co.shutdown())
            visual.assert_not_called()

    def test_close_waits_for_capture_and_render_without_publishing(self):
        for stage in ("capture", "render"):
            with self.subTest(stage=stage):
                co = Coordinator(self.tmp.name)
                self.addCleanup(co.shutdown)
                co.state = "listening"
                entered, release = threading.Event(), threading.Event()
                wav = Path(self.tmp.name) / "fixture.wav"
                sf.write(wav, np.full(9600, 0.25, np.float32), 24000)

                def block(*args, **kwargs):
                    entered.set()
                    release.wait(3)
                    if stage == "capture":
                        return "late transcript", "fixture"
                    return list(range(10)), 0.05, 0.1, object()

                co.vis = SimpleNamespace(render_frames=block, carry=None)
                capture = block if stage == "capture" else None
                with patch.object(co.A, "transcribe", side_effect=capture) as stt, \
                     patch.object(co.A, "record_seconds"), \
                     patch.object(co.A, "synthesize", return_value=(wav, "fixture")) as synth:
                    try:
                        self.assertTrue(co.submit_turn(None if capture else "text"))
                        self.assertTrue(entered.wait(2))
                        self.assertFalse(co.shutdown(timeout=0))
                    finally:
                        release.set()
                    self.assertTrue(co.shutdown())
                    self.assertIsNone(co._turn)
                    self.assertIsNone(co.vis)
                    self.assertFalse(co._turn_worker.is_alive())
                    self.assertFalse(list(Path(self.tmp.name).glob("turn_*")))
                    if capture:
                        stt.assert_called_once()
                        synth.assert_not_called()

    def test_repeat_turns_keep_history_frames_and_workers_bounded(self):
        def synthesize(text, path):
            sf.write(path, np.full(9600, 0.25, np.float32), 24000)
            return path, "fixture"

        self.co.vis = SimpleNamespace(render_frames=lambda *a, **kw: (list(range(10)), 0, 0, None))
        with patch.object(self.co.A, "synthesize", side_effect=synthesize):
            for _ in range(40):
                self.assertTrue(self.co.submit_turn("repeat"))
                self.co._turn_worker.join(2)
                self.assertFalse(self.co._turn_worker.is_alive())
                self.assertEqual(self.co.state, "ready")
                self.co.start_playback()
                self.co.start_playback()
                self.assertEqual(self.co.audio._drain(9600)[1], 9600)
                self.co.current_frame()
                self.assertEqual(self.co.state, "listening")
                self.assertIsNone(self.co._turn)
                self.assertIsNone(self.co.audio._output)
                self.assertFalse(list(Path(self.tmp.name).glob("turn_*")))
        self.assertEqual(self.co.audio.frames_played, 40 * 9600)
        self.assertLessEqual(len(self.co.chat.history), 21)

    def test_close_during_playback_drops_remaining_audio_and_marks_interruption(self):
        wav = Path(self.tmp.name) / "speech.wav"
        sf.write(wav, np.full(9600, 0.25, np.float32), 24000)
        self.co.vis = SimpleNamespace(render_frames=lambda *a, **kw: (list(range(10)), 0, 0, None))
        with patch.object(self.co.A, "synthesize", return_value=(wav, "fixture")):
            self.assertNotIn("error", self.co.turn_text("interrupt"))
        self.co.start_playback()
        request = self.co._turn.player.request
        self.co.audio._drain(128)
        self.assertTrue(self.co.shutdown())
        self.assertTrue(request.cancelled)
        self.assertEqual(self.co.audio._drain(1024)[1], 0)
        self.assertEqual(self.co.chat.history[-1]["content"], "[response interrupted]")


class RenderLifecycle(unittest.TestCase):
    def test_dispatcher_closes_on_exception_and_renderer_accepts_next_request(self):
        from app.animation.visual import VisualEngine

        engine = VisualEngine.__new__(VisualEngine)
        engine.lock = threading.Lock()
        engine.model = SimpleNamespace(_last_tails=object())
        engine.vram_peak = 0
        engine.dropped = 0
        closed = []

        class Dispatcher:
            def shutdown(self, timeout):
                closed.append(self)

        def render_with_failure(**kwargs):
            kwargs["dispatcher"].dispatch(0, [np.zeros((2, 2, 3))], 0)
            raise RuntimeError("decoder failed")

        engine.agent = SimpleNamespace(run_inference=render_with_failure)
        with patch("fast_float.streaming.dispatcher.FrameDispatcher", Dispatcher), \
             patch.object(engine, "_poll_vram", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "decoder failed"):
                engine.render_frames("unused.wav", limit=1, cancel=threading.Event())
            self.assertFalse(engine.lock.locked())
            self.assertEqual(len(closed), 1)
            engine.agent.run_inference = lambda **kw: kw["dispatcher"].dispatch(
                0, [np.ones((2, 2, 3))], 0)
            frames, _, _, tails = engine.render_frames(
                "unused.wav", limit=1, cancel=threading.Event())
            self.assertEqual(len(closed), 2)
            self.assertTrue(np.all(frames[0] == 1))
            self.assertIs(tails, engine.model._last_tails)
            self.assertIsNone(engine.model._motion_chunks)
