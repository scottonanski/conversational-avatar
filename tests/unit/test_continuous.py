"""Regressions for the presentation clock, motion recovery and hands-free admission."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import os
import threading
import time

import numpy as np
import soundfile as sf

from app import main as app
from app.audio import audio
from app.animation.visual import MotionTrack
from app.audio.voice import VoiceActivity


class ContinuousPresentation(TestCase):
    def test_dac_position_advances_between_callbacks_and_holds_in_a_gap(self):
        system = audio.AudioSystem()
        rate = system.out_sr
        request = system.play_array(np.ones(rate, np.float32), rate)
        block = np.empty(rate // 4, np.float32)
        system._fill(block, 1.0)
        system._fill(block, 1.4)
        self.assertEqual(request.position(.99, rate), 0)
        self.assertAlmostEqual(request.position(1.12, rate), .12)
        self.assertEqual(request.position(1.35, rate), .25)
        self.assertAlmostEqual(request.position(1.44, rate), .29)
        self.assertEqual(request.position(1.9, rate), .50)

    def test_cancel_recovers_last_painted_motion_instead_of_selected_or_final_motion(self):
        import torch

        # Slots 0–3 follow two pre-request context samples.
        motion = torch.arange(6).reshape(1, 6, 1)
        track = MotionTrack([(0, 2, motion, motion + 100)])
        with TemporaryDirectory() as directory:
            co = app.Coordinator(directory)
            co._turn = turn = app.Turn(TemporaryDirectory(dir=directory))
            co.state = "speaking"
            co.vis = SimpleNamespace()
            turn.frames = [object() for _ in range(4)]
            co.mark_painted((turn.frames[1], track, 1))
            co._candidate = (turn.frames[2], track, 2)
            co.cancel_turn()
            frame, mode, _ = co.current_frame()
            self.assertIs(frame, turn.frames[1])
            self.assertEqual(mode, "listening")
            carry = co._painted_carry()
            self.assertEqual(carry["prev_x"].flatten().tolist(), [2, 3])
            self.assertEqual(carry["prev_wa"].flatten().tolist(), [102, 103])
            self.assertEqual(carry["seam"].flatten().tolist(), [2, 3])
            turn.files.cleanup()

    def test_idle_batches_keep_the_session_slot_grid(self):
        with TemporaryDirectory() as directory:
            co = app.Coordinator(directory)
            co.state = "listening"
            co._sil_seq = list(range(25))
            co._idle_next = (list(range(25, 50)), None)
            co._idle_slot = 100
            with patch.object(co, "_session_slot", side_effect=[124, 125, 126]):
                self.assertEqual([co.current_frame()[0] for _ in range(3)], [24, 25, 26])


class HandsFree(TestCase):
    def test_pending_word_at_endpoint_gets_one_onset_window(self):
        # The classifier can lag the sound by a block. Steady background
        # sound should still end the utterance at the normal boundary.
        detector = VoiceActivity.__new__(VoiceActivity)

        def feed(probability, level, count=1):
            detector.session = SimpleNamespace(
                run=lambda *_: (np.array([probability]), detector._h, detector._c))
            return detector.feed(np.full(count * detector.samples, level, np.float32))

        for ending in ("quiet", "word", "noise"):
            with self.subTest(ending=ending):
                detector.reset()
                self.assertIsNone(feed(.9, .05, 8))
                self.assertIsNone(feed(.1, .001, detector.end_blocks-1))
                if ending == "quiet":
                    self.assertIsNotNone(feed(.1, .001))
                else:
                    self.assertIsNone(feed(.1, .015))
                    if ending == "noise":
                        self.assertIsNotNone(feed(.1, .015, detector.onset_grace))
                    else:
                        self.assertIsNone(feed(.9, .04, 8))
                        result = feed(.1, .001, detector.end_blocks)
                        self.assertEqual(len(result), (16+detector.end_blocks+3)*detector.samples)
                self.assertFalse(detector.provisional)

    def test_audio_gate_covers_dac_drain_even_when_last_callback_was_submitted(self):
        system = audio.AudioSystem()
        system._out_stream = SimpleNamespace(active=True, time=1.0)
        rate = system.out_sr
        system.play_array(np.ones(rate // 4, np.float32), rate)
        self.assertTrue(system.output_blocks_capture())
        system._fill(np.empty(rate // 4, np.float32), 1.1)
        system._out_stream.time = 1.5
        self.assertTrue(system.output_blocks_capture())
        system._out_stream.time = 1.7
        self.assertFalse(system.output_blocks_capture())

    def test_capture_cursor_reports_overrun(self):
        system = audio.AudioSystem(in_sr=10, in_seconds=1)
        for i in range(3):
            system._capture(np.full(5, i, np.float32))
        end, samples, overrun = system.capture_since(0)
        self.assertEqual(end, 15)
        self.assertTrue(overrun)
        np.testing.assert_array_equal(samples, [1] * 5 + [2] * 5)
        _, tail, overrun = system.capture_since(12)
        self.assertFalse(overrun)
        np.testing.assert_array_equal(tail, [2] * 3)

    @skipUnless((app.BASE / "models/whistle/whistle.cact").is_file() and
                (app.BASE / "third_party/audio.cpp/audiocpp_server").is_file(),
                "run setup.sh to install the local speech engines")
    @patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"})
    def test_live_ring_vad_finalizes_once_and_transcribes_after_playback_guard(self):
        from scipy.signal import resample_poly

        fixture = Path(app.BASE) / "runs_state" / "window_probe" / "kokoro.wav"
        if fixture.is_file():
            pcm, rate = sf.read(fixture, dtype="float32")
        else:
            with TemporaryDirectory() as directory:
                generated, detail = audio.synthesize(
                    "Please bring the bright blue paper. Then take a breath.",
                    Path(directory) / "fixture.wav")
                self.assertIsNotNone(generated, detail)
                pcm, rate = sf.read(generated, dtype="float32")
        self.assertEqual(rate, 24000)
        pcm = resample_poly(pcm, 2, 3).astype(np.float32)
        silence = np.zeros(16000, np.float32)
        ready = threading.Event()
        transcriptions = []

        def create_detector():
            detector = VoiceActivity()
            ready.set()
            return detector

        def transcribe(path):
            transcriptions.append(path)
            original_pcm, sr = sf.read(path)
            self.assertEqual(sr, 16000)
            self.assertGreater(len(original_pcm), 16000)
            return original_transcribe(path)

        with TemporaryDirectory() as directory:
            co = app.Coordinator(directory)
            co.state = "listening"
            co.audio = audio.AudioSystem()
            # Hold the turn in the existing chat stage, after actual transcription.
            received = threading.Event()
            co.chat.generate = lambda text: (received.set(), "fixture reply")[1]
            original_transcribe = co.A.transcribe
            with patch("app.audio.voice.VoiceActivity", side_effect=create_detector), \
                 patch.object(co.A, "transcribe", side_effect=transcribe), \
                 patch.object(co.A, "synthesize", return_value=(None, "fixture finished after STT")):
                co._voice_worker = threading.Thread(target=co._listen_for_voice)
                co._voice_worker.start()
                try:
                    self.assertTrue(ready.wait(5))
                    co.audio.play_array(np.ones(24000, np.float32), 24000)
                    co.audio._capture(np.concatenate([pcm, silence]))
                    self.assertFalse(received.wait(.2))
                    self.assertIsNone(co._turn)
                    self.assertFalse(co.voice_provisional)
                    co.audio.stop_output()
                    time.sleep(.1)
                    seen_provisional = False
                    for block in np.array_split(np.concatenate([silence, pcm, silence]), 24):
                        co.audio._capture(block)
                        time.sleep(.04)
                        seen_provisional |= co.voice_provisional
                    self.assertTrue(seen_provisional)
                    self.assertTrue(received.wait(15))
                    self.assertEqual(len(transcriptions), 1)
                    heard = next(text.lower() for who, text in co.transcript if who == "you")
                    self.assertIn("bright blue paper", heard)
                finally:
                    self.assertTrue(co.shutdown())
