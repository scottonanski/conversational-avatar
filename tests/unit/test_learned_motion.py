"""Source, timing and motion tests for the trained controller."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import build_motion_cache as builder


class SourceTests(unittest.TestCase):
    def test_png_order_and_rejection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for n in range(145):
                (root / f"frame_{n}.png").touch()
            self.assertEqual(builder.ordered_pngs(root)[10].name, "frame_10.png")
            (root / "frame_01.png").touch()
            with self.assertRaises(ValueError):
                builder.ordered_pngs(root)
            (root / "frame_01.png").unlink()
            (root / "frame_99.png").unlink()
            with self.assertRaises(ValueError):
                builder.ordered_pngs(root)

    def test_builder_rejects_wrong_pixels_at_the_right_index(self):
        import io
        from unittest.mock import patch, MagicMock
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for n in range(1, 146):
                (root / f"frame_{n}.png").touch()
            decoder = MagicMock()
            frame = np.zeros((544, 544, 3), np.uint8)
            decoder.stdout = io.BytesIO(frame.tobytes() + (frame+1).tobytes())
            with patch.object(builder.subprocess, "Popen") as popen, \
                    patch.object(builder.cv2, "imread", return_value=frame):
                popen.return_value.__enter__.return_value = decoder
                with self.assertRaisesRegex(ValueError, "frame_2.png"):
                    builder.verified_frames(root / "clip.mp4", root)

    def test_anchor_rejects_parted_lips_even_with_zero_jaw(self):
        names = ["jawOpen", "browInnerUp", "mouthFunnel", "mouthPucker"]
        for name in ("eyeBlink", "eyeLookDown", "eyeLookUp", "eyeLookIn", "eyeLookOut",
                     "browOuterUp", "browDown", "mouthSmile", "mouthFrown"):
            names.extend([name + "Left", name + "Right"])
        scores = np.zeros((3, len(names)))
        scores[1, 0] = .01
        valid = np.array([True, True, False])
        self.assertEqual(builder.select_neutral_frame(
            valid, scores, names, np.zeros((3, 3)), np.array([11., .3, .1])), 1)
        with self.assertRaises(ValueError):
            builder.select_neutral_frame(valid, scores, names, np.zeros((3, 3)), np.ones(3)*3)


class DynamicsTests(unittest.TestCase):
    def test_forced_alignment_handles_repeats_and_reuses_live_features(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        import torchaudio
        from app.animation.learned_motion import word_times
        labels = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_labels()
        tokens = [0 if c == "-" else labels.index(c)+3 for c in "--A---|-B-E-E---"]
        features = torch.eye(32)[tokens][None]*12
        head = (torch.eye(32), torch.zeros(32))
        encoder = Mock(return_value=SimpleNamespace(last_hidden_state=features))
        audio = torch.zeros(1, 5120)
        self.assertEqual(word_times("A bee.", audio, encoder, head, features), {0: 2, 2: 10})
        encoder.assert_not_called()
        self.assertEqual(word_times("A bee.", audio, encoder, head, features[:, :5]), {0: 1, 2: 5})
        encoder.assert_called_once()
        self.assertEqual(word_times("A bee." * 10, audio, encoder, head, features), {})

    def test_all_frames_duplicate_weights_and_disconnected_edges(self):
        from scripts.train_motion import weights
        valid = np.ones((16,145), dtype=bool)
        valid[10, [59,62,65,67,70,*range(72,107)]] = False
        w, edge, labels = weights(valid)
        self.assertEqual(np.count_nonzero(w), 2320)
        self.assertTrue(np.all(w[[8,15]] == .5))
        self.assertEqual(w.sum(), 2175)
        self.assertEqual(labels.sum(), 2135)
        self.assertEqual(w[~valid].sum(), 40)
        self.assertTrue(np.all(labels[~valid] == 0))
        self.assertTrue(np.all(edge[:, 0] == 0))
        self.assertTrue(np.all(edge[:, 1:][valid[:,1:] != valid[:,:-1]] == 0))
        self.assertTrue(np.all(edge[10, 73:107] == 1))

    def test_untracked_visual_motion_matters_but_missing_labels_do_not(self):
        from scripts.train_motion import fit
        rng = np.random.default_rng(33)
        names = ["mouthPucker", "mouthFunnel", "browInnerUp"] + [
            x+s for x in ("browDown", "eyeLookDown", "eyeLookUp") for s in ("Left", "Right")]
        valid = np.ones((16,145), dtype=bool)
        valid[10, 60:100] = False
        data = dict(valid=valid, delta_alpha=rng.normal(size=(16,145,20)),
                    geometry=rng.normal(size=(16,145,5)), score_names=names,
                    scores=rng.normal(size=(16,145,len(names))), neutral_indices=np.zeros(16, int),
                    euler_deg=rng.normal(size=(16,145,3)), blink_avg=rng.normal(size=(16,145)))
        a = fit(data, (5, 11, 14))
        data["geometry"][~valid] = np.nan
        data["scores"][~valid] = np.nan
        data["delta_alpha"][[5,11,14]] *= 100
        b = fit(data, (5,11,14))
        np.testing.assert_array_equal(a["dynamics"], b["dynamics"])
        np.testing.assert_array_equal(a["readout"], b["readout"])
        data["delta_alpha"][10, 70] += 5.
        c = fit(data, (5,11,14))
        self.assertFalse(np.allclose(a["dynamics"], c["dynamics"]))
        np.testing.assert_array_equal(a["readout"], c["readout"])

    def test_rare_cues_are_explicit_and_negation_is_respected(self):
        from app.animation.learned_motion import beats
        self.assertFalse(beats("Please push the blue button.", "calm"))
        self.assertFalse(beats("I was not terrified.", "calm"))
        self.assertFalse(beats("This isn't funny.", "empathetic"))
        self.assertEqual(beats("I froze in fear.", "concerned"), [(2, "tension")])
        self.assertEqual(beats("I had to push hard.", "calm"), [(9, "effort")])


class FittedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.animation.recorded_motion import DEFAULT_CACHE_REL, load_performance
        from app.config import ROOT
        path = ROOT / DEFAULT_CACHE_REL
        if not path.is_file():
            raise unittest.SkipTest("Local learned cache has not been built")
        cls.lib = load_performance(path)

    def test_training_and_runtime_routes_cover_all_takes(self):
        m = self.lib
        self.assertEqual(m.enabled, set(range(len(m.meta["clips"]))))
        self.assertTrue(np.all(m.fit_weight > 0))
        self.assertEqual(set(m.sources), {6, 8, 11, 12, 15})
        self.assertEqual({s.clip_id for s in m.segments if s.mood == "listening"}, {3, 5})
        self.assertEqual({s.clip_id for s in m.segments if s.mood == "thinking"}, {0, 1, 4, 9, 10, 14} | set(m.rotations))
        for spec in m.segments:
            y = m.evaluate_idle_trajectory_512(spec, hub_anchor_512=m.portrait_r_s)
            np.testing.assert_allclose(y[0], m.portrait_r_s)
            np.testing.assert_allclose(y[-1], m.portrait_r_s)
            self.assertLess(np.linalg.norm(np.diff(y, axis=0), axis=1).max(), 2.5)
        self.assertGreater(m.g[2,22,0], 10)
        self.assertTrue(all(c["lip_gap_px"] <= .5 for c in m.meta["clips"]))
        self.assertLess(m.meta["validation"]["next_code_rmse"], m.meta["validation"]["constant_velocity_rmse"])

    def test_expression_is_local_in_time_and_rare_cues_never_drive_jaw(self):
        from unittest.mock import patch
        m = self.lib
        for word, expected in [("lovely", 2), ("funny", 2), ("sorry", 2), ("push hard", 7), ("terrified", 13)]:
            m.trace = []
            speech = m.speech("hello " + word, "calm", .45, 256)
            with patch("app.animation.performance.word_times", return_value={6:218}):
                speech.align(None, None, True)
            self.assertEqual(m.trace[0]["clip"], expected)
            self.assertGreater(np.linalg.norm(speech.accents[218]), .5)
            self.assertLess(np.abs(speech.accents[:190]).max(), 1e-5)
            axes = 5 if expected != 2 else 1
            np.testing.assert_allclose(speech.accents @ m.readout[:, :axes], 0., atol=1e-5)
            m.trace = None

    def test_pronunciation_matching_isolated_before_smoothing(self):
        import torch
        from unittest.mock import patch
        m = self.lib
        speech = m.speech("the map", "calm", .45, 145)
        raw = torch.from_numpy(m.portrait_r_s + m.delta_alpha[6] @ m.direction_Q.T)
        # Inspect the articulation prior independently from temporal easing.
        with patch.object(speech, "ease", side_effect=lambda path, shape: path):
            out = torch.cat([speech(raw[None, i:i+50], i)[0] for i in range(0,145,50)])
        change = (out-raw).numpy() @ m.direction_Q
        closed = (m.delta_alpha[6] @ m.readout[:, 0]) < 2.
        np.testing.assert_allclose(change[closed], 0., atol=1.e-6)
        self.assertGreater(np.linalg.norm(change), .01)
        self.assertLess(np.abs(change @ m.readout[:, 0]).max(), .601)
        np.testing.assert_allclose(change @ m.readout[:, 5:], 0., atol=2e-5)

    def test_rapid_closures_ease_before_contact_and_do_not_delay_speech(self):
        m = self.lib
        speech = m.speech("blue map", "calm", .45, 12)
        gap = np.array([0., 0., 6., 16., 23., 22., 20., 4., .5, 0., 0., 0.])
        path = gap[:, None]*m.close_axis
        shape = path @ m.readout[:, :5]
        result = speech.ease(path, shape) @ m.readout[:, 0]
        np.testing.assert_allclose(result[gap <= 2], gap[gap <= 2], atol=1.e-5)
        self.assertLess(np.max(-np.diff(result)), np.max(-np.diff(gap))*.75)
        self.assertGreater(result.max(), 18.)
        self.assertLessEqual(abs(int(result.argmax()) - int(gap.argmax())), 1)

    def test_easing_continues_from_previous_emitted_speech(self):
        import torch
        m = self.lib
        s = m.speech("blue map", "calm", .45, 51)
        sample = torch.from_numpy(m.portrait_r_s + m.delta_alpha[6] @ m.direction_Q.T)[None]
        a = s(sample[:, :50], 0)
        np.testing.assert_allclose(s.tail, (a[0, -2:].numpy()-m.portrait_r_s) @ m.direction_Q, atol=1.e-5)
        b = s(sample[:, 50:51], 50)
        self.assertEqual(b.shape, (1, 1, 512))
        self.assertTrue(torch.isfinite(b).all())

    def test_grin_uses_a_closed_smile_through_contacts(self):
        from unittest.mock import patch
        m = self.lib
        speech = m.speech("funny", "amused", .45, 60)
        with patch("app.animation.performance.word_times", return_value={0: 30}):
            speech.align(None, None, True)
        slots = np.arange(60)
        gap = np.full((60, 1), 12.)
        def composed():
            shape = np.column_stack([gap, np.zeros((60, 4))])
            return speech._compose(slots, shape, np.zeros((60, 20)), np.zeros((60, 20)))[0]
        opened = composed()
        gap[29:32] = [[0.], [2.], [3.]]
        held = composed()
        self.assertTrue(np.all((held[29:32] @ m.readout[:, 0]) < 0))
        self.assertGreater(np.linalg.norm(held[30]), 1.)
        self.assertGreater(np.linalg.norm(held[30]-opened[30]), 1.)
        self.assertGreater((held[30] @ m.readout[:, 2]), 2.)

    def test_both_speech_paths_use_refinement_only_when_enabled(self):
        from unittest.mock import patch
        from app.main import Coordinator
        co = Coordinator.__new__(Coordinator)
        co._recorded_motion = self.lib
        cfg = {"animation": {"recorded_motion": True, "recorded_motion_speech": True}}
        with patch("app.main.settings", return_value=cfg):
            first = co._speech_motion(90, "hello", None, "calm")
            later = co._speech_motion(90, "hello", None, "calm", first=False)
            self.assertIn("entry_mouth_projector", first)
            self.assertNotIn("entry_mouth_projector", later)
            self.assertIsNot(first["motion_refiner"], later["motion_refiner"])
            cfg["animation"]["recorded_motion_speech_weight"] = 0.
            self.assertEqual(co._speech_motion(90, "hello", None, "calm"), {})
            cfg["animation"]["recorded_motion_speech_weight"] = .45
            cfg["animation"]["recorded_motion_speech"] = False
            self.assertEqual(co._speech_motion(90, "hello", None, "calm"), {})

    def test_recovery_depends_on_displayed_velocity(self):
        import torch
        m = self.lib
        hub = m.portrait_r_s
        a = torch.from_numpy(hub + m.delta_alpha[3, 23:25] @ m.direction_Q.T)
        b = a.clone()
        b[0] = b[1]
        y = m.recovery({"seam": a[None]}, hub, 18)
        z = m.recovery({"seam": b[None]}, hub, 18)
        self.assertFalse(np.allclose(y[0], z[0]))
        self.assertLess(np.linalg.norm(y[-1]-hub), .25)
