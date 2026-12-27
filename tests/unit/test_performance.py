"""Training and runtime contracts for the all-frame performance model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


class TrajectoryTests(unittest.TestCase):
    def test_easing_preserves_constant_speed_and_pinned_end(self):
        from app.animation.learned_motion import ease_motion
        series = np.arange(24, dtype=float)[:, None] * np.array([[1., .5]])
        filtered = ease_motion(series[2:], 1.15, series[:2], pin_end=True)
        np.testing.assert_allclose(filtered, series[2:], atol=1.e-5)
        samples = series.copy()
        samples[9] += 10.
        filtered = ease_motion(samples, 1.15, pin_end=True)
        np.testing.assert_array_equal(filtered[-1], samples[-1])
        self.assertLess(np.max(np.abs(np.diff(filtered, n=2, axis=0))),
                        np.max(np.abs(np.diff(samples, n=2, axis=0))))
        np.testing.assert_array_equal(ease_motion(samples[:1], 1.), samples[:1])

    def test_landmark_regression_removes_pose_preserves_nonrigid_signal(self):
        from scripts.train_performance import landmarks
        raw = np.random.default_rng(78).uniform(.2, .6, (1, 1, 478, 3))
        points = np.repeat(raw, 4, axis=1)
        points[:, 1:3] = raw @ np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]])*1.11 + .1
        points[:, 2, 13, 1] += .02
        points[:, 3] = np.nan
        a, b = landmarks(points, np.array([0]), np.array([[True, True, True, False]]))
        self.assertGreater(np.linalg.norm(a[0, 1]), 10.)
        np.testing.assert_allclose(b[0, 1], 0., atol=1.e-8)
        self.assertGreater(np.linalg.norm(b[0, 2]), 4.)
        self.assertTrue(np.all(a[0, 3] == 0) and np.all(b[0, 3] == 0))


class PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.animation.recorded_motion import load_performance
        from app.config import ROOT
        path = ROOT / ".app-data/recorded_motion/performance_v2.npz"
        if not path.is_file():
            raise unittest.SkipTest("Local performance model has not been built")
        cls.lib = load_performance(path)
        if cls.lib is None:
            raise AssertionError("Installed KATE performance could not be loaded")

    def test_wrong_portrait_or_renderer_disables_model(self):
        from app.animation.recorded_motion import load_performance
        with TemporaryDirectory() as temp:
            other = Path(temp) / "other"
            other.write_bytes(b"different identity or weights")
            for key in ("portrait_path", "checkpoint_path"):
                with self.subTest(changed=key), self.assertLogs("her", level="WARNING"):
                    self.assertIsNone(load_performance(self.lib.cache_path, **{key: other}))

    def test_profile_views_train_but_never_drive_a_turn(self):
        m = self.lib
        self.assertEqual(m.enabled, set(range(len(m.meta["clips"]))))
        self.assertEqual(np.count_nonzero(m.fit_weight), m.meta["total_frames"])
        self.assertEqual(m.fit_weight[~m.valid].sum(), m.meta["total_missing"])
        self.assertTrue(all(m.fit_weight[i].sum() == 145 for i in m.rotations))
        self.assertEqual(len(m.rotations), sum(c.get("role") == "rotation" for c in m.meta["clips"]))
        self.assertLessEqual(abs(m.pose[m.safe, 1]).max(), 9.5)
        self.assertTrue(np.all(m.dense[~m.valid] == 0))
        self.assertEqual(m.meta["dense_validation"]["withheld"], [5, 11, 14])
        self.assertLess(m.meta["dense_validation"]["rmse"], m.meta["dense_validation"]["neutral_rmse"])
        self.assertLess(m.meta["validation"]["next_code_rmse"], m.meta["validation"]["constant_velocity_rmse"])

    def test_installed_fit_covers_the_extracted_inventory(self):
        import json
        from app.config import ROOT
        from app.animation.recorded_motion import file_sha256
        corpus = ROOT / ".app-data/kate-training-v2"
        if not corpus.exists():
            self.skipTest("Local sources have not been extracted")
        sources = json.loads((corpus/"sources.json").read_text())
        m = self.lib
        self.assertEqual(m.meta["corpus_sha256"], file_sha256(corpus/"manifest.csv"))
        self.assertEqual(m.enabled, {item["id"] for item in sources})
        self.assertEqual(m.fit_weight.size, sum(item["frames"] for item in sources))
        for src in sources:
            clip = m.meta["clips"][src["id"]]
            self.assertEqual(clip["sha256"], src["sha256"])
            self.assertEqual(clip["frames_processed"], src["frames"])
            self.assertEqual(int(m.valid[src["id"]].sum()), src["tracked"])

    def test_gestures_ignore_unreliable_poses_and_rejoin_the_hub(self):
        m = self.lib
        saved = m.observed.copy()
        try:
            for spec in m.idle_segment_specs():
                frames = m.evaluate_idle_trajectory_512(spec, hub_anchor_512=m.portrait_r_s)
                m.observed[~m.safe] = 1.e6
                again = m.evaluate_idle_trajectory_512(spec, hub_anchor_512=m.portrait_r_s)
                m.observed[:] = saved
                np.testing.assert_allclose(frames, again)
                np.testing.assert_allclose(frames[0], m.portrait_r_s)
                np.testing.assert_allclose(frames[-1], m.portrait_r_s)
        finally:
            m.observed[:] = saved

    def test_rare_cues_dont_drive_jaw_or_head(self):
        for word in ("push hard", "froze in fear"):
            s = self.lib.speech(word, "calm", .45, 55)
            with patch("app.animation.performance.word_times", return_value={0: 30}):
                s.align(None, None, True)
            self.assertGreater(np.linalg.norm(s.accents[30]), 1.)
            np.testing.assert_allclose(s.accents @ self.lib.readout[:, :8], 0., atol=1.e-5)

    def test_speech_turns_keep_nods_and_articulation(self):
        m = self.lib
        codes = m.delta_alpha[[1, 10]].reshape(-1, 20)
        correction = m.turn_correction(codes)
        yaw = m.rest_yaw + (codes + correction) @ m.readout[:, 6]
        self.assertLessEqual(np.max(np.abs(yaw)), m.yaw_limit + 1.e-4)
        np.testing.assert_allclose(correction @ np.delete(m.readout, 6, axis=1), 0., atol=1.e-4)
        self.assertGreater(np.max(abs(correction)), .5)

    def test_held_expression_and_spoken_negation(self):
        m = self.lib
        for text, intent in [("That isn't funny.", "amused"), ("I'm not worried.", "concerned")]:
            self.assertFalse(m.speech(text, intent, .45, 90).cues)
            self.assertEqual(m.recovery_intent(intent, text), "neutral")
        s = m.speech("I like that.", "amused", .45, 44)
        self.assertEqual(s.cues, [(7, "grin")])
        with patch("app.animation.performance.word_times", return_value={7: 33}):
            s.align(None, None, True)
        self.assertGreater(np.linalg.norm(s.accents[-1]), 1.)
        np.testing.assert_allclose(m.close_axis @ m.readout[:, 5:], 0., atol=1.e-5)

    def test_interruption_does_not_play_the_grin(self):
        import torch
        m = self.lib
        hub = m.portrait_r_s
        state = {"seam": torch.tensor(np.tile(hub, (1, 2, 1)))}
        idle = m.recovery(state, hub, 18)
        np.testing.assert_allclose(idle, np.tile(hub, (18, 1)))
        grin = m.recovery(state, hub, m.recovery_frames("amused"), intent="amused")
        self.assertGreater(np.linalg.norm(grin-hub, axis=1).max(), 5.)
        np.testing.assert_allclose(grin[-1], hub)
