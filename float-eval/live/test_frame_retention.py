"""Run with ff/bin/python -m unittest live.test_frame_retention from float-eval.

Regression coverage for the frame-retention fix in VisualEngine.render_frames
(efficiency-research/runs/HOST-MEMORY-FINDINGS.md). The per-request Tap class
closes over the request's frame dict, and a class always sits in a reference
cycle. If the dict is not emptied, each reply's frame copies stay in RAM until
Python's next full garbage collection. No GPU or model is needed: a fake agent
feeds frames through the real FrameDispatcher.
"""
import gc
import threading
import unittest
import weakref
from concurrent.futures import CancelledError

import numpy as np

from live.visual import VisualEngine


class _Model:
    _last_tails = "tails"


class _Agent:
    """Stands in for OptimizedInferenceAgent: binds the dispatcher and submits frames."""

    def __init__(self, n=12, batch=4, cancel_after=None, cancel=None, skip=None):
        self.n, self.batch, self.cancel_after, self.cancel, self.skip = n, batch, cancel_after, cancel, skip
        self.submitted = []

    def run_inference(self, *, dispatcher, **_):
        from fast_float.streaming.types import StreamMeta
        dispatcher.bind(StreamMeta(width=8, height=8, request_id="test", total_frames=self.n))
        for start in range(0, self.n, self.batch):
            if self.cancel_after is not None and start >= self.cancel_after:
                self.cancel.set()
            buf = np.stack([np.full((8, 8, 3), i % 256, np.uint8)
                            for i in range(start, min(start + self.batch, self.n)) if i != self.skip])
            self.submitted.append(buf)
            dispatcher.submit(buf, idx=start)


def _engine(agent):
    eng = object.__new__(VisualEngine)
    eng.agent, eng.model, eng.lock = agent, _Model(), threading.Lock()
    eng.vram_peak, eng.dropped = 0, 0
    eng._poll_vram = lambda: 0
    return eng


def _frame_arrays_in_garbage():
    """Bytes of ndarrays reachable only from unreachable (cyclic) garbage."""
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        gc.collect()
        held = 0
        for o in gc.garbage:
            if type(o).__name__ == "cell":
                try:
                    o = o.cell_contents
                except ValueError:
                    continue
            if isinstance(o, dict):
                held += sum(v.nbytes for v in o.values() if isinstance(v, np.ndarray))
        return held
    finally:
        gc.set_debug(0)
        gc.garbage.clear()


class FrameRetention(unittest.TestCase):
    def setUp(self):
        gc.collect()

    def test_frames_are_ordered_owned_copies(self):
        agent = _Agent()
        frames, first, wall, tails = _engine(agent).render_frames("a.wav", limit=12, cancel=threading.Event())
        self.assertEqual(len(frames), 12)
        self.assertEqual([int(f[0, 0, 0]) for f in frames], list(range(12)))
        self.assertEqual(tails, "tails")
        self.assertIsNotNone(first)
        for f in frames:
            self.assertTrue(f.flags.owndata)
            self.assertFalse(any(np.shares_memory(f, b) for b in agent.submitted))

    def test_frames_freed_without_garbage_collection(self):
        gc.disable()
        try:
            frames, *_ = _engine(_Agent()).render_frames("a.wav", limit=12, cancel=threading.Event())
            refs = [weakref.ref(f) for f in frames]
            del frames
            self.assertEqual(sum(r() is not None for r in refs), 0,
                             "frame copies outlived the caller's list (retained by the request's closure)")
        finally:
            gc.enable()

    def test_repeated_renders_leave_no_frames_in_cyclic_garbage(self):
        gc.disable()
        try:
            eng = _engine(_Agent())
            for _ in range(5):
                frames, *_ = eng.render_frames("a.wav", limit=12, cancel=threading.Event())
                del frames
            self.assertEqual(_frame_arrays_in_garbage(), 0)
        finally:
            gc.enable()

    def test_cancelled_render_leaves_no_frames_in_cyclic_garbage(self):
        cancel = threading.Event()
        gc.disable()
        try:
            with self.assertRaises(CancelledError):
                _engine(_Agent(cancel_after=8, cancel=cancel)).render_frames("a.wav", limit=12, cancel=cancel)
            self.assertEqual(_frame_arrays_in_garbage(), 0)
        finally:
            gc.enable()

    def test_failed_render_leaves_no_frames_in_cyclic_garbage(self):
        gc.disable()
        try:
            eng = _engine(_Agent(skip=5))
            with self.assertRaises(RuntimeError):
                eng.render_frames("a.wav", limit=12, cancel=threading.Event())
            self.assertEqual(eng.dropped, 1)
            self.assertEqual(_frame_arrays_in_garbage(), 0)
        finally:
            gc.enable()


if __name__ == "__main__":
    unittest.main()
