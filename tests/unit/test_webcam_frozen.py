"""Regression tests proving a frozen webcam never emits stale perception or rewrites old snapshots."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest

import numpy as np

from app.vision.gnm_watcher import GNMWatcher
from app.vision import gnm_worker


class _FakeAnalyzer:
    def __init__(self) -> None:
        self.calls = 0

    def process(self, rgb: np.ndarray, now: float | None = None) -> dict:
        self.calls += 1
        return {
            "present": True,
            "cue": "attentive",
            "smile": 0.0,
            "brow_raise": 0.0,
            "brow_furrow": 0.0,
            "mouth_open": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "nod": False,
            "shake": False,
            "ms": 1.0,
        }


class _StallingCamera:
    """Delivers `good_frames` distinct frames, then stalls returning (False, None)."""

    def __init__(self, good_frames: int = 1) -> None:
        self.good_frames = good_frames
        self.reads = 0
        self.released = False

    def read(self):
        self.reads += 1
        if self.reads <= self.good_frames:
            frame = np.full((64, 64, 3), (self.reads * 37) % 250, dtype=np.uint8)
            return True, frame
        time.sleep(0.02)
        return False, None

    def release(self):
        self.released = True


class _DuplicateFrozenCamera:
    """Delivers 1 frame then repeats the exact byte-identical buffer forever (hung UVC driver)."""

    def __init__(self) -> None:
        self.frame = np.full((64, 64, 3), 123, dtype=np.uint8)
        self.released = False

    def read(self):
        time.sleep(0.02)
        return True, self.frame.copy()

    def release(self):
        self.released = True


class FrozenWebcamTests(unittest.TestCase):
    def test_stalled_camera_does_not_reemit_ok_or_rewrite_stale_snapshot(self):
        with TemporaryDirectory() as directory:
            snap = Path(directory) / "webcam_latest.jpg"
            emitted: list[dict] = []
            snap_writes = []
            orig_write = gnm_worker._write_snapshot

            def counting_write(bgr, path, max_width=512):
                ok = orig_write(bgr, path, max_width=max_width)
                if ok:
                    snap_writes.append(time.monotonic())
                return ok

            stop = threading.Event()
            cam = _StallingCamera(good_frames=1)
            analyzer = _FakeAnalyzer()

            def run():
                gnm_worker.run_camera_stream(
                    cap=cam,
                    analyzer=analyzer,
                    camera_index=0,
                    cam_fps=30.0,
                    gnm_fps=15.0,
                    snapshot_path=str(snap),
                    snapshot_interval=0.10,
                    preview_shm="",
                    preview_fps=30.0,
                    max_frames=0,
                    stale_timeout=0.35,
                    stopping=stop,
                    emit=emitted.append,
                    write_snapshot=counting_write,
                )

            t = threading.Thread(target=run, daemon=True)
            t.start()
            time.sleep(1.1)
            stop.set()
            t.join(timeout=3.0)

            ok_events = [e for e in emitted if e.get("status") == "ok"]
            stale_events = [e for e in emitted if e.get("status") == "stale"]
            self.assertEqual(len(ok_events), 1, f"Expected exactly 1 ok report, got {len(ok_events)}: {emitted}")
            self.assertEqual(len(snap_writes), 1, f"Expected exactly 1 snapshot write, got {len(snap_writes)}")
            self.assertGreaterEqual(len(stale_events), 1, f"Expected stale event after stall: {emitted}")
            self.assertFalse(snap.exists(), "Stale snapshot file must be cleared once camera stalls")

    def test_duplicate_frozen_buffer_triggers_stale_and_clears_snapshot(self):
        with TemporaryDirectory() as directory:
            snap = Path(directory) / "webcam_latest.jpg"
            emitted: list[dict] = []
            snap_writes = []
            orig_write = gnm_worker._write_snapshot

            def counting_write(bgr, path, max_width=512):
                ok = orig_write(bgr, path, max_width=max_width)
                if ok:
                    snap_writes.append(time.monotonic())
                return ok

            stop = threading.Event()
            cam = _DuplicateFrozenCamera()
            analyzer = _FakeAnalyzer()

            t = threading.Thread(
                target=gnm_worker.run_camera_stream,
                kwargs=dict(
                    cap=cam,
                    analyzer=analyzer,
                    camera_index=0,
                    cam_fps=30.0,
                    gnm_fps=15.0,
                    snapshot_path=str(snap),
                    snapshot_interval=0.10,
                    preview_shm="",
                    preview_fps=30.0,
                    max_frames=0,
                    stale_timeout=0.35,
                    stopping=stop,
                    emit=emitted.append,
                    write_snapshot=counting_write,
                ),
                daemon=True,
            )
            t.start()
            time.sleep(1.1)
            stop.set()
            t.join(timeout=3.0)

            ok_events = [e for e in emitted if e.get("status") == "ok"]
            stale_events = [e for e in emitted if e.get("status") == "stale"]
            self.assertEqual(len(ok_events), 1, f"Duplicate frozen buffer emitted {len(ok_events)} ok events")
            self.assertEqual(len(snap_writes), 1, f"Duplicate frozen buffer rewrote snapshot {len(snap_writes)} times")
            self.assertGreaterEqual(len(stale_events), 1)
            self.assertFalse(snap.exists())

    def test_gnm_watcher_clears_state_and_image_on_stale_status(self):
        with TemporaryDirectory() as directory:
            snap = Path(directory) / "webcam_latest.jpg"
            snap.write_bytes(b"\xff\xd8\xffstale")
            watcher = GNMWatcher({
                "enabled": True,
                "send_image": True,
                "show_preview": True,
                "camera_index": 0,
                "fps": 6,
                "gnm_python": ".venv-gnm/bin/python",
            })
            watcher._snapshot_path = snap
            watcher._handle_message({"status": "ok", "present": True, "cue": "smiling", "yaw": 0.0, "has_image": True})
            self.assertIsNotNone(watcher.snapshot())
            self.assertEqual(watcher.latest_image_path(), snap)

            watcher._handle_message({"status": "stale", "present": False, "cue": "camera stalled", "has_image": False})
            self.assertIsNone(watcher.snapshot())
            self.assertIsNone(watcher.cue())
            self.assertIsNone(watcher.latest_image_path())
            self.assertEqual(watcher.status_text(), "stalled")


if __name__ == "__main__":
    unittest.main()
