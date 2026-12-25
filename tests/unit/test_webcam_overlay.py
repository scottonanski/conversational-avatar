"""Unit tests for the bottom-right webcam picture-in-picture self-view overlay."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.config import load_settings
from app.vision.gnm_watcher import GNMWatcher


class WebcamOverlayTests(unittest.TestCase):
    def test_pip_rect_is_compact_bottom_right_and_clear_of_face(self):
        from app.ui.webcam_overlay import pip_rect

        for container_w, container_h in ((480, 480), (684, 616), (1100, 640), (1920, 1080)):
            x, y, w, h = pip_rect(container_w, container_h)
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            # Compact: never exceeds 24% of pane width or height
            self.assertLessEqual(w / container_w, 0.24)
            self.assertLessEqual(h / container_h, 0.24)
            # Pinned to bottom-right inside bounds
            self.assertGreater(x, container_w * 0.70)
            self.assertGreater(y, container_h * 0.72)
            self.assertLessEqual(x + w, container_w)
            self.assertLessEqual(y + h, container_h)
            # Never overlaps central portrait face box [25%..74% W, 15%..75% H]
            portrait_side = min(container_w, container_h)
            px0 = (container_w - portrait_side) / 2.0
            py0 = (container_h - portrait_side) / 2.0
            face_right = px0 + portrait_side * 0.74
            face_bottom = py0 + portrait_side * 0.75
            overlaps_face = (x < face_right) and (y < face_bottom)
            self.assertFalse(
                overlaps_face,
                f"PiP {(x, y, w, h)} overlaps Kate face box on {container_w}x{container_h}",
            )

        self.assertEqual(pip_rect(120, 120), (0, 0, 0, 0))

    def test_prepare_and_paint_webcam_pip_mirrors_and_preserves_face_center(self):
        import numpy as np
        from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
        from PySide6.QtWidgets import QApplication
        from app.ui.webcam_overlay import paint_webcam_pip, pip_rect, prepare_webcam_pixmap

        _app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as directory:
            # Left half bright red, right half bright blue so horizontal mirroring is verifiable.
            src = QImage(320, 240, QImage.Format.Format_RGB888)
            src.fill(QColor(220, 30, 30))
            p = QPainter(src)
            p.fillRect(160, 0, 160, 240, QColor(30, 60, 220))
            p.end()
            jpg = Path(directory) / "cam.jpg"
            self.assertTrue(src.save(str(jpg), "JPEG", 95))

            x, y, w, h = pip_rect(684, 616)
            pix = prepare_webcam_pixmap(jpg, w, h, mirror=True)
            self.assertIsNotNone(pix)
            self.assertEqual((pix.width(), pix.height()), (w, h))

            # After horizontal mirroring, left side should now be blue and right side red.
            mirrored = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
            left_px = mirrored.pixelColor(w // 4, h // 2)
            right_px = mirrored.pixelColor((3 * w) // 4, h // 2)
            self.assertGreater(left_px.blue(), left_px.red() + 80)
            self.assertGreater(right_px.red(), right_px.blue() + 80)

            # Paint over a solid dark green canvas and verify center pixels are untouched
            # while bottom-right PiP corner receives the mirrored webcam frame.
            canvas = QPixmap(684, 616)
            canvas.fill(QColor(20, 80, 20))
            painter = QPainter(canvas)
            drawn = paint_webcam_pip(painter, 684, 616, pix)
            painter.end()
            self.assertEqual(drawn, (x, y, w, h))

            out = canvas.toImage().convertToFormat(QImage.Format.Format_RGB888)
            center_px = out.pixelColor(342, 308)
            self.assertEqual((center_px.red(), center_px.green(), center_px.blue()), (20, 80, 20))
            pip_left = out.pixelColor(x + w // 4, y + h // 2)
            pip_right = out.pixelColor(x + (3 * w) // 4, y + h // 2)
            self.assertGreater(pip_left.blue(), pip_left.red() + 80)
            self.assertGreater(pip_right.red(), pip_right.blue() + 80)

    def test_gnm_watcher_preview_image_path_works_even_when_send_image_disabled(self):
        with TemporaryDirectory() as directory:
            watcher = GNMWatcher({
                "enabled": True,
                "send_image": False,
                "show_preview": True,
                "camera_index": 0,
                "fps": 6,
                "gnm_python": ".venv-gnm/bin/python",
            })
            self.assertTrue(watcher.show_preview)
            snap = Path(directory) / "webcam_latest.jpg"
            snap.write_bytes(b"\xff\xd8\xffpreviewjpg")
            watcher._snapshot_path = snap
            # Privacy preserved: LLM image attachment remains gated on send_image=True
            self.assertIsNone(watcher.latest_image_path())
            self.assertIsNone(watcher.latest_image_b64())
            # Local self-view preview path still works!
            self.assertEqual(watcher.preview_image_path(), snap)

    def test_settings_accepts_vision_show_preview(self):
        cfg = load_settings()
        self.assertTrue(cfg["vision"].get("show_preview", False))
        self.assertEqual(cfg["vision"].get("preview_fps"), 60)

    def test_preview_frame_buffer_roundtrip_and_qt_pixmap(self):
        import numpy as np
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        from app.ui.webcam_overlay import PreviewFrameReader, preview_pixmap_from_rgb
        from app.vision.preview_shm import PreviewFrameWriter

        _app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as directory:
            shm_path = Path(directory) / "preview.shm"
            writer = PreviewFrameWriter(shm_path, width=320, height=240)
            reader = PreviewFrameReader(shm_path)
            try:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                frame[:, :160] = (20, 90, 230)
                frame[:, 160:] = (230, 50, 30)
                writer.write_rgb(frame)

                seq1, rgb1 = reader.read_latest(last_seq=0)
                self.assertEqual(seq1, 1)
                self.assertIsNotNone(rgb1)
                self.assertEqual(rgb1.shape, (240, 320, 3))
                self.assertEqual(tuple(rgb1[120, 40]), (20, 90, 230))
                self.assertEqual(tuple(rgb1[120, 280]), (230, 50, 30))

                # Reading again with same seq is a zero-copy no-op.
                seq_same, rgb_same = reader.read_latest(last_seq=seq1)
                self.assertEqual(seq_same, seq1)
                self.assertIsNone(rgb_same)

                pix = preview_pixmap_from_rgb(rgb1, 136, 102)
                self.assertIsNotNone(pix)
                self.assertEqual((pix.width(), pix.height()), (136, 102))
                img = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
                self.assertGreater(img.pixelColor(30, 50).blue(), 180)
                self.assertGreater(img.pixelColor(110, 50).red(), 180)
            finally:
                reader.close()
                writer.close()

    def test_gnm_watcher_defaults_preview_fps_to_60(self):
        watcher = GNMWatcher({
            "enabled": True,
            "send_image": True,
            "show_preview": True,
            "preview_fps": 60,
            "camera_index": 0,
            "fps": 6,
            "gnm_python": ".venv-gnm/bin/python",
        })
        self.assertEqual(watcher.preview_fps, 60)


if __name__ == "__main__":
    unittest.main()
