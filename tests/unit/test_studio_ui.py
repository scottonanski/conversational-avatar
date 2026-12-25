"""Unit tests for K.A.T.E.'s dark studio Qt theme, transcript formatting, and styled dialogs."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class StudioUIThemeTests(unittest.TestCase):
    def test_apply_studio_theme_installs_dark_stylesheet_and_palette(self):
        from PySide6.QtWidgets import QApplication
        from app.ui.theme import STUDIO_QSS, apply_studio_theme

        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)
        self.assertGreater(len(app.styleSheet()), 500)
        self.assertEqual(app.styleSheet(), STUDIO_QSS)
        self.assertIn("QScrollBar", STUDIO_QSS)
        self.assertIn("QCheckBox::indicator", STUDIO_QSS)
        # Window background in palette must be genuinely dark, never light GTK gray.
        bg = app.palette().window().color()
        self.assertLess(bg.red(), 35)
        self.assertLess(bg.green(), 38)
        self.assertLess(bg.blue(), 45)

    def test_format_transcript_html_escapes_html_and_styles_roles(self):
        from app.ui.theme import format_transcript_html

        html = format_transcript_html([
            ("sys", "Camera ready <v4>"),
            ("you", "Hello <b>Kate</b> & world"),
            ("Kate", "Good morning!"),
        ])
        self.assertIn("Camera ready &lt;v4&gt;", html)
        self.assertIn("Hello &lt;b&gt;Kate&lt;/b&gt; &amp; world", html)
        self.assertNotIn("<b>Kate</b>", html)
        self.assertIn("Good morning!", html)
        self.assertIn("YOU", html)
        self.assertIn("K.A.T.E.", html)

    def test_state_badge_style_maps_semantic_states(self):
        from app.ui.theme import state_badge_spec

        listening = state_badge_spec("listening")
        hearing = state_badge_spec("hearing you")
        thinking = state_badge_spec("thinking")
        speaking = state_badge_spec("speaking")
        # Each interactive state has a distinct semantic accent color.
        colors = {listening["dot"], hearing["dot"], thinking["dot"], speaking["dot"]}
        self.assertEqual(len(colors), 4)
        self.assertEqual(listening["text"], "Listening")
        self.assertEqual(hearing["text"], "Hearing you")
        self.assertEqual(speaking["text"], "Speaking")

    def test_settings_dialog_renders_dark_under_studio_theme(self):
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        from app.config import load_settings
        from app.ui.settings_dialog import SettingsDialog
        from app.ui.theme import apply_studio_theme

        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)
        dlg = SettingsDialog(load_settings(), lambda *_: None)
        dlg.show()
        app.processEvents()
        grab = dlg.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        # Corner background pixel must reflect dark studio chrome, not default light Fusion gray (~240).
        px = grab.pixelColor(4, 4)
        self.assertLess(px.red(), 40)
        self.assertLess(px.green(), 45)
        self.assertLess(px.blue(), 55)
        dlg.close()


if __name__ == "__main__":
    unittest.main()
