import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import SETTINGS_PATH, load_settings, save_conversation_settings
from app.ui.settings_dialog import SettingsDialog


class ConversationSettings(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "settings.toml"
        self.original = SETTINGS_PATH.read_text(encoding="utf-8")
        self.path.write_text(self.original, encoding="utf-8")

    def test_save_preserves_other_settings_and_comments(self):
        self.path.write_text(self.original.replace('model = "gemini-flash-latest"',
                                                  'model = "gemini-flash-latest" # my model'))
        save_conversation_settings("gemini", 'model "new"', path=self.path)
        result = load_settings(self.path)
        self.assertEqual(result["gemini"]["model"], 'model "new"')
        self.assertEqual(result["conversation"]["backend"], "gemini")
        self.assertEqual(result["ollama"], load_settings(SETTINGS_PATH)["ollama"])
        self.assertIn('# my model', self.path.read_text())
        self.assertIn('# Choose your AI provider:', self.path.read_text())

    def test_compatible_provider_and_invalid_input(self):
        save_conversation_settings("openai_compat", "my-model", url="https://example.com/v1", path=self.path)
        result = load_settings(self.path)
        self.assertEqual(result["openai_compat"]["model"], "my-model")
        self.assertEqual(result["openai_compat"]["url"], "https://example.com/v1")
        before = self.path.read_text()
        with self.assertRaises(ValueError):
            save_conversation_settings("openai_compat", "name", url="bad", path=self.path)
        with self.assertRaises(ValueError):
            save_conversation_settings("gemini", "  ", path=self.path)
        self.assertEqual(self.path.read_text(), before)

    def test_dialog_switches_models_and_saves_selection(self):
        app = QApplication.instance() or QApplication([])
        calls = []
        dialog = SettingsDialog(load_settings(self.path), lambda *args: calls.append(args))
        dialog.provider.setCurrentIndex(dialog.provider.findData("ollama"))
        self.assertEqual(dialog.model.text(), load_settings(self.path)["ollama"]["model"])
        dialog.model.setText("chosen:latest")
        dialog._save()
        self.assertEqual(calls[0][:2], ("ollama", "chosen:latest"))
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)

    def test_coordinator_rejects_changing_during_a_turn(self):
        from app.main import Coordinator
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"KATE_LAUNCH_BACKEND": "echo"}):
            coordinator = Coordinator(directory)
            coordinator.state = "speaking"
            with patch("app.main.save_conversation_settings") as save:
                with self.assertRaises(RuntimeError):
                    coordinator.set_conversation("gemini", "new")
                save.assert_not_called()

    def test_coordinator_applies_selection_and_keeps_conversation(self):
        from app.main import Coordinator
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "KATE_LAUNCH_BACKEND": "echo", "AVATAR_OLLAMA_CLOUD_MODEL": "cloud-model"
        }):
            coordinator = Coordinator(directory)
            coordinator.state = "listening"
            coordinator.chat.history.append({"role": "user", "content": "Hello"})
            with patch("app.main.save_conversation_settings", side_effect=lambda b, m, url: 
                       save_conversation_settings(b, m, url=url, path=self.path)):
                coordinator.set_conversation("ollama", "new-local-model")
            self.assertEqual(coordinator.chat.backend, "ollama")
            self.assertIsNone(coordinator.chat._cloud_model)
            self.assertEqual(coordinator.chat.history[-1]["content"], "Hello")
            self.assertEqual(load_settings(self.path)["ollama"]["model"], "new-local-model")


if __name__ == "__main__":
    unittest.main()
