"""Speech recognition adapter keeps the existing audio interface."""
from unittest import TestCase
from unittest.mock import Mock, patch

from app.audio import audio


class WhistleAdapter(TestCase):
    def test_returns_transcript_and_engine_name(self):
        model = Mock()
        model.transcribe.return_value = {"text": "  Hello Kate.  "}
        with patch.object(audio, "load_transcriber", return_value=model):
            text, backend = audio.AudioSystem().transcribe("utterance.wav")
        self.assertEqual((text, backend), ("Hello Kate.", "cactus-whistle"))
        model.transcribe.assert_called_once_with("utterance.wav")

    def test_transcription_error_is_reported_to_coordinator(self):
        with patch.object(audio, "load_transcriber", side_effect=RuntimeError("missing engine")):
            text, detail = audio.AudioSystem().transcribe("utterance.wav")
        self.assertIsNone(text)
        self.assertIn("missing engine", detail)
