import json
import os
import threading
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from app.chat import ChatSession
from app.config import settings


class GeminiChat(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / ".env").write_text("GEMINI_API_KEY=test-key\n")
        for context in (patch("app.chat.ROOT", root), patch.dict(os.environ, {}, clear=True)):
            context.start()
            self.addCleanup(context.stop)
        self.send = patch("app.chat.urllib.request.urlopen").start()
        self.addCleanup(patch.stopall)

    def test_streams_visible_text_with_history_and_system(self):
        self.send.return_value = BytesIO(
            b'data: {"candidates":[{"content":{"parts":[{"text":"private","thought":true},{"text":"Hello"}]}}]}\n\n'
            b'data: {"candidates":[{"content":{"parts":[{"text":" there."}]},"finishReason":"STOP"}]}\n\n')
        chat = ChatSession("gemini", system="Be kind")
        chat.complete("Earlier", "Yes")
        chat.warmup()
        self.assertEqual(chat.respond("Hi"), "Hello there.")
        request = self.send.call_args.args[0]
        self.assertIn("gemini-flash-latest:streamGenerateContent?alt=sse", request.full_url)
        self.assertEqual(request.unredirected_hdrs["X-goog-api-key"], "test-key")
        body = json.loads(request.data)
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "Be kind")
        self.assertEqual([item["role"] for item in body["contents"]], ["user", "model", "user"])
        self.assertEqual(chat.history[-1]["content"], "Hello there.")

    def test_configured_model_and_generation_options_reach_request(self):
        self.send.return_value = BytesIO(b'data: {"candidates":[{"finishReason":"STOP"}]}\n\n')
        config = {**settings(), "gemini": {"model": "chosen-model", "temperature": 0.4,
                  "top_p": 0.8, "top_k": 20, "max_output_tokens": 256}}
        with patch("app.chat.settings", return_value=config):
            ChatSession("gemini", system="Test").respond("Hi")
        request = self.send.call_args.args[0]
        self.assertIn("chosen-model:streamGenerateContent", request.full_url)
        self.assertEqual(json.loads(request.data)["generationConfig"], {
            "temperature": 0.4, "topP": 0.8, "topK": 20, "maxOutputTokens": 256})

    def test_environment_model_does_not_override_settings(self):
        self.send.return_value = BytesIO(b'data: {"candidates":[{"finishReason":"STOP"}]}\n\n')
        os.environ["GEMINI_MODEL"] = "session-model"
        ChatSession("gemini", system="Test").respond("Hi")
        self.assertIn(settings()["gemini"]["model"] + ":streamGenerateContent", self.send.call_args.args[0].full_url)
        self.assertNotIn("generationConfig", json.loads(self.send.call_args.args[0].data))

    def test_openai_compatible_settings_and_dotenv_key(self):
        (Path(self._root()) / ".env").write_text("LLM_API_KEY=compat-key\n")
        self.send.return_value = BytesIO(b'{"choices":[{"message":{"content":"Hello"}}]}')
        config = {**settings(), "openai_compat": {"url": "https://example.test/v1",
                  "model": "custom", "max_reply_tokens": 42, "temperature": 0.3}}
        with patch("app.chat.settings", return_value=config):
            self.assertEqual(ChatSession("openai_compat", system="Test").respond("Hi"), "Hello")
        request = self.send.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer compat-key")
        body = json.loads(request.data)
        self.assertEqual((body["model"], body["max_tokens"], body["temperature"]), ("custom", 42, 0.3))

    def test_cancel_closes_stream(self):
        cancel = threading.Event()
        self.send.return_value = BytesIO(b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n')
        stream = ChatSession("gemini", system="Test").stream_text("Hi", cancel)
        self.assertEqual(next(stream), "Hello")
        cancel.set()
        self.assertEqual(list(stream), [])

    def test_missing_key_does_not_call_google(self):
        (Path(self._root()) / ".env").unlink()
        with self.assertRaisesRegex(RuntimeError, "needs GEMINI_API_KEY"):
            ChatSession("gemini", system="Test").respond("Hi")
        self.send.assert_not_called()

    def _root(self):
        from app.chat import ROOT
        return ROOT

    def test_google_error_does_not_expose_key(self):
        self.send.side_effect = HTTPError("https://example.test", 403, "test-key", {}, None)
        with self.assertRaisesRegex(RuntimeError, "HTTP 403") as error:
            ChatSession("gemini", system="Test").respond("Hi")
        self.assertNotIn("test-key", str(error.exception))

    def test_truncated_stream_is_an_error(self):
        self.send.return_value = BytesIO(b'data: {"candidates":[]}\n\n')
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            ChatSession("gemini", system="Test").respond("Hi")
