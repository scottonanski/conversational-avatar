import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from app.chat import ChatSession
from app.config import settings


class OllamaCloud(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for context in (patch("app.chat.ROOT", root), patch.dict(os.environ, clear=True)):
            context.start()
            self.addCleanup(context.stop)
        self.dotenv = root / ".env"
        self.dotenv.write_text("OLLAMA_API_KEY=test-key\n")
        send = patch("app.chat.urllib.request.urlopen")
        self.send = send.start()
        self.addCleanup(send.stop)

    def reply(self):
        self.send.return_value = BytesIO(
            b'{"message":{"thinking":"private"}}\n'
            b'{"message":{"content":"Hello."},"done":true}\n'
        )

    def test_key_alone_keeps_normal_chat_local(self):
        os.environ.update(AVATAR_OLLAMA_MODEL="ignored", AVATAR_OLLAMA_URL="http://ignored")
        self.reply()
        self.assertEqual(ChatSession("ollama", system="Test").respond("Hi"), "Hello.")
        request = self.send.call_args.args[0]
        self.assertEqual(request.full_url, settings()["ollama"]["url"].rstrip("/") + "/api/chat")
        self.assertEqual(json.loads(request.data)["model"], settings()["ollama"]["model"])
        config = settings()["ollama"]
        self.assertEqual(json.loads(request.data)["options"], {
            "temperature": config["temperature"], "num_gpu": config["gpu_layers"],
            "num_ctx": config["context_size"], "num_thread": config["cpu_threads"],
            "num_predict": config["max_reply_tokens"]})
        self.assertIsNone(request.get_header("Authorization"))

    def test_cloud_session_streams_only_visible_text_and_skips_local_lifecycle(self):
        self.reply()
        os.environ["AVATAR_OLLAMA_CLOUD_MODEL"] = "gpt-oss:120b"
        chat = ChatSession("ollama", system="Test")
        chat.warmup()
        self.assertEqual(chat.respond("Hi"), "Hello.")
        chat.close()
        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertEqual(request.full_url, "https://ollama.com/api/chat")
        self.assertEqual(request.unredirected_hdrs["Authorization"], "Bearer test-key")
        self.assertEqual(json.loads(request.data)["model"], "gpt-oss:120b")

    def test_cloud_without_key_stays_offline(self):
        self.dotenv.unlink()
        os.environ["AVATAR_OLLAMA_CLOUD_MODEL"] = "gpt-oss:120b"
        with self.assertRaisesRegex(RuntimeError, "needs OLLAMA_API_KEY"):
            ChatSession("ollama", system="Test").respond("Hi")
        self.send.assert_not_called()

    def test_payment_error_does_not_send_a_second_request(self):
        os.environ["AVATAR_OLLAMA_CLOUD_MODEL"] = "gpt-oss:120b"
        self.send.side_effect = HTTPError("https://ollama.com/api/chat", 402, "", {}, None)
        with self.assertRaisesRegex(RuntimeError, "requires credits or a plan"):
            ChatSession("ollama", system="Test").respond("Hi")
        self.send.assert_called_once()
