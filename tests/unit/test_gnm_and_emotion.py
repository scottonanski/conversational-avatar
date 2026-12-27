"""Unit tests for reply-tone + Google GNM emotion conditioning and cached idle playback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import main as app
from app.animation.emotion import describe_visual_cue_for_llm, pick_emotion
from app.chat import ChatSession
from app.config import load_settings


class EmotionAndVisionTests(unittest.TestCase):
    def test_pick_emotion_matches_reply_semantics(self):
        self.assertEqual(pick_emotion("I am so glad to hear that, that is wonderful!"), "happy")
        self.assertEqual(pick_emotion("I am really sorry you are going through such a heavy loss."), "sad")
        self.assertEqual(pick_emotion("Whoa, really? That is completely unexpected!"), "surprise")
        self.assertEqual(pick_emotion("Let us look at what happened step by step."), "neutral")

    def test_pick_emotion_mirrors_gnm_cue_when_text_is_calm(self):
        self.assertEqual(pick_emotion("Tell me more about that.", user_cue="smiling"), "happy")
        self.assertEqual(pick_emotion("Tell me more about that.", user_cue="surprised"), "surprise")
        self.assertEqual(pick_emotion("I am sorry that feels so heavy.", user_cue="smiling"), "sad")
        self.assertEqual(pick_emotion("Anything here.", mode="s2e"), "S2E")
        self.assertEqual(pick_emotion("So happy!", mode="neutral"), "neutral")

    def test_visual_cue_injects_into_request_without_polluting_history(self):
        chat = ChatSession(backend="ollama", system="You are Kate.")
        self.assertEqual(
            describe_visual_cue_for_llm({"present": True, "cue": "smiling"}),
            "a smile-like upward mouth expression",
        )
        self.assertEqual(
            describe_visual_cue_for_llm({"present": True, "cue": "nodding"}),
            "a nodding head motion",
        )
        self.assertNotIn("agreement", describe_visual_cue_for_llm({"present": True, "cue": "nodding"}))
        self.assertNotIn("thoughtfully", describe_visual_cue_for_llm({"present": True, "cue": "looking away"}))
        self.assertIsNone(describe_visual_cue_for_llm({"present": True, "cue": "attentive"}))
        self.assertIsNone(describe_visual_cue_for_llm({"present": False, "cue": "away"}))
        chat.visual_cue = "a smile-like upward mouth expression"
        msgs = chat._messages("Hello")
        self.assertIn("a smile-like upward mouth expression", msgs[0]["content"])
        self.assertNotIn("a smile-like upward mouth expression", chat.history[0]["content"])

    def test_visual_image_attaches_to_current_turn_only(self):
        import base64
        from app.vision.gnm_watcher import GNMWatcher

        chat = ChatSession(backend="ollama", system="You are Kate.")
        chat.visual_image_b64 = "ZmFrZWpwZWc="
        msgs = chat._messages("What am I holding?", image_attached=True)
        self.assertEqual(msgs[-1]["images"], ["ZmFrZWpwZWc="])
        self.assertIn("webcam", msgs[0]["content"].lower())
        chat.complete("What am I holding?", "A coffee mug.")
        self.assertNotIn("images", chat.history[-2])
        with TemporaryDirectory() as directory:
            watcher = GNMWatcher({"enabled": True, "send_image": True, "camera_index": 0, "fps": 6,
                                  "gnm_python": ".venv-gnm/bin/python"})
            self.assertEqual(watcher.gnm_python, Path(app.BASE) / ".venv-gnm/bin/python")
            snap = Path(directory) / "webcam.jpg"
            snap.write_bytes(b"\xff\xd8\xfftestjpg")
            watcher._snapshot_path = snap
            got = watcher.latest_image_b64()
            self.assertEqual(base64.b64decode(got), b"\xff\xd8\xfftestjpg")

    def test_pmm_ollama_adapter_attaches_image_and_keeps_user_prompt_clean(self):
        import io
        import json
        from pmm.adapters.ollama_adapter import OllamaAdapter

        sent = []

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False

        def fake_urlopen(req, timeout=0):
            url = req.full_url
            body = json.loads(req.data.decode("utf-8"))
            sent.append((url, body))
            if url.endswith("/api/show"):
                return _FakeResp(json.dumps({"capabilities": ["completion", "vision"]}).encode())
            return _FakeResp(json.dumps({
                "response": json.dumps({"speech": "I see a red mug.", "controls": []}),
                "done": True,
                "done_reason": "stop",
            }).encode())

        with TemporaryDirectory() as directory:
            snap = Path(directory) / "cam.jpg"
            snap.write_bytes(b"\xff\xd8\xffpmmjpg")
            adapter = OllamaAdapter(
                model="qwen3.5:4b", spoken=True,
                image_path=str(snap), visual_cue="smiling warmly",
            )
            with patch("pmm.adapters.ollama_adapter.request.urlopen", side_effect=fake_urlopen):
                res = adapter.generate_reply("SYSTEM", "What am I holding?")
            self.assertEqual(res.status, "complete")
            self.assertEqual(res.meta["spoken_text"], "I see a red mug.")
            gen_calls = [body for url, body in sent if url.endswith("/api/generate")]
            self.assertEqual(len(gen_calls), 1)
            self.assertEqual(len(gen_calls[0]["images"]), 1)
            self.assertIn("Live webcam view", gen_calls[0]["prompt"])
            self.assertIn("smiling warmly", gen_calls[0]["prompt"])

    def test_cached_idle_ping_pongs_smoothly(self):
        with TemporaryDirectory() as directory:
            co = app.Coordinator(directory)
            co.state = "listening"
            co._sil_seq = [0, 1, 2, 3]
            co._idle_cached = True
            co._idle_slot = 10
            with patch.object(co, "_session_slot", side_effect=[10, 11, 12, 13, 14, 15, 16, 17]):
                seq = [co.current_frame()[0] for _ in range(8)]
            self.assertEqual(seq, [0, 1, 2, 3, 2, 1, 0, 1])

    def test_settings_allows_optional_vision_and_animation_keys(self):
        cfg = load_settings()
        self.assertIn("vision", cfg)
        self.assertTrue(cfg["animation"]["use_fp16"])
        self.assertTrue(cfg["animation"]["cached_idle"])
        with TemporaryDirectory() as directory:
            minimal = Path(directory) / "minimal.toml"
            minimal.write_text(
                '[conversation]\nbackend = "ollama"\n'
                '[gemini]\nmodel = "gemini-flash-latest"\n'
                '[openai_compat]\n'
                '[ollama]\nmodel = "llama3.2:latest"\nurl = "http://127.0.0.1:11434"\n'
                'context_size = 1024\ngpu_layers = -1\ncpu_threads = 4\nmax_reply_tokens = 64\ntemperature = 0.5\n'
                '[pmm]\nmodel = "llama3.2:latest"\nollama_url = "http://localhost:11434"\n'
                '[speech_recognition]\nmodel = "models/whistle/whistle.cact"\n'
                '[voice]\nvoice = "bf_lily"\nlanguage = "en-gb"\ncpu_threads = 4\n'
                '[animation]\nportrait = "assets/portrait.png"\nsampling_steps = 6\n'
                '[audio]\nhands_free = true\necho_cancellation = true\n',
                encoding="utf-8",
            )
            parsed = load_settings(minimal)
            self.assertNotIn("vision", parsed)


if __name__ == "__main__":
    unittest.main()
