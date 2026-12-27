"""Chat — interchangeable LLM backend with ordinary session history.

Backends: ollama | gemini (streaming) | echo (diagnostic) | pmm (persistent managed turn) | openai_compat (any OpenAI-compatible
/chat/completions endpoint via stdlib urllib).
"""
import json
import logging
import os
import re
import urllib.error
import urllib.request
import urllib.parse

from dotenv import dotenv_values

from app.animation.emotion import format_visual_prompt_note
from app.config import ROOT, settings

ORDINARY_SESSION_NOTE = (
    "This is ordinary session-only chat: you only have the messages from this current "
    "session and no persistent memory across separate sessions."
)


def load_voice_prompt(root=None) -> str:
    """Load the shared conversational voice prompt from config/prompts/chat.txt."""
    base = root if root is not None else ROOT
    return (base / "config/prompts/chat.txt").read_text(encoding="utf-8").strip()


class ChatSession:
    def __init__(self, backend=None, system=None):
        self.backend = backend or os.environ.get("KATE_LAUNCH_BACKEND", settings()["conversation"]["backend"])
        self._custom_system = system is not None
        if self.backend == "pmm":
            self.system = None
        elif system is not None:
            self.system = system
        else:
            self.system = load_voice_prompt(ROOT)
        self.history = []
        self._ollama_target = None
        self._cloud_model = os.getenv("AVATAR_OLLAMA_CLOUD_MODEL") if self.backend == "ollama" else None
        self.visual_cue = None
        self.visual_image_path = None
        self.visual_image_b64 = None
        self.visual_status = None
        self.visual_perception = None
        self._vision_caps = {}
        self._mind = None
        self._mind_busy_cb = None
        self._pmm_committed_in_generate = False
        if self.system:
            self.history.append({"role": "system", "content": self.system})

    def _ensure_mind(self):
        if self._mind is None:
            from pmm.mind.cognition import MerkleMindRuntime
            self._mind = MerkleMindRuntime(is_interaction_busy=self._mind_busy_cb)
        return self._mind

    def mind_activity(self):
        mind = self._mind
        return mind.activity if self.backend == "pmm" and mind is not None else None

    def mind_status(self):
        if self.backend != "pmm":
            return None
        if self._mind is None:
            return "ready"
        return self._mind.status_summary()

    def mind_report(self):
        if self.backend != "pmm":
            return "Switch AI provider to PMM (or launch ./launch-pmm.sh) to inspect Kate's Merkle-MemeGraph Mind."
        from pmm.mind.inspect import format_mind_report
        return format_mind_report(self._ensure_mind().graph)

    def close(self):
        mind = self._mind
        self._mind = None
        if mind is not None:
            try:
                mind.close()
            except Exception as exc:
                logging.getLogger("her").warning("MerkleMind close failed: %s", exc)
        target = self._ollama_target
        self._ollama_target = None
        if target is None:
            return
        base, model = target
        try:
            request = urllib.request.Request(
                base.rstrip("/") + "/api/generate",
                data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=2) as response:
                response.read()
        except (OSError, ValueError) as exc:
            logging.getLogger("her").warning("Ollama unload failed for %s: %s", model, exc)

    def respond(self, user_text):
        user_text = (user_text or "").strip()
        if not user_text:
            return ""
        reply = self.generate(user_text)
        self.complete(user_text, reply)
        return reply

    @property
    def streaming(self):
        if self.backend == "pmm":
            return os.environ.get("KATE_PMM_LEGACY") != "1"
        return self.backend in ("ollama", "gemini")

    def _ollama_supports_vision(self, base, model):
        key = (base, model)
        if key in self._vision_caps:
            return self._vision_caps[key]
        supported = False
        try:
            req = urllib.request.Request(
                base + "/api/show",
                data=json.dumps({"name": model}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2) as response:
                info = json.load(response)
            supported = "vision" in (info.get("capabilities") or ())
        except (OSError, ValueError):
            supported = False
        self._vision_caps[key] = supported
        return supported

    def _system_prompt(self, *, image_attached=False):
        if not self.system:
            return None
        parts = [self.system]
        if not self._custom_system and self.backend != "pmm":
            parts.append(ORDINARY_SESSION_NOTE)
        visual_note = format_visual_prompt_note(
            image_attached=image_attached,
            visual_cue=self.visual_cue,
            visual_status=self.visual_status,
        )
        if visual_note:
            parts.append(visual_note)
        return "\n\n".join(parts)

    def _messages(self, user_text, *, image_attached=False):
        offset = int(bool(self.system))
        head = [{"role": "system", "content": self._system_prompt(image_attached=image_attached)}] if offset else []
        user_msg = {"role": "user", "content": user_text}
        if image_attached and self.visual_image_b64:
            user_msg["images"] = [self.visual_image_b64]
        return head + self.history[offset:][-12:] + [user_msg]

    def _ollama(self, messages, *, warmup=False):
        config = settings()["ollama"]
        payload = {
            "messages": messages, "stream": not warmup, "think": False,
            "options": {"temperature": config["temperature"]},
        }
        headers = {"Content-Type": "application/json"}
        if self._cloud_model:
            key = (dotenv_values(ROOT / ".env", interpolate=False).get("OLLAMA_API_KEY") or "").strip()
            if not key:
                raise RuntimeError("Ollama Cloud needs OLLAMA_API_KEY in .env.")
            base = "https://ollama.com"
            payload["model"] = self._cloud_model
        else:
            base = config["url"].rstrip("/")
            model = config["model"]
            self._ollama_target = (base, model)
            payload.update(model=model, keep_alive="10m")
            payload["options"].update(
                num_gpu=config["gpu_layers"], num_ctx=config["context_size"],
                num_thread=config["cpu_threads"], num_predict=config["max_reply_tokens"],
            )
        request = urllib.request.Request(
            base + "/api/chat", data=json.dumps(payload).encode(), headers=headers,
        )
        if self._cloud_model:
            request.add_unredirected_header("Authorization", "Bearer " + key)
        try:
            return urllib.request.urlopen(request, timeout=45)
        except urllib.error.HTTPError as exc:
            if self._cloud_model and exc.code == 401:
                raise RuntimeError("Ollama Cloud rejected the API key in .env.") from exc
            if self._cloud_model and exc.code == 402:
                raise RuntimeError("Ollama Cloud requires credits or a plan for this request. Relaunch normally for local chat.") from exc
            detail = exc.read(1000).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}. {detail}") from exc

    def warmup(self):
        if self.backend == "pmm":
            if os.environ.get("KATE_PMM_LEGACY") != "1":
                self._ensure_mind().warmup()
            return
        if self.backend != "ollama" or self._cloud_model:
            return
        with self._ollama([], warmup=True) as response:
            response.read()

    def stream_text(self, user_text, cancel):
        if self.backend == "pmm":
            yield from self._ensure_mind().stream_turn(
                user_text,
                image_b64=self.visual_image_b64,
                visual_cue=self.visual_cue,
                visual_status=self.visual_status,
                cancel=cancel,
            )
            return
        if self.backend == "gemini":
            yield from self._gemini_stream(user_text, cancel)
            return
        attach_img = False
        if self.visual_image_b64 and not self._cloud_model:
            config = settings()["ollama"]
            attach_img = self._ollama_supports_vision(config["url"].rstrip("/"), config["model"])
        with self._ollama(self._messages(user_text, image_attached=attach_img)) as response:
            for line in response:
                if cancel.is_set():
                    return
                part = json.loads(line)
                if "error" in part:
                    raise RuntimeError(part["error"])
                if part.get("message", {}).get("content"):
                    yield part["message"]["content"]
                if part.get("done"):
                    return
            raise RuntimeError("Ollama disconnected before finishing")

    def _gemini_stream(self, user_text, cancel):
        local = dotenv_values(ROOT / ".env", interpolate=False)
        key = (os.environ.get("GEMINI_API_KEY") or local.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Gemini needs GEMINI_API_KEY in .env or the environment.")
        config = settings()["gemini"]
        model = config["model"].strip()
        attach_img = bool(self.visual_image_b64)
        messages = self._messages(user_text, image_attached=False)
        contents = []
        non_system = [m for m in messages if m["role"] != "system"]
        for idx, message in enumerate(non_system):
            parts = [{"text": message["content"]}]
            if attach_img and idx == len(non_system) - 1 and message["role"] == "user":
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": self.visual_image_b64}})
            contents.append({
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": parts,
            })
        payload = {"contents": contents}
        if self.system:
            payload["systemInstruction"] = {"parts": [{"text": self._system_prompt(image_attached=attach_img)}]}
        options = {target: config[source] for source, target in (
            ("temperature", "temperature"), ("top_p", "topP"), ("top_k", "topK"),
            ("max_output_tokens", "maxOutputTokens")) if source in config}
        if options:
            payload["generationConfig"] = options
        url = ("https://generativelanguage.googleapis.com/v1beta/models/" +
               urllib.parse.quote(model, safe="") + ":streamGenerateContent?alt=sse")
        request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        request.add_unredirected_header("x-goog-api-key", key)
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                raise RuntimeError("Gemini is temporarily unavailable or overloaded; try again later.") from exc
            raise RuntimeError(f"Gemini request failed (HTTP {exc.code}); check the API key, model and quota.") from exc
        with response:
            data = []
            finished = False
            for raw in response:
                if cancel.is_set():
                    return
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                    continue
                if line or not data:
                    continue
                part = json.loads("\n".join(data))
                data.clear()
                if part.get("error"):
                    raise RuntimeError("Gemini returned an error during generation.")
                if part.get("promptFeedback", {}).get("blockReason"):
                    raise RuntimeError("Gemini blocked the request.")
                for candidate in part.get("candidates", []):
                    for item in candidate.get("content", {}).get("parts", []):
                        if item.get("text") and not item.get("thought"):
                            yield item["text"]
                    reason = candidate.get("finishReason")
                    if reason:
                        if reason not in ("STOP", "MAX_TOKENS"):
                            raise RuntimeError(f"Gemini stopped generation: {reason}.")
                        finished = True
            if not finished and not cancel.is_set():
                raise RuntimeError("Gemini disconnected before finishing.")

    def sentences(self, user_text, cancel):
        pending = ""
        first_segment = True
        for delta in self.stream_text(user_text, cancel):
            pending += delta
            # Release the first complete clause when it is long enough to
            # carry useful speech. Later segments retain sentence context.
            boundaries = r'[.!?]["”]?(?=\s)'
            if first_segment:
                boundaries = r'(?:[.!?,;:]["”]?|—)(?=\s)'
            for boundary in re.finditer(boundaries, pending):
                text = pending[:boundary.end()].strip()
                ends_clause = text.rstrip('"”')[-1] in ",;:—"
                if first_segment:
                    minimum_words = 4 if ends_clause else 3
                else:
                    minimum_words = 5
                if len(text.split()) >= minimum_words:
                    break
            else:
                continue
            yield text
            first_segment = False
            pending = pending[boundary.end():].lstrip()
        if pending.strip() and not cancel.is_set():
            yield pending.strip()

    def generate(self, user_text):
        if self.backend == "pmm":
            if os.environ.get("KATE_PMM_LEGACY") == "1":
                from app.chat.pmm import managed_reply, ollama_target

                self._ollama_target = ollama_target()
                return managed_reply(
                    user_text,
                    image_path=self.visual_image_path,
                    visual_cue=self.visual_cue,
                )
            reply = self._ensure_mind().generate_turn(
                user_text,
                image_b64=self.visual_image_b64,
                visual_cue=self.visual_cue,
                visual_status=self.visual_status,
                perception=self.visual_perception,
            )
            self._pmm_committed_in_generate = True
            self.visual_perception = None
            return reply
        if self.streaming:
            import threading

            return "".join(self.stream_text(user_text, threading.Event())).strip()
        if self.backend == "openai_compat":
            offset = int(bool(self.system))
            head = [{"role": "system", "content": self._system_prompt(image_attached=False)}] if offset else []
            messages = head + self.history[offset:][-18:]
            messages.append({"role": "user", "content": user_text})
            return self._openai_compat(messages)
        return self._echo(user_text)

    def complete(self, user_text, reply, interrupted=False):
        if self.backend == "pmm":
            if self._pmm_committed_in_generate:
                self._pmm_committed_in_generate = False
                return
            if self._mind is not None and os.environ.get("KATE_PMM_LEGACY") != "1":
                self._mind.commit_turn(
                    user_text,
                    reply or "",
                    perception=self.visual_perception,
                    interrupted=interrupted,
                )
            self.visual_perception = None
            return
        self.history.extend((
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": "[response interrupted]" if interrupted else reply},
        ))
        if len(self.history) > 21:
            del self.history[1 if self.system else 0:-20]

    def _echo(self, text):
        return "I hear you — you said: %s." % text[:280]

    def _openai_compat(self, messages):
        config = settings()["openai_compat"]
        base = config.get("url", "").rstrip("/")
        model = config.get("model", "")
        key = (os.environ.get("LLM_API_KEY") or dotenv_values(ROOT / ".env", interpolate=False).get("LLM_API_KEY") or "").strip()
        if not base or not model:
            return "(openai_compat needs url and model in config/settings.toml.)"
        body = json.dumps({"model": model, "messages": messages,
                           "max_tokens": config.get("max_reply_tokens", 120),
                           "temperature": config.get("temperature", 0.7)}).encode()
        req = urllib.request.Request(base + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return "My language model is unreachable (%s) — but I'm still here." % e
