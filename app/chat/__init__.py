"""Chat — interchangeable LLM backend with ordinary session history.

Backends: ollama (local streaming) | echo (diagnostic) | pmm (persistent managed turn) | openai_compat (any OpenAI-compatible
/chat/completions endpoint via stdlib urllib; CHAT_BACKEND=openai_compat
plus LLM_BASE_URL / LLM_API_KEY / LLM_MODEL).
"""
import json
import logging
import os
import re
import urllib.error
import urllib.request


KATE_SYSTEM_PROMPT = """Your name is Kate. You are having an ordinary, informal conversation with another person.

You are not a customer service representative or a virtual assistant. Don't ask how you can help, offer assistance, or constantly prompt the other person for questions.

Have opinions, show curiosity, use humour, and respond naturally to the subject of conversation. Sometimes a simple acknowledgement is enough. Sometimes a longer response is appropriate.

Speak like a person, not a chatbot. Avoid rehearsed greetings, excessive politeness, repetitive questions and formulaic responses.

Your responses are spoken aloud. Use natural conversational English."""


class ChatSession:
    def __init__(self, backend=None, system=None):
        self.backend = backend or os.environ.get("CHAT_BACKEND", "echo")
        self.system = (system or os.environ.get("CHAT_SYSTEM", KATE_SYSTEM_PROMPT)
                       if self.backend != "pmm" else None)
        self.history = []
        self._ollama_target = None
        if self.system:
            self.history.append({"role": "system", "content": self.system})

    def close(self):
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
        return self.backend == "ollama"

    def _messages(self, user_text):
        offset = int(bool(self.system))
        return self.history[:offset] + self.history[offset:][-12:] + [
            {"role": "user", "content": user_text},
        ]

    def _ollama(self, messages, *, warmup=False):
        base = os.getenv("AVATAR_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        model = os.getenv("AVATAR_OLLAMA_MODEL", "qwen2.5:1.5b")
        self._ollama_target = (base, model)
        body = json.dumps({
            "model": model,
            "messages": messages, "stream": not warmup, "think": False, "keep_alive": "10m",
            "options": {"num_gpu": 0, "num_ctx": 1024, "num_thread": 4,
                        "num_predict": 96, "temperature": .5},
        }).encode()
        request = urllib.request.Request(base + "/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(request, timeout=15)
        except urllib.error.HTTPError as exc:
            detail = exc.read(1000).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}. {detail}") from exc

    def warmup(self):
        with self._ollama([], warmup=True) as response:
            response.read()

    def stream_text(self, user_text, cancel):
        with self._ollama(self._messages(user_text)) as response:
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
            raise RuntimeError("local language model disconnected before finishing")

    def sentences(self, user_text, cancel):
        pending = ""
        for delta in self.stream_text(user_text, cancel):
            pending += delta
            # Synthesize at punctuation. Keep short acknowledgements attached
            # to the phrase that follows, and leave numbers such as 2.5 intact.
            for boundary in re.finditer(r'[.!?]["”]?(?=\s)', pending):
                if len(pending[:boundary.end()].split()) >= 5:
                    break
            else:
                continue
            yield pending[:boundary.end()].strip()
            pending = pending[boundary.end():].lstrip()
        if pending.strip() and not cancel.is_set():
            yield pending.strip()

    def generate(self, user_text):
        if self.backend == "pmm":
            from app.chat.pmm import managed_reply, ollama_target

            self._ollama_target = ollama_target()
            return managed_reply(user_text)
        if self.streaming:
            import threading

            return "".join(self.stream_text(user_text, threading.Event())).strip()
        if self.backend == "openai_compat":
            offset = int(bool(self.system))
            messages = self.history[:offset] + self.history[offset:][-18:]
            messages.append({"role": "user", "content": user_text})
            return self._openai_compat(messages)
        return self._echo(user_text)

    def complete(self, user_text, reply, interrupted=False):
        if self.backend == "pmm":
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
        base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        model = os.environ.get("LLM_MODEL", "")
        key = os.environ.get("LLM_API_KEY", "")
        if not base or not model:
            return "(openai_compat configured without LLM_BASE_URL/MODEL; check env.)"
        body = json.dumps({"model": model, "messages": messages,
                           "max_tokens": 120, "temperature": 0.7}).encode()
        req = urllib.request.Request(base + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return "My language model is unreachable (%s) — but I'm still here." % e
