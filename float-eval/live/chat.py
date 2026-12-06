"""Chat — interchangeable LLM backend with ordinary session history.

Backends: echo (offline default) | openai_compat (any OpenAI-compatible
/chat/completions endpoint via stdlib urllib; CHAT_BACKEND=openai_compat
plus LLM_BASE_URL / LLM_API_KEY / LLM_MODEL).
"""
import json
import os
import urllib.request


class ChatSession:
    def __init__(self, backend=None, system=None):
        self.backend = backend or os.environ.get("CHAT_BACKEND", "echo")
        self.system = system or os.environ.get(
            "CHAT_SYSTEM", "You are a friendly face-to-face companion. Keep replies to one or two short sentences.")
        self.history = []
        if self.system:
            self.history.append({"role": "system", "content": self.system})

    def respond(self, user_text):
        user_text = (user_text or "").strip()
        if not user_text:
            return ""
        reply = self.generate(user_text)
        self.complete(user_text, reply)
        return reply

    def generate(self, user_text):
        if self.backend == "openai_compat":
            offset = int(bool(self.system))
            messages = self.history[:offset] + self.history[offset:][-18:]
            messages.append({"role": "user", "content": user_text})
            return self._openai_compat(messages)
        return self._echo(user_text)

    def complete(self, user_text, reply, interrupted=False):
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
