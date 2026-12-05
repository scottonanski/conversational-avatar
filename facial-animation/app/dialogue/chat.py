"""Chat — interchangeable LLM provider with ordinary session history.

Backends:
  echo          offline default, no deps, no network.
  openai_compat any OpenAI-compatible /chat/completions endpoint via stdlib
                urllib. Select with CHAT_BACKEND=openai_compat plus
                LLM_BASE_URL / LLM_API_KEY / LLM_MODEL env vars.

No memory systems, no cognitive layers. Just messages in, reply out.
"""
import json
import os
import urllib.request


class ChatSession:
    def __init__(self, backend=None, system=None):
        self.backend = backend or os.environ.get("CHAT_BACKEND", "echo")
        self.system = system or os.environ.get(
            "CHAT_SYSTEM", "You are a friendly face-to-face companion. Keep replies short.")
        self.history = []
        if self.system:
            self.history.append({"role": "system", "content": self.system})

    def respond(self, user_text):
        user_text = (user_text or "").strip()
        if not user_text:
            return ""
        self.history.append({"role": "user", "content": user_text})
        if self.backend == "openai_compat":
            reply = self._openai_compat_reply()
        else:
            reply = self._echo_reply(user_text)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _echo_reply(self, user_text):
        return ("I hear you — you said: %s. "
                "(Echo backend. Set CHAT_BACKEND=openai_compat + LLM_BASE_URL "
                "to plug in a real LLM.)" % user_text[:280])

    def _openai_compat_reply(self):
        base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        model = os.environ.get("LLM_MODEL", "")
        key = os.environ.get("LLM_API_KEY", "")
        if not base or not model:
            return ("Chat backend is openai_compat but LLM_BASE_URL/LLM_MODEL "
                    "are not set. Falling back to echo.")
        body = json.dumps({
            "model": model,
            "messages": self.history[-20:],
            "max_tokens": 150,
            "temperature": 0.7,
        }).encode()
        req = urllib.request.Request(
            base + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     **({"Authorization": "Bearer " + key} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return "Chat endpoint unreachable (%s). Still listening." % e
