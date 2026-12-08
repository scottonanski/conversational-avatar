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

from app.config import ROOT, settings





class ChatSession:
    def __init__(self, backend=None, system=None):
        self.backend = backend or os.environ.get("KATE_LAUNCH_BACKEND", settings()["conversation"]["backend"])
        self.system = (system or (ROOT / "config/prompts/chat.txt").read_text(encoding="utf-8").strip()
                       if self.backend != "pmm" else None)
        self.history = []
        self._ollama_target = None
        self._cloud_model = os.getenv("AVATAR_OLLAMA_CLOUD_MODEL") if self.backend == "ollama" else None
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
        return self.backend in ("ollama", "gemini")

    def _messages(self, user_text):
        offset = int(bool(self.system))
        return self.history[:offset] + self.history[offset:][-12:] + [
            {"role": "user", "content": user_text},
        ]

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
            return urllib.request.urlopen(request, timeout=15)
        except urllib.error.HTTPError as exc:
            if self._cloud_model and exc.code == 401:
                raise RuntimeError("Ollama Cloud rejected the API key in .env.") from exc
            if self._cloud_model and exc.code == 402:
                raise RuntimeError("Ollama Cloud requires credits or a plan for this request. Relaunch normally for local chat.") from exc
            detail = exc.read(1000).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}. {detail}") from exc

    def warmup(self):
        if self.backend != "ollama" or self._cloud_model:
            return
        with self._ollama([], warmup=True) as response:
            response.read()

    def stream_text(self, user_text, cancel):
        if self.backend == "gemini":
            yield from self._gemini_stream(user_text, cancel)
            return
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
            raise RuntimeError("Ollama disconnected before finishing")

    def _gemini_stream(self, user_text, cancel):
        local = dotenv_values(ROOT / ".env", interpolate=False)
        key = (os.environ.get("GEMINI_API_KEY") or local.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Gemini needs GEMINI_API_KEY in .env or the environment.")
        config = settings()["gemini"]
        model = config["model"].strip()
        messages = self._messages(user_text)
        payload = {"contents": [
            {"role": "model" if message["role"] == "assistant" else "user",
             "parts": [{"text": message["content"]}]}
            for message in messages if message["role"] != "system"
        ]}
        if self.system:
            payload["systemInstruction"] = {"parts": [{"text": self.system}]}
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
                boundaries = r'[.!?,;:]["”]?(?=\s)'
            for boundary in re.finditer(boundaries, pending):
                text = pending[:boundary.end()].strip()
                minimum_words = 6 if text.rstrip('"”')[-1] in ",;:" else 5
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
