# SPDX-License-Identifier: PMM-1.0
"""Model-agnostic transient LLM engines for Kate's Merkle-MemeGraph Mind.

The Mind (MerkleMemeGraph) is permanent and cryptographically verifiable;
any local or cloud LLM adapter here is simply a hot-swappable processor
driving fast System 1 dialogue and structured System 2 cognition.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Any, Dict, Iterator, List, Optional, Protocol
import urllib.error
import urllib.parse
import urllib.request

from dotenv import dotenv_values

from app.config import ROOT, settings

LOG = logging.getLogger("her")
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    match = _JSON_OBJECT_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


class MindEngine(Protocol):
    engine_id: str

    def stream_dialogue(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        *,
        image_b64: Optional[str] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        ...

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        ...

    def supports_vision(self) -> bool:
        ...

    def warmup(self) -> None:
        ...

    def close(self) -> None:
        ...


class OllamaMindEngine:
    """Local Ollama engine (supports streaming, vision auto-detection, and strict JSON schema)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        *,
        context_size: int = 4096,
        gpu_layers: int = -1,
        cpu_threads: int = 6,
        max_reply_tokens: int = 110,
        temperature: float = 0.55,
    ) -> None:
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.context_size = int(context_size)
        self.gpu_layers = int(gpu_layers)
        self.cpu_threads = int(cpu_threads)
        self.max_reply_tokens = int(max_reply_tokens)
        self.temperature = float(temperature)
        self.engine_id = f"ollama:{self.model}"
        self._vision_supported: Optional[bool] = None

    def supports_vision(self) -> bool:
        if self._vision_supported is not None:
            return self._vision_supported
        supported = False
        try:
            req = urllib.request.Request(
                self.base_url + "/api/show",
                data=json.dumps({"name": self.model}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                info = json.load(resp)
            supported = "vision" in (info.get("capabilities") or ())
        except (OSError, ValueError):
            supported = False
        self._vision_supported = supported
        return supported

    def _base_options(self, *, max_tokens: int, temperature: float) -> Dict[str, Any]:
        return {
            "num_gpu": self.gpu_layers,
            "num_ctx": self.context_size,
            "num_thread": self.cpu_threads,
            "num_predict": max_tokens,
            "temperature": temperature,
        }

    def warmup(self) -> None:
        payload = {
            "model": self.model,
            "messages": [],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": self._base_options(max_tokens=1, temperature=0.0),
        }
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            resp.read()

    def close(self) -> None:
        try:
            req = urllib.request.Request(
                self.base_url + "/api/generate",
                data=json.dumps({"model": self.model, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                resp.read()
        except (OSError, ValueError):
            pass

    def stream_dialogue(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        *,
        image_b64: Optional[str] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        assembled: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for idx, msg in enumerate(messages):
            item = {"role": msg["role"], "content": msg["content"]}
            if (
                image_b64
                and idx == len(messages) - 1
                and msg["role"] == "user"
                and self.supports_vision()
            ):
                item["images"] = [image_b64]
            assembled.append(item)

        payload = {
            "model": self.model,
            "messages": assembled,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": self._base_options(max_tokens=self.max_reply_tokens, temperature=self.temperature),
        }
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                for line in response:
                    if cancel is not None and cancel.is_set():
                        return
                    part = json.loads(line)
                    if "error" in part:
                        raise RuntimeError(part["error"])
                    delta = (part.get("message") or {}).get("content")
                    if delta:
                        yield delta
                    if part.get("done"):
                        return
                raise RuntimeError("Ollama disconnected before finishing")
        except urllib.error.HTTPError as exc:
            detail = exc.read(800).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}. {detail}") from exc

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": self._base_options(max_tokens=320, temperature=0.2),
        }
        if schema is not None:
            payload["format"] = schema
        else:
            payload["format"] = "json"
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                part = json.loads(response.read().decode("utf-8"))
            content = (part.get("message") or {}).get("content") or ""
            return _extract_json_object(content)
        except Exception as exc:
            LOG.warning("MindEngine System 2 Ollama JSON call failed: %s", exc)
            return None


class GeminiMindEngine:
    """Google Gemini engine (streaming SSE + vision inlineData + JSON responseMimeType)."""

    def __init__(self, model: str = "gemini-flash-latest") -> None:
        self.model = model.strip()
        self.engine_id = f"gemini:{self.model}"

    def _api_key(self) -> str:
        local = dotenv_values(ROOT / ".env", interpolate=False)
        key = (os.environ.get("GEMINI_API_KEY") or local.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Gemini needs GEMINI_API_KEY in .env or the environment.")
        return key

    def supports_vision(self) -> bool:
        return True

    def warmup(self) -> None:
        return

    def close(self) -> None:
        return

    def stream_dialogue(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        *,
        image_b64: Optional[str] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        key = self._api_key()
        contents = []
        for idx, msg in enumerate(messages):
            parts: List[Dict[str, Any]] = [{"text": msg["content"]}]
            if image_b64 and idx == len(messages) - 1 and msg["role"] == "user":
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": image_b64}})
            contents.append({
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": parts,
            })
        payload: Dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 256},
        }
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + urllib.parse.quote(self.model, safe="")
            + ":streamGenerateContent?alt=sse"
        )
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        req.add_unredirected_header("x-goog-api-key", key)
        with urllib.request.urlopen(req, timeout=30) as response:
            buf: List[str] = []
            for raw in response:
                if cancel is not None and cancel.is_set():
                    return
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    buf.append(line[5:].lstrip())
                    continue
                if line or not buf:
                    continue
                part = json.loads("\n".join(buf))
                buf.clear()
                for cand in part.get("candidates", []):
                    for item in cand.get("content", {}).get("parts", []):
                        if item.get("text") and not item.get("thought"):
                            yield item["text"]

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        try:
            key = self._api_key()
            generation_config: Dict[str, Any] = {
                "temperature": 0.2,
                "maxOutputTokens": 384,
                "responseMimeType": "application/json",
            }
            if schema is not None:
                generation_config["responseJsonSchema"] = schema
            payload = {
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "generationConfig": generation_config,
            }
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + urllib.parse.quote(self.model, safe="")
                + ":generateContent"
            )
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            req.add_unredirected_header("x-goog-api-key", key)
            with urllib.request.urlopen(req, timeout=30) as response:
                part = json.loads(response.read().decode("utf-8"))
            text = ""
            for cand in part.get("candidates", []):
                for item in cand.get("content", {}).get("parts", []):
                    if item.get("text") and not item.get("thought"):
                        text += item["text"]
            return _extract_json_object(text)
        except Exception as exc:
            LOG.warning("MindEngine System 2 Gemini JSON call failed: %s", exc)
            return None


def resolve_mind_engine(model_spec: Optional[str] = None, ollama_url: Optional[str] = None) -> MindEngine:
    """Create a model-agnostic MindEngine from Kate's [pmm] settings or an explicit prefix."""
    cfg = settings()
    pmm_cfg = cfg["pmm"]
    ollama_cfg = cfg["ollama"]
    raw_model = (model_spec or os.environ.get("PMM_MODEL") or pmm_cfg["model"]).strip()
    prefix, sep, rest = raw_model.partition(":")
    if sep and prefix.lower() == "gemini":
        return GeminiMindEngine(model=rest.strip() or cfg["gemini"]["model"])
    if sep and prefix.lower() == "ollama":
        raw_model = rest.strip()
    url = (ollama_url or os.environ.get("OLLAMA_BASE_URL") or pmm_cfg["ollama_url"]).strip()
    return OllamaMindEngine(
        model=raw_model,
        base_url=url,
        context_size=max(2048, int(ollama_cfg.get("context_size", 2048))),
        gpu_layers=int(ollama_cfg.get("gpu_layers", -1)),
        cpu_threads=int(ollama_cfg.get("cpu_threads", 6)),
        max_reply_tokens=max(140, int(ollama_cfg.get("max_reply_tokens", 96))),
        temperature=float(ollama_cfg.get("temperature", 0.5)),
    )
