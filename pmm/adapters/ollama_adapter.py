# SPDX-License-Identifier: PMM-1.0
# Copyright (c) 2025 Scott O'Nanski

# Path: pmm/adapters/ollama_adapter.py
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from urllib import request

from pmm.adapters import (
    AdapterTransportError,
    GenerationResult,
    GenerationStatus,
    resolve_output_budget_tokens,
)

from pmm.adapters.spoken import SPOKEN_INSTRUCTIONS, SPOKEN_SCHEMA, spoken_result


class OllamaAdapter:
    """Ollama transport for an already complete system prompt."""

    supports_output_budget = True

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        output_budget_tokens: int | None = None,
        output_budget_source: str | None = None,
        spoken: bool = False,
        image_path: str | None = None,
        visual_cue: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("PMM_OLLAMA_MODEL", "llama3")
        self.spoken = spoken
        self.image_path = image_path
        self.visual_cue = (visual_cue or "").strip() or None
        self._vision_supported: bool | None = None
        self.base_url = base_url or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        environment_budget = os.environ.get("PMM_OUTPUT_BUDGET_TOKENS") not in (
            None,
            "",
        )
        self.output_budget_tokens = resolve_output_budget_tokens(output_budget_tokens)
        self.output_budget_source = output_budget_source or (
            "argument"
            if output_budget_tokens is not None
            else "environment" if environment_budget else "not_applicable"
        )

    def _supports_vision(self) -> bool:
        if self._vision_supported is not None:
            return self._vision_supported
        supported = False
        try:
            req = request.Request(
                f"{self.base_url.rstrip('/')}/api/show",
                data=json.dumps({"name": self.model}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with request.urlopen(req, timeout=2) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            supported = "vision" in (info.get("capabilities") or ())
        except Exception:
            supported = False
        self._vision_supported = supported
        return supported

    def generate_reply(
        self, system_prompt: str, user_prompt: str
    ) -> GenerationResult:
        output_format = SPOKEN_INSTRUCTIONS if self.spoken else ""
        image_b64 = None
        if self.image_path:
            img_file = Path(self.image_path)
            if img_file.is_file() and self._supports_vision():
                try:
                    raw = img_file.read_bytes()
                    if raw:
                        image_b64 = base64.b64encode(raw).decode("ascii")
                except OSError:
                    image_b64 = None
        visual_note = ""
        if image_b64 is not None:
            visual_note = (
                "\n\n[Live webcam view: a fresh photo from the user's webcam is attached to this "
                "turn. Describe only what is actually visible when asked or relevant."
            )
            if self.visual_cue:
                visual_note += (
                    f" Face tracker also detected {self.visual_cue} (tentative motion reading only; "
                    "do not infer agreement, intent, or mood from tracking alone)."
                )
            visual_note += "]"
        elif self.visual_cue:
            visual_note = (
                "\n\n[Camera tracker only: no webcam image is attached, so you cannot see the user. "
                f"Face tracker detected {self.visual_cue} (tentative motion reading only; do not "
                "assume agreement or mood).]"
            )
        prompt = f"{system_prompt}{output_format}{visual_note}\nUser: {user_prompt}\nAssistant:"
        prompt_measurements = {
            "adapter_system_primer_insertions": 0,
            "total_assembled_prompt_chars": len(prompt),
            "context_window_tokens": getattr(self, "context_window_tokens", None),
        }
        options = {"temperature": 0}
        if self.output_budget_tokens is not None:
            options["num_predict"] = self.output_budget_tokens
        body = {
            "model": self.model,
            "prompt": prompt,
            "options": options,
            "stream": False,
        }
        if image_b64 is not None:
            body["images"] = [image_b64]
        if self.spoken:
            body["think"] = False
            body["format"] = SPOKEN_SCHEMA
        # Record generation params deterministically
        generation_meta = {
            "provider": "ollama",
            "model": self.model,
            "temperature": 0,
            "top_p": None,
            "seed": None,
            "configured_output_budget_tokens": self.output_budget_tokens,
            "output_budget_source": self.output_budget_source,
        }
        data = json.dumps(body).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(
                req, timeout=180
            ) as resp:  # pragma: no cover (network in CI)
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise AdapterTransportError(
                type(exc).__name__,
                meta={**generation_meta, **prompt_measurements},
            ) from exc

        text = payload.get("response", "")
        if not isinstance(text, str):
            text = ""
        done = payload.get("done")
        done_reason = payload.get("done_reason")
        if done is True and done_reason == "length":
            status: GenerationStatus = "truncated"
        elif done is True and done_reason == "stop" and text.strip():
            status = "complete"
        elif done is True and done_reason == "stop":
            status = "empty"
        else:
            status = "indeterminate"

        thinking = payload.get("thinking")
        meta = {
            **generation_meta,
            **prompt_measurements,
            "done": done,
            "done_reason": done_reason,
            "prompt_eval_count": payload.get("prompt_eval_count"),
            "provider_prompt_tokens": payload.get("prompt_eval_count"),
            "eval_count": payload.get("eval_count"),
            "provider_output_tokens": payload.get("eval_count"),
            "provider_reasoning_tokens": None,
            "provider_stop_reason": done_reason,
            "length_limit_reached": done_reason == "length",
            "total_duration": payload.get("total_duration"),
            "load_duration": payload.get("load_duration"),
            "prompt_eval_duration": payload.get("prompt_eval_duration"),
            "eval_duration": payload.get("eval_duration"),
            "thinking_present": isinstance(thinking, str) and bool(thinking),
            "thinking_char_count": len(thinking) if isinstance(thinking, str) else 0,
        }
        result = GenerationResult(text=text, status=status, meta=meta)
        return spoken_result(result) if self.spoken else result
