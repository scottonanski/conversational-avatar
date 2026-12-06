# SPDX-License-Identifier: PMM-1.0
# Copyright (c) 2025 Scott O'Nanski

# Path: pmm/adapters/dummy_adapter.py
"""Deterministic dummy chat adapter for tests.

Echoes user input and emits a single well-formed commitment line.
"""

from __future__ import annotations

import json

from pmm.adapters import GenerationResult
from pmm.adapters.spoken import spoken_result


class DummyAdapter:
    def __init__(self, spoken: bool = False) -> None:
        self.spoken = spoken

    def generate_reply(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        speech = f"Echo: {user_prompt}"
        control = "COMMIT: note this item"
        if self.spoken:
            text = json.dumps({"speech": speech, "controls": [control]})
        else:
            text = f"{speech}\n{control}"
        result = GenerationResult(
            text=text,
            status="complete",
            meta={"provider": "dummy"},
        )
        return spoken_result(result) if self.spoken else result

    # Deterministic latency hint for diagnostics (ms)
    deterministic_latency_ms: int = 0
