# SPDX-License-Identifier: PMM-1.0
# Copyright (c) 2025 Scott O'Nanski

"""Decode the managed-turn dialogue envelope before PMM parses control lines."""

import json
import re
from dataclasses import replace

from pmm.adapters import GenerationResult
from pmm.core.semantic_extractor import (
    COMMITMENT_OUTCOME_PREFIX,
    COMMITMENT_REVIEW_PREFIX,
    REFLECTION_REINTERPRETATION_PREFIX,
)

SPOKEN_INSTRUCTIONS = (
    '\n\nReturn one JSON object with a "speech" string and a "controls" array of strings. '
    'Put only user-facing dialogue in "speech". Keep analysis and reasoning out of it. '
    'Put each PMM control in its own "controls" item using the existing grammar. '
    'If present, put the assistant.v1 header first in "controls".'
)
SPOKEN_SCHEMA = {
    "type": "object",
    "properties": {
        "speech": {"type": "string"},
        "controls": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["speech", "controls"],
    "additionalProperties": False,
}

JSON_PREFIXES = (
    "REFLECT:", COMMITMENT_OUTCOME_PREFIX, COMMITMENT_REVIEW_PREFIX,
    REFLECTION_REINTERPRETATION_PREFIX,
)
PREFIXES = ("COMMIT:", "CLOSE:", "CLAIM:", *JSON_PREFIXES)
HEADER_KEYS = {"intent", "outcome", "next", "self_model", "evidence_designations", "concepts"}
MARKER = re.compile(
    r"(?<!\w)(?:" + "|".join(p[:-1] for p in PREFIXES) + r")\s*:", re.IGNORECASE
)
THINK_TAG = re.compile(r"<\s*(/?)\s*think\s*>", re.IGNORECASE)
CONTROL_KEYS = HEADER_KEYS | {"speech", "controls"}
HEADER_START = re.compile(r'\{\s*"(?:' + "|".join(sorted(CONTROL_KEYS)) + r')"\s*:')
CLAIM_TYPE = re.compile(r"[^=\n]+?=\s*")
DECODER = json.JSONDecoder()


def _remove_reasoning(text: str) -> str:
    visible = []
    start = 0
    depth = 0
    for tag in THINK_TAG.finditer(text):
        if not tag[1]:
            if depth == 0:
                visible.append(text[start:tag.start()])
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                start = tag.end()
        else:
            # Some models emit only a closing tag after a reasoning preamble.
            visible.clear()
            start = tag.end()
    if depth == 0:
        visible.append(text[start:])
    return " ".join(visible)


def visible_dialogue(text: str) -> str:
    """Remove reserved PMM syntax, including controls embedded inside dialogue."""
    remaining = _remove_reasoning(text)
    visible = []
    while True:
        marker = MARKER.search(remaining)
        object_start = remaining.find("{")
        if object_start >= 0 and (not marker or object_start < marker.start()):
            try:
                obj, end = DECODER.raw_decode(remaining, object_start)
            except ValueError:
                if HEADER_START.match(remaining, object_start):
                    visible.append(remaining[:object_start])
                    break
                end = object_start + 1
            else:
                if isinstance(obj, dict) and CONTROL_KEYS.intersection(obj):
                    visible.append(remaining[:object_start])
                    remaining = remaining[end:]
                    continue
                # Inspect unrecognized objects for embedded controls as well.
                end = object_start + 1
            visible.append(remaining[:end])
            remaining = remaining[end:]
        elif marker:
            visible.append(remaining[:marker.start()])
            marker_name = marker[0][:-1].strip().upper() + ":"
            payload = remaining[marker.end():].lstrip(" \t")
            if marker_name == "CLAIM:":
                claim = CLAIM_TYPE.match(payload)
                if claim:
                    payload = payload[claim.end():]
            if marker_name in (*JSON_PREFIXES, "CLAIM:") and payload.lstrip().startswith(("{", "[")):
                try:
                    _, end = DECODER.raw_decode(payload.lstrip())
                except ValueError:
                    # An unfinished object can span lines. Its tail is ambiguous.
                    break
                remaining = payload.lstrip()[end:]
            else:
                _, newline, remaining = payload.partition("\n")
                visible.append(newline)
        else:
            visible.append(remaining)
            break
    return "".join(visible).strip()


def _control_line(line: object) -> bool:
    if not isinstance(line, str) or line.splitlines() != [line] or THINK_TAG.search(line):
        return False
    prefix, colon, value = line.partition(":")
    value = value.strip()
    if not colon or prefix + colon not in PREFIXES or not value:
        return False
    if prefix in ("COMMIT", "CLOSE"):
        return not MARKER.search(value)
    if prefix == "CLAIM":
        claim_type, equals, value = value.partition("=")
        if not equals or not claim_type.strip():
            return False
    try:
        return isinstance(json.loads(value), dict)
    except ValueError:
        return False


def spoken_result(result: GenerationResult) -> GenerationResult:
    if result.status != "complete":
        return result

    try:
        envelope = json.loads(result.text)
    except ValueError:
        envelope = None
    if isinstance(envelope, dict) and envelope.keys() == {"speech", "controls"}:
        speech, controls = envelope["speech"], envelope["controls"]
        if isinstance(speech, str) and isinstance(controls, list):
            speech = visible_dialogue(speech)
            if speech:
                header = []
                if controls and isinstance(controls[0], str) and controls[0].startswith("{"):
                    try:
                        candidate = json.loads(controls[0])
                    except ValueError:
                        candidate = None
                    if isinstance(candidate, dict) and HEADER_KEYS.intersection(candidate):
                        header.append(json.dumps(candidate, ensure_ascii=True))
                accepted = [line for line in controls if _control_line(line)]
                rejected = len(controls) - len(header) - len(accepted)
                return replace(
                    result,
                    text="\n".join([*header, speech, *accepted]),
                    meta={**result.meta, "spoken_text": speech, "rejected_spoken_controls": rejected},
                )
    return replace(result, status="indeterminate",
                   meta={**result.meta, "error_category": "invalid_spoken_response"})


class SpokenAdapter:
    """Apply the same output contract to providers without a native schema request."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def generate_reply(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        return spoken_result(self.adapter.generate_reply(system_prompt + SPOKEN_INSTRUCTIONS, user_prompt))
