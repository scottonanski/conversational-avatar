from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pmm.adapters import AdapterTransportError, GenerationResult
from pmm.adapters.ollama_adapter import OllamaAdapter
from pmm.core.event_log import EventLog
from pmm.runtime.loop import RuntimeLoop
from pmm.runtime.oneshot_cli import run_one_turn
from pmm.runtime.prompts import SYSTEM_PRIMER


class ResultAdapter:
    def __init__(self, result: GenerationResult) -> None:
        self.result = result

    def generate_reply(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        return self.result


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"response": "OK", "done": True, "done_reason": "stop"}, "complete"),
        ({"response": "", "done": True, "done_reason": "stop"}, "empty"),
        ({"response": "partial", "done": True, "done_reason": "length"}, "truncated"),
        ({"response": "text", "done": True, "done_reason": "other"}, "indeterminate"),
        ({"response": "text", "done": False}, "indeterminate"),
    ],
)
def test_ollama_classifies_generation_envelope(payload, expected_status) -> None:
    payload = {
        **payload,
        "thinking": "private reasoning",
        "eval_count": 12,
        "prompt_eval_count": 34,
    }
    adapter = OllamaAdapter(model="ornith:test")
    with patch(
        "pmm.adapters.ollama_adapter.request.urlopen",
        return_value=FakeResponse(payload),
    ) as urlopen:
        complete_system = f"{SYSTEM_PRIMER}\n\nprovider policy"
        result = adapter.generate_reply(complete_system, "user")

    assert result.status == expected_status
    assert result.text == payload["response"]
    assert result.meta["thinking_present"] is True
    assert result.meta["thinking_char_count"] == len("private reasoning")
    assert "thinking" not in result.meta
    expected_prompt = f"{complete_system}\nUser: user\nAssistant:"
    request_body = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
    assert request_body["prompt"] == expected_prompt
    assert request_body["prompt"].count(SYSTEM_PRIMER) == 1
    assert result.meta["adapter_system_primer_insertions"] == 0
    assert result.meta["total_assembled_prompt_chars"] == len(expected_prompt)
    assert result.meta["provider_prompt_tokens"] == 34


def test_openai_transmits_complete_system_prompt_without_primer_injection() -> None:
    complete_system = f"{SYSTEM_PRIMER}\n\nprovider policy"
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="OK"), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(prompt_tokens=55),
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    fake_openai = SimpleNamespace(OpenAI=lambda: client)
    with patch.dict(sys.modules, {"openai": fake_openai}):
        from pmm.adapters.openai_adapter import OpenAIAdapter

        result = OpenAIAdapter(model="test").generate_reply(complete_system, "user")

    assert captured["messages"] == [
        {"role": "system", "content": complete_system},
        {"role": "user", "content": "user"},
    ]
    assert captured["messages"][0]["content"].count(SYSTEM_PRIMER) == 1
    assert result.meta["adapter_system_primer_insertions"] == 0
    assert result.meta["provider_prompt_tokens"] == 55


def test_spoken_turn_preserves_pmm_controls_without_speaking_them(tmp_path) -> None:
    header = json.dumps(
        {"intent": "answer", "outcome": "done", "next": "listen", "self_model": "PMM"}
    )
    speech = "I can help you find the blue paper."
    marker = "COMMIT: Follow up about the blue paper."
    payload = {
        "response": json.dumps({"speech": speech, "controls": [header, marker]}),
        "thinking": "Private reasoning",
        "done": True,
        "done_reason": "stop",
    }
    with patch(
        "pmm.adapters.ollama_adapter.request.urlopen",
        return_value=FakeResponse(payload),
    ) as urlopen:
        result = run_one_turn(
            db_path=str(tmp_path / "spoken.db"),
            prompt="Can you help?",
            model="ollama:granite4.2:8b",
            spoken=True,
            include_events=True,
        )

    body = json.loads(urlopen.call_args.args[0].data)
    assert body["think"] is False
    assert body["format"]["required"] == ["speech", "controls"]
    assert body["prompt"].count(SYSTEM_PRIMER) == 1
    assert result["generation_status"] == "complete"
    assert result["assistant"] == speech
    assert result["assistant_raw"] == "\n".join([header, speech, marker])
    event = next(e for e in result["events"] if e["kind"] == "assistant_message")
    assert event["meta"]["assistant_schema"] == "assistant.v1"
    assert any(e["kind"] == "commitment_open" for e in result["events"])


def test_spoken_turn_keeps_inline_controls_out_of_playback_and_ledger(tmp_path):
    class OtherProvider:
        def generate_reply(self, system_prompt, user_prompt):
            assert system_prompt.count(SYSTEM_PRIMER) == 1
            assert '"speech" string' in system_prompt
            return GenerationResult(
                text=json.dumps({
                    "speech": (
                        '<think>Private reasoning.</think>I am doing well. '
                        'COMMITMENT_OUTCOME:{"cid":"invented"} '
                        'COMMITMENT_REVIEW:{\n"cid":"invented"} '
                        'REFLECTION_REINTERPRETATION:{"cid":"invented"}\n'
                        'COMMIT: Do not record this.\n'
                        'How are you?'
                    ),
                    "controls": [
                        "COMMIT: Follow up tomorrow.",
                        'COMMITMENT_OUTCOME:{"cid":"invented"}',
                        "COMMITMENT_REVIEW:{bad json",
                        "CLAIM:bad\nCOMMIT: Also do not record this.",
                    ],
                }),
                status="complete",
            )

    result = run_one_turn(
        db_path=str(tmp_path / "other.db"),
        prompt="How are you?",
        adapter=OtherProvider(),
        spoken=True,
        include_events=True,
    )

    assert result["generation_status"] == "complete"
    assert result["assistant"].split() == "I am doing well. How are you?".split()
    assert "Do not record" not in result["assistant_raw"]
    assert "Private reasoning" not in result["assistant_raw"]
    event = next(e for e in result["events"] if e["kind"] == "assistant_message")
    assert event["meta"]["rejected_spoken_controls"] == 2
    assert sum(e["kind"] == "commitment_open" for e in result["events"]) == 1
    assert not any(e["kind"] == "commitment_outcome" for e in result["events"])


@pytest.mark.parametrize("response", ["Unstructured text", '{"speech":"","controls":[]}'])
def test_invalid_spoken_result_is_not_promoted(tmp_path, response) -> None:
    payload = {"response": response, "done": True, "done_reason": "stop"}
    with patch(
        "pmm.adapters.ollama_adapter.request.urlopen",
        return_value=FakeResponse(payload),
    ):
        result = run_one_turn(
            db_path=str(tmp_path / "spoken.db"),
            prompt="Can you help?",
            model="ollama:granite4.2:8b",
            spoken=True,
            include_events=True,
        )

    assert result["generation_status"] == "indeterminate"
    assert result["generation_failure"]["meta"]["error_category"] == "invalid_spoken_response"
    assert not result["assistant"]
    assert not any(e["kind"] == "assistant_message" for e in result["events"])


def test_ollama_transport_error_retains_safe_request_measurements() -> None:
    adapter = OllamaAdapter(model="ornith:test")
    with patch(
        "pmm.adapters.ollama_adapter.request.urlopen",
        side_effect=TimeoutError("private transport detail"),
    ), pytest.raises(AdapterTransportError) as caught:
        adapter.generate_reply(f"{SYSTEM_PRIMER}\npolicy", "private prompt")

    assert caught.value.category == "TimeoutError"
    assert caught.value.meta["provider"] == "ollama"
    assert caught.value.meta["total_assembled_prompt_chars"] > 0
    assert "private transport detail" not in str(caught.value)


def test_openai_transport_error_retains_safe_request_measurements() -> None:
    def create(**kwargs):
        raise TimeoutError("private SDK detail")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    fake_openai = SimpleNamespace(OpenAI=lambda: client)
    with patch.dict(sys.modules, {"openai": fake_openai}), pytest.raises(
        AdapterTransportError
    ) as caught:
        from pmm.adapters.openai_adapter import OpenAIAdapter

        OpenAIAdapter(model="test").generate_reply(
            f"{SYSTEM_PRIMER}\npolicy", "private prompt"
        )

    assert caught.value.category == "TimeoutError"
    assert caught.value.meta["provider"] == "openai"
    assert caught.value.meta["total_assembled_prompt_chars"] > 0
    assert "private SDK detail" not in str(caught.value)


@pytest.mark.parametrize("status", ["empty", "truncated", "indeterminate"])
def test_failed_generation_cannot_reach_semantic_parsers(status) -> None:
    partial = (
        "Partial visible response\n"
        "COMMIT: must not persist\n"
        'CLAIM:identity_proposal={"token":"identity.Invalid"}\n'
        'REFLECT:{"summary":"must not persist"}'
    )
    adapter = ResultAdapter(
        GenerationResult(
            text=partial,
            status=status,
            meta={
                "provider": "test",
                "done_reason": "length" if status == "truncated" else "stop",
                "thinking_present": True,
                "thinking_char_count": 42,
            },
        )
    )
    log = EventLog(":memory:")
    loop = RuntimeLoop(eventlog=log, adapter=adapter, autonomy=False)

    events = loop.run_turn("trigger failure")

    failures = [e for e in events if e["kind"] == "generation_failure"]
    assert len(failures) == 1
    assert failures[0]["content"] == partial
    assert failures[0]["meta"]["status"] == status
    assert "thinking" not in failures[0]["meta"]
    forbidden = {
        "assistant_message",
        "commitment_open",
        "commitment_close",
        "claim",
        "identity_adoption",
        "reflection",
        "metrics_turn",
        "concept_bind_event",
        "concept_bind_thread",
    }
    assert not any(e["kind"] in forbidden for e in events)


def test_complete_generation_reaches_normal_processing() -> None:
    adapter = ResultAdapter(
        GenerationResult(
            text="Complete response\nCOMMIT: persist this",
            status="complete",
            meta={"provider": "test", "done_reason": "stop"},
        )
    )
    log = EventLog(":memory:")
    loop = RuntimeLoop(eventlog=log, adapter=adapter, autonomy=False)

    events = loop.run_turn("trigger success")

    assert any(e["kind"] == "assistant_message" for e in events)
    assert any(e["kind"] == "commitment_open" for e in events)
    assert not any(e["kind"] == "generation_failure" for e in events)


def test_oneshot_exposes_failure_without_assistant_message() -> None:
    adapter = ResultAdapter(
        GenerationResult(
            text="unfinished partial response",
            status="truncated",
            meta={"provider": "test", "done_reason": "length"},
        )
    )

    result = run_one_turn(
        db_path=":memory:",
        prompt="trigger truncation",
        adapter=adapter,
        include_events=True,
    )

    assert result["assistant"] == ""
    assert result["assistant_raw"] == ""
    assert result["generation_status"] == "truncated"
    assert result["generation_failure"]["partial_response"] == (
        "unfinished partial response"
    )
    assert not any(e["kind"] == "assistant_message" for e in result["events"])
