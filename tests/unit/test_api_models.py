"""Tests for golem.api.models."""

from golem.api.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    HealthResponse,
    ModelObject,
)
from golem.health.models import HealthState, HealthStatus
from golem.llm.models import TokenUsage

# ---------------------------------------------------------------------------
# ChatCompletionRequest
# ---------------------------------------------------------------------------


def test_request_defaults() -> None:
    req = ChatCompletionRequest(model="quick", messages=[])
    assert req.stream is False
    assert req.temperature == 0.7
    assert req.max_tokens is None


def test_request_stream_true() -> None:
    req = ChatCompletionRequest(model="quick", messages=[], stream=True)
    assert req.stream is True


def test_request_max_tokens() -> None:
    req = ChatCompletionRequest(model="quick", messages=[], max_tokens=512)
    assert req.max_tokens == 512


def test_request_messages_preserved() -> None:
    msgs = [{"role": "user", "content": "Hello"}]
    req = ChatCompletionRequest(model="quick", messages=msgs)
    assert req.messages == msgs


def test_request_stream_options_absent_or_null_means_no_usage() -> None:
    absent = ChatCompletionRequest.model_validate({"model": "q", "messages": []})
    null = ChatCompletionRequest.model_validate(
        {"model": "q", "messages": [], "stream_options": None}
    )
    null_flag = ChatCompletionRequest.model_validate(
        {"model": "q", "messages": [], "stream_options": {"include_usage": None}}
    )
    assert absent.stream_options is None
    assert null.stream_options is None
    assert null_flag.stream_options is not None
    assert not null_flag.stream_options.include_usage


def test_request_stream_options_include_usage_parsed_and_unknown_keys_ignored() -> None:
    req = ChatCompletionRequest.model_validate(
        {
            "model": "q",
            "messages": [],
            "stream": True,
            "stream_options": {"include_usage": True, "include_obfuscation": False},
        }
    )
    assert req.stream_options is not None
    assert req.stream_options.include_usage is True


# ---------------------------------------------------------------------------
# ChatCompletionChoice
# ---------------------------------------------------------------------------


def test_choice_defaults() -> None:
    choice = ChatCompletionChoice(message={"role": "assistant", "content": "Hi"})
    assert choice.index == 0
    assert choice.finish_reason == "stop"


def test_choice_message_preserved() -> None:
    msg = {"role": "assistant", "content": "42"}
    choice = ChatCompletionChoice(message=msg)
    assert choice.message == msg


# ---------------------------------------------------------------------------
# ChatCompletionResponse
# ---------------------------------------------------------------------------


def test_response_defaults() -> None:
    resp = ChatCompletionResponse(
        id="chatcmpl-123",
        model="quick",
        choices=[ChatCompletionChoice(message={"role": "assistant", "content": "Hi"})],
    )
    assert resp.object == "chat.completion"
    assert resp.usage is None


def test_completion_usage_from_token_usage_copies_the_split() -> None:
    usage = CompletionUsage.from_token_usage(
        TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    )
    assert usage.model_dump() == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
    }


def test_response_serialises_usage_in_openai_shape() -> None:
    resp = ChatCompletionResponse(
        id="chatcmpl-u",
        model="quick",
        choices=[ChatCompletionChoice(message={"role": "assistant", "content": "Hi"})],
        usage=CompletionUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )
    assert resp.model_dump()["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


def test_response_serialises() -> None:
    resp = ChatCompletionResponse(
        id="chatcmpl-abc",
        model="quick",
        choices=[ChatCompletionChoice(message={"role": "assistant", "content": "Done"})],
    )
    data = resp.model_dump()
    assert data["id"] == "chatcmpl-abc"
    assert data["choices"][0]["message"]["content"] == "Done"


# ---------------------------------------------------------------------------
# ModelObject
# ---------------------------------------------------------------------------


def test_model_object_defaults() -> None:
    obj = ModelObject(id="Golem Quick")
    assert obj.object == "model"
    assert obj.owned_by == "golem"


def test_model_object_id_preserved() -> None:
    obj = ModelObject(id="Golem Research")
    assert obj.id == "Golem Research"


# ---------------------------------------------------------------------------
# HealthResponse
# ---------------------------------------------------------------------------


def test_health_response_serialises() -> None:
    resp = HealthResponse(
        status="degraded",
        components={"qwen-27b": HealthStatus(status=HealthState.UNAVAILABLE)},
    )
    data = resp.model_dump(mode="json")
    assert data["status"] == "degraded"
    assert data["components"]["qwen-27b"]["status"] == "unavailable"


def test_health_response_empty_components() -> None:
    resp = HealthResponse(status="ok", components={})
    assert resp.model_dump(mode="json") == {"status": "ok", "components": {}}
