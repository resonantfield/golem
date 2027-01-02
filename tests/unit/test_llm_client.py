"""Tests for golem.llm.client.LLMClient.

HTTP responses are mocked with respx so no real server is needed.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from golem.config import BackendConfig
from golem.exceptions import (
    LLMClientError,
    LLMIncompleteStreamError,
    LLMStallError,
    LLMTimeoutError,
)
from golem.health.models import HealthReason, HealthState
from golem.llm.client import LLMClient
from golem.llm.models import ThinkingBudget, ToolSchema
from golem.llm.usage import activate_usage_tally, deactivate_usage_tally

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

BASE_URL = "http://test-backend:8080/v1"
HEALTH_URL = "http://test-backend:8080/health"
COMPLETIONS_URL = f"{BASE_URL}/chat/completions"


@pytest.fixture
def config() -> BackendConfig:
    """Plain text backend with no reasoning format."""
    return BackendConfig(
        url=BASE_URL,
        model_name="test-model",
        capabilities=frozenset({"text"}),
        server_type="llama-server",
    )


@pytest.fixture
def deepseek_config() -> BackendConfig:
    """Backend configured to emit deepseek reasoning traces."""
    return BackendConfig(
        url=BASE_URL,
        model_name="test-model",
        capabilities=frozenset({"text", "reasoning"}),
        reasoning_format="deepseek",
        server_type="llama-server",
    )


def test_build_payload_carries_structured_output_when_supported() -> None:
    """The request carries the schema only when the backend declares support."""
    schema = {"type": "object", "properties": {"content": {"type": "string"}}}
    supported = LLMClient(
        name="tr",
        config=BackendConfig(
            url=BASE_URL,
            model_name="m",
            capabilities=frozenset({"text"}),
            server_type="vllm",
            supports_structured_output=True,
        ),
    )
    payload = supported._build_payload(  # noqa: SLF001 -- assert the wired request body
        [HumanMessage(content="q")], None, 0.2, 3000, schema
    )
    assert payload["structured_outputs"] == {"json": schema}

    unsupported = LLMClient(
        name="spark",
        config=BackendConfig(
            url=BASE_URL,
            model_name="m",
            capabilities=frozenset({"text"}),
            server_type="llama-server",
            supports_structured_output=False,
        ),
    )
    payload_omitted = unsupported._build_payload(  # noqa: SLF001
        [HumanMessage(content="q")], None, 0.2, 3000, schema
    )
    assert "structured_outputs" not in payload_omitted


def test_client_timeout_reflects_config_value() -> None:
    """The client's httpx timeout comes from the backend config, not a constant."""
    config = BackendConfig(
        url=BASE_URL,
        model_name="test-model",
        capabilities=frozenset({"text"}),
        server_type="llama-server",
        llm_request_timeout_seconds=123.0,
    )
    client = LLMClient(name="test-backend", config=config)
    assert client._http.timeout.read == 123.0  # noqa: SLF001 -- assert the wired timeout


@pytest.fixture
def client(config: BackendConfig) -> LLMClient:
    return LLMClient(name="test-backend", config=config, timeout=5.0)


@pytest.fixture
def deepseek_client(deepseek_config: BackendConfig) -> LLMClient:
    return LLMClient(name="test-backend", config=deepseek_config, timeout=5.0)


def make_completion_response(
    content: str,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
) -> dict[str, Any]:
    """Build a minimal OpenAI-format chat completion response dict."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


def test_backend_name_property(client: LLMClient) -> None:
    assert client.backend_name == "test-backend"


def test_capabilities_property(client: LLMClient) -> None:
    assert client.capabilities == frozenset({"text"})


# ---------------------------------------------------------------------------
# chat() -- success paths
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_returns_ai_message(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("Hello!"))
    )
    ai_msg, usage = await client.chat([HumanMessage(content="Hi")])

    assert isinstance(ai_msg, AIMessage)
    assert ai_msg.content == "Hello!"
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 30


@respx.mock
async def test_chat_with_system_message(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("Sure"))
    )
    await client.chat([SystemMessage(content="Be helpful"), HumanMessage(content="Help")])

    sent = json.loads(route.calls[0].request.content)
    assert sent["messages"][0]["role"] == "system"
    assert sent["messages"][1]["role"] == "user"


@respx.mock
async def test_chat_sends_temperature_and_model(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    await client.chat([HumanMessage(content="x")], temperature=0.3)

    sent = json.loads(route.calls[0].request.content)
    assert sent["temperature"] == 0.3
    assert sent["model"] == "test-model"


@respx.mock
async def test_chat_sends_max_tokens_when_given(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    await client.chat([HumanMessage(content="x")], max_tokens=512)

    sent = json.loads(route.calls[0].request.content)
    assert sent["max_tokens"] == 512


@respx.mock
async def test_chat_omits_max_tokens_when_none(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    await client.chat([HumanMessage(content="x")])

    sent = json.loads(route.calls[0].request.content)
    assert "max_tokens" not in sent


@respx.mock
async def test_chat_sends_tool_schemas(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    tools = [ToolSchema(function={"name": "calc", "description": "d", "parameters": {}})]
    await client.chat([HumanMessage(content="x")], tools=tools)

    sent = json.loads(route.calls[0].request.content)
    assert len(sent["tools"]) == 1
    assert sent["tools"][0]["function"]["name"] == "calc"


# ---------------------------------------------------------------------------
# chat() -- tool call response
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_parses_tool_calls(client: LLMClient) -> None:
    raw_tool_calls = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
        }
    ]
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=make_completion_response("", tool_calls=raw_tool_calls)
        )
    )
    ai_msg, _ = await client.chat([HumanMessage(content="What is 1+1?")])

    assert len(ai_msg.tool_calls) == 1
    tc = ai_msg.tool_calls[0]
    assert tc["id"] == "call_abc"
    assert tc["name"] == "calculator"
    assert tc["args"] == {"expression": "1+1"}


@respx.mock
async def test_chat_sends_tool_message_correctly(client: LLMClient) -> None:
    """ToolMessage in conversation history must map to role=tool with tool_call_id."""
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("done"))
    )
    tool_msg = ToolMessage(content="42", tool_call_id="call_abc")
    await client.chat([tool_msg])

    sent = json.loads(route.calls[0].request.content)
    assert sent["messages"][0]["role"] == "tool"
    assert sent["messages"][0]["tool_call_id"] == "call_abc"
    assert sent["messages"][0]["content"] == "42"


@respx.mock
async def test_chat_sends_ai_message_with_tool_calls(client: LLMClient) -> None:
    """AIMessage with tool_calls in history must include them in the wire payload."""
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("done"))
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "calc", "args": {"expression": "2+2"}, "type": "tool_call"}
        ],
    )
    await client.chat([ai_msg])

    sent = json.loads(route.calls[0].request.content)
    msg = sent["messages"][0]
    assert msg["role"] == "assistant"
    assert msg["tool_calls"][0]["function"]["name"] == "calc"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"expression": "2+2"}


# ---------------------------------------------------------------------------
# chat() -- deepseek reasoning extraction
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_deepseek_extracts_thinking(deepseek_client: LLMClient) -> None:
    content = "<think>Let me reason about this.</think>The answer is 42."
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response(content))
    )
    ai_msg, _ = await deepseek_client.chat([HumanMessage(content="What is the answer?")])

    assert ai_msg.content == "The answer is 42."
    assert ai_msg.additional_kwargs["reasoning_content"] == "Let me reason about this."


@respx.mock
async def test_chat_deepseek_no_think_block_unchanged(deepseek_client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("Plain answer."))
    )
    ai_msg, _ = await deepseek_client.chat([HumanMessage(content="hello")])

    assert ai_msg.content == "Plain answer."
    assert "reasoning_content" not in ai_msg.additional_kwargs


@respx.mock
async def test_chat_no_deepseek_leaves_think_tags_intact(client: LLMClient) -> None:
    content = "<think>internal</think>response"
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response(content))
    )
    ai_msg, _ = await client.chat([HumanMessage(content="hi")])

    # Without deepseek format, <think> tags are not stripped
    assert "<think>" in str(ai_msg.content)
    assert "reasoning_content" not in ai_msg.additional_kwargs


# ---------------------------------------------------------------------------
# chat() -- error paths
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_raises_llm_client_error_on_http_500(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(500))
    with pytest.raises(LLMClientError) as exc_info:
        await client.chat([HumanMessage(content="hello")])

    assert exc_info.value.backend_name == "test-backend"
    assert exc_info.value.status_code == 500


@respx.mock
async def test_chat_raises_llm_client_error_on_http_404(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(404))
    with pytest.raises(LLMClientError) as exc_info:
        await client.chat([HumanMessage(content="hello")])

    assert exc_info.value.status_code == 404


@respx.mock
async def test_chat_http_error_surfaces_response_body(
    client: LLMClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Red-first: LLMClientError discards the HTTP response body today, which has
    obscured production incidents. A 400 with a JSON error body must surface that
    body in the raised error message and in an error log event."""
    body = {"error": {"message": "System message must be at the beginning", "code": 400}}
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(400, json=body))

    with (
        caplog.at_level(logging.ERROR, logger="golem.llm.client"),
        pytest.raises(LLMClientError) as exc_info,
    ):
        await client.chat([HumanMessage(content="hello")])

    assert exc_info.value.status_code == 400
    assert "System message must be at the beginning" in str(exc_info.value)
    record = next(r for r in caplog.records if r.getMessage() == "chat request failed")
    assert "System message must be at the beginning" in record.__dict__["response_body"]
    assert record.__dict__["status_code"] == 400


@respx.mock
async def test_chat_http_error_carries_the_truncated_body_as_an_attribute(
    client: LLMClient,
) -> None:
    """The body reaches the exception as ``response_body``, cut like the message's copy."""
    text = "maximum context length " + "x" * 2000
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(400, text=text))

    with pytest.raises(LLMClientError) as exc_info:
        await client.chat([HumanMessage(content="hello")])

    assert exc_info.value.response_body == text[:500]
    assert str(exc_info.value) == f"HTTP 400 from 'test-backend': {text[:500]}"


@respx.mock
async def test_chat_raises_llm_timeout_error(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(side_effect=httpx.TimeoutException("timed out"))
    with pytest.raises(LLMTimeoutError) as exc_info:
        await client.chat([HumanMessage(content="hello")])

    assert exc_info.value.backend_name == "test-backend"
    assert exc_info.value.status_code is None


# ---------------------------------------------------------------------------
# chat_stream()
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_stream_yields_lines(client: LLMClient) -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(200, text=sse_body))
    lines = [line async for line in client.chat_stream([HumanMessage(content="hi")])]

    assert len(lines) == 3
    assert "Hello" in lines[0]
    assert "[DONE]" in lines[2]


@respx.mock
async def test_chat_stream_sends_stream_true(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, text="data: [DONE]\n\n")
    )
    async for _ in client.chat_stream([HumanMessage(content="hi")]):
        pass

    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True


@respx.mock
async def test_chat_stream_raises_on_http_error(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(LLMClientError) as exc_info:
        async for _ in client.chat_stream([HumanMessage(content="hi")]):
            pass

    assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# health_check()
# ---------------------------------------------------------------------------


@respx.mock
async def test_health_check_available_on_200(client: LLMClient) -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200))
    status = await client.health_check()
    assert status.status is HealthState.AVAILABLE
    assert status.reason is None
    assert status.latency_ms is not None
    # The result is cached on the client.
    assert client.health is status


@respx.mock
async def test_health_check_unavailable_on_non_200(client: LLMClient) -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(503))
    status = await client.health_check()
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.ERROR


@respx.mock
async def test_health_check_unreachable_on_network_error(client: LLMClient) -> None:
    respx.get(HEALTH_URL).mock(side_effect=httpx.ConnectError("refused"))
    status = await client.health_check()
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.UNREACHABLE


@respx.mock
async def test_health_check_strips_v1_suffix(client: LLMClient) -> None:
    route = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200))
    await client.health_check()
    assert route.called
    assert str(route.calls[0].request.url) == HEALTH_URL


# ---------------------------------------------------------------------------
# mark_unavailable()
# ---------------------------------------------------------------------------


def test_mark_unavailable_sets_health_without_network(client: LLMClient) -> None:
    client.mark_unavailable(HealthReason.UNREACHABLE)
    assert client.health.status is HealthState.UNAVAILABLE
    assert client.health.reason is HealthReason.UNREACHABLE
    assert client.health.checked_at is not None


def test_mark_unavailable_defaults_to_unreachable(client: LLMClient) -> None:
    client.mark_unavailable()
    assert client.health.reason is HealthReason.UNREACHABLE


# ---------------------------------------------------------------------------
# Streaming supervisor path (stall-bounded aggregation) -- section 1
# ---------------------------------------------------------------------------


def _sse(obj: dict[str, Any]) -> bytes:
    """Encode one OpenAI-style streaming chunk as an SSE ``data:`` frame."""
    return f"data: {json.dumps(obj)}\n\n".encode()


_SSE_DONE = b"data: [DONE]\n\n"


class _DelayedSSEStream(httpx.AsyncByteStream):
    """An async byte stream that yields SSE frames with per-frame delays.

    The delay before a frame lets a test open a silence gap the client's stall
    clock must catch; ``asyncio.sleep`` is cancelled cleanly when the client
    aborts the stall.
    """

    def __init__(self, frames: list[bytes], gaps: list[float]) -> None:
        self._frames = frames
        self._gaps = gaps

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for gap, frame in zip(self._gaps, self._frames, strict=True):
            if gap:
                await asyncio.sleep(gap)
            yield frame

    async def aclose(self) -> None:
        return None


def _stream_response(frames: list[bytes], gaps: list[float] | None = None) -> httpx.Response:
    """Build a streaming SSE response, optionally pacing frames with gaps."""
    gaps = gaps if gaps is not None else [0.0] * len(frames)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_DelayedSSEStream(frames, gaps),
    )


@respx.mock
async def test_streaming_aggregates_content_only(deepseek_client: LLMClient) -> None:
    frames = [
        _sse({"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]}),
        _sse({"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]}),
        _sse(
            {
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
        ),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, usage = await deepseek_client.chat(
        [HumanMessage(content="hi")], stall_timeout_seconds=5.0
    )

    assert msg.content == "Hello"
    assert "reasoning_content" not in msg.additional_kwargs
    assert msg.tool_calls == []
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (3, 2, 5)


@respx.mock
async def test_streaming_aggregates_reasoning_and_content(deepseek_client: LLMClient) -> None:
    frames = [
        _sse({"choices": [{"delta": {"reasoning_content": "let me "}}]}),
        _sse({"choices": [{"delta": {"reasoning_content": "think"}}]}),
        _sse({"choices": [{"delta": {"content": "The answer."}, "finish_reason": "stop"}]}),
        _sse({"choices": [], "usage": {"total_tokens": 9}}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, usage = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.content == "The answer."
    assert msg.additional_kwargs["reasoning_content"] == "let me think"
    assert usage.total_tokens == 9


@respx.mock
async def test_streaming_aggregates_multichunk_tool_calls(deepseek_client: LLMClient) -> None:
    frames = [
        _sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "web_search", "arguments": '{"q": '},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
        _sse(
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ),
        _sse({"choices": [], "usage": {"total_tokens": 4}}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0]["id"] == "call_1"
    assert msg.tool_calls[0]["name"] == "web_search"
    assert msg.tool_calls[0]["args"] == {"q": "x"}


@respx.mock
async def test_streaming_shape_equals_non_streaming_field_for_field(
    deepseek_client: LLMClient,
) -> None:
    """The streamed result matches the non-streaming parse of the same logical
    response field for field: text, reasoning, tool_calls, and usage."""
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"q": "x"}'},
    }
    # Non-streaming: one response with inline reasoning and a tool call.
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200,
            json=make_completion_response(
                "<think>reason</think>Final",
                tool_calls=[tool_call],
                prompt_tokens=10,
                completion_tokens=20,
            ),
        )
    )
    ns_msg, ns_usage = await deepseek_client.chat([HumanMessage(content="q")])

    # Streaming: the same content split into deltas, reasoning on its own channel.
    frames = [
        _sse({"choices": [{"delta": {"reasoning_content": "reason"}}]}),
        _sse({"choices": [{"delta": {"content": "Final"}}]}),
        _sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "web_search", "arguments": '{"q": "x"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ),
        _sse(
            {
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }
        ),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
    s_msg, s_usage = await deepseek_client.chat(
        [HumanMessage(content="q")], stall_timeout_seconds=5.0
    )

    assert s_msg.content == ns_msg.content
    assert s_msg.additional_kwargs.get("reasoning_content") == ns_msg.additional_kwargs.get(
        "reasoning_content"
    )
    assert s_msg.tool_calls == ns_msg.tool_calls
    assert s_usage == ns_usage


@respx.mock
async def test_streaming_stall_raises_with_progress_payload(deepseek_client: LLMClient) -> None:
    """A stream silent past the threshold raises LLMStallError carrying the gap
    and the progress aggregated before the silence."""
    frames = [
        _sse({"choices": [{"delta": {"content": "partial"}}]}),
        _sse({"choices": [{"delta": {"content": "never arrives"}}]}),
    ]
    # The second frame is delayed far past the stall threshold.
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames, gaps=[0.0, 5.0]))

    with pytest.raises(LLMStallError) as exc_info:
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=0.2)

    err = exc_info.value
    assert err.backend_name == "test-backend"
    assert err.events_received == 1
    assert err.chars_aggregated == len("partial")
    assert err.seconds_since_last_event >= 0.2


@respx.mock
async def test_streaming_slow_but_ticking_completes(deepseek_client: LLMClient) -> None:
    """A stream whose events keep ticking under the threshold completes, even
    though its total duration exceeds the per-event threshold: the bound is
    liveness, not duration."""
    frames = [_sse({"choices": [{"delta": {"content": str(i)}}]}) for i in range(6)]
    frames.append(_sse({"choices": [], "usage": {"total_tokens": 6}}))
    frames.append(_SSE_DONE)
    # Six 0.03s gaps sum to ~0.18s, well over the 0.1s per-event threshold, yet
    # no single gap trips it.
    gaps = [0.03] * len(frames)
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames, gaps=gaps))

    msg, usage = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=0.1)

    assert msg.content == "012345"
    assert usage.total_tokens == 6


# ---------------------------------------------------------------------------
# Reasoning-strip hardening at the client seam -- section 4
# ---------------------------------------------------------------------------


def test_extract_reasoning_strips_stray_leading_close_tag(deepseek_client: LLMClient) -> None:
    """Red-first: a template-pre-opened reasoning block leaves a stray leading
    </think> with no opening <think>. Today the closed-pair regex misses it and
    the contamination (with a JSON decoy inside) flows into brace extraction; the
    real object after </think> must survive as clean content."""
    text = (
        'weigh {"kind": "answer"} versus a plan, decide to plan.'
        '</think>{"kind": "plan", "plan": "p", "subtasks": []}'
    )
    cleaned, reasoning = deepseek_client._extract_reasoning(text)  # noqa: SLF001

    assert cleaned == '{"kind": "plan", "plan": "p", "subtasks": []}'
    assert reasoning is not None
    assert "decide to plan" in reasoning


def test_extract_reasoning_strips_unterminated_open_tag(deepseek_client: LLMClient) -> None:
    """An unterminated <think> (opened, never closed) strips from the tag to the
    end of text into reasoning."""
    text = "prefix<think>reasoning that runs to the very end with no close"
    cleaned, reasoning = deepseek_client._extract_reasoning(text)  # noqa: SLF001

    assert cleaned == "prefix"
    assert reasoning == "reasoning that runs to the very end with no close"


def test_extract_reasoning_wellformed_pair_unchanged(deepseek_client: LLMClient) -> None:
    """A well-formed pair strips exactly as before."""
    cleaned, reasoning = deepseek_client._extract_reasoning(  # noqa: SLF001
        "<think>the reasoning</think>the answer"
    )
    assert cleaned == "the answer"
    assert reasoning == "the reasoning"


def test_extract_reasoning_idempotent_on_clean_text(deepseek_client: LLMClient) -> None:
    """Stripping already-clean text is a no-op, and stays a no-op when repeated."""
    clean = "a normal answer with no tags at all"
    once = deepseek_client._extract_reasoning(clean)  # noqa: SLF001
    assert once == (clean, None)
    twice = deepseek_client._extract_reasoning(once[0])  # noqa: SLF001
    assert twice == (clean, None)


@respx.mock
async def test_streaming_strips_contaminated_reasoning_at_the_seam(
    deepseek_client: LLMClient,
) -> None:
    """The streaming aggregator normalizes the assembled text after completion, so
    contaminated model output (a stray leading close-tag with a JSON decoy) is
    stripped at the seam. Whatever the graph resends downstream (the repair turn)
    is therefore already clean."""
    frames = [
        _sse({"choices": [{"delta": {"content": 'musing {"decoy": 1} then decide.</think>'}}]}),
        _sse({"choices": [{"delta": {"content": '{"kind": "plan"}'}}]}),
        _sse({"choices": [], "usage": {"total_tokens": 3}}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.content == '{"kind": "plan"}'  # clean, ready for brace extraction
    assert "decoy" in msg.additional_kwargs["reasoning_content"]  # decoy quarantined in reasoning


# ---------------------------------------------------------------------------
# Dual-key reasoning capture
#
# llama.cpp emits `reasoning_content`; vLLM 0.22.1 renamed it to `reasoning` to
# follow OpenAI's chain-of-thought guidance. Both serve the worker pool, so both
# keys are read, `reasoning` first. The internal key on additional_kwargs stays
# `reasoning_content` so no caller changes.
# ---------------------------------------------------------------------------


def _with_reasoning(
    content: str,
    tool_calls: list[dict[str, Any]] | None = None,
    **reasoning_fields: str,
) -> dict[str, Any]:
    """Build a completion response carrying reasoning under the given wire key(s)."""
    payload = make_completion_response(content, tool_calls=tool_calls)
    payload["choices"][0]["message"].update(reasoning_fields)
    return payload


_TOOL_CALL = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "baltic dry index"}'},
    }
]


def _reasoning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return the reasoning log records, selected by field rather than message text."""
    return [r for r in caplog.records if hasattr(r, "wire_reasoning_key")]


@respx.mock
async def test_non_streaming_reads_the_vllm_reasoning_key(deepseek_client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=_with_reasoning("Answer.", reasoning="vLLM thought.")
        )
    )
    msg, _ = await deepseek_client.chat([HumanMessage(content="q")])

    assert msg.additional_kwargs["reasoning_content"] == "vLLM thought."
    assert msg.content == "Answer."


@respx.mock
async def test_non_streaming_reads_the_llamacpp_reasoning_key(
    deepseek_client: LLMClient,
) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=_with_reasoning("Answer.", reasoning_content="llama.cpp thought.")
        )
    )
    msg, _ = await deepseek_client.chat([HumanMessage(content="q")])

    assert msg.additional_kwargs["reasoning_content"] == "llama.cpp thought."


@respx.mock
async def test_reasoning_key_wins_when_both_are_present(deepseek_client: LLMClient) -> None:
    """A server emitting both is emitting the new name authoritatively."""
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200,
            json=_with_reasoning("Answer.", reasoning="new key", reasoning_content="old key"),
        )
    )
    msg, _ = await deepseek_client.chat([HumanMessage(content="q")])

    assert msg.additional_kwargs["reasoning_content"] == "new key"


@respx.mock
async def test_streaming_accumulates_the_vllm_reasoning_key(deepseek_client: LLMClient) -> None:
    frames = [
        _sse({"choices": [{"delta": {"reasoning": "let me "}}]}),
        _sse({"choices": [{"delta": {"reasoning": "think"}}]}),
        _sse({"choices": [{"delta": {"content": "Answer."}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.additional_kwargs["reasoning_content"] == "let me think"
    assert msg.content == "Answer."


@respx.mock
async def test_streaming_accumulates_the_llamacpp_reasoning_key(
    deepseek_client: LLMClient,
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"reasoning_content": "let me "}}]}),
        _sse({"choices": [{"delta": {"reasoning_content": "think"}}]}),
        _sse({"choices": [{"delta": {"content": "Answer."}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.additional_kwargs["reasoning_content"] == "let me think"


@respx.mock
async def test_server_reasoning_survives_without_deepseek_format(client: LLMClient) -> None:
    """The gate defect: reasoning_format governs the inline strip, not a server field.

    Inert today because every research backend sets deepseek, but it would
    silently drop reasoning on any backend added without it.
    """
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=_with_reasoning("Answer.", reasoning="server side"))
    )
    msg, _ = await client.chat([HumanMessage(content="q")])

    assert msg.additional_kwargs["reasoning_content"] == "server side"


@respx.mock
async def test_inline_strip_stays_gated_while_the_server_field_is_not(
    client: LLMClient,
) -> None:
    """The restructure must ungate only the server field.

    With a non-deepseek format the <think> tags stay in content, and only the
    server-supplied reasoning is captured.
    """
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200,
            json=_with_reasoning("<think>inline</think>Answer.", reasoning="server side"),
        )
    )
    msg, _ = await client.chat([HumanMessage(content="q")])

    assert "<think>inline</think>" in str(msg.content)  # not stripped
    assert msg.additional_kwargs["reasoning_content"] == "server side"  # inline not merged in


@respx.mock
async def test_reasoning_log_names_the_vllm_wire_key(
    deepseek_client: LLMClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The logged key is what makes a future rename visible as a change."""
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=_with_reasoning("Answer.", tool_calls=_TOOL_CALL, reasoning="why I searched")
        )
    )
    with caplog.at_level(logging.DEBUG, logger="golem.llm.client"):
        await deepseek_client.chat([HumanMessage(content="q")])

    records = _reasoning_records(caplog)
    assert len(records) == 1
    assert records[0].wire_reasoning_key == "reasoning"
    assert records[0].reasoning == "why I searched"
    assert records[0].levelno == logging.DEBUG
    # The decision the reasoning produced rides the same record.
    assert "web_search" in str(records[0].tool_calls)
    assert "baltic dry index" in str(records[0].tool_calls)


@respx.mock
async def test_reasoning_log_names_the_llamacpp_wire_key(
    deepseek_client: LLMClient, caplog: pytest.LogCaptureFixture
) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=_with_reasoning("Answer.", reasoning_content="spark thought")
        )
    )
    with caplog.at_level(logging.DEBUG, logger="golem.llm.client"):
        await deepseek_client.chat([HumanMessage(content="q")])

    records = _reasoning_records(caplog)
    assert len(records) == 1
    assert records[0].wire_reasoning_key == "reasoning_content"


@respx.mock
async def test_streaming_log_names_the_observed_wire_key_not_the_synthetic_one(
    deepseek_client: LLMClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The streaming path rebuilds a synthetic message keyed reasoning_content.

    Without the observed key threaded through, a vLLM stream would be logged as
    llama.cpp-shaped and the rename would stay invisible.
    """
    frames = [
        _sse({"choices": [{"delta": {"reasoning": "streamed thought"}}]}),
        _sse({"choices": [{"delta": {"content": "Answer."}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    with caplog.at_level(logging.DEBUG, logger="golem.llm.client"):
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    records = _reasoning_records(caplog)
    assert len(records) == 1
    assert records[0].wire_reasoning_key == "reasoning"


@respx.mock
async def test_response_without_reasoning_logs_nothing(
    deepseek_client: LLMClient, caplog: pytest.LogCaptureFixture
) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("Plain answer."))
    )
    with caplog.at_level(logging.DEBUG, logger="golem.llm.client"):
        msg, _ = await deepseek_client.chat([HumanMessage(content="q")])

    assert _reasoning_records(caplog) == []
    assert "reasoning_content" not in msg.additional_kwargs


# ---------------------------------------------------------------------------
# Finalize-salvage request fields and finish_reason surfacing
# ---------------------------------------------------------------------------


def test_build_payload_carries_sampling_and_template_kwargs_only_when_set(
    client: LLMClient,
) -> None:
    """top_p/top_k/presence_penalty/chat_template_kwargs serialize only when not None."""
    with_fields = client._build_payload(  # noqa: SLF001 -- assert the wired request body
        [HumanMessage(content="q")],
        None,
        0.7,
        8192,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.0,
        chat_template_kwargs={"enable_thinking": False},
    )
    assert with_fields["top_p"] == 0.95
    assert with_fields["top_k"] == 20
    assert with_fields["presence_penalty"] == 1.0
    assert with_fields["chat_template_kwargs"] == {"enable_thinking": False}

    without = client._build_payload([HumanMessage(content="q")], None, 0.7, None)  # noqa: SLF001
    for field in ("top_p", "top_k", "presence_penalty", "chat_template_kwargs"):
        assert field not in without


@respx.mock
async def test_chat_sends_new_fields_on_the_wire_only_when_set(client: LLMClient) -> None:
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    await client.chat(
        [HumanMessage(content="q")],
        presence_penalty=1.0,
        chat_template_kwargs={"enable_thinking": False},
    )
    body = json.loads(route.calls[0].request.content)
    assert body["presence_penalty"] == 1.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "top_p" not in body and "top_k" not in body

    await client.chat([HumanMessage(content="q")])
    body_default = json.loads(route.calls[1].request.content)
    for field in ("top_p", "top_k", "presence_penalty", "chat_template_kwargs"):
        assert field not in body_default


@respx.mock
async def test_chat_surfaces_finish_reason_on_response_metadata(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    msg, usage = await client.chat([HumanMessage(content="q")])
    assert msg.response_metadata["finish_reason"] == "stop"
    assert usage.completion_tokens == 20


@respx.mock
async def test_chat_finish_reason_none_when_backend_omits_it(client: LLMClient) -> None:
    response = make_completion_response("ok")
    del response["choices"][0]["finish_reason"]
    del response["usage"]
    respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=response))
    msg, usage = await client.chat([HumanMessage(content="q")])
    assert msg.response_metadata["finish_reason"] is None
    assert usage.completion_tokens == 0  # the established TokenUsage shape


@respx.mock
async def test_streaming_surfaces_finish_reason_on_response_metadata(
    deepseek_client: LLMClient,
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"content": "Hi"}, "finish_reason": "length"}]}),
        _sse({"choices": [], "usage": {"completion_tokens": 2, "total_tokens": 5}}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
    msg, usage = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
    assert msg.response_metadata["finish_reason"] == "length"
    assert usage.completion_tokens == 2


# ---------------------------------------------------------------------------
# Request usage tally (golem.llm.usage)
# ---------------------------------------------------------------------------


@respx.mock
async def test_chat_records_usage_into_the_active_request_tally(client: LLMClient) -> None:
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=make_completion_response("ok", prompt_tokens=11, completion_tokens=4)
        )
    )
    tally, token = activate_usage_tally()
    try:
        await client.chat([HumanMessage(content="q")])
    finally:
        deactivate_usage_tally(token)

    snapshot = tally.snapshot()
    assert (snapshot.prompt_tokens, snapshot.completion_tokens, snapshot.total_tokens) == (
        11,
        4,
        15,
    )
    assert tally.llm_calls == 1


@respx.mock
async def test_streaming_chat_records_usage_into_the_active_request_tally(
    deepseek_client: LLMClient,
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}),
        _sse(
            {
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37},
            }
        ),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
    tally, token = activate_usage_tally()
    try:
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
    finally:
        deactivate_usage_tally(token)

    assert tally.snapshot().total_tokens == 37
    assert tally.llm_calls == 1


@respx.mock
async def test_chat_records_usage_even_when_the_reply_fails_to_parse(client: LLMClient) -> None:
    # The backend served the call (tokens were spent) but its tool-call arguments
    # are not valid JSON. The usage is recorded before parsing, so it still counts.
    raw_tool_calls = [
        {
            "id": "call_bad",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": '},
        }
    ]
    respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200,
            json=make_completion_response(
                "", tool_calls=raw_tool_calls, prompt_tokens=9, completion_tokens=3
            ),
        )
    )
    tally, token = activate_usage_tally()
    try:
        with pytest.raises(json.JSONDecodeError):
            await client.chat([HumanMessage(content="q")])
    finally:
        deactivate_usage_tally(token)

    assert tally.snapshot().total_tokens == 12
    assert tally.llm_calls == 1


# ---------------------------------------------------------------------------
# Thinking budget request fields (research reliability, stage 1)
# ---------------------------------------------------------------------------


def _budget_client(*, supported: bool) -> LLMClient:
    return LLMClient(
        name="test-backend",
        config=BackendConfig(
            url=BASE_URL,
            model_name="test-model",
            capabilities=frozenset({"text", "reasoning"}),
            reasoning_format="deepseek",
            server_type="llama-server",
            supports_thinking_budget=supported,
        ),
    )


_BUDGET = ThinkingBudget(tokens=512, message="\n\nPlanning is done.\n")
_BUDGET_FIELDS = ("reasoning_budget_tokens", "reasoning_budget_message")


def test_build_payload_sends_the_thinking_budget_only_with_argument_and_flag() -> None:
    sent = _budget_client(supported=True)._build_payload(  # noqa: SLF001 -- the wired body
        [HumanMessage(content="q")], None, 0.7, 100, thinking_budget=_BUDGET
    )
    assert sent["reasoning_budget_tokens"] == 512
    assert sent["reasoning_budget_message"] == "\n\nPlanning is done.\n"
    # Thinking stays on: the cap never rides with a thinking-off switch.
    assert "chat_template_kwargs" not in sent

    no_argument = _budget_client(supported=True)._build_payload(  # noqa: SLF001
        [HumanMessage(content="q")], None, 0.7, 100
    )
    no_flag = _budget_client(supported=False)._build_payload(  # noqa: SLF001
        [HumanMessage(content="q")], None, 0.7, 100, thinking_budget=_BUDGET
    )
    for payload in (no_argument, no_flag):
        for field in _BUDGET_FIELDS:
            assert field not in payload


@respx.mock
async def test_thinking_budget_reaches_the_wire_on_both_chat_paths() -> None:
    client = _budget_client(supported=True)
    route = respx.post(COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, json=make_completion_response("ok"))
    )
    await client.chat([HumanMessage(content="q")], thinking_budget=_BUDGET)
    plain = json.loads(route.calls[0].request.content)
    assert plain["reasoning_budget_tokens"] == 512

    frames = [
        _sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    route.mock(return_value=_stream_response(frames))
    await client.chat(
        [HumanMessage(content="q")], stall_timeout_seconds=5.0, thinking_budget=_BUDGET
    )
    streamed = json.loads(route.calls[1].request.content)
    assert streamed["stream"] is True
    assert streamed["reasoning_budget_tokens"] == 512
    assert streamed["reasoning_budget_message"] == "\n\nPlanning is done.\n"


# ---------------------------------------------------------------------------
# A stream must finish
# ---------------------------------------------------------------------------


@respx.mock
async def test_streaming_without_finish_reason_or_done_raises(
    deepseek_client: LLMClient,
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"reasoning_content": "hmm"}}]}),
        _sse({"choices": [{"delta": {"content": "half a rep"}}]}),
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    with pytest.raises(LLMIncompleteStreamError) as excinfo:
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert isinstance(excinfo.value, LLMClientError)
    assert excinfo.value.backend_name == "test-backend"
    assert excinfo.value.events_received == 2
    assert excinfo.value.chars_aggregated == len("hmm") + len("half a rep")


_SERVER_ERROR = {"message": "the KV cache is full", "type": "server_error", "code": 500}


@pytest.mark.parametrize("tail", [[_SSE_DONE], []], ids=["then-done", "without-done"])
@respx.mock
async def test_streaming_error_event_raises_with_the_server_message(
    deepseek_client: LLMClient, caplog: pytest.LogCaptureFixture, tail: list[bytes]
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"content": "half a rep"}}]}),
        _sse({"error": _SERVER_ERROR}),
        *tail,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    with caplog.at_level(logging.ERROR), pytest.raises(LLMClientError) as excinfo:
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert type(excinfo.value) is LLMClientError  # not LLMIncompleteStreamError
    assert "the KV cache is full" in str(excinfo.value)
    assert excinfo.value.response_body is not None
    assert "the KV cache is full" in excinfo.value.response_body
    assert excinfo.value.status_code is None  # the HTTP status was 200
    assert excinfo.value.backend_name == "test-backend"
    logged = [r for r in caplog.records if r.getMessage() == "streaming chat returned an error"]
    assert len(logged) == 1
    assert "the KV cache is full" in logged[0].__dict__["response_body"]


@respx.mock
async def test_streaming_error_event_raises_at_once(deepseek_client: LLMClient) -> None:
    # The next frame never comes in time: waiting for it would stall instead.
    frames = [_sse({"error": "x" * 5000}), _SSE_DONE]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames, gaps=[0.0, 5.0]))

    with pytest.raises(LLMClientError) as excinfo:
        await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=0.2)

    assert type(excinfo.value) is LLMClientError
    assert excinfo.value.response_body == "x" * 500  # truncated


@respx.mock
async def test_streaming_null_error_is_not_an_error(deepseek_client: LLMClient) -> None:
    frames = [
        _sse({"error": None, "choices": [{"delta": {"content": "whole"}}]}),
        _sse({"error": None, "choices": [{"delta": {}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.content == "whole"


@respx.mock
async def test_streaming_with_done_alone_passes(deepseek_client: LLMClient) -> None:
    frames = [_sse({"choices": [{"delta": {"content": "whole"}}]}), _SSE_DONE]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.content == "whole"
    assert msg.response_metadata["finish_reason"] is None


@respx.mock
async def test_streaming_with_finish_reason_alone_passes(deepseek_client: LLMClient) -> None:
    frames = [_sse({"choices": [{"delta": {"content": "whole"}, "finish_reason": "length"}]})]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.response_metadata["finish_reason"] == "length"


@respx.mock
async def test_streaming_answer_written_twice_yields_only_the_second_object(
    deepseek_client: LLMClient,
) -> None:
    """After a forced close of thinking the model wrote its JSON, second-guessed
    itself, wrote a literal close tag and wrote the JSON again. Only what
    follows the tag is the answer."""
    first = '{"kind": "plan", "plan": "first", "subtasks": []}'
    second = '{"kind": "plan", "plan": "second", "subtasks": []}'
    frames = [
        _sse({"choices": [{"delta": {"reasoning_content": "capped thinking"}}]}),
        _sse({"choices": [{"delta": {"content": first}}]}),
        _sse(
            {"choices": [{"delta": {"content": " Wait, let me reconsider the scope. </think>"}}]}
        ),
        _sse({"choices": [{"delta": {"content": second}, "finish_reason": "stop"}]}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))

    msg, _ = await deepseek_client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)

    assert msg.content == second
    assert "first" in msg.additional_kwargs["reasoning_content"]
    assert "capped thinking" in msg.additional_kwargs["reasoning_content"]
