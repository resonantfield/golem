"""Tests for the ``llm.chat`` span the LLM client opens on both chat paths."""

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import HumanMessage, SystemMessage
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)
from opentelemetry.trace import StatusCode

from golem.config import BackendConfig
from golem.exceptions import LLMClientError, LLMStallError
from golem.llm.client import LLMClient
from golem.llm.models import ThinkingBudget, ToolSchema
from golem.tracing import attributes as attr
from tests.tracing.support import MemoryTracing, attrs, parent_name

BASE_URL = "http://test-backend:8080/v1"
COMPLETIONS_URL = f"{BASE_URL}/chat/completions"

IN = SpanAttributes.LLM_INPUT_MESSAGES
OUT = SpanAttributes.LLM_OUTPUT_MESSAGES


def _config(**overrides: Any) -> BackendConfig:  # noqa: ANN401
    values: dict[str, Any] = {
        "url": BASE_URL,
        "model_name": "test-model",
        "capabilities": frozenset({"text", "reasoning"}),
        "reasoning_format": "deepseek",
        "server_type": "vllm",
    }
    values.update(overrides)
    return BackendConfig(**values)


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime."""
    memory = MemoryTracing()
    yield memory
    memory.close()


@pytest.fixture
async def client() -> AsyncIterator[LLMClient]:
    """A client for a backend without structured-output support."""
    llm = LLMClient("worker-llm", _config())
    yield llm
    await llm.close()


def _completion(
    *,
    content: str = "the answer",
    reasoning: dict[str, str] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, **(reasoning or {})}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {"choices": [{"message": message, "finish_reason": finish_reason}]}
    if usage is not None:
        body["usage"] = usage
    return body


USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
SEARCH_TOOL = ToolSchema(
    function={
        "name": "web_search",
        "description": "Search the web.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    }
)


def _sse(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


_SSE_DONE = b"data: [DONE]\n\n"


class _DelayedSSEStream(httpx.AsyncByteStream):
    """An async byte stream that yields SSE frames with per-frame delays."""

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
    gaps = gaps if gaps is not None else [0.0] * len(frames)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_DelayedSSEStream(frames, gaps),
    )


class TestNonStreaming:
    """The plain POST path."""

    @respx.mock
    async def test_untraced_call_opens_no_span(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        respx.post(COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, json=_completion(usage=USAGE))
        )
        await client.chat([HumanMessage(content="q")])
        assert mem.spans() == []

    @respx.mock
    async def test_request_attributes_match_the_sent_payload(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        route = respx.post(COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, json=_completion(usage=USAGE))
        )
        with mem.request():
            await client.chat(
                [SystemMessage(content="be brief"), HumanMessage(content="what is 2+2?")],
                tools=[SEARCH_TOOL],
                temperature=0.2,
                max_tokens=64,
                structured_output={"type": "object"},
                top_p=0.9,
            )
        sent = json.loads(route.calls.last.request.content)
        spans = mem.spans()
        span = mem.one("llm.chat")
        got = attrs(span)
        assert parent_name(span, spans) == "golem.request"
        assert got[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.LLM.value
        assert got[SpanAttributes.LLM_MODEL_NAME] == "test-model"

        params = json.loads(got[SpanAttributes.LLM_INVOCATION_PARAMETERS])
        assert params == {k: v for k, v in sent.items() if k not in ("messages", "tools")}
        assert params["temperature"] == 0.2
        assert params["max_tokens"] == 64
        assert params["top_p"] == 0.9
        # The backend does not declare structured-output support: nothing was sent.
        assert "structured_outputs" not in sent
        assert got["golem.llm.structured_output"] is False

        assert got[f"{IN}.0.{MessageAttributes.MESSAGE_ROLE}"] == "system"
        assert got[f"{IN}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "be brief"
        assert got[f"{IN}.1.{MessageAttributes.MESSAGE_ROLE}"] == "user"
        assert got[f"{IN}.1.{MessageAttributes.MESSAGE_CONTENT}"] == "what is 2+2?"
        schema = json.loads(got[f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"])
        assert schema == sent["tools"][0]

        assert got["golem.backend.name"] == "worker-llm"
        assert got["golem.backend.server_type"] == "vllm"
        assert got["golem.llm.streaming"] is False
        assert got["golem.llm.thinking"] == "default"
        # Decision 3: no input or output value on an LLM span.
        assert SpanAttributes.INPUT_VALUE not in got
        assert SpanAttributes.OUTPUT_VALUE not in got
        # Time-to-first values belong to the streaming path only.
        assert not [key for key in got if key.startswith("golem.llm.time_to_first")]

    @respx.mock
    async def test_structured_output_and_thinking_off_where_sent(self, mem: MemoryTracing) -> None:
        route = respx.post(COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, json=_completion(usage=USAGE))
        )
        llm = LLMClient("worker-llm", _config(supports_structured_output=True))
        try:
            with mem.request():
                await llm.chat(
                    [HumanMessage(content="q")],
                    structured_output={"type": "object"},
                    chat_template_kwargs={"enable_thinking": False},
                )
        finally:
            await llm.close()
        sent = json.loads(route.calls.last.request.content)
        got = attrs(mem.one("llm.chat"))
        assert sent["structured_outputs"] == {"json": {"type": "object"}}
        assert got["golem.llm.structured_output"] is True
        assert got["golem.llm.thinking"] == "off"
        params = json.loads(got[SpanAttributes.LLM_INVOCATION_PARAMETERS])
        assert params["structured_outputs"] == {"json": {"type": "object"}}
        assert params["chat_template_kwargs"] == {"enable_thinking": False}

    @respx.mock
    async def test_response_attributes(self, mem: MemoryTracing, client: LLMClient) -> None:
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query": "x"}'},
        }
        respx.post(COMPLETIONS_URL).mock(
            return_value=httpx.Response(
                200,
                json=_completion(
                    content="calling a tool",
                    reasoning={"reasoning": "let me think"},
                    tool_calls=[tool_call],
                    usage=USAGE,
                    finish_reason="tool_calls",
                ),
            )
        )
        with mem.request():
            await client.chat([HumanMessage(content="q")])
        span = mem.one("llm.chat")
        got = attrs(span)
        assert span.status.status_code is not StatusCode.ERROR
        assert got[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 11
        assert got[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 7
        assert got[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 18
        assert got["golem.llm.usage_reported"] is True
        assert got[SpanAttributes.LLM_FINISH_REASON] == "tool_calls"
        assert got[attr.REASONING] == "let me think"
        assert got[attr.REASONING_KEY] == "reasoning"
        assert got[f"{OUT}.0.{MessageAttributes.MESSAGE_ROLE}"] == "assistant"
        assert got[f"{OUT}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "calling a tool"
        call = f"{OUT}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
        assert got[f"{call}.{ToolCallAttributes.TOOL_CALL_ID}"] == "call_1"
        assert got[f"{call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "web_search"
        assert json.loads(
            got[f"{call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"]
        ) == {"query": "x"}

    @respx.mock
    async def test_legacy_reasoning_key_and_inline_think(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        respx.post(COMPLETIONS_URL).mock(
            side_effect=[
                httpx.Response(
                    200, json=_completion(reasoning={"reasoning_content": "old"}, usage=USAGE)
                ),
                httpx.Response(
                    200, json=_completion(content="<think>inline</think>answer", usage=USAGE)
                ),
            ]
        )
        with mem.request():
            await client.chat([HumanMessage(content="q")])
            await client.chat([HumanMessage(content="q")])
        first, second = (attrs(s) for s in mem.by_name("llm.chat"))
        assert first[attr.REASONING] == "old"
        assert first[attr.REASONING_KEY] == "reasoning_content"
        assert second[attr.REASONING] == "inline"
        assert attr.REASONING_KEY not in second
        # The output message carries the answer with the think block removed.
        assert second[f"{OUT}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "answer"

    @respx.mock
    async def test_missing_usage_is_flagged(self, mem: MemoryTracing, client: LLMClient) -> None:
        respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=_completion()))
        with mem.request():
            await client.chat([HumanMessage(content="q")])
        got = attrs(mem.one("llm.chat"))
        assert got["golem.llm.usage_reported"] is False
        assert got[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 0

    @respx.mock
    async def test_http_error_is_recorded(self, mem: MemoryTracing, client: LLMClient) -> None:
        respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(400, text="bad request"))
        with mem.request(), pytest.raises(LLMClientError):
            await client.chat([HumanMessage(content="q")])
        span = mem.one("llm.chat")
        assert span.status.status_code is StatusCode.ERROR
        assert attrs(span)["http.response.status_code"] == 400
        assert [e.name for e in span.events] == ["exception"]

    @respx.mock
    async def test_tool_argument_parse_failure_keeps_the_raw_message(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        bad_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query": "unterminated'},
        }
        respx.post(COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, json=_completion(tool_calls=[bad_call], usage=USAGE))
        )
        with mem.request(), pytest.raises(json.JSONDecodeError):
            await client.chat([HumanMessage(content="q")])
        span = mem.one("llm.chat")
        got = attrs(span)
        assert span.status.status_code is StatusCode.ERROR
        raw = json.loads(got["golem.llm.raw_message"])
        assert raw["tool_calls"][0]["function"]["arguments"] == '{"query": "unterminated'
        # Usage was set where it is parsed, so it survives the parse failure.
        assert got[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 18


class TestStreaming:
    """The stall-bounded streaming path."""

    @respx.mock
    async def test_streamed_call_span(self, mem: MemoryTracing, client: LLMClient) -> None:
        frames = [
            _sse({"choices": [{"delta": {"reasoning": "thinking "}}]}),
            _sse({"choices": [{"delta": {"reasoning": "hard"}}]}),
            _sse({"choices": [{"delta": {"content": "final "}}]}),
            _sse({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}),
            _sse({"choices": [], "usage": USAGE}),
            _SSE_DONE,
        ]
        route = respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
        with mem.request():
            await client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
        sent = json.loads(route.calls.last.request.content)
        span = mem.one("llm.chat")
        got = attrs(span)
        assert got["golem.llm.streaming"] is True
        params = json.loads(got[SpanAttributes.LLM_INVOCATION_PARAMETERS])
        assert params == {k: v for k, v in sent.items() if k not in ("messages", "tools")}
        assert params["stream"] is True
        assert params["stream_options"] == {"include_usage": True}
        assert got[f"{IN}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "q"
        assert got[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 18
        assert got[SpanAttributes.LLM_FINISH_REASON] == "stop"
        assert got[attr.REASONING] == "thinking hard"
        # The key the deltas used, not the synthetic key the message is rebuilt with.
        assert got[attr.REASONING_KEY] == "reasoning"
        assert got[f"{OUT}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "final answer"
        first_event = got["golem.llm.time_to_first_event_ms"]
        first_token = got["golem.llm.time_to_first_token_ms"]
        first_content = got["golem.llm.time_to_first_content_ms"]
        assert 0 <= first_event <= first_token <= first_content

    @respx.mock
    async def test_no_content_means_no_first_content_time(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        frames = [
            _sse({"choices": [{"delta": {"reasoning_content": "only thinking"}}]}),
            _sse({"choices": [], "usage": USAGE}),
            _SSE_DONE,
        ]
        respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
        with mem.request():
            await client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
        got = attrs(mem.one("llm.chat"))
        assert "golem.llm.time_to_first_token_ms" in got
        assert "golem.llm.time_to_first_content_ms" not in got
        assert got[attr.REASONING_KEY] == "reasoning_content"

    @respx.mock
    async def test_stall_keeps_the_partial_text(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        frames = [
            _sse({"choices": [{"delta": {"reasoning": "hmm"}}]}),
            _sse({"choices": [{"delta": {"content": "partial"}}]}),
            _sse({"choices": [{"delta": {"content": "never arrives"}}]}),
        ]
        respx.post(COMPLETIONS_URL).mock(
            return_value=_stream_response(frames, gaps=[0.0, 0.0, 5.0])
        )
        with mem.request(), pytest.raises(LLMStallError):
            await client.chat([HumanMessage(content="q")], stall_timeout_seconds=0.05)
        span = mem.one("llm.chat")
        got = attrs(span)
        assert span.status.status_code is StatusCode.ERROR
        assert got["golem.llm.stall.seconds_since_last_event"] >= 0.05
        assert got["golem.llm.stall.events_received"] == 2
        assert got["golem.llm.stall.chars_aggregated"] == len("hmm") + len("partial")
        assert got["golem.llm.partial_output"] == "partial"
        assert got["golem.llm.partial_reasoning"] == "hmm"

    @respx.mock
    async def test_error_event_keeps_the_partial_text(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        frames = [
            _sse({"choices": [{"delta": {"reasoning": "hmm"}}]}),
            _sse({"choices": [{"delta": {"content": "partial"}}]}),
            _sse({"error": {"message": "engine died"}}),
            _SSE_DONE,
        ]
        respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
        with mem.request(), pytest.raises(LLMClientError, match="engine died"):
            await client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
        span = mem.one("llm.chat")
        assert span.status.status_code is StatusCode.ERROR
        assert attrs(span)["golem.llm.partial_output"] == "partial"
        assert attrs(span)["golem.llm.partial_reasoning"] == "hmm"

    @respx.mock
    async def test_streaming_http_error_is_recorded(
        self, mem: MemoryTracing, client: LLMClient
    ) -> None:
        respx.post(COMPLETIONS_URL).mock(return_value=httpx.Response(503, text="overloaded"))
        with mem.request(), pytest.raises(LLMClientError):
            await client.chat([HumanMessage(content="q")], stall_timeout_seconds=5.0)
        span = mem.one("llm.chat")
        assert span.status.status_code is StatusCode.ERROR
        assert attrs(span)["http.response.status_code"] == 503
        assert attrs(span)["golem.llm.streaming"] is True


@respx.mock
async def test_thinking_budget_is_visible_in_the_invocation_parameters(
    mem: MemoryTracing,
) -> None:
    frames = [
        _sse({"choices": [{"delta": {"content": "report"}, "finish_reason": "stop"}]}),
        _sse({"choices": [], "usage": USAGE}),
        _SSE_DONE,
    ]
    respx.post(COMPLETIONS_URL).mock(return_value=_stream_response(frames))
    llm = LLMClient(
        "supervisor-llm", _config(server_type="llama-server", supports_thinking_budget=True)
    )
    try:
        with mem.request():
            await llm.chat(
                [HumanMessage(content="q")],
                stall_timeout_seconds=5.0,
                thinking_budget=ThinkingBudget(tokens=16384, message="close"),
            )
    finally:
        await llm.close()
    got = attrs(mem.one("llm.chat"))
    params = json.loads(got[SpanAttributes.LLM_INVOCATION_PARAMETERS])
    assert params["reasoning_budget_tokens"] == 16384
    assert params["reasoning_budget_message"] == "close"
    # The cap bounds thinking; it does not turn thinking off.
    assert got["golem.llm.thinking"] == "default"
