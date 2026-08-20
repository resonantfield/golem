"""Tests for golem.llm.client.LLMClient.

HTTP responses are mocked with respx so no real server is needed.
"""

import json
import logging
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from golem.config import BackendConfig
from golem.exceptions import LLMClientError, LLMTimeoutError
from golem.health.models import HealthReason, HealthState
from golem.llm.client import LLMClient
from golem.llm.models import ToolSchema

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
