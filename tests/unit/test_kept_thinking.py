"""Section 4 of the keep-thinking spec: how thinking travels back to a server."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from golem.config import BackendConfig
from golem.llm.client import LLMClient
from tests.tracing.support import MemoryTracing, attrs

URL = "http://model.test/v1/chat/completions"
FIELDS = {"reasoning", "reasoning_content"}
CALL = {"id": "c1", "name": "look", "args": {"at": "x"}}


def _client(**config: Any) -> LLMClient:  # noqa: ANN401
    values: dict[str, Any] = {
        "url": "http://model.test/v1",
        "model_name": "m",
        "capabilities": frozenset({"text"}),
        "server_type": "vllm",
        **config,
    }
    return LLMClient("b", BackendConfig(**values))


def _history(thinking: str = "one") -> list[BaseMessage]:
    return [
        HumanMessage(content="q"),
        AIMessage(
            content="I look.",
            tool_calls=[CALL],
            additional_kwargs={"reasoning_content": thinking},
        ),
        ToolMessage(content="seen", tool_call_id="c1"),
    ]


def _answer(**fields: str) -> httpx.Response:
    message = {"role": "assistant", "content": "ok", **fields}
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})


def _stream(**fields: str) -> httpx.Response:
    frames: list[Any] = [
        {"choices": [{"delta": fields}]},
        {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body)


async def _send(
    client: LLMClient,
    messages: list[BaseMessage],
    reply: httpx.Response | None = None,
    **options: Any,  # noqa: ANN401
) -> tuple[list[dict[str, Any]], AIMessage]:
    """Make one call and return the messages the server got and the reply."""
    with respx.mock:
        route = respx.post(URL).mock(return_value=reply or _answer())
        message, _usage = await client.chat(messages, **options)
        sent: list[dict[str, Any]] = json.loads(route.calls[0].request.content)["messages"]
    return sent, message


async def test_thinking_goes_back_beside_the_content() -> None:
    sent, _ = await _send(_client(), _history(), keep_thinking=True)
    plain, _ = await _send(_client(), _history())
    assert sent[1] == {**plain[1], "reasoning_content": "one"}
    assert plain[1]["content"] == "I look."
    assert (sent[0], sent[2]) == (plain[0], plain[2])


@pytest.mark.parametrize(
    ("config", "options"),
    [
        ({}, {}),
        ({"keep_thinking": False}, {"keep_thinking": True}),
        ({}, {"keep_thinking": True, "chat_template_kwargs": {"enable_thinking": False}}),
    ],
    ids=["not asked for", "setting off", "thinking off"],
)
async def test_when_no_thinking_is_sent(config: dict[str, Any], options: dict[str, Any]) -> None:
    sent, _ = await _send(_client(**config), _history(), **options)
    assert not any(FIELDS & message.keys() for message in sent)


@pytest.mark.parametrize("empty", ["", " \n"])
async def test_an_empty_field_is_never_sent(empty: str) -> None:
    messages = [*_history(empty), AIMessage(content="no thinking")]
    sent, _ = await _send(_client(), messages, keep_thinking=True)
    assert not any(FIELDS & message.keys() for message in sent)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("field", sorted(FIELDS))
async def test_the_name_is_the_one_the_server_last_used(field: str, stream: bool) -> None:
    client = _client()
    build = _stream if stream else _answer
    options: dict[str, Any] = {"keep_thinking": True}
    if stream:
        options["stall_timeout_seconds"] = 5.0
    first, reply = await _send(client, _history(), build(**{field: " two\n"}), **options)
    assert first[1]["reasoning_content"] == "one"  # before its first reply
    # A reply without thinking says nothing about the name.
    second, _ = await _send(client, [*_history(), reply], build(), **options)
    third, _ = await _send(client, [*_history(), reply], build(), **options)
    for sent in (second, third):
        assert [message[field] for message in sent if field in message] == ["one", " two\n"]
        [other] = FIELDS - {field}
        assert not any(other in message for message in sent)


async def test_thinking_inside_the_content_is_kept_as_before() -> None:
    client = _client(reasoning_format="deepseek")
    _, reply = await _send(client, _history(), _answer(content="<think> a \n</think> ok "))
    assert (reply.content, reply.additional_kwargs) == ("ok", {"reasoning_content": "a"})
    sent, _ = await _send(client, [reply], keep_thinking=True)
    assert sent == [{"role": "assistant", "content": "ok", "reasoning_content": "a"}]


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    memory = MemoryTracing(enabled=True)
    yield memory
    memory.close()


@pytest.mark.parametrize(("keep", "expected"), [(True, (2, 9)), (False, (0, 0))])
async def test_the_span_counts_what_was_sent(
    mem: MemoryTracing, keep: bool, expected: tuple[int, int]
) -> None:
    secret = AIMessage(content="x", additional_kwargs={"reasoning_content": "secret"})
    with mem.request():
        await _send(_client(), [*_history(), secret], keep_thinking=keep)
    span = attrs(mem.one("llm.chat"))
    sent = (span["golem.llm.thinking_sent.messages"], span["golem.llm.thinking_sent.chars"])
    assert sent == expected
    assert "secret" not in str(span)
