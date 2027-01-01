"""Section 4 of the keep-thinking spec, through the app: which calls send thinking back."""

import json
from typing import Any

import httpx
import pytest
import respx

from tests.integration.test_research_chat import (
    DONE,
    EARLY,
    _assistant,
    _chunks,
    _plan,
    _research_config,
    _user,
)
from tests.integration.test_research_images import (
    PICTURE_URL,
    _vision_config,
    _with_tool,
    picture,
)
from tests.tracing.test_trace_tree import (
    CHAT,
    SUP_URL,
    USAGE,
    WRK_URL,
    _call,
    _finalize_json,
    _open_app,
)

__all__ = ["picture"]  # the fixture

WRK2_URL = "http://wrk2.test/v1/chat/completions"
ASK = f"What does {PICTURE_URL} show?"


def _thinks(
    thought: str,
    content: str = "",
    call: tuple[str, dict[str, Any]] | None = None,
    field: str = "reasoning",
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content, field: thought}
    if call is not None:
        message["tool_calls"] = [_call(*call, call_id=f"id-{thought.strip()}")]
    choice = {"message": message, "finish_reason": "tool_calls" if call else "stop"}
    return httpx.Response(200, json={"choices": [choice], "usage": USAGE})


def _supervisor_reply(text: str) -> httpx.Response:
    frames = [
        {"choices": [{"delta": {"reasoning_content": "supervisor thought"}}]},
        {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body)


class _Server:
    """Answers from a script and keeps the requests."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self._replies = list(replies)
        self.sent: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(json.loads(request.content))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _sent_thinking(body: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (field, message[field])
        for message in body["messages"]
        for field in ("reasoning", "reasoning_content")
        if field in message
    ]


LOOK = ("view_image", {"url": PICTURE_URL})
SUM = ("calculator", {"expression": "1+1"})


async def test_quick_keeps_its_thinking(picture: bytes) -> None:
    server = _Server(_thinks(" one\n", call=LOOK), _thinks("two", call=SUM), _thinks("3", "Done."))
    config = _with_tool(_vision_config("wrk"))
    old = {**_assistant("Old answer."), "reasoning_content": "old thought"}
    messages = [_user("Before"), old, _user(ASK)]
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=server)
            respx.get(PICTURE_URL).respond(200, content=picture)
            body = {"model": "quick", "stream": True, "messages": messages}
            chunks = _chunks(await app.client.post(CHAT, json=body))
    first, second, third = server.sent
    # Nothing of an earlier chat turn, then every step of this request.
    assert _sent_thinking(first) == []
    assert _sent_thinking(second) == [("reasoning", " one\n")]
    assert _sent_thinking(third) == [("reasoning", " one\n"), ("reasoning", "two")]
    assert "old thought" not in json.dumps(server.sent)
    shown = [text for field, text in chunks if field == "reasoning_content"]
    assert "*[thinking]* one\n\n" in shown  # the status line has no stray spaces


async def test_a_worker_keeps_its_thinking_and_nobody_else_does(picture: bytes) -> None:
    look = _thinks("one", call=LOOK)
    read = _thinks("two", call=("fetch_webpage", {}))
    # A draft in prose: finalize runs, its first reply is a stub, so salvage does too.
    worker = _Server(
        look,
        read,
        _thinks("three", "A draft in prose."),
        _thinks("four", json.dumps({"content": "short"})),
        _thinks("five", _finalize_json("The chart shows noise [S1].")),
        _thinks("six", EARLY),
    )
    supervisor = _Server(
        _supervisor_reply("no json"),  # decompose and its repair
        *(_supervisor_reply(text) for text in (_plan("alpha"), "no json", DONE)),
        _supervisor_reply("The report [9]."),  # synthesis and its repair
        _supervisor_reply("The report [1]."),
    )
    async with _open_app(_with_tool(_vision_config("wrk", interim_report=False))) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=supervisor)
            respx.post(WRK_URL).mock(side_effect=worker)
            respx.get(PICTURE_URL).respond(200, content=picture)
            await app.chat("research", ASK)
    first, second, third, finalize, salvage = worker.sent
    assert _sent_thinking(first) == []
    assert _sent_thinking(second) == [("reasoning", "one")]
    # With the tool picture, a user message, between the first two steps.
    assert _sent_thinking(third) == [("reasoning", "one"), ("reasoning", "two")]
    roles = [message["role"] for message in third["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant", "tool"]
    assert _sent_thinking(finalize) == _sent_thinking(salvage) == []
    assert len(supervisor.sent) == 6
    assert not any(map(_sent_thinking, supervisor.sent))


async def test_the_interim_report_sends_no_thinking() -> None:
    supervisor = _Server(*map(_supervisor_reply, (_plan("alpha"), DONE, "The report [1].")))
    worker = _Server(
        _thinks("one", call=("fetch_webpage", {})),
        _thinks("two", _finalize_json("A finding [S1].")),
        _thinks("three", EARLY),
    )
    async with _open_app(_research_config()) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=supervisor)
            respx.post(WRK_URL).mock(side_effect=worker)
            body = {"model": "research", "stream": True, "messages": [_user("q")]}
            await app.client.post(CHAT, json=body)
    assert [_sent_thinking(sent) for sent in worker.sent] == [[], [("reasoning", "one")], []]


async def test_a_worker_that_changes_backend_uses_the_new_servers_name() -> None:
    config = _research_config(interim_report=False)
    config.backends["wrk2"] = config.backends["wrk"].model_copy(
        update={"url": "http://wrk2.test/v1"}
    )
    config.topologies["research"].role_backends["worker"] = ["wrk", "wrk2"]
    supervisor = _Server(*map(_supervisor_reply, (_plan("alpha"), DONE, "The report [1].")))
    first = _Server(_thinks("one", call=SUM), httpx.ConnectError("gone"))
    second = _Server(
        _thinks("two", call=("fetch_webpage", {}), field="reasoning_content"),
        _thinks("three", _finalize_json("A finding [S1]."), field="reasoning_content"),
    )
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=supervisor)
            respx.post(WRK_URL).mock(side_effect=first)
            respx.post(WRK2_URL).mock(side_effect=second)
            await app.chat("research", "q")
    assert _sent_thinking(first.sent[1]) == [("reasoning", "one")]
    assert _sent_thinking(second.sent[0]) == [("reasoning_content", "one")]
    assert _sent_thinking(second.sent[1]) == [
        ("reasoning_content", "one"),
        ("reasoning_content", "two"),
    ]


@pytest.mark.parametrize("model", ["quick", "research"])
async def test_the_setting_turns_it_off(model: str) -> None:
    config = _research_config(interim_report=False)
    config.backends["wrk"] = config.backends["wrk"].model_copy(update={"keep_thinking": False})
    supervisor = _Server(*map(_supervisor_reply, (_plan("alpha"), DONE, "The report.")))
    worker = _Server(_thinks("one", call=SUM), _thinks("two", "Done."))
    async with _open_app(config) as app:
        with respx.mock(assert_all_called=False) as mock:
            mock.post(SUP_URL).mock(side_effect=supervisor)
            mock.post(WRK_URL).mock(side_effect=worker)
            await app.chat(model, "q")
    assert [_sent_thinking(sent) for sent in worker.sent] == [[], []]
