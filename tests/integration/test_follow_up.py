"""Follow-up questions and clean history, checked on the payloads actually sent.

Each test drives real requests through the app over real LLM clients with the
backends mocked, so what is asserted is what a model server would receive.
"""

import json
import logging
from typing import Any

import httpx
import pytest
import respx

from golem.api.streaming import ANSWER_SEPARATOR
from tests.integration.test_date_and_background import _recording
from tests.tracing.support import attrs
from tests.tracing.test_trace_tree import (
    CHAT,
    RESEARCH_SUPERVISOR,
    SUP_URL,
    WRK_URL,
    _App,
    _by_objective,
    _call,
    _config,
    _open_app,
    _reply,
    _research_workers,
    _scripted,
    _sse,
    _subtask,
)

Message = dict[str, Any]

# What an older chat holds in front of an answer: status lines used to be sent as
# answer text. Frozen here, because nothing writes this format any more.
OLD_STATUS = (
    "> *[thinking]* Calling LLM...\n"
    '> **[golem]** calculator({"expression": "6*7"})\n'
    f"> **[golem]** calculator -&gt; success\n{ANSWER_SEPARATOR}"
)


async def _send(app: _App, model: str, messages: list[Message], *, stream: bool) -> httpx.Response:
    return await app.client.post(
        CHAT, json={"model": model, "stream": stream, "messages": messages}
    )


def _stored_text(response: httpx.Response) -> str:
    """Join a streamed reply's content chunks, as a chat client stores them."""
    text = ""
    for line in response.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for choice in json.loads(line.removeprefix("data: "))["choices"]:
            text += choice["delta"].get("content") or ""
    return text


async def test_quick_history_holds_the_answer_and_no_status_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sent: list[list[Message]] = []
    replies = [
        _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
        _reply("It is 42."),
        _reply("Still 42."),
    ]
    # User text is never cleaned, even when it looks like a status block.
    follow_up = "> **[golem]** what is this line?\n\n---\n\nPlease explain."
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=_recording(_scripted(replies), sent))
            question = {"role": "user", "content": "What is 6*7?"}
            first = _stored_text(await _send(app, "quick", [question], stream=True))
            assert first == "It is 42."  # status lines are not answer text
            with caplog.at_level(logging.DEBUG, logger="golem.api.app"):
                await _send(
                    app,
                    "quick",
                    [
                        question,
                        {"role": "assistant", "content": OLD_STATUS + first},
                        {"role": "user", "content": follow_up},
                    ],
                    stream=False,
                )

    assert [(m["role"], m["content"]) for m in sent[-1][1:]] == [
        ("user", "What is 6*7?"),
        ("assistant", "It is 42."),
        ("user", follow_up),
    ]
    records = [r for r in caplog.records if r.getMessage() == "assistant history cleaned"]
    assert [r.assistant_turns_cleaned for r in records] == [1]  # type: ignore[attr-defined]
    assert not [
        r for r in caplog.records if r.name == "golem.api.app" and "It is 42" in str(vars(r))
    ]


async def test_an_assistant_turn_that_never_answered_is_dropped() -> None:
    sent: list[list[Message]] = []
    parts = [{"type": "text", "text": "> **[golem]** a list is left alone"}]
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=_recording(_scripted([_reply("ok")]), sent))
            await _send(
                app,
                "quick",
                [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": parts},
                    {"role": "user", "content": "two"},
                    {"role": "assistant", "content": "> *[thinking]* Calling LLM...\n"},
                    {"role": "user", "content": "three"},
                ],
                stream=False,
            )
    assert [m["content"] for m in sent[0][1:]] == ["one", parts, "two", "three"]


async def test_research_question_then_follow_up() -> None:
    """The planner sees the first exchange, cleaned; nothing else sees it."""
    question = {"role": "user", "content": "What mats exist?"}
    follow_up = "Which of these is best for a garage?"
    background = "The query is about the mats Alpha and Beta."
    context = f"What the query refers to, according to the research lead:\n\n{background}"
    second_run = [
        json.dumps(
            {
                "kind": "plan",
                "plan": "compare",
                "background": background,
                "subtasks": [_subtask("alpha"), _subtask("beta")],
            }
        ),
        json.dumps({"kind": "continue", "plan": "dig", "subtasks": [_subtask("gamma")]}),
        json.dumps({"kind": "done"}),
        "Beta is best [1].",
    ]
    to_supervisor: list[list[Message]] = []
    to_workers: list[list[Message]] = []

    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=_scripted([_sse(t) for t in RESEARCH_SUPERVISOR]))
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            first = _stored_text(await _send(app, "research", [question], stream=True))
        old_report = first[first.index("The report body cites its source [1].") :]
        assert "[Supervisor]" not in first
        assert "[thinking]" not in first

        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_recording(_scripted([_sse(t) for t in second_run]), to_supervisor)
            )
            respx.post(WRK_URL).mock(
                side_effect=_recording(_by_objective(_research_workers()), to_workers)
            )
            response = await _send(
                app,
                "research",
                [
                    question,
                    {"role": "assistant", "content": OLD_STATUS + first},
                    {"role": "user", "content": follow_up},
                ],
                stream=False,
            )
        spans = [s for s in app.mem.spans() if s.name == "research.decompose"]

    answer = response.json()["choices"][0]["message"]["content"]
    assert answer.startswith("Beta is best [1].")

    decompose, *later = to_supervisor
    assert decompose[1]["content"] == (
        f"Earlier question:\n\nWhat mats exist?\n\nEarlier answer:\n\n{old_report}\n\n"
        f"The user now asks:\n\n{follow_up}"
    )
    assert len(later) == 3  # assess after each round, then synthesis
    for messages in later:
        assert f"Research query:\n\n{follow_up}\n\n{context}\n\n" in messages[1]["content"]
    assert to_workers
    for messages in [*later, *to_workers]:
        sent = json.dumps(messages)
        assert "The report body" not in sent
        assert "What mats exist?" not in sent
    for messages in to_workers:
        assert follow_up not in json.dumps(messages)

    first_attrs, second_attrs = (attrs(s) for s in spans)
    assert first_attrs["golem.follow_up"] is False
    assert "golem.previous_answer.chars" not in first_attrs
    assert second_attrs["golem.follow_up"] is True
    assert second_attrs["golem.previous_answer.chars"] == len(old_report)
