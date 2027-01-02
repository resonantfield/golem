"""Stage 2 of ``docs/spec-research-reports-chat-images.md``: the chat.

Status in the reasoning channel, the clarifying question and the interim report.
Each test drives real requests through the app over real LLM clients with the
backends mocked, so what is asserted is what a client or a model server gets.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage

from golem.agent.research import graph as graph_module
from golem.agent.research.conversation import (
    ResearchQuery,
    previous_exchange,
    research_query,
)
from golem.api.streaming import final_answer_text
from golem.config import GolemConfig, ResearchLimits
from tests.tracing.support import attrs
from tests.tracing.test_trace_tree import (
    CHAT,
    SUP_URL,
    WRK_URL,
    _App,
    _by_objective,
    _call,
    _config,
    _finalize_json,
    _open_app,
    _reply,
    _scripted,
    _sse,
    _subtask,
)

Message = dict[str, Any]
Chunk = tuple[str, str]


def _user(text: str) -> Message:
    return {"role": "user", "content": text}


def _assistant(text: str) -> Message:
    return {"role": "assistant", "content": text}


def _research_config(**limits: object) -> GolemConfig:
    """The shared two-backend config with some research limits replaced."""
    config = _config()
    research = config.topologies["research"]
    assert isinstance(research.limits, ResearchLimits)
    research.limits = research.limits.model_copy(update=limits)
    return config


def _chunks(response: httpx.Response) -> list[Chunk]:
    """Read a stream as ``(field, text)`` pairs, one per delta field."""
    out: list[Chunk] = []
    for line in response.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for choice in json.loads(line.removeprefix("data: "))["choices"]:
            out += list(choice["delta"].items())
    return out


def _content(chunks: list[Chunk]) -> str:
    return "".join(text for field, text in chunks if field == "content")


def _plan(*labels: str, background: str = "It is about X.") -> str:
    return json.dumps(
        {
            "kind": "plan",
            "plan": "look",
            "background": background,
            "subtasks": [_subtask(label) for label in labels],
        }
    )


def _continue(label: str) -> str:
    return json.dumps({"kind": "continue", "plan": "dig", "subtasks": [_subtask(label)]})


DONE = json.dumps({"kind": "done"})


def _reads_a_page(label: str) -> list[httpx.Response]:
    return [
        _reply(tool_calls=[_call("fetch_webpage", {}, f"call-{label}")]),
        _reply(_finalize_json(f"The {label} finding [S1].")),
    ]


INTERIM_PROMPT = (
    "Write a short interim report for a reader who is waiting for the full one. Address the "
    'reader as "you". Use only the findings below. Start with one short paragraph that gives '
    "the most likely answer so far. Then list up to five of the most useful facts as plain "
    "bullet points. If something important is still open, say so in one sentence. If the question "
    "asks about a specific page, file or picture that could not be opened, say that first. No "
    "headings, no bold labels, no source numbers. Write in the language of the question. In "
    "English, use American spelling."
)


class _Backends:
    """Scripted supervisor and worker servers that record what they are sent."""

    def __init__(
        self,
        supervisor: list[str],
        labels: tuple[str, ...] = ("alpha", "beta"),
        interim: Callable[[], Awaitable[httpx.Response]] | httpx.Response | None = None,
        workers: dict[str, list[httpx.Response]] | None = None,
    ) -> None:
        self._supervisor = _scripted([_sse(text) for text in supervisor])
        scripts = workers or {f"find {label}": _reads_a_page(label) for label in labels}
        self._workers = _by_objective(scripts)
        self._interim = interim
        self.to_supervisor: list[list[Message]] = []
        self.to_workers: list[list[Message]] = []
        self.interim_requests: list[dict[str, Any]] = []

    def _on_supervisor(self, request: httpx.Request) -> httpx.Response:
        self.to_supervisor.append(json.loads(request.content)["messages"])
        return self._supervisor(request)

    async def _on_worker(self, request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        if INTERIM_PROMPT in str(sent["messages"][0]["content"]):
            self.interim_requests.append(sent)
            if isinstance(self._interim, httpx.Response):
                return self._interim
            assert self._interim is not None, "unexpected interim call"
            return await self._interim()
        self.to_workers.append(sent["messages"])
        return self._workers(request)

    async def ask(
        self, app: _App, messages: list[Message], *, stream: bool = True, usage: bool = False
    ) -> httpx.Response:
        body: dict[str, Any] = {"model": "research", "stream": stream, "messages": messages}
        if usage:
            body["stream_options"] = {"include_usage": True}
        with respx.mock(assert_all_called=False) as mock:
            mock.post(SUP_URL).mock(side_effect=self._on_supervisor)
            mock.post(WRK_URL).mock(side_effect=self._on_worker)
            return await app.client.post(CHAT, json=body)


# ---------------------------------------------------------------------------
# 5.1 Status and thinking in the collapsible block
# ---------------------------------------------------------------------------


async def test_quick_streams_status_as_reasoning_and_the_answer_as_content() -> None:
    replies = [
        _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
        _reply("It is 42."),
    ]
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=_scripted(replies))
            body = {"model": "quick", "stream": True, "messages": [_user("What is 6*7?")]}
            chunks = _chunks(await app.client.post(CHAT, json=body))
    assert chunks == [
        ("reasoning_content", "*[thinking]* Calling LLM...\n\n"),
        ("reasoning_content", '**[golem]** calculator({"expression": "6*7"})\n\n'),
        ("reasoning_content", "**[golem]** calculator -&gt; success\n\n"),
        ("reasoning_content", "*[thinking]* Calling LLM...\n\n"),
        ("content", "It is 42."),
    ]


async def test_research_streams_only_the_report_as_content() -> None:
    backends = _Backends([_plan("alpha", "beta"), DONE, "The report [1]."])
    async with _open_app(_research_config(interim_report=False)) as app:
        chunks = _chunks(await backends.ask(app, [_user("q")]))
    content = [text for field, text in chunks if field == "content"]
    assert len(content) == 1
    assert content[0].startswith("The report [1].\n\n## Sources")
    status = [text for field, text in chunks if field == "reasoning_content"]
    assert "**[Supervisor]** Planned 2 subtask(s).\n\n" in status
    assert any(text.startswith("**[Researcher:alpha]** ") for text in status)
    assert not any(text.startswith(">") or "\n---\n" in text for text in status)


async def test_direct_answer_is_the_only_content() -> None:
    backends = _Backends(['{"kind": "answer", "answer": "It is blue."}'])
    async with _open_app(_config()) as app:
        chunks = _chunks(await backends.ask(app, [_user("q")]))
    assert [c for c in chunks if c[0] == "content"] == [("content", "It is blue.")]
    assert chunks[-1][0] == "content"
    assert len(chunks) > 1


# ---------------------------------------------------------------------------
# 5.2 One clarifying question
# ---------------------------------------------------------------------------

CLARIFY_RULE = (
    "You may instead ask the user one question, but ONLY when the query cannot be planned well "
    "without the answer: different likely answers would send the research in different "
    "directions, and neither the query nor the conversation settles it. Typical cases are a "
    "missing budget, place or purpose for a purchase, or a name that could mean two different "
    "things. Do not ask about anything research can find out, about the length or format of "
    "the report, or to be polite. If a sensible assumption exists, plan with it and state it in "
    "background. When in doubt, research. Keep the question to one or two short sentences."
    "\n\nRespond with ONE JSON object and nothing else."
)
CLARIFY_EXAMPLE = (
    '"source_hints": "..."}]}\n\nTo ask the user:\n'
    '{"kind": "clarify", "question": "<your question>"}\n\nNo prose, no code fence,'
)
CLARIFIED_NOTE = (
    "\n\nThe user has answered your question. Plan the research now. If the reply leaves the "
    "choice to you, make a sensible assumption and state it in background. If the reply asks "
    "something else entirely, follow the reply."
)
MARKER = '*Reply with your answer, or say "go ahead" to let me choose.*'
CLARIFY = json.dumps({"kind": "clarify", "question": "What is your budget?"})
ASKED = f"What is your budget?\n\n{MARKER}"
QUESTION = "Which microscope should I buy?"
REPLY = "About 300 dollars."
COMBINED = f"{QUESTION}\n\nGolem asked: What is your budget?\nThe user replied: {REPLY}"


@pytest.mark.parametrize("stream", [True, False])
async def test_a_question_is_sent_with_the_marker_and_starts_no_worker(stream: bool) -> None:
    backends = _Backends([CLARIFY])
    async with _open_app(_config()) as app:
        response = await backends.ask(app, [_user(QUESTION)], stream=stream)
        [span] = [s for s in app.mem.spans() if s.name == "research.decompose"]
    if stream:
        text = _content(_chunks(response))
    else:
        text = response.json()["choices"][0]["message"]["content"]
    assert text == ASKED
    assert backends.to_workers == []
    assert attrs(span)["golem.decision"] == "clarify"
    system = str(backends.to_supervisor[0][0]["content"])
    assert CLARIFY_RULE in system
    assert CLARIFY_EXAMPLE in system
    assert CLARIFIED_NOTE not in system


async def test_the_reply_plans_with_the_question_and_the_answer_together() -> None:
    backends = _Backends([_plan("alpha"), DONE, "The report [1]."], ("alpha",))
    history = [_user(QUESTION), _assistant(f"{ASKED}\n"), _user(REPLY)]
    async with _open_app(_config()) as app:
        await backends.ask(app, history, stream=False)
    decompose, assess, synthesize = backends.to_supervisor
    assert decompose[1]["content"] == f"Research query:\n\n{COMBINED}"
    assert str(decompose[0]["content"]).endswith(CLARIFIED_NOTE)
    assert "You may instead ask" not in str(decompose[0]["content"])
    assert '"clarify"' not in str(decompose[0]["content"])
    for messages in (assess, synthesize):
        assert messages[1]["content"].startswith(f"Research query:\n\n{COMBINED}\n\nFindings")


@pytest.mark.parametrize(
    ("limits", "history"),
    [
        # Never twice in a row.
        ({}, [_user(QUESTION), _assistant(ASKED), _user(REPLY)]),
        ({"clarify": False}, [_user(QUESTION)]),
        # A continuation.
        ({}, [_user("q"), _assistant("The report.\n\n[golem:continue] offer"), _user("go on")]),
    ],
    ids=["just_answered", "setting_off", "continuation"],
)
async def test_a_question_that_is_not_allowed_goes_to_the_repair_call(
    limits: dict[str, object], history: list[Message]
) -> None:
    answer = '{"kind": "answer", "answer": "Fine."}'
    backends = _Backends([CLARIFY, answer])
    async with _open_app(_research_config(**limits)) as app:
        response = await backends.ask(app, history, stream=False)
    assert response.json()["choices"][0]["message"]["content"] == "Fine."
    first, repair = backends.to_supervisor
    assert "clarify" not in str(first[0]["content"])
    assert repair[2]["content"] == CLARIFY


async def test_a_blank_question_goes_to_the_repair_call() -> None:
    blank = json.dumps({"kind": "clarify", "question": "  "})
    backends = _Backends([blank, CLARIFY])
    async with _open_app(_config()) as app:
        response = await backends.ask(app, [_user(QUESTION)], stream=False)
    assert response.json()["choices"][0]["message"]["content"] == ASKED
    assert len(backends.to_supervisor) == 2


async def test_the_exchange_before_the_original_question_is_the_previous_one() -> None:
    backends = _Backends(['{"kind": "answer", "answer": "Fine."}'])
    history = [
        _user("What microscopes exist?"),
        _assistant("Stereo and compound ones."),
        _user(QUESTION),
        _assistant(ASKED),
        _user(REPLY),
    ]
    async with _open_app(_config()) as app:
        await backends.ask(app, history, stream=False)
    assert backends.to_supervisor[0][1]["content"] == (
        "Earlier question:\n\nWhat microscopes exist?\n\n"
        "Earlier answer:\n\nStereo and compound ones.\n\n"
        f"The user now asks:\n\n{COMBINED}"
    )


async def test_a_later_follow_up_sees_the_question_together_with_its_answer() -> None:
    backends = _Backends(['{"kind": "answer", "answer": "Fine."}'])
    history = [
        _user(QUESTION),
        _assistant(ASKED),
        _user(REPLY),
        _assistant("Buy the Alpha."),
        _user("Does it have a camera?"),
    ]
    async with _open_app(_config()) as app:
        await backends.ask(app, history, stream=False)
    system, human = backends.to_supervisor[0]
    assert human["content"] == (
        f"Earlier question:\n\n{COMBINED}\n\nEarlier answer:\n\nBuy the Alpha.\n\n"
        "The user now asks:\n\nDoes it have a camera?"
    )
    # Golem may ask again: the user has not just answered a question.
    assert "You may instead ask" in str(system["content"])


async def test_links_come_from_the_question_and_the_reply_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []
    real = graph_module.run_worker

    async def spy(*args: Any, user_urls: list[str], **kwargs: Any) -> Any:  # noqa: ANN401
        seen.append(user_urls)
        return await real(*args, user_urls=user_urls, **kwargs)

    monkeypatch.setattr(graph_module, "run_worker", spy)
    history = [
        _user("Is https://a.test/1 good?"),
        _assistant(f"Do you mean https://golem.test/x ?\n\n{MARKER}"),
        _user("No, https://b.test/2"),
    ]
    backends = _Backends([_plan("alpha"), DONE, "The report [1]."], ("alpha",))
    async with _open_app(_config()) as app:
        await backends.ask(app, history, stream=False)
    assert seen == [["https://a.test/1", "https://b.test/2"]]


# ---------------------------------------------------------------------------
# 5.3 Interim report after the first round
# ---------------------------------------------------------------------------

FIRST_LINE = (
    "> **Interim report.** Early findings, not yet compared with each other. "
    "The full report follows below."
)
END_LINE = "*End of the interim report. Golem is now writing the full report.*"
EARLY = "Probably alpha."
FRAME = f"{FIRST_LINE}\n\n{EARLY}\n\n{END_LINE}\n\n---\n\n"
TWO_ROUNDS = [_plan("alpha", "beta"), _continue("gamma"), DONE, "The report [1]."]
ONE_ROUND = [_plan("alpha"), DONE, "The report [1]."]


async def test_interim_report_is_sent_once_after_the_first_round() -> None:
    labels = ("alpha", "beta", "gamma")
    with_interim = _Backends(TWO_ROUNDS, labels, interim=_reply(EARLY))
    without = _Backends(TWO_ROUNDS, labels)
    async with _open_app(_research_config()) as app:
        response = await with_interim.ask(app, [_user("What is X?")], usage=True)
        spans = app.mem.spans()
    async with _open_app(_research_config(interim_report=False)) as app:
        plain = await without.ask(app, [_user("What is X?")], usage=True)

    content = [text for field, text in _chunks(response) if field == "content"]
    report = _content(_chunks(plain))
    assert report.startswith("The report [1].")
    assert content == [FRAME, report]
    # Every other call is the same with and without it.
    assert with_interim.to_supervisor == without.to_supervisor
    assert len(with_interim.to_workers) == len(without.to_workers)
    # Its tokens count in the request usage.
    tokens = [
        json.loads(r.text.splitlines()[-4].removeprefix("data: "))["usage"]["total_tokens"]
        for r in (response, plain)
    ]
    assert tokens[0] - tokens[1] == 15
    phases = [
        attrs(s).get("golem.phase")
        for s in spans
        if s.name == "llm.chat" and attrs(s).get("golem.phase") == "interim"
    ]
    assert phases == ["interim"]

    [sent] = with_interim.interim_requests
    assert sent["max_tokens"] == 4096
    assert "chat_template_kwargs" not in sent  # thinking stays on
    assert "tools" not in sent
    human = sent["messages"][1]["content"]
    assert human.startswith("Research query:\n\nWhat is X?\n\n")
    assert "Finding 1 [status: ok] for subtask: find alpha" in human
    # The findings exactly as the first assess call shows them.
    assert human == with_interim.to_supervisor[1][1]["content"]


async def test_interim_report_does_not_wait_for_assess(monkeypatch: pytest.MonkeyPatch) -> None:
    real = graph_module.assess

    async def slow_assess(*args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        await asyncio.sleep(0.2)
        return await real(*args, **kwargs)

    monkeypatch.setattr(graph_module, "assess", slow_assess)
    backends = _Backends(ONE_ROUND, ("alpha",), interim=_reply(EARLY))
    async with _open_app(_config()) as app:
        chunks = _chunks(await backends.ask(app, [_user("q")]))
    assessing = "*[thinking]* Assessing the findings gathered so far.\n\n"
    assert chunks.index(("content", FRAME)) < chunks.index(("reasoning_content", assessing))


async def test_interim_report_knows_what_a_follow_up_is_about() -> None:
    backends = _Backends(ONE_ROUND, ("alpha",), interim=_reply(EARLY))
    history = [_user("q1"), _assistant("a1"), _user("and this one?")]
    async with _open_app(_config()) as app:
        await backends.ask(app, history)
    assert (
        "and this one?\n\nWhat the query refers to, according to the research lead:\n\n"
        "It is about X.\n\n"
    ) in backends.interim_requests[0]["messages"][1]["content"]


async def test_interim_report_is_cleaned() -> None:
    text = f"Probably alpha [1].\n{END_LINE}\n- A fact [2][3]."
    backends = _Backends(ONE_ROUND, ("alpha",), interim=_reply(text))
    async with _open_app(_config()) as app:
        chunks = _chunks(await backends.ask(app, [_user("q")]))
    assert ("content", FRAME.replace(EARLY, "Probably alpha.\n- A fact.")) in chunks


def _cut_reply() -> httpx.Response:
    body = _reply(EARLY).json()
    body["choices"][0]["finish_reason"] = "length"
    return httpx.Response(200, json=body)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        _reply("  "),
        _reply("[1]"),
        _cut_reply(),
    ],
    ids=["failure", "unreadable", "empty", "empty_once_cleaned", "truncated"],
)
async def test_no_interim_report_when_the_call_gives_none(
    reply: httpx.Response, caplog: pytest.LogCaptureFixture
) -> None:
    backends = _Backends(ONE_ROUND, ("alpha",), interim=reply)
    async with _open_app(_config()) as app:
        with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
            content = _content(_chunks(await backends.ask(app, [_user("q")])))
    assert content.startswith("The report [1].")
    assert len(backends.interim_requests) == 1
    assert [r.getMessage() for r in caplog.records].count("no interim report") == 1


async def test_a_slow_interim_report_is_given_up(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(graph_module, "_INTERIM_WAIT_SECONDS", 0.05, raising=False)
    cancelled: list[bool] = []

    async def _hang() -> httpx.Response:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        raise AssertionError("not reached")

    backends = _Backends(ONE_ROUND, ("alpha",), interim=_hang)
    async with _open_app(_config()) as app:
        with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
            content = _content(_chunks(await backends.ask(app, [_user("q")])))
    assert content.startswith("The report [1].")
    assert cancelled == [True]
    assert [r.getMessage() for r in caplog.records].count("no interim report") == 1


async def test_a_blocking_request_makes_no_interim_call() -> None:
    backends = _Backends(ONE_ROUND, ("alpha",), interim=_reply(EARLY))
    async with _open_app(_config()) as app:
        response = await backends.ask(app, [_user("q")], stream=False)
    assert response.json()["choices"][0]["message"]["content"].startswith("The report [1].")
    assert backends.interim_requests == []


async def test_no_interim_call_without_a_usable_finding() -> None:
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        interim=_reply(EARLY),
        workers={"find alpha": [_reply("From memory.")]},
    )
    async with _open_app(_config()) as app:
        content = _content(_chunks(await backends.ask(app, [_user("q")])))
    assert content.startswith("The report")
    assert backends.interim_requests == []


async def test_a_run_that_fails_after_the_interim_report_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _boom(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise RuntimeError("boom")

    monkeypatch.setattr(graph_module, "synthesize", _boom)
    backends = _Backends(ONE_ROUND, ("alpha",), interim=_reply(EARLY))
    async with _open_app(_config()) as app:
        chunks = _chunks(await backends.ask(app, [_user("q")]))
    content = [text for field, text in chunks if field == "content"]
    assert content[0] == FRAME
    assert content[1].startswith("Something went wrong inside Golem.")
    assert len(content) == 2


async def test_the_next_turn_sees_neither_status_nor_interim_text() -> None:
    first = _Backends(ONE_ROUND, ("alpha",), interim=_reply(EARLY))
    second = _Backends(['{"kind": "answer", "answer": "Fine."}'])
    async with _open_app(_config()) as app:
        stored = _content(_chunks(await first.ask(app, [_user("q1")])))
        assert stored.startswith(FIRST_LINE)
        await second.ask(app, [_user("q1"), _assistant(stored), _user("q2")], stream=False)
    report = stored.removeprefix(FRAME)
    assert second.to_supervisor[0][1]["content"] == (
        f"Earlier question:\n\nq1\n\nEarlier answer:\n\n{report}\n\nThe user now asks:\n\nq2"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"{FRAME}The report.\n\n---\n\nMore.", "The report.\n\n---\n\nMore."),
        # A client may trim the parts it stores.
        (f"\n{FIRST_LINE}\n\n{EARLY}\n\n{END_LINE}\n\n---\nThe report.\n", "The report."),
        (FRAME, ""),
        (f"{FIRST_LINE}\n\n{EARLY}\n\n{END_LINE}", ""),
        (f"{FIRST_LINE}\n\nProbably al", ""),
        (f"The report.\n\n{FRAME}", f"The report.\n\n{FRAME}"),
    ],
)
def test_the_interim_frame_is_removed_from_an_answer(text: str, expected: str) -> None:
    assert final_answer_text(text) == expected


def test_a_marker_without_an_original_question_is_an_ordinary_turn() -> None:
    messages = [AIMessage(content=ASKED), HumanMessage(content=REPLY)]
    assert research_query(messages) == ResearchQuery(text=REPLY, user_text=REPLY)
    assert previous_exchange(messages) is None
