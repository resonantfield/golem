"""The ``worker.finalize`` span records what the finalize call was given.

The finalize call reads a cleaned, trimmed copy of the worker transcript. These
attributes make the trim, and a transcript that ends on an unexecuted tool
call, visible in a trace.
"""

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from golem import tracing
from golem.agent.research.models import DraftState
from golem.agent.research.worker import (
    _FINALIZE_TRANSCRIPT_CHAR_BUDGET,
    _finalize,
    _trim_transcript,
)
from golem.config import FinalizeSettings
from tests.tracing.support import MemoryTracing, attrs
from tests.unit.test_research_worker import FakeAdmission

PREFIX = "golem.finalize.transcript."
REPLY = AIMessage(content='{"content": "c", "uncovered": []}')


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime, shut down after the test."""
    memory = MemoryTracing()
    yield memory
    memory.close()


def _tool_turn(call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "fetch_webpage", "args": {"url": "https://e.test"}, "id": call_id}],
    )


async def _finalize_traced(
    mem: MemoryTracing, transcript: list[BaseMessage]
) -> tuple[Mapping[str, Any], list[BaseMessage]]:
    """Run one finalize call under a ``worker.finalize`` span.

    Returns:
        The span's attributes and the transcript messages the call was sent
        (the finalize system prompt at position 0 left out).
    """
    admission = FakeAdmission([REPLY])
    with mem.request(), tracing.span("worker.finalize", kind=tracing.CHAIN):
        await _finalize(
            transcript,
            admission=admission,  # type: ignore[arg-type]
            deadline=1e12,
            settings=FinalizeSettings(),
            draft_state=DraftState.COMPLETE,
        )
    sent = admission.calls[0][1]
    assert isinstance(sent[0], SystemMessage)
    return attrs(mem.one("worker.finalize")), sent[1:]


class TestTrimResult:
    """The trim reports what it removed without changing what it keeps."""

    def test_under_budget_reports_nothing_dropped(self) -> None:
        transcript: list[BaseMessage] = [HumanMessage(content="abc"), AIMessage(content="de")]
        trimmed = _trim_transcript(transcript, char_budget=100)
        assert trimmed.messages == transcript
        assert (trimmed.messages_total, trimmed.messages_dropped) == (2, 0)
        assert (trimmed.chars_total, trimmed.chars_dropped, trimmed.chars_limit) == (5, 0, 100)

    def test_over_budget_reports_what_was_removed(self) -> None:
        transcript: list[BaseMessage] = [
            HumanMessage(content="s" * 10),
            AIMessage(content="a" * 10),
            *[AIMessage(content="m" * 50) for _ in range(4)],
            AIMessage(content="n" * 20),
        ]
        trimmed = _trim_transcript(transcript, char_budget=60)
        assert [len(str(m.content)) for m in trimmed.messages] == [10, 10, 20]
        assert (trimmed.messages_total, trimmed.messages_dropped) == (7, 4)
        assert (trimmed.chars_total, trimmed.chars_dropped, trimmed.chars_limit) == (240, 200, 60)


class TestFinalizeSpanAttributes:
    """The attributes describe the messages sent to the finalize call."""

    async def test_transcript_under_the_budget(self, mem: MemoryTracing) -> None:
        transcript: list[BaseMessage] = [
            SystemMessage(content="worker system prompt"),
            HumanMessage(content="the subtask"),
            AIMessage(content="draft findings"),
            HumanMessage(content="[budget reminder] wrap up now"),
        ]
        got, sent = await _finalize_traced(mem, transcript)
        assert len(sent) == 2
        assert got[PREFIX + "messages_total"] == 2
        assert got[PREFIX + "messages_dropped"] == 0
        assert got[PREFIX + "chars_total"] == len("the subtask") + len("draft findings")
        assert got[PREFIX + "chars_dropped"] == 0
        assert got[PREFIX + "chars_limit"] == _FINALIZE_TRANSCRIPT_CHAR_BUDGET
        assert got[PREFIX + "ends_on_tool_call"] is False

    async def test_transcript_over_the_budget(self, mem: MemoryTracing) -> None:
        page = "p" * 9000
        turns: list[BaseMessage] = []
        for n in range(8):
            turns += [_tool_turn(f"c{n}"), ToolMessage(content=page, tool_call_id=f"c{n}")]
        clean: list[BaseMessage] = [
            HumanMessage(content="the subtask"),
            *turns,
            AIMessage(content="final draft"),
        ]
        transcript: list[BaseMessage] = [SystemMessage(content="worker system prompt"), *clean]
        got, sent = await _finalize_traced(mem, transcript)

        chars = lambda ms: sum(len(str(m.content)) for m in ms)  # noqa: E731
        assert len(sent) < len(clean)
        assert got[PREFIX + "messages_total"] == len(clean)
        assert got[PREFIX + "messages_dropped"] == len(clean) - len(sent)
        assert got[PREFIX + "chars_total"] == chars(clean)
        assert got[PREFIX + "chars_dropped"] == chars(clean) - chars(sent)
        assert got[PREFIX + "chars_dropped"] > 0
        assert got[PREFIX + "chars_limit"] == _FINALIZE_TRANSCRIPT_CHAR_BUDGET
        assert chars(sent) <= _FINALIZE_TRANSCRIPT_CHAR_BUDGET
        assert got[PREFIX + "ends_on_tool_call"] is False

    async def test_transcript_ending_on_an_assistant_tool_call(self, mem: MemoryTracing) -> None:
        transcript: list[BaseMessage] = [
            SystemMessage(content="worker system prompt"),
            HumanMessage(content="the subtask"),
            _tool_turn("c1"),
            ToolMessage(content="a page", tool_call_id="c1"),
            _tool_turn("c2"),
            HumanMessage(content="[budget reminder] wrap up now"),
        ]
        got, sent = await _finalize_traced(mem, transcript)
        assert isinstance(sent[-1], AIMessage) and sent[-1].tool_calls
        assert got[PREFIX + "ends_on_tool_call"] is True
        assert got[PREFIX + "messages_dropped"] == 0

    async def test_untraced_finalize_sends_the_same_messages(self, mem: MemoryTracing) -> None:
        transcript: list[BaseMessage] = [
            HumanMessage(content="the subtask"),
            AIMessage(content="draft findings"),
        ]
        _, traced_sent = await _finalize_traced(mem, transcript)
        admission = FakeAdmission([REPLY])
        assert tracing.is_active() is False
        await _finalize(
            transcript,
            admission=admission,  # type: ignore[arg-type]
            deadline=1e12,
            settings=FinalizeSettings(),
            draft_state=DraftState.COMPLETE,
        )
        assert admission.calls[0][1][1:] == traced_sent
