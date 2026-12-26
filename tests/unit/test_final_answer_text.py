"""Removing Golem's own status lines from an answer the client resends.

Every input is built with the functions that format the stream, so a change to
the status format breaks these tests instead of silently breaking the cleanup.
"""

import json

import pytest

from golem.agent.research.report import TRUNCATION_NOTICE
from golem.api.streaming import (
    ANSWER_SEPARATOR,
    final_answer_text,
    format_status_event,
    format_token,
)
from golem.status import StatusEvent


def _text(*chunks: str) -> str:
    """Join SSE chunks into the text a client stores."""
    return "".join(
        json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"]["content"]
        for chunk in chunks
    )


def _status(summary: str, event_type: str = "tool_call", agent: str = "golem") -> str:
    return format_status_event(
        StatusEvent(
            agent_name=agent,
            agent_role="test",
            event_type=event_type,
            summary=summary,
            correlation_id="c",
        )
    )


def _streamed(answer: str, *statuses: str) -> str:
    return _text(*statuses, format_token(ANSWER_SEPARATOR), format_token(answer))


@pytest.mark.parametrize(
    "text",
    [
        "Just an answer.",
        "",
        "  Leading space stays.  ",
        "First part.\n\n---\n\nSecond part.",
        "> A quotation.\n\n---\n\nAnd a comment.",
        # Not at the start, so it is text and not a status block.
        "The log said:\n> **[golem]** calculator -> success\n\n---\n\nDone.",
        f"{TRUNCATION_NOTICE}\n\nThe report.\n\n---\n\nMore.",
    ],
)
def test_text_without_a_leading_status_line_is_unchanged(text: str) -> None:
    assert final_answer_text(text) == text


@pytest.mark.parametrize("agent", ["golem", "Supervisor", "Researcher:US <policy> [2026]"])
def test_status_lines_are_removed(agent: str) -> None:
    text = _streamed(
        "The answer.",
        _status("Calling LLM...", "thinking"),
        _status("web_search({})", agent=agent),
        _status("web_search -> success", "tool_result", agent=agent),
    )
    assert final_answer_text(text) == "The answer."


def test_multi_line_thinking_with_rules_is_removed() -> None:
    thinking = "First idea.\n\n---\n\nSecond idea.\n---\nThird."
    text = _streamed(
        "The answer.", _status(thinking, "thinking"), _status("calculator -> success")
    )
    assert final_answer_text(text) == "The answer."


@pytest.mark.parametrize(
    "thinking", ["One.\n\n---\n\nTwo.", "One.\n\n---", "---\n\nTwo.", "One.\n\n---\n\n"]
)
def test_thinking_with_a_rule_as_the_last_status_line_is_removed(thinking: str) -> None:
    text = _streamed("The answer.", _status("x"), _status(thinking, "thinking"))
    assert final_answer_text(text) == "The answer."


def test_a_report_keeps_its_own_rules() -> None:
    report = "# Report\n\nPart one.\n\n---\n\nPart two.\n\n---\n\n[golem:continue] offer"
    assert final_answer_text(_streamed(report, _status("Writing.", agent="Supervisor"))) == report


def test_a_truncated_report_keeps_its_notice() -> None:
    report = f"{TRUNCATION_NOTICE}\n\nThe report.\n\n## Sources\n[1] https://a.test/"
    assert final_answer_text(_streamed(report, _status("Writing.", agent="Supervisor"))) == report


@pytest.mark.parametrize(
    "answer",
    [
        # Ends with an imitated status line.
        "It is 42.\n\n> **[golem]** calculator -> success",
        # Opens with one, and no separator follows.
        "> **[golem]** calculator -> success\nIt is 42.",
        # A report's own quotation, without and with a later rule.
        "The report.\n\n> **[Note]** quoted\n\nMore.",
        "The report.\n\n> **[Note]** quoted\n\n---\n\nMore.",
    ],
)
def test_a_status_like_line_in_the_answer_does_not_lose_the_answer(answer: str) -> None:
    assert final_answer_text(_streamed(answer, _status("Calling LLM...", "thinking"))) == answer


@pytest.mark.parametrize("copies", [1, 2])
def test_an_imitated_status_block_before_the_answer_is_removed(copies: int) -> None:
    imitated = "> *[thinking]* Calling LLM...\n\n> **[golem]** x -> success\n\n\n---\n\n"
    text = _streamed(imitated * copies + "It is 42.", _status("Calling LLM...", "thinking"))
    assert final_answer_text(text) == "It is 42."


def test_status_without_an_answer_gives_nothing() -> None:
    assert final_answer_text(_text(_status("Calling LLM...", "thinking"), _status("x"))) == ""


def test_a_summary_line_that_is_only_a_rule_becomes_another_rule() -> None:
    text = _text(_status("a\n---\nb\n\n---\n\nc", "thinking"))
    assert text == "> *[thinking]* a\n***\nb\n\n***\n\nc\n"


@pytest.mark.parametrize("line", ["| --- |", "|---|---|", "----", "a --- b", "- ---", "--"])
def test_other_dashes_in_a_summary_are_left_alone(line: str) -> None:
    assert _text(_status(f"a\n{line}\nb")) == f"> **[golem]** a\n{line}\nb\n"
