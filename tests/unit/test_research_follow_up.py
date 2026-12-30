"""A research follow-up: seeding, the planner's view, and what the rest sees.

The previous exchange reaches the planner only. Assess and synthesis get the
planner's background instead, and workers get neither.
"""

import json
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import TypeAdapter

from golem.agent.research import graph as graph_module
from golem.agent.research.graph import (
    CONTINUATION_MARKER,
    assess,
    decompose,
    research_user_urls,
    run_round,
    synthesize,
)
from golem.agent.research.models import (
    AssessDecision,
    ContinueResearch,
    Finding,
    FinishResearch,
    ResearchDecision,
    ResearchPlan,
)
from golem.agent.research.prompts import (
    assess_messages,
    decompose_messages,
    synthesize_messages,
)
from golem.api.app import _convert_messages, _seed_research_state
from golem.status import CollectingStatusEmitter
from tests.unit.test_research_graph import (
    FakeAdmission,
    _continue_json,
    _finding_with_sources,
    _limits,
    _plan_json,
    _state,
    _subtask,
    _with_background,
)

STATUS = "> *[thinking]* Planning.\n> **[Supervisor]** Writing the research report.\n\n\n---\n\n"
UNANSWERED = "> *[thinking]* Planning.\n"

# Word for word the text of spec-research-follow-ups.md section 5.1, which the
# planner replay of 2026-12-26 tested.
FOLLOW_UP_NOTE = (
    "This query comes after an earlier question in the same conversation. You are given "
    "that question and the answer it received. Use them to work out what the new query "
    'refers to, such as "these", "the second one" or "it".\n'
    "- If the new query is about something else, ignore the earlier exchange completely.\n"
    "- If the earlier answer already contains what the user asks for, answer directly from "
    "it. Say that this comes from the earlier research, and give source names and links "
    "instead of [n] numbers. If you are unsure, or the user wants something newer, plan "
    "research.\n"
    "- If you plan research, name what the query refers to in full, in background and in "
    "every subtask. Workers cannot see the earlier exchange. Take names exactly as the "
    "earlier exchange writes them.\n"
    "- The earlier answer may contain mistakes. Do not present its claims in background as "
    "checked facts."
)
CONTEXT_BLOCK = (
    "\n\nWhat the query refers to, according to the research lead:\n\nIt is about Freedonia."
)


def _seed(turns: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    raw = [{"role": role, "content": content} for role, content in turns]
    return _seed_research_state(_convert_messages(raw), _limits(), "c", "")


def _exchange(state: dict[str, Any]) -> tuple[str | None, str | None]:
    return state["previous_question"], state["previous_answer"]


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


def _follow_up_state(**overrides: object) -> Any:  # noqa: ANN401 -- a TypedDict of mixed values
    return _state(
        **{
            "previous_question": "Which mats exist?",
            "previous_answer": "THE OLD REPORT [1]. See https://a.test/mats.",
            **overrides,
        }
    )


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


async def test_first_question_seeds_no_previous_exchange() -> None:
    state = _seed([("system", "s"), ("user", "q1")])
    assert _exchange(state) == (None, None)
    assert state["query_context"] is None


async def test_follow_up_seeds_the_latest_exchange_cleaned() -> None:
    state = _seed(
        [
            ("user", "q1"),
            ("assistant", f"{STATUS}a1"),
            ("user", "q2"),
            ("assistant", f"{STATUS}The report.\n\n---\n\nIts end."),
            ("user", "q3"),
        ]
    )
    assert _exchange(state) == ("q2", "The report.\n\n---\n\nIts end.")
    assert state["carry_forward"] is None


async def test_a_run_that_never_answered_is_skipped() -> None:
    later = [("user", "q2"), ("assistant", UNANSWERED), ("user", "q3")]
    assert _exchange(_seed([("user", "q1"), ("assistant", "a1"), *later])) == ("q1", "a1")
    assert _exchange(_seed(later)) == (None, None)


async def test_an_answer_with_no_question_before_it_is_not_an_exchange() -> None:
    assert _exchange(_seed([("assistant", "hello"), ("user", "q")])) == (None, None)


async def test_only_the_text_of_a_question_with_an_image_is_used() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    answer = ("assistant", "a mat")
    with_text = [{"type": "text", "text": "what is this?"}, image]
    assert _exchange(_seed([("user", with_text), answer, ("user", "q")])) == (
        "what is this?",
        "a mat",
    )
    assert _exchange(_seed([("user", [image]), answer, ("user", "q")])) == (
        "Explain what the attached image shows.",
        "a mat",
    )


async def test_both_texts_are_limited_and_cut_at_a_line_break() -> None:
    line = "x" * 99 + "\n"
    state = _seed([("user", line * 50), ("assistant", line * 1_300), ("user", "q")])
    assert _exchange(state) == ((line * 40).rstrip("\n"), (line * 1_200).rstrip("\n"))


async def test_a_text_without_a_line_break_is_still_limited() -> None:
    state = _seed([("user", "x" * 5_000), ("assistant", "y" * 130_000), ("user", "q")])
    assert _exchange(state) == ("x" * 4_000, "y" * 120_000)


async def test_continuation_carries_a_clean_report_and_no_exchange() -> None:
    report = f"The report.\n\n{CONTINUATION_MARKER} offer"
    state = _seed([("user", "q1"), ("assistant", STATUS + report), ("user", "continue")])
    assert state["carry_forward"] == "The report."
    assert _exchange(state) == (None, None)


# ---------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------


def test_links_of_the_previous_exchange_count_as_the_users() -> None:
    urls = research_user_urls(
        "and https://q.test/3 ?",
        None,
        previous_question="see https://q.test/1",
        previous_answer="[1] A - https://a.test/x\n[2] B - https://q.test/1",
    )
    assert urls == ["https://q.test/3", "https://q.test/1", "https://a.test/x"]


async def test_workers_may_open_links_of_the_previous_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    async def fake_run_worker(*args: object, user_urls: list[str], **kwargs: object) -> Finding:
        seen.append(user_urls)
        return _finding_with_sources("https://b.test/")

    monkeypatch.setattr(graph_module, "run_worker", fake_run_worker)
    await run_round(
        _follow_up_state(plan=ResearchPlan(plan="p", subtasks=[_subtask()])),
        worker=None,
        admission=FakeAdmission([]),  # type: ignore[arg-type]
        writer=lambda _e: None,
        limits=_limits(),
    )
    assert seen == [["https://a.test/mats"]]


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def test_planner_message_and_note_on_a_follow_up() -> None:
    fresh_system, _ = decompose_messages("Which is best?", "ctx", max_workers=3)
    system, human = decompose_messages(
        "Which is best?",
        "ctx",
        max_workers=3,
        previous_question="Which mats exist?",
        previous_answer="Mats {A} and B.",
    )
    assert system.content == f"{fresh_system.content}\n\n{FOLLOW_UP_NOTE}"
    assert human.content == (
        "Earlier question:\n\nWhich mats exist?\n\n"
        "Earlier answer:\n\nMats {A} and B.\n\n"
        "The user now asks:\n\nWhich is best?"
    )


def test_planner_message_without_a_previous_exchange_is_unchanged() -> None:
    system, human = decompose_messages("q", "", max_workers=3)
    assert "earlier question" not in str(system.content)
    assert str(system.content).endswith("nothing outside the JSON object.")
    assert human.content == "Research query:\n\nq"


async def test_decompose_shows_the_planner_the_previous_exchange() -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a"))])
    await decompose(
        _follow_up_state(),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    system, human = admission.calls[0][1]
    assert isinstance(system, SystemMessage)
    assert FOLLOW_UP_NOTE in str(system.content)
    assert "Earlier question:\n\nWhich mats exist?" in str(human.content)
    assert "Earlier answer:\n\nTHE OLD REPORT [1]." in str(human.content)


@pytest.mark.parametrize(
    ("follow_up", "report"),
    [(True, "In May, says the BBC."), (False, "In May [1], says the BBC.")],
)
async def test_direct_answer_drops_citation_markers_only_on_a_follow_up(
    follow_up: bool, report: str
) -> None:
    reply = AIMessage(content='{"kind": "answer", "answer": "In May [1], says the BBC."}')
    result = await decompose(
        _follow_up_state() if follow_up else _state(),
        admission=FakeAdmission([reply]),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert result["report"] == report


async def test_direct_answer_on_a_follow_up_keeps_numbered_links() -> None:
    answer = "In May [3], see [1](https://a.test/) and [[2]](https://b.test/)."
    reply = AIMessage(content=json.dumps({"kind": "answer", "answer": answer}))
    result = await decompose(
        _follow_up_state(),
        admission=FakeAdmission([reply]),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert result["report"] == "In May, see [1](https://a.test/) and [[2]](https://b.test/)."


# ---------------------------------------------------------------------------
# Query context for assess and synthesis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("follow_up", "background", "expected"),
    [
        (True, " It is about Freedonia. ", "It is about Freedonia."),
        (True, "  ", None),
        (False, "It is about Freedonia.", None),
    ],
)
async def test_decompose_sets_the_query_context_on_a_follow_up(
    follow_up: bool, background: str, expected: str | None
) -> None:
    result = await decompose(
        _follow_up_state() if follow_up else _state(),
        admission=FakeAdmission([_with_background(_plan_json("a"), background)]),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert result.get("query_context") == expected


async def test_assess_and_synthesize_get_the_context_and_not_the_old_report() -> None:
    admission = FakeAdmission(
        [
            _with_background(_continue_json("b"), "Another background."),
            AIMessage(content='{"kind": "done"}'),
            AIMessage(content="The new report [1]."),
        ]
    )
    state = _follow_up_state(
        query_context="It is about Freedonia.",
        findings=[_finding_with_sources("https://b.test/")],
        round=1,
    )
    kwargs: dict[str, Any] = {"admission": admission, "limits": _limits(), "emitter": _emitter()}
    first = await assess(state, **kwargs)
    assert "query_context" not in first  # assess does not change it
    await assess({**state, **first, "round": 2}, **kwargs)
    await synthesize(state, **kwargs)

    assert len(admission.calls) == 3
    for _role, messages in admission.calls:
        human = str(messages[1].content)
        assert human.startswith(f"Research query:\n\nthe research query{CONTEXT_BLOCK}\n\n")
        assert "THE OLD REPORT" not in "".join(str(m.content) for m in messages)


def test_context_block_is_the_only_difference_in_both_messages() -> None:
    findings = [_finding_with_sources("https://b.test/")]

    def build(**extra: Any) -> list[list[BaseMessage]]:  # noqa: ANN401
        return [
            assess_messages("q", findings, "", max_workers=3, **extra),
            synthesize_messages("q", findings, [], "", **extra),
        ]

    plain, with_context = build(), build(query_context="It is about Freedonia.")
    assert str(plain[0][1].content).startswith("Research query:\n\nq\n\nFindings so far:\n\n")
    assert str(plain[1][1].content).startswith("Research query:\n\nq\n\nFindings:\n\n")
    for before, after in zip(plain, with_context, strict=True):
        assert isinstance(after[1], HumanMessage)
        assert after[0].content == before[0].content
        assert str(after[1].content).replace(CONTEXT_BLOCK, "", 1) == before[1].content


# ---------------------------------------------------------------------------
# background: null
# ---------------------------------------------------------------------------


def test_null_background_is_accepted_as_blank() -> None:
    body = {"plan": "p", "background": None, "subtasks": []}
    plan: Any = TypeAdapter(ResearchDecision).validate_python({"kind": "plan", **body})
    more: ContinueResearch | FinishResearch = TypeAdapter(AssessDecision).validate_python(
        {"kind": "continue", **body}
    )
    assert isinstance(plan, ResearchPlan) and plan.background == ""
    assert isinstance(more, ContinueResearch) and more.background == ""
