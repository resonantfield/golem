"""Tests for the supervisor research graph nodes, routers, and dispatch.

The admission router and the worker are faked: ``FakeAdmission`` scripts the
supervisor's decision calls with canned AIMessages, and ``_StubWorker`` /
``_RaisingWorker`` stand in for the compiled worker graph so ``run_round`` can be
exercised without a real worker. Node functions are called directly (the
module-level DI form) so each contract is asserted in isolation.
"""

import asyncio
import json
import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.agent.research.graph import (
    CONTINUATION_MARKER,
    assess,
    decompose,
    finalize_direct,
    parse_continuation,
    research_recursion_limit,
    route_after_assess,
    route_after_decompose,
    run_round,
    synthesize,
)
from golem.agent.research.models import (
    Finding,
    FindingStatus,
    ResearchPlan,
    Source,
    SubtaskSpec,
)
from golem.agent.research.state import ResearchState
from golem.agent.state import AgentState
from golem.config import ResearchLimits, ResearchRoleBudget
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter, StatusEvent

# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


class FakeAdmission:
    """Scripts supervisor (and worker) admission.chat calls in sequence."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[BaseMessage]]] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        return self._responses.pop(0), TokenUsage(total_tokens=7)


class _StubWorker:
    """A compiled-graph stand-in whose ainvoke returns a fixed final state."""

    def __init__(self, final_state: AgentState) -> None:
        self._final_state = final_state

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        return self._final_state


class _RaisingWorker:
    """A worker whose ainvoke raises an exception run_worker does not contain."""

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        raise RuntimeError("unexpected worker failure")


def _limits() -> ResearchLimits:
    return ResearchLimits(
        supervisor=ResearchRoleBudget(max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000),
        worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
        max_workers=9,
        max_rounds=4,
        max_wall_clock_seconds=600,
        max_call_retries=2,
    )


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter(agent_name="test", agent_role="test", correlation_id="c")


def _state(**overrides: object) -> ResearchState:
    base: ResearchState = {
        "messages": [HumanMessage(content="the research query")],
        "findings": [],
        "plan": None,
        "round": 0,
        "deadline": asyncio.get_running_loop().time() + 100.0,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "stopped_on_limit": False,
        "report": None,
        "carry_forward": None,
        "correlation_id": "c",
        "golem_md": "",
        "status_updates": [],
    }
    base.update(overrides)  # type: ignore[typeddict-item]
    return base


def _subtask(label: str = "x") -> SubtaskSpec:
    return SubtaskSpec(label=label, objective="o", scope="s", output_format="f")


def _subtask_dict(label: str = "x") -> dict[str, str]:
    return {"label": label, "objective": "o", "scope": "s", "output_format": "f"}


def _plan_json(*labels: str, plan: str = "the plan") -> str:
    return json.dumps(
        {"kind": "plan", "plan": plan, "subtasks": [_subtask_dict(label) for label in labels]}
    )


def _continue_json(*labels: str) -> str:
    subtasks = [_subtask_dict(label) for label in labels]
    return json.dumps({"kind": "continue", "plan": "more", "subtasks": subtasks})


def _worker_final(content: str = '{"content": "done", "uncovered": []}') -> AgentState:
    return {
        "messages": [HumanMessage(content="q"), AIMessage(content=content)],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 1},
        "sources": [],
    }


def _finding_with_sources(
    *urls: str,
    content: str = "c",
    status: FindingStatus = FindingStatus.OK,
    subtask: str = "o",
    uncovered: list[str] | None = None,
) -> Finding:
    return Finding(
        subtask_id="s",
        subtask=subtask,
        content=content,
        sources=[Source(url=url) for url in urls],  # type: ignore[arg-type]
        status=status,
        uncovered=uncovered or [],
    )


# ---------------------------------------------------------------------------
# decompose
# ---------------------------------------------------------------------------


async def test_decompose_direct_answer_routes_to_finalize_direct() -> None:
    admission = FakeAdmission([AIMessage(content='{"kind": "answer", "answer": "42"}')])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())

    assert result["plan"] is None
    assert result["report"] == "42"
    assert route_after_decompose(result) == "answer"
    assert result["budget_usage"]["llm_calls"] == 1


async def test_decompose_plan_routes_to_run_round() -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a", "b"))])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())

    plan = result["plan"]
    assert isinstance(plan, ResearchPlan)
    assert len(plan.subtasks) == 2
    assert route_after_decompose(result) == "plan"


async def test_decompose_caps_plan_to_max_workers() -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a", "b", "c"))])
    limits = _limits().model_copy(update={"max_workers": 2})
    result = await decompose(_state(), admission=admission, limits=limits, emitter=_emitter())

    plan = result["plan"]
    assert isinstance(plan, ResearchPlan)
    assert len(plan.subtasks) == 2  # trimmed from three to the cap


async def test_decompose_unparseable_after_repair_degrades_to_direct() -> None:
    # Two unparseable replies (initial plus the one repair) degrade to a direct
    # fallback answer rather than crashing the run.
    admission = FakeAdmission([AIMessage(content="not json"), AIMessage(content="still not json")])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())

    assert result["plan"] is None
    assert isinstance(result["report"], str) and result["report"]
    assert route_after_decompose(result) == "answer"
    assert result["budget_usage"]["llm_calls"] == 2  # the repair call is counted


async def test_decompose_continuation_frames_prior_report() -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a"))])
    state = _state(
        messages=[HumanMessage(content="dig into the gaps")],
        carry_forward="PRIOR REPORT: we found X but not Y.",
    )
    result = await decompose(state, admission=admission, limits=_limits(), emitter=_emitter())

    assert route_after_decompose(result) == "plan"  # a continuation still plans
    system, human = admission.calls[0][1]
    assert "continues an earlier research run" in system.content  # the continuation note
    assert "PRIOR REPORT: we found X but not Y." in human.content  # the carried report
    assert "dig into the gaps" in human.content  # the new instruction


# ---------------------------------------------------------------------------
# parse_continuation
# ---------------------------------------------------------------------------


def test_parse_continuation_extracts_prior_report_stripped_of_offer() -> None:
    report = (
        "The findings so far.\n\n## Sources\n[1] https://a.test/\n\n---\n\n"
        f"{CONTINUATION_MARKER} continue?"
    )
    history: list[BaseMessage] = [
        HumanMessage(content="original query"),
        AIMessage(content=report),
        HumanMessage(content="continue please"),
    ]
    carry = parse_continuation(history)

    assert carry is not None
    assert CONTINUATION_MARKER not in carry  # the offer is stripped
    assert not carry.endswith("---")  # the trailing separator is stripped too
    assert "The findings so far." in carry
    assert "[1] https://a.test/" in carry  # the sources are kept as context


def test_parse_continuation_none_without_marker() -> None:
    history: list[BaseMessage] = [
        HumanMessage(content="q1"),
        AIMessage(content="a completed report with no marker"),
        HumanMessage(content="an unrelated new question"),
    ]
    assert parse_continuation(history) is None


def test_parse_continuation_none_on_fresh_request() -> None:
    assert parse_continuation([HumanMessage(content="a brand new query")]) is None


# ---------------------------------------------------------------------------
# run_round
# ---------------------------------------------------------------------------


async def test_run_round_appends_one_finding_per_subtask() -> None:
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a"), _subtask("b")])
    worker = _StubWorker(_worker_final())
    result = await run_round(
        _state(plan=plan),
        worker=worker,
        admission=FakeAdmission([]),
        writer=lambda _e: None,
        limits=_limits(),
    )

    assert len(result["findings"]) == 2
    assert all(isinstance(f, Finding) for f in result["findings"])
    assert result["round"] == 1


async def test_run_round_status_line_reports_ok_and_partial_counts() -> None:
    """Red-first: the round-complete status line reported only 'N ok'; PARTIAL
    findings must be visible too, as 'N ok, M partial'."""
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a"), _subtask("b")])
    # Both workers end naturally with a source but flag an uncovered gap -> PARTIAL.
    partial_state: AgentState = {
        "messages": [HumanMessage(content="q"), AIMessage(content="draft")],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 1},
        "sources": [Source(url="https://ex.test/a")],  # type: ignore[arg-type]
    }
    worker = _StubWorker(partial_state)
    admission = FakeAdmission(
        [AIMessage(content='{"content": "found", "uncovered": ["a gap"]}') for _ in range(2)]
    )
    events: list[StatusEvent] = []

    result = await run_round(
        _state(plan=plan),
        worker=worker,
        admission=admission,
        writer=events.append,
        limits=_limits(),
    )

    assert all(f.status is FindingStatus.PARTIAL for f in result["findings"])
    summaries = [e.summary for e in events]
    assert any("2 finding(s), 0 ok, 2 partial" in s for s in summaries)


async def test_run_round_gather_backstop_maps_a_raise_to_errored_finding() -> None:
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a")])
    result = await run_round(
        _state(plan=plan),
        worker=_RaisingWorker(),
        admission=FakeAdmission([]),
        writer=lambda _e: None,
        limits=_limits(),
    )

    assert len(result["findings"]) == 1
    assert result["findings"][0].status is FindingStatus.ERRORED
    assert result["round"] == 1  # the round still completes


async def test_run_round_backstop_logs_the_uncontained_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # An exception that escapes run_worker (here a RuntimeError standing in for an
    # uncontained tool error) is logged with its type and traceback, not silently
    # converted to an errored Finding.
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a")])
    with caplog.at_level(logging.WARNING, logger="golem.agent.research.graph"):
        await run_round(
            _state(plan=plan, correlation_id="corr-7"),
            worker=_RaisingWorker(),
            admission=FakeAdmission([]),
            writer=lambda _e: None,
            limits=_limits(),
        )

    record = next(r for r in caplog.records if "past run_worker containment" in r.getMessage())
    assert record.exc_info is not None
    assert record.exc_info[0] is RuntimeError  # the real cause survives
    assert record.correlation_id == "corr-7"
    assert record.error_type == "RuntimeError"


async def test_run_round_supervisor_events_carry_supervisor_label() -> None:
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a")])
    events: list[StatusEvent] = []
    await run_round(
        _state(plan=plan),
        worker=_StubWorker(_worker_final()),
        admission=FakeAdmission([]),
        writer=events.append,
        limits=_limits(),
    )

    supervisor_events = [e for e in events if e.agent_role == "supervisor"]
    assert supervisor_events
    assert all(e.agent_name == "Supervisor" for e in supervisor_events)


# ---------------------------------------------------------------------------
# assess: model decisions
# ---------------------------------------------------------------------------


async def test_assess_continue_redispatches() -> None:
    admission = FakeAdmission([AIMessage(content=_continue_json("a"))])
    result = await assess(
        _state(round=1, findings=[Finding(subtask_id="s", subtask="o", content="x")]),
        admission=admission,
        limits=_limits(),
        emitter=_emitter(),
    )

    assert isinstance(result["plan"], ResearchPlan)
    assert route_after_assess(result) == "continue"


async def test_assess_done_synthesizes() -> None:
    admission = FakeAdmission([AIMessage(content='{"kind": "done"}')])
    result = await assess(
        _state(round=1), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["plan"] is None
    assert route_after_assess(result) == "done"
    assert result.get("stopped_on_limit") is not True  # a model-chosen finish


async def test_assess_unparseable_decision_finishes() -> None:
    admission = FakeAdmission([AIMessage(content="nope"), AIMessage(content="still nope")])
    result = await assess(
        _state(round=1), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["plan"] is None  # bias to done on a double parse failure
    assert route_after_assess(result) == "done"


# ---------------------------------------------------------------------------
# assess: hard guards force synthesize past the bounds (no model vote)
# ---------------------------------------------------------------------------


async def test_assess_round_cap_forces_synthesize_and_sets_limit_flag() -> None:
    admission = FakeAdmission([])  # must not be consulted
    result = await assess(
        _state(round=4), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["plan"] is None
    assert route_after_assess(result) == "done"
    # The round cap is a hard-limit stop and drives continuation, so the flag is
    # set, unlike a model-chosen finish.
    assert result["stopped_on_limit"] is True
    assert admission.calls == []


async def test_assess_deadline_forces_synthesize_and_sets_limit_flag() -> None:
    admission = FakeAdmission([])
    past = asyncio.get_running_loop().time() - 1.0
    result = await assess(
        _state(round=1, deadline=past), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["plan"] is None
    assert result["stopped_on_limit"] is True
    assert admission.calls == []


async def test_assess_supervisor_budget_forces_synthesize_and_sets_limit_flag() -> None:
    admission = FakeAdmission([])
    spent = {"llm_calls": 20, "tool_calls": 0, "total_tokens": 0}  # at supervisor max_llm_calls
    result = await assess(
        _state(round=1, budget_usage=spent),
        admission=admission,
        limits=_limits(),
        emitter=_emitter(),
    )

    assert result["plan"] is None
    assert result["stopped_on_limit"] is True
    assert admission.calls == []


# ---------------------------------------------------------------------------
# synthesize and finalize_direct
# ---------------------------------------------------------------------------


async def test_synthesize_returns_report_with_no_sources_unchanged() -> None:
    # A finding with no sources yields an empty numbered set: no citations, no
    # sources section, and (with no limit stop) no continuation offer.
    admission = FakeAdmission([AIMessage(content="The report.")])
    finding = Finding(subtask_id="s", subtask="o", content="x", status=FindingStatus.OK)
    result = await synthesize(_state(findings=[finding]), admission=admission, emitter=_emitter())

    assert result["report"] == "The report."
    assert result["messages"][-1].content == "The report."
    assert admission.calls[0][0] == "supervisor"


async def test_synthesize_appends_sources_section_with_used_referenced_split() -> None:
    # Two sources: the report cites only the first, so it is "used" and the
    # second is "referenced" (gathered but not cited).
    admission = FakeAdmission([AIMessage(content="Finding rests on [1].")])
    finding = _finding_with_sources("https://a.test/", "https://b.test/")
    result = await synthesize(_state(findings=[finding]), admission=admission, emitter=_emitter())

    report = result["report"]
    assert "## Sources" in report
    assert "Sources cited:" in report
    assert "[1] https://a.test/" in report
    assert "Additional sources consulted:" in report
    assert "[2] https://b.test/" in report


async def test_synthesize_integrity_guard_repairs_once_on_out_of_range_citation() -> None:
    # First draft cites [2] but only [1] exists; the one repair returns a draft
    # citing the valid number, so no marker is stripped.
    admission = FakeAdmission(
        [
            AIMessage(content="Claim grounded in [2]."),  # invalid: only [1] exists
            AIMessage(content="Claim grounded in [1]."),  # repair: resolves
        ]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(_state(findings=[finding]), admission=admission, emitter=_emitter())

    assert len(admission.calls) == 2  # the single repair retry happened
    assert "[2]" not in result["report"]  # the invalid citation is gone
    assert "Claim grounded in [1]." in result["report"]


async def test_synthesize_strips_dangling_citation_when_repair_still_invalid() -> None:
    # Both the draft and the repair cite an out-of-range [5]; after the capped
    # repair the dangling marker is stripped, leaving no citation that points
    # nowhere. The valid source [1] still appears in the appended sources list.
    admission = FakeAdmission(
        [
            AIMessage(content="A claim [5]."),  # invalid
            AIMessage(content="A claim [5]."),  # repair still invalid
        ]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(_state(findings=[finding]), admission=admission, emitter=_emitter())

    assert len(admission.calls) == 2
    assert "[5]" not in result["report"]  # the dangling marker is stripped
    assert "A claim." in result["report"]  # the leading space was cleaned up too
    assert "[1] https://a.test/" in result["report"]  # the real source is still listed


async def test_synthesize_surfaces_gaps_in_the_prompt() -> None:
    admission = FakeAdmission([AIMessage(content="report")])
    findings = [
        _finding_with_sources("https://a.test/", uncovered=["the 2025 figures"]),
        _finding_with_sources(status=FindingStatus.ERRORED, subtask="reach the paywalled study"),
    ]
    await synthesize(_state(findings=findings), admission=admission, emitter=_emitter())

    human = admission.calls[0][1][-1].content
    assert "the 2025 figures" in human  # the uncovered angle is surfaced
    assert "reach the paywalled study" in human  # the errored subtask is surfaced


async def test_synthesize_appends_continuation_offer_on_limit_stop() -> None:
    admission = FakeAdmission([AIMessage(content="A report citing [1].")])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=True), admission=admission, emitter=_emitter()
    )

    assert CONTINUATION_MARKER in result["report"]
    assert result["report"].rstrip().endswith('(or simply "continue").')  # the offer is the tail


async def test_synthesize_no_continuation_offer_on_model_finish() -> None:
    admission = FakeAdmission([AIMessage(content="A report citing [1].")])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=False), admission=admission, emitter=_emitter()
    )

    assert CONTINUATION_MARKER not in result["report"]


async def test_finalize_direct_returns_the_stored_answer() -> None:
    result = await finalize_direct(_state(report="the direct answer"), emitter=_emitter())
    assert result["messages"][-1].content == "the direct answer"


# ---------------------------------------------------------------------------
# Routers and recursion limit
# ---------------------------------------------------------------------------


def test_routers_read_the_plan_slot() -> None:
    with_plan: dict[str, Any] = {"plan": ResearchPlan(plan="p", subtasks=[_subtask()])}
    without_plan: dict[str, Any] = {"plan": None}
    assert route_after_decompose(with_plan) == "plan"  # type: ignore[arg-type]
    assert route_after_decompose(without_plan) == "answer"  # type: ignore[arg-type]
    assert route_after_assess(with_plan) == "continue"  # type: ignore[arg-type]
    assert route_after_assess(without_plan) == "done"  # type: ignore[arg-type]


def test_recursion_limit_scales_with_max_rounds() -> None:
    assert research_recursion_limit(_limits()) == 2 * 4 + 5
    assert research_recursion_limit(_limits().model_copy(update={"max_rounds": 7})) == 2 * 7 + 5
