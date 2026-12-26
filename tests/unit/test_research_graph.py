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
    _DECISION_THINKING_CLOSE,
    _STOP_SYNTHESIS_FAILED,
    _SUPERVISOR_REPAIR_MAX_TOKENS,
    _SYNTHESIS_THINKING_CLOSE,
    CONTINUATION_MARKER,
    _finding_census,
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
from golem.agent.research.report import TRUNCATION_NOTICE
from golem.agent.research.state import ResearchState
from golem.agent.state import AgentState
from golem.config import ResearchLimits, ResearchRoleBudget
from golem.exceptions import BackendsExhaustedError, LLMClientError
from golem.llm.models import ThinkingBudget, TokenUsage
from golem.status import CollectingStatusEmitter, StatusEvent
from golem.tools.provenance import SourceOrigin

# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


# Clears the finalize classification's 400-char floor, so a scripted finalize
# reply classifies OK and triggers no salvage retry.
_LONG = ("lorem " * 80).strip()


class FakeAdmission:
    """Scripts supervisor (and worker) admission.chat calls in sequence."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[BaseMessage]]] = []
        self.max_tokens_seen: list[int | None] = []
        self.thinking_budgets_seen: list[object] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float | None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        self.max_tokens_seen.append(max_tokens)
        self.thinking_budgets_seen.append(thinking_budget)
        return self._responses.pop(0), TokenUsage(total_tokens=7)


class _StubWorker:
    """A compiled-graph stand-in whose ainvoke returns a fixed final state."""

    def __init__(self, final_state: AgentState) -> None:
        self._final_state = final_state

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        return self._final_state


class _RaisingWorker:
    """A worker whose ainvoke raises an exception run_worker does not contain."""

    def __init__(self, error: Exception | None = None) -> None:
        self._error = error or RuntimeError("unexpected worker failure")

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        raise self._error


class _ScriptedAdmission:
    """An admission stand-in that plays a fixed script of replies and errors."""

    def __init__(self, script: list[AIMessage | Exception]) -> None:
        self._script = list(script)
        self.calls = 0

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        deadline: float | None,
        **kwargs: object,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls += 1
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step, TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)


class _RaisingAdmission:
    """An admission stand-in whose chat always raises, counting attempts.

    Optionally records the ``deadline`` each call was given, for the
    deadline-exempt (``deadline=None``) synthesize assertion.
    """

    def __init__(self, error: Exception | None = None) -> None:
        self._error = error or BackendsExhaustedError("no reachable backend")
        self.calls = 0
        self.deadlines: list[float | None] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float | None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls += 1
        self.deadlines.append(deadline)
        raise self._error


class _SleepingAdmission:
    """An admission stand-in that sleeps before returning, to exercise the
    synthesize heartbeat, and records the deadline it was given."""

    def __init__(self, response: AIMessage, sleep: float) -> None:
        self._response = response
        self._sleep = sleep
        self.deadlines: list[float | None] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float | None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.deadlines.append(deadline)
        await asyncio.sleep(self._sleep)
        return self._response, TokenUsage(total_tokens=7)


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
        "direct": False,
        "round": 0,
        "deadline": asyncio.get_running_loop().time() + 1000.0,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "stopped_on_limit": False,
        "stop_reason": None,
        "report": None,
        "report_outcome": None,
        "carry_forward": None,
        "previous_question": None,
        "previous_answer": None,
        "query_context": None,
        "correlation_id": "c",
        "golem_md": "",
        "date_line": "",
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


async def test_decompose_transport_failure_degrades_to_direct(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A transport/admission failure in decompose degrades to a direct fallback
    answer (today only parse failures degrade; transport failures propagate), and
    logs the degraded-step event with step='decompose'."""
    admission = _RaisingAdmission()
    with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
        result = await decompose(
            _state(),
            admission=admission,  # type: ignore[arg-type]
            limits=_limits(),
            emitter=_emitter(),
        )

    assert result["plan"] is None
    assert isinstance(result["report"], str) and result["report"]  # a fallback answer
    assert route_after_decompose(result) == "answer"
    record = next(r for r in caplog.records if r.getMessage() == "supervisor step degraded")
    assert record.step == "decompose"
    assert record.error_type == "BackendsExhaustedError"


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


async def test_run_round_logs_the_origin_distribution(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provenance measurement: each round reports how its sources were obtained.

    The MODEL count is the fabrication signal, and it is the number that decides
    whether identifier-addressed search results are worth building.
    """
    import logging

    plan = ResearchPlan(plan="p", subtasks=[_subtask("a")])
    final: AgentState = {
        "messages": [
            HumanMessage(content="q"),
            AIMessage(content='{"content": "done", "uncovered": []}'),
        ],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 1},
        "sources": [
            Source(url="https://s.test/1", origin=SourceOrigin.SEARCHED),  # type: ignore[arg-type]
            Source(url="https://s.test/2", origin=SourceOrigin.SEARCHED),  # type: ignore[arg-type]
            Source(url="https://d.test/1", origin=SourceOrigin.DERIVED),  # type: ignore[arg-type]
            Source(url="https://m.test/1", origin=SourceOrigin.MODEL),  # type: ignore[arg-type]
        ],
    }

    # One scripted response for the worker's finalize call; without it the
    # worker errors and its sources never reach a Finding.
    admission = FakeAdmission([AIMessage(content=f'{{"content": "{_LONG}", "uncovered": []}}')])

    with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
        await run_round(
            _state(plan=plan),
            worker=_StubWorker(final),
            admission=admission,
            writer=lambda _e: None,
            limits=_limits(),
        )

    record = next(r for r in caplog.records if r.getMessage() == "round source provenance")
    assert record.round == 1
    assert record.sources_total == 4
    assert record.sources_searched == 2
    assert record.sources_derived == 1
    assert record.sources_model == 1
    assert record.sources_user == 0
    assert record.sources_unknown == 0


async def test_run_round_status_line_reports_partial_omitting_zero_categories() -> None:
    """Status census: the round-complete census names every non-zero status and omits zeros;
    two PARTIAL findings read '2 partial', not '0 ok, 2 partial'."""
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
        [AIMessage(content=f'{{"content": "{_LONG}", "uncovered": ["a gap"]}}') for _ in range(2)]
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
    assert any("2 finding(s), 2 partial." in s for s in summaries)
    assert not any("0 ok" in s for s in summaries)  # zero categories omitted


def test_finding_census_names_all_statuses_and_omits_zeros() -> None:
    """Status census: names ok/partial/empty/errored, omitting zero-count categories."""
    findings = [
        _finding_with_sources("https://a/", status=FindingStatus.OK),
        _finding_with_sources("https://b/", status=FindingStatus.PARTIAL),
        _finding_with_sources(content="", status=FindingStatus.EMPTY),
        _finding_with_sources(content="", status=FindingStatus.ERRORED),
    ]
    assert _finding_census(findings) == "1 ok, 1 partial, 1 empty, 1 errored"
    only_errored = [_finding_with_sources(content="", status=FindingStatus.ERRORED)]
    assert _finding_census(only_errored) == "1 errored"  # no unaccounted "0 ok, 0 partial"


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("unexpected worker failure"),
        # A Finding invariant violation that escaped the worker's own containment
        # is a ValueError (pydantic's ValidationError subclasses it).
        ValueError("empty finding must not carry content (12 chars)"),
    ],
)
async def test_run_round_gather_backstop_maps_a_raise_to_errored_finding(
    error: Exception,
) -> None:
    plan = ResearchPlan(plan="p", subtasks=[_subtask("a")])
    result = await run_round(
        _state(plan=plan),
        worker=_RaisingWorker(error),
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


async def test_assess_admission_failure_is_contained_and_routes_to_synthesize(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Red-first (run A): an injected admission failure kills the graph today.
    After: assess contains it, routes to synthesize with stopped_on_limit set, and
    logs one 'supervisor step degraded' event with step, error type, and round."""
    admission = _RaisingAdmission()
    with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
        result = await assess(
            _state(round=1),
            admission=admission,  # type: ignore[arg-type]
            limits=_limits(),
            emitter=_emitter(),
        )

    assert result["plan"] is None
    assert route_after_assess(result) == "done"  # a failed assess routes to synthesize
    assert result["stopped_on_limit"] is True  # so continuation is offered
    record = next(r for r in caplog.records if r.getMessage() == "supervisor step degraded")
    assert record.step == "assess"
    assert record.error_type == "BackendsExhaustedError"
    assert record.round == 1


async def test_assess_client_error_is_contained_too() -> None:
    """A reachable-backend LLMClientError from assess is contained the same way."""
    admission = _RaisingAdmission(LLMClientError("boom", backend_name="sup", status_code=500))
    result = await assess(
        _state(round=2),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert result["plan"] is None
    assert result["stopped_on_limit"] is True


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
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["report"] == "The report."
    assert result["messages"][-1].content == "The report."
    assert admission.calls[0][0] == "supervisor"


async def test_synthesize_appends_only_the_cited_sources() -> None:
    # Two sources gathered, one cited. Only the cited source is listed: an
    # uncited page backed no claim and is not a reference.
    admission = FakeAdmission([AIMessage(content="Finding rests on [1].")])
    finding = _finding_with_sources("https://a.test/", "https://b.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    report = result["report"]
    assert "## Sources" in report
    assert "[1] https://a.test/" in report
    assert "Additional sources consulted" not in report
    assert "https://b.test/" not in report


async def test_synthesize_lists_all_sources_when_the_report_cited_none() -> None:
    """Sources gathered but nothing cited: list them all, not nothing.

    The companion to the no-sources-at-all case above, which renders no section.
    Everything in the numbered set has already survived rejection, so this is a
    real page that did not ground a claim, not a citation titled "404!".
    """
    admission = FakeAdmission([AIMessage(content="A report with no citation markers.")])
    finding = _finding_with_sources("https://a.test/", "https://b.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    report = result["report"]
    assert "## Sources" in report
    assert "[1] https://a.test/" in report
    assert "[2] https://b.test/" in report


async def test_synthesize_logs_the_citable_origin_distribution(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The same distribution over the set actually offered to the model."""
    import logging

    admission = FakeAdmission([AIMessage(content="A report citing [1].")])
    finding = Finding(
        subtask_id="s",
        subtask="o",
        content="c",
        sources=[
            Source(url="https://u.test/1", origin=SourceOrigin.USER),  # type: ignore[arg-type]
            Source(url="https://m.test/1", origin=SourceOrigin.MODEL),  # type: ignore[arg-type]
            Source(url="https://x.test/1"),  # defaults to UNKNOWN
        ],
        status=FindingStatus.OK,
    )

    with caplog.at_level(logging.INFO, logger="golem.agent.research.graph"):
        await synthesize(
            _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
        )

    record = next(r for r in caplog.records if r.getMessage() == "citable source provenance")
    assert record.sources_total == 3
    assert record.sources_user == 1
    assert record.sources_model == 1
    assert record.sources_unknown == 1
    assert record.sources_searched == 0
    assert record.sources_derived == 0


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
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert len(admission.calls) == 2  # the single repair retry happened
    assert "[2]" not in result["report"]  # the invalid citation is gone
    assert "Claim grounded in [1]." in result["report"]


async def test_synthesize_strips_dangling_citation_when_repair_still_invalid() -> None:
    # Both the draft and the repair cite an out-of-range [5]; after the capped
    # repair the dangling marker is stripped, leaving no citation that points
    # nowhere.
    #
    # Stripping the last marker also empties the cited set, so the report ships
    # with no sources section at all even though a real page was read. That is
    # the deliberate consequence of listing only what the report cited: with
    # every citation gone there is nothing the text is grounded in to list.
    admission = FakeAdmission(
        [
            AIMessage(content="A claim [5]."),  # invalid
            AIMessage(content="A claim [5]."),  # repair still invalid
        ]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert len(admission.calls) == 2
    assert "[5]" not in result["report"]  # the dangling marker is stripped
    assert "A claim." in result["report"]  # the leading space was cleaned up too
    # Stripping the last marker leaves a body citing nothing, which is the same
    # state as a modelless report: list everything that survived rejection rather
    # than shipping a report with no sources at all.
    assert "[1] https://a.test/" in result["report"]


async def test_synthesize_surfaces_gaps_in_the_prompt() -> None:
    admission = FakeAdmission([AIMessage(content="report")])
    findings = [
        _finding_with_sources("https://a.test/", uncovered=["the 2025 figures"]),
        _finding_with_sources(
            content="", status=FindingStatus.ERRORED, subtask="reach the paywalled study"
        ),
    ]
    await synthesize(
        _state(findings=findings), admission=admission, limits=_limits(), emitter=_emitter()
    )

    human = admission.calls[0][1][-1].content
    assert "the 2025 figures" in human  # the uncovered angle is surfaced
    assert "reach the paywalled study" in human  # the errored subtask is surfaced


async def test_synthesize_appends_continuation_offer_on_limit_stop() -> None:
    admission = FakeAdmission([AIMessage(content="A report citing [1].")])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=True),
        admission=admission,
        limits=_limits(),
        emitter=_emitter(),
    )

    assert CONTINUATION_MARKER in result["report"]
    assert result["report"].rstrip().endswith('(or simply "continue").')  # the offer is the tail


async def test_synthesize_no_continuation_offer_on_model_finish() -> None:
    admission = FakeAdmission([AIMessage(content="A report citing [1].")])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=False),
        admission=admission,
        limits=_limits(),
        emitter=_emitter(),
    )

    assert CONTINUATION_MARKER not in result["report"]


# ---------------------------------------------------------------------------
# synthesize resilience ladder (section 2)
# ---------------------------------------------------------------------------


async def test_synthesize_raise_through_is_contained_with_modelless_report() -> None:
    """Red-first (run-A class): an admission failure propagates out of synthesize
    today. After: one retry, then a modelless report built from the findings, and
    the node never raises."""
    findings = [
        _finding_with_sources(
            "https://ex.test/a", content="finding one content", subtask="the alpha subtask"
        )
    ]
    admission = _RaisingAdmission()

    result = await synthesize(
        _state(findings=findings, stopped_on_limit=False),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )

    report = result["report"]
    assert "finding one content" in report  # the findings' content is compiled in
    assert "https://ex.test/a" in report  # numbered sources listed
    assert report.startswith(_COMPILED_PREAMBLE)  # honest degradation preamble
    assert CONTINUATION_MARKER in report  # continuation offer present
    assert admission.calls == 2  # one retry: two attempts before degrading
    # The node returned a report and a final message; it never raised.
    assert result["messages"][-1].content == report


async def test_modelless_report_lists_every_source_under_one_heading() -> None:
    """The degraded path emits no [n] markers, so nothing would be "cited".

    Listing everything consulted under a plain heading is the honest description
    of that report; dropping the section would lose attribution entirely.
    """
    findings = [
        _finding_with_sources(
            "https://ex.test/a", "https://ex.test/b", content="c", subtask="the subtask"
        )
    ]

    result = await synthesize(
        _state(findings=findings, stopped_on_limit=False),
        admission=_RaisingAdmission(),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )

    report = result["report"]
    assert "## Sources" in report
    assert "https://ex.test/a" in report
    assert "https://ex.test/b" in report
    assert "Additional sources consulted" not in report


async def test_synthesize_passes_no_run_deadline() -> None:
    """Synthesize is deadline-exempt: it must hand admission deadline=None so slot
    acquisition uses the fixed window, not an already-expired run remainder."""
    admission = _SleepingAdmission(AIMessage(content="A report."), sleep=0.0)
    finding = _finding_with_sources("https://a.test/")

    await synthesize(
        _state(findings=[finding]),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )

    assert admission.deadlines == [None]  # the single synthesis call carried no deadline


async def test_synthesize_emits_heartbeats_under_throttle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the (slow) synthesis call runs, a throttled heartbeat re-emits the
    'writing the research report' status so the stream is never silent."""
    import golem.agent.research.graph as graph_mod

    monkeypatch.setattr(graph_mod, "_SYNTHESIS_HEARTBEAT_SECONDS", 0.02)
    admission = _SleepingAdmission(AIMessage(content="A report."), sleep=0.12)
    emitter = _emitter()
    finding = _finding_with_sources("https://a.test/")

    await synthesize(
        _state(findings=[finding]),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=emitter,
    )

    beats = [e for e in emitter.events if "research report" in e.summary.lower()]
    # The opening status plus at least one heartbeat fired during the ~0.12s call.
    assert len(beats) >= 2


async def test_finalize_direct_returns_the_stored_answer() -> None:
    result = await finalize_direct(_state(report="the direct answer"), emitter=_emitter())
    assert result["messages"][-1].content == "the direct answer"


# ---------------------------------------------------------------------------
# Honest degrade wording, real stop reason, and the wall-clock dispatch gate
# ---------------------------------------------------------------------------


async def test_decompose_double_parse_failure_uses_honest_wording() -> None:
    """Honest degrade wording: the parse double-failure message names the internal cause and stops
    telling the user to rephrase a prompt that may have worked before."""
    admission = FakeAdmission([AIMessage(content="nope"), AIMessage(content="still nope")])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert "could not be parsed twice" in result["report"]
    assert "rephrase" not in result["report"].lower()


async def test_decompose_transport_failure_uses_honest_transport_wording() -> None:
    """Honest degrade wording: a transport-failure degrade names the transport
    cause, not a parse."""
    admission = _RaisingAdmission()
    result = await decompose(
        _state(),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert "reaching the planning model" in result["report"]


async def test_continuation_footer_names_the_round_cap_stop() -> None:
    """Stop-reason footer: on a limit stop the footer states the actual stop reason from state."""
    admission = FakeAdmission([AIMessage(content="A report.")])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=True, stop_reason="the round cap was reached"),
        admission=admission,
        limits=_limits(),
        emitter=_emitter(),
    )
    assert CONTINUATION_MARKER in result["report"]
    assert "the round cap was reached" in result["report"]


async def test_continuation_footer_names_the_synthesis_failure_on_modelless_report() -> None:
    """Stop-reason footer: the modelless footer names the same cause as its preamble,
    even when a limit flag with a different stop_reason is also set."""
    admission = _RaisingAdmission()
    finding = _finding_with_sources("https://a.test/", content="found")
    result = await synthesize(
        _state(findings=[finding], stopped_on_limit=True, stop_reason="the round cap was reached"),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert _STOP_SYNTHESIS_FAILED in result["report"]
    assert "the round cap was reached" not in result["report"]  # no disagreement


async def test_assess_low_wall_clock_routes_to_synthesize_without_dispatch() -> None:
    """Wall-clock dispatch gate: with remaining wall clock under the floor, assess
    routes to synthesize (a new round would deadline-stop) without the model."""
    admission = FakeAdmission([])  # must not be consulted
    near = asyncio.get_running_loop().time() + 60.0  # under the 120s floor
    result = await assess(
        _state(round=1, deadline=near), admission=admission, limits=_limits(), emitter=_emitter()
    )
    assert result["plan"] is None
    assert result["stopped_on_limit"] is True
    assert result["stop_reason"] == "the time budget was nearly spent"
    assert admission.calls == []  # no assess call and no dispatch under the floor


# ---------------------------------------------------------------------------
# Runaway-generation caps carried on every supervisor call
# ---------------------------------------------------------------------------


async def test_decompose_call_carries_its_max_tokens_cap() -> None:
    """Runaway caps (red-first): decompose's supervisor call carries no max_tokens today; it
    must carry the decompose/assess cap."""
    admission = FakeAdmission([AIMessage(content=_plan_json("a"))])
    await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert admission.max_tokens_seen == [_limits().decision.max_tokens]


async def test_assess_call_carries_its_max_tokens_cap() -> None:
    """Runaway caps (red-first): assess's supervisor call must carry the decompose/assess cap."""
    admission = FakeAdmission([AIMessage(content='{"kind": "done"}')])
    await assess(_state(round=1), admission=admission, limits=_limits(), emitter=_emitter())
    assert admission.max_tokens_seen == [_limits().decision.max_tokens]


async def test_supervisor_repair_call_carries_the_repair_cap() -> None:
    """Runaway caps (red-first): the decision repair call carries the (smaller) repair cap,
    the main call the decompose/assess cap."""
    admission = FakeAdmission([AIMessage(content="not json"), AIMessage(content=_plan_json("a"))])
    await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert admission.max_tokens_seen == [
        _limits().decision.max_tokens,
        _SUPERVISOR_REPAIR_MAX_TOKENS,
    ]


async def test_synthesize_call_carries_its_max_tokens_cap() -> None:
    """Runaway caps (red-first): synthesize's supervisor call must carry the synthesize cap."""
    admission = FakeAdmission([AIMessage(content="A report.")])
    finding = _finding_with_sources("https://a.test/")
    await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )
    assert admission.max_tokens_seen == [_limits().synthesis.max_tokens]


# ---------------------------------------------------------------------------
# Unparseable supervisor text logged; decompose/assess heartbeats
# ---------------------------------------------------------------------------


async def test_decompose_parse_failure_logs_raw_text(caplog: pytest.LogCaptureFixture) -> None:
    """Unparseable-text logging: the parse-failure warning carries the
    stripped-but-unparseable text, truncated to 500, so the model's actual output
    is visible in the logs."""
    garbage = "reasoning with no json object at all, just prose. " * 20  # > 500 chars
    admission = FakeAdmission([AIMessage(content=garbage), AIMessage(content=garbage)])
    with caplog.at_level(logging.WARNING, logger="golem.agent.research.graph"):
        await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())

    parse_fail = next(
        r
        for r in caplog.records
        if r.getMessage().startswith("supervisor decision failed to parse")
    )
    assert parse_fail.raw_text.startswith("reasoning with no json")
    assert len(parse_fail.raw_text) == 500  # truncated at the cap
    repair_fail = next(
        r for r in caplog.records if r.getMessage() == "supervisor decision repair failed"
    )
    assert repair_fail.raw_text  # the repair reply is logged too


async def test_decompose_emits_planning_heartbeat_under_throttle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervisor heartbeats: while the decompose call runs, a throttled 'Planning the research'
    heartbeat is emitted."""
    import golem.agent.research.graph as graph_mod

    monkeypatch.setattr(graph_mod, "_SYNTHESIS_HEARTBEAT_SECONDS", 0.02)
    admission = _SleepingAdmission(AIMessage(content=_plan_json("a")), sleep=0.12)
    emitter = _emitter()

    await decompose(
        _state(),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=emitter,
    )

    assert any(e.summary == "Planning the research" for e in emitter.events)


async def test_assess_emits_assessing_heartbeat_under_throttle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervisor heartbeats: while the assess call runs, a throttled 'Assessing
    findings' heartbeat is emitted."""
    import golem.agent.research.graph as graph_mod

    monkeypatch.setattr(graph_mod, "_SYNTHESIS_HEARTBEAT_SECONDS", 0.02)
    admission = _SleepingAdmission(AIMessage(content='{"kind": "done"}'), sleep=0.12)
    emitter = _emitter()

    await assess(
        _state(round=1),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=emitter,
    )

    assert any(e.summary == "Assessing findings" for e in emitter.events)


# ---------------------------------------------------------------------------
# Routers and recursion limit
# ---------------------------------------------------------------------------


def test_route_after_decompose_answers_on_direct_even_with_pre_seeded_plan() -> None:
    """Degrade routing (red-first): a degraded decompose sets direct=True and must route to
    finalize_direct even when a non-None plan is present in the thread state (the
    state-bleed fall-through). Today the router keys only on plan -> run_round."""
    bled: dict[str, Any] = {
        "plan": ResearchPlan(plan="p", subtasks=[_subtask()]),
        "direct": True,
    }
    assert route_after_decompose(bled) == "answer"  # type: ignore[arg-type]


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


# ---------------------------------------------------------------------------
# Research reliability, stage 1: thinking budgets, report outcome, truncation
# ---------------------------------------------------------------------------


def _budget_limits() -> ResearchLimits:
    limits = _limits()
    limits.synthesis.thinking_budget_tokens = 4096
    limits.decision.thinking_budget_tokens = 2048
    return limits


def _cut(content: str) -> AIMessage:
    """A reply the backend stopped at the token cap."""
    return AIMessage(content=content, response_metadata={"finish_reason": "length"})


async def test_supervisor_calls_send_no_thinking_budget_by_default() -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a")), AIMessage(content="A report.")])
    await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    await synthesize(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert admission.thinking_budgets_seen == [None, None]


async def test_decompose_and_assess_send_the_decision_thinking_budget() -> None:
    admission = FakeAdmission(
        [AIMessage(content=_plan_json("a")), AIMessage(content='{"kind": "done"}')]
    )
    limits = _budget_limits()
    await decompose(_state(), admission=admission, limits=limits, emitter=_emitter())
    await assess(_state(round=1), admission=admission, limits=limits, emitter=_emitter())

    expected = ThinkingBudget(tokens=2048, message=_DECISION_THINKING_CLOSE)
    assert admission.thinking_budgets_seen == [expected, expected]
    assert _DECISION_THINKING_CLOSE == (
        "\n\nI have planned enough. I will write the JSON object now.\n"
    )


async def test_decision_repair_budget_is_limited_to_half_the_repair_cap() -> None:
    admission = FakeAdmission([AIMessage(content="not json"), AIMessage(content=_plan_json("a"))])
    await decompose(_state(), admission=admission, limits=_budget_limits(), emitter=_emitter())

    repair = admission.thinking_budgets_seen[1]
    assert repair == ThinkingBudget(
        tokens=_SUPERVISOR_REPAIR_MAX_TOKENS // 2, message=_DECISION_THINKING_CLOSE
    )

    small = _budget_limits()
    small.decision.thinking_budget_tokens = 100  # under half the repair cap: kept as is
    admission = FakeAdmission([AIMessage(content="not json"), AIMessage(content=_plan_json("a"))])
    await decompose(_state(), admission=admission, limits=small, emitter=_emitter())
    assert admission.thinking_budgets_seen[1] == ThinkingBudget(
        tokens=100, message=_DECISION_THINKING_CLOSE
    )


async def test_synthesis_and_citation_repair_send_the_synthesis_thinking_budget() -> None:
    admission = FakeAdmission(
        [AIMessage(content="Claim grounded in [2]."), AIMessage(content="Claim grounded in [1].")]
    )
    finding = _finding_with_sources("https://a.test/")
    await synthesize(
        _state(findings=[finding]),
        admission=admission,
        limits=_budget_limits(),
        emitter=_emitter(),
    )

    expected = ThinkingBudget(tokens=4096, message=_SYNTHESIS_THINKING_CLOSE)
    assert admission.thinking_budgets_seen == [expected, expected]
    assert _SYNTHESIS_THINKING_CLOSE == "\n\nPlanning is done. I will write the report now.\n"


async def test_synthesize_prompt_carries_the_configured_target_words() -> None:
    admission = FakeAdmission([AIMessage(content="A report.")])
    limits = _limits()
    limits.synthesis.target_words = 2500
    await synthesize(_state(), admission=admission, limits=limits, emitter=_emitter())
    system = admission.calls[0][1][0].content
    assert "- At most 2,500 words in total." in system


async def test_synthesize_complete_report_records_the_outcome() -> None:
    admission = FakeAdmission([AIMessage(content="The report.")])
    result = await synthesize(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert result["report_outcome"] == "complete"


async def test_synthesize_empty_then_complete_uses_the_second(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Thinking used the whole cap: the first reply has no report text.
    admission = FakeAdmission([_cut("   "), AIMessage(content="The second report.")])
    with caplog.at_level(logging.WARNING):
        result = await synthesize(
            _state(), admission=admission, limits=_limits(), emitter=_emitter()
        )

    assert len(admission.calls) == 2
    assert result["report"] == "The second report."
    assert result["report_outcome"] == "complete"
    # Both calls were served, so both count against the supervisor budget.
    assert result["budget_usage"] == {"llm_calls": 2, "tool_calls": 0, "total_tokens": 14}
    empties = [r for r in caplog.records if r.getMessage() == "synthesis reply was empty"]
    assert len(empties) == 1
    assert empties[0].__dict__["total_tokens"] == 7
    assert empties[0].__dict__["finish_reason"] == "length"


async def test_synthesize_empty_twice_gives_the_compiled_report() -> None:
    admission = FakeAdmission([AIMessage(content=""), _cut("")])
    finding = _finding_with_sources("https://a.test/", content="what the worker found")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert len(admission.calls) == 2  # the existing single retry, no third call
    assert result["report_outcome"] == "modelless"
    assert "what the worker found" in result["report"]
    assert "[1] https://a.test/" in result["report"]
    assert result["budget_usage"]["total_tokens"] == 14
    assert result["budget_usage"]["llm_calls"] == 2  # both empty replies were served


_COMPILED_PREAMBLE = (
    "Note: the report-writing model could not produce a usable report after two attempts. "
    "The findings gathered during this run are compiled below directly, without model "
    "synthesis or inline citations."
)

_EMPTY_REPLY = AIMessage(content="")
_CALL_FAILED = BackendsExhaustedError("no reachable backend")
_STREAM_ERROR = LLMClientError("Error in the stream from 'sup'", backend_name="sup")


@pytest.mark.parametrize(
    ("script", "served"),
    [
        ([_EMPTY_REPLY, _EMPTY_REPLY], 2),
        ([_CALL_FAILED, _CALL_FAILED], 0),
        ([_CALL_FAILED, _EMPTY_REPLY], 1),
        ([_EMPTY_REPLY, _CALL_FAILED], 1),
        ([_STREAM_ERROR, _STREAM_ERROR], 0),
    ],
)
async def test_compiled_report_wording_is_the_same_for_every_cause(
    script: list[AIMessage | Exception], served: int
) -> None:
    admission = _ScriptedAdmission(script)
    result = await synthesize(
        _state(),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )

    assert admission.calls == 2
    assert result["report_outcome"] == "modelless"
    assert result["report"].startswith(_COMPILED_PREAMBLE + "\n\n")
    assert _STOP_SYNTHESIS_FAILED == (
        "the report-writing model could not produce a usable report after two attempts"
    )
    offer = result["report"].removeprefix(_COMPILED_PREAMBLE)
    assert _STOP_SYNTHESIS_FAILED in offer
    assert "unreachable" not in result["report"]
    # Only the replies the backend served count against the budget.
    assert result["budget_usage"]["llm_calls"] == served
    assert result["budget_usage"]["total_tokens"] == 7 * served


async def test_synthesize_failed_then_complete_counts_one_call() -> None:
    # Also the retry after an error event in the stream (an LLMClientError).
    admission = _ScriptedAdmission([_STREAM_ERROR, AIMessage(content="The report.")])
    result = await synthesize(
        _state(),
        admission=admission,  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )

    assert admission.calls == 2
    assert result["report"] == "The report."
    assert result["report_outcome"] == "complete"
    assert result["budget_usage"] == {"llm_calls": 1, "tool_calls": 0, "total_tokens": 7}


async def test_synthesize_failure_twice_records_the_modelless_outcome() -> None:
    result = await synthesize(
        _state(),
        admission=_RaisingAdmission(),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert result["report_outcome"] == "modelless"


async def test_synthesize_truncated_report_is_trimmed_and_carries_the_notice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Cut mid-sentence, with a dangling citation: no repair call, the marker is
    # stripped directly, and no continuation offer even on a limit stop.
    admission = FakeAdmission([_cut("Settled claim [1]. Dangling claim [7]. The coalition is")])
    finding = _finding_with_sources("https://a.test/")
    with caplog.at_level(logging.WARNING):
        result = await synthesize(
            _state(
                findings=[finding], stopped_on_limit=True, stop_reason="the round cap was reached"
            ),
            admission=admission,
            limits=_limits(),
            emitter=_emitter(),
        )

    report = result["report"]
    assert len(admission.calls) == 1  # no citation repair call
    assert report.startswith(TRUNCATION_NOTICE + "\n\n")
    assert "Settled claim [1]. Dangling claim." in report
    assert "The coalition is" not in report
    assert "[7]" not in report
    assert "[1] https://a.test/" in report  # the sources section still follows
    assert CONTINUATION_MARKER not in report
    assert result["report_outcome"] == "truncated"
    assert result["messages"][-1].content == report
    cut = [r for r in caplog.records if r.getMessage() == "synthesis report was truncated"]
    assert len(cut) == 1
    assert cut[0].__dict__["total_tokens"] == 7


async def test_synthesize_truncated_repair_reply_is_discarded() -> None:
    # The repair reply was cut off: keep the original and strip its markers.
    admission = FakeAdmission(
        [AIMessage(content="Good claim [1]. Bad claim [5]. The end."), _cut("Good claim [1]. Bad")]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    report = result["report"]
    assert len(admission.calls) == 2
    assert "Good claim [1]. Bad claim. The end." in report
    assert "[5]" not in report
    assert TRUNCATION_NOTICE not in report
    assert result["report_outcome"] == "complete"
    assert result["budget_usage"]["llm_calls"] == 2  # the discarded call was still served


async def test_synthesize_empty_repair_reply_is_discarded() -> None:
    admission = FakeAdmission(
        [AIMessage(content="Good claim [1]. Bad claim [5]."), AIMessage(content="  ")]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert "Good claim [1]. Bad claim." in result["report"]
    assert result["report_outcome"] == "complete"


_LONG_REPORT = "Good claim [1]. Bad claim [5]." + " The coalition holds a majority." * 10


@pytest.mark.parametrize(
    "repair",
    [
        pytest.param("[5] [6]", id="only-invalid-markers"),
        pytest.param("Bad claim [1].", id="one-corrected-sentence"),
        # Markers do not count toward the length, so citations cannot pad a stub.
        pytest.param("Bad claim [1]." + " [1]" * 200, id="padded-with-markers"),
    ],
)
async def test_synthesize_repair_that_shrinks_the_report_is_rejected(
    repair: str, caplog: pytest.LogCaptureFixture
) -> None:
    admission = FakeAdmission([AIMessage(content=_LONG_REPORT), AIMessage(content=repair)])
    finding = _finding_with_sources("https://a.test/")
    with caplog.at_level(logging.WARNING):
        result = await synthesize(
            _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
        )

    original = _LONG_REPORT.replace(" [5]", "")
    assert result["report"].startswith(original)
    assert "[5]" not in result["report"]
    assert result["report_outcome"] == "complete"
    # The rejected reply was served, so it still counts, tokens included.
    assert result["budget_usage"] == {"llm_calls": 2, "tool_calls": 0, "total_tokens": 14}
    rejected = [
        r
        for r in caplog.records
        if r.getMessage() == "citation repair reply unusable; keeping the original report"
    ]
    assert len(rejected) == 1
    fields = rejected[0].__dict__
    assert fields["original_chars"] == len(original.replace(" [1]", "").strip())
    assert fields["repair_chars"] < 0.8 * fields["original_chars"]


async def test_synthesize_full_length_repair_is_accepted_and_stripped() -> None:
    # The repair fixed one marker and left another dangling: accepted, then stripped.
    repair = _LONG_REPORT.replace("[5]", "[1]") + " One more [9]."
    admission = FakeAdmission([AIMessage(content=_LONG_REPORT), AIMessage(content=repair)])
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert "Bad claim [1]." in result["report"]
    assert "One more." in result["report"]
    assert "[9]" not in result["report"]


@pytest.mark.parametrize(("repair_chars", "accepted"), [(80, True), (79, False)])
async def test_synthesize_repair_length_threshold(repair_chars: int, accepted: bool) -> None:
    admission = FakeAdmission(
        [AIMessage(content="a" * 100 + " [5]"), AIMessage(content="b" * repair_chars + " [1]")]
    )
    finding = _finding_with_sources("https://a.test/")
    result = await synthesize(
        _state(findings=[finding]), admission=admission, limits=_limits(), emitter=_emitter()
    )

    assert result["report"].startswith("b" if accepted else "a" * 100)


async def test_direct_path_leaves_the_report_outcome_unset() -> None:
    admission = FakeAdmission([AIMessage(content='{"kind": "answer", "answer": "Four."}')])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert "report_outcome" not in result


# ---------------------------------------------------------------------------
# Planner background
# ---------------------------------------------------------------------------

_NO_BACKGROUND = "plan has no background for its workers"


def _with_background(decision_json: str, background: str) -> AIMessage:
    return AIMessage(content=json.dumps({**json.loads(decision_json), "background": background}))


async def test_background_survives_subtask_capping(caplog: pytest.LogCaptureFixture) -> None:
    labels = [f"s{n}" for n in range(12)]
    admission = FakeAdmission([_with_background(_plan_json(*labels), " About Freedonia. ")])
    limits = _limits()
    with caplog.at_level(logging.WARNING):
        result = await decompose(_state(), admission=admission, limits=limits, emitter=_emitter())

    assert len(result["plan"].subtasks) == limits.max_workers < len(labels)
    assert result["plan"].background == "About Freedonia."
    assert _NO_BACKGROUND not in [r.getMessage() for r in caplog.records]


async def test_plan_without_background_costs_no_repair_call_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    admission = FakeAdmission([AIMessage(content=_plan_json("a"))])
    with caplog.at_level(logging.WARNING):
        result = await decompose(
            _state(), admission=admission, limits=_limits(), emitter=_emitter()
        )

    assert len(admission.calls) == 1
    assert result["plan"].background == ""
    assert _NO_BACKGROUND in [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize(
    ("written", "kept"),
    [
        (None, "The first background."),
        ("  ", "The first background."),
        ("A new background.", "A new background."),
    ],
)
async def test_assess_continue_reuses_the_previous_background_when_omitted(
    written: str | None, kept: str, caplog: pytest.LogCaptureFixture
) -> None:
    reply = _continue_json("b")
    message = AIMessage(content=reply) if written is None else _with_background(reply, written)
    previous = ResearchPlan(plan="p", background="The first background.", subtasks=[_subtask()])
    with caplog.at_level(logging.WARNING):
        result = await assess(
            _state(plan=previous, round=1),
            admission=FakeAdmission([message]),
            limits=_limits(),
            emitter=_emitter(),
        )

    assert result["plan"].background == kept
    warned = _NO_BACKGROUND in [r.getMessage() for r in caplog.records]
    assert warned is (kept != written)


async def test_background_is_cut_at_a_sentence_end() -> None:
    sentence = "Freedonia held an election in October 2026. "
    admission = FakeAdmission([_with_background(_plan_json("a"), sentence * 60)])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())

    background = result["plan"].background
    assert len(background) <= 1200
    assert len(background) > 1200 - len(sentence)
    assert background.endswith("October 2026.")


async def test_background_with_no_sentence_end_is_still_limited() -> None:
    admission = FakeAdmission([_with_background(_plan_json("a"), "word " * 500)])
    result = await decompose(_state(), admission=admission, limits=_limits(), emitter=_emitter())
    assert 0 < len(result["plan"].background) <= 1200
