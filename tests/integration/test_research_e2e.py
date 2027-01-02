"""Integration test: the research topology end to end with a fake admission.

Drives the compiled research graph (real supervisor nodes and a real worker
subgraph) over a scripted ``FakeAdmission``. A worker that reads no page skips
finalize and lands as EMPTY, so tests that need the finalize path register the
in-process ``_FakeFetch`` tool and script one fetch turn before the worker's
draft; the scripted sequence stays deterministic either way. These tests assert
the run shape and the continuation round trip, not citation formatting (that is
covered in ``test_research_graph.py`` and ``test_citations.py``).
"""

import asyncio
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel

from golem.agent.research.graph import (
    CONTINUATION_MARKER,
    build_research_graph,
    research_recursion_limit,
)
from golem.agent.research.models import FindingStatus, Source
from golem.agent.research.state import ResearchState
from golem.agent.state import AgentState
from golem.api.app import _seed_research_state
from golem.config import ResearchLimits, ResearchRoleBudget, TopologyConfig
from golem.llm.models import TokenUsage
from golem.llm.usage import activate_usage_tally, deactivate_usage_tally, record_usage
from golem.status import StatusEvent
from golem.tools.base import BaseTool, ToolMetadata, ToolResult
from golem.tools.registry import ToolRegistry

SOURCE_URL = "https://example.test/article"


class FakeAdmission:
    """Scripts supervisor and worker admission.chat calls in sequence."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[BaseMessage]]] = []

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
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        return self._responses.pop(0), TokenUsage(total_tokens=5)


class _NoArgs(BaseModel):
    pass


class _FakeFetch(BaseTool[_NoArgs]):
    """A fetch_webpage stand-in that returns content and one citable source."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="fetch_webpage",
            description="fake fetch",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        return ToolResult(
            success=True,
            data="page content",
            sources=[Source(url=SOURCE_URL, title="Article")],
        )


def _registry_with_fetch() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_FakeFetch())
    return registry


def _fetch_turn() -> AIMessage:
    """A worker loop turn that calls fetch_webpage, so the worker gathers a source."""
    return AIMessage(content="", tool_calls=[{"name": "fetch_webpage", "args": {}, "id": "t1"}])


def _ok_worker_finalize(lead: str, uncovered: str = "[]") -> str:
    """A worker finalize reply whose content clears the 400-char classification
    floor (so no salvage retry fires) while keeping the test's key phrase."""
    padding = "lorem " * 80
    return f'{{"content": "{lead} {padding.strip()}", "uncovered": {uncovered}}}'


def _config() -> TopologyConfig:
    return TopologyConfig(
        display_name="Research",
        builder="research",
        stream_thinking=False,
        role_backends={"supervisor": "sup", "worker": ["w"]},
        limits=ResearchLimits(
            supervisor=ResearchRoleBudget(
                max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
            ),
            worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
            max_workers=9,
            max_rounds=4,
            max_wall_clock_seconds=600,
            max_call_retries=2,
        ),
    )


def _initial_state(query: str = "What is the state of X?") -> ResearchState:
    limits = _config().limits
    assert isinstance(limits, ResearchLimits)
    return {
        "messages": [HumanMessage(content=query)],
        "findings": [],
        "plan": None,
        "direct": False,
        "round": 0,
        "deadline": asyncio.get_running_loop().time() + limits.max_wall_clock_seconds,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "stopped_on_limit": False,
        "stop_reason": None,
        "report": None,
        "report_outcome": None,
        "carry_forward": None,
        "previous_question": None,
        "previous_answer": None,
        "interim_requested": False,
        "query_context": None,
        "earlier_pictures": [],
        "correlation_id": "e2e",
        "golem_md": "",
        "date_line": "",
        "status_updates": [],
    }


def _run_config() -> dict[str, Any]:
    limits = _config().limits
    assert isinstance(limits, ResearchLimits)
    return {
        "configurable": {"thread_id": "e2e"},
        "recursion_limit": research_recursion_limit(limits),
    }


def _plan_one(label: str = "alpha") -> str:
    return (
        '{"kind": "plan", "plan": "investigate", "subtasks": '
        f'[{{"label": "{label}", "objective": "find X", "scope": "only X", '
        '"output_format": "prose"}]}'
    )


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


async def test_research_run_produces_a_report() -> None:
    admission = FakeAdmission(
        [
            AIMessage(content=_plan_one()),  # decompose -> plan, one subtask
            AIMessage(content="draft loop message"),  # worker loop call (natural end)
            AIMessage(content='{"kind": "done"}'),  # assess -> done
            AIMessage(content="Here is the final report on X."),  # synthesize
        ]
    )
    graph = build_research_graph(ToolRegistry(), admission, _config())  # type: ignore[arg-type]

    result = await graph.ainvoke(_initial_state(), config=_run_config())

    assert result["messages"][-1].content == "Here is the final report on X."
    assert result["report"] == "Here is the final report on X."
    assert len(result["findings"]) == 1
    # Supervisor: decompose, assess, synthesize; worker: one loop call and, with
    # no page read, no finalize call. All four scripted responses were consumed.
    assert admission._responses == []  # noqa: SLF001 -- assert the script was exhausted


async def test_direct_answer_dispatches_no_workers() -> None:
    admission = FakeAdmission([AIMessage(content='{"kind": "answer", "answer": "X is 42."}')])
    graph = build_research_graph(ToolRegistry(), admission, _config())  # type: ignore[arg-type]

    result = await graph.ainvoke(_initial_state(), config=_run_config())

    assert result["messages"][-1].content == "X is 42."
    assert result["findings"] == []
    # Exactly one supervisor call (decompose); no worker was ever dispatched.
    assert len(admission.calls) == 1
    assert admission.calls[0][0] == "supervisor"


async def test_continuation_round_trip_seeds_from_a_limit_stopped_report() -> None:
    # Phase 1: a one-round-capped run produces a limit-stopped report carrying the
    # continuation offer. Phase 2: that report, resent as history, seeds a fresh
    # bounded run whose decompose plans from the prior report's gaps plus the new
    # instruction. A run with no marker carries nothing forward.
    config = _config()
    limits = config.limits
    assert isinstance(limits, ResearchLimits)
    one_round = limits.model_copy(update={"max_rounds": 1})
    capped_config = config.model_copy(update={"limits": one_round})

    # Phase 1: decompose -> one subtask; worker; round cap forces synthesize (no
    # assess call). The worker flags an uncovered angle that becomes a stated gap.
    phase1 = FakeAdmission(
        [
            AIMessage(content=_plan_one("alpha")),
            _fetch_turn(),  # worker loop call: fetch (records the source)
            AIMessage(content="draft"),  # worker loop call
            AIMessage(content=_ok_worker_finalize("found X", '["the Y angle is open"]')),
            AIMessage(content="Partial report on X. The Y angle remains open."),
        ]
    )
    graph1 = build_research_graph(_registry_with_fetch(), phase1, capped_config)  # type: ignore[arg-type]

    state1 = _seed_research_state([HumanMessage(content="Research X.")], one_round, "run-1", "")
    run1_config = {
        "configurable": {"thread_id": "run-1"},
        "recursion_limit": research_recursion_limit(one_round),
    }
    result1 = await graph1.ainvoke(state1, config=run1_config)
    report1 = result1["report"]

    assert CONTINUATION_MARKER in report1  # the limit stop appended the offer
    assert result1["stopped_on_limit"] is True

    # Phase 2: the prior report is resent as the assistant turn, with a new user
    # instruction. The seed detects the marker and carries the report forward.
    history = [
        HumanMessage(content="Research X."),
        AIMessage(content=report1),
        HumanMessage(content="Now cover the Y angle."),
    ]
    state2 = _seed_research_state(history, limits, "run-2", "")

    assert state2["carry_forward"] is not None
    assert "Partial report on X." in state2["carry_forward"]
    assert CONTINUATION_MARKER not in state2["carry_forward"]  # offer stripped
    assert state2["budget_usage"] == {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}

    phase2 = FakeAdmission(
        [
            AIMessage(content=_plan_one("beta")),
            AIMessage(content="draft"),  # worker loop call (no page read: no finalize)
            AIMessage(content='{"kind": "done"}'),
            AIMessage(content="Final report covering X and Y."),
        ]
    )
    graph2 = build_research_graph(ToolRegistry(), phase2, _config())  # type: ignore[arg-type]
    result2 = await graph2.ainvoke(
        state2,
        config={
            "configurable": {"thread_id": "run-2"},
            "recursion_limit": research_recursion_limit(limits),
        },
    )

    # decompose (the first supervisor call) saw both the carried report and the
    # new instruction, so it plans from the gaps rather than from scratch.
    decompose_human = phase2.calls[0][1][-1].content
    assert "The Y angle remains open." in decompose_human
    assert "Now cover the Y angle." in decompose_human
    assert result2["report"] == "Final report covering X and Y."

    # A fresh, unrelated request with no marker carries nothing forward.
    fresh = _seed_research_state(
        [
            HumanMessage(content="Research X."),
            AIMessage(content="A completed report with no marker."),
            HumanMessage(content="An unrelated new question."),
        ],
        limits,
        "run-3",
        "",
    )
    assert fresh["carry_forward"] is None


async def test_worker_recursion_limit_tracks_config_worker_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker subgraph's recursion_limit is sized from the live config worker
    budget (2 * max_llm_calls + 3), not run_worker's shipped default. Drives the
    graph-side path (run_round_node -> run_round -> run_worker) with worker
    max_llm_calls set to a non-default 40 and captures the config handed to
    worker.ainvoke. Reads 27 (the default) today; 83 after the wiring."""
    captured: list[object] = []

    class _CapturingWorker:
        async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
            captured.append(config)
            return {
                "messages": [
                    HumanMessage(content="q"),
                    AIMessage(content='{"content": "done", "uncovered": []}'),
                ],
                "status_updates": [],
                "correlation_id": "e2e",
                "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 10},
                "sources": [Source(url=SOURCE_URL)],  # a read page, so finalize runs
            }

    monkeypatch.setattr(
        "golem.agent.research.graph.build_research_worker",
        lambda registry, admission, config, **_kwargs: _CapturingWorker(),
    )

    # A research config whose worker call budget is a non-default 40.
    base = _config()
    limits = base.limits
    assert isinstance(limits, ResearchLimits)
    limits40 = limits.model_copy(
        update={"worker": limits.worker.model_copy(update={"max_llm_calls": 40})}
    )
    config = base.model_copy(update={"limits": limits40})

    admission = FakeAdmission(
        [
            AIMessage(content=_plan_one()),  # decompose -> plan (one subtask)
            AIMessage(content=_ok_worker_finalize("x")),  # worker finalize call
            AIMessage(content='{"kind": "done"}'),  # assess -> done
            AIMessage(content="report"),  # synthesize
        ]
    )
    graph = build_research_graph(ToolRegistry(), admission, config)  # type: ignore[arg-type]

    run_config = {
        "configurable": {"thread_id": "e2e"},
        "recursion_limit": research_recursion_limit(limits40),
    }
    await graph.ainvoke(_initial_state(), config=run_config)

    assert len(captured) == 1
    worker_config = captured[0]
    assert isinstance(worker_config, dict)
    assert worker_config.get("recursion_limit") == 2 * 40 + 3  # 83


async def test_supervisor_and_worker_status_reach_one_stream() -> None:
    admission = FakeAdmission(
        [
            AIMessage(content=_plan_one("alpha")),
            _fetch_turn(),  # worker loop call: fetch (records the source)
            AIMessage(content="draft"),  # worker loop call
            AIMessage(content=_ok_worker_finalize("found some X")),  # worker finalize
            AIMessage(content='{"kind": "done"}'),
            AIMessage(content="The report."),
        ]
    )
    graph = build_research_graph(_registry_with_fetch(), admission, _config())  # type: ignore[arg-type]

    events: list[StatusEvent] = []
    async for event in graph.astream(_initial_state(), config=_run_config(), stream_mode="custom"):
        if isinstance(event, StatusEvent):
            events.append(event)

    names = {e.agent_name for e in events}
    # Both the supervisor and the worker emitted through the one run stream.
    assert "Supervisor" in names
    assert "Researcher:alpha" in names


# ---------------------------------------------------------------------------
# Finalize guards: a zero-source worker never puts text in front of synthesis
# ---------------------------------------------------------------------------


class _ScriptedByWorker:
    """Scripts supervisor calls in order and worker calls per subtask objective.

    Two workers run concurrently under ``asyncio.gather``, so an order-scripted
    fake could hand one worker the other's reply. Worker replies are keyed by the
    objective text that rides every worker call (the framed subtask is in the
    loop transcript and in the finalize transcript alike).
    """

    def __init__(self, supervisor: list[AIMessage], workers: dict[str, list[AIMessage]]) -> None:
        self._supervisor = list(supervisor)
        self._workers = {key: list(replies) for key, replies in workers.items()}
        self.calls: list[tuple[str, list[BaseMessage]]] = []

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
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        if role == "supervisor":
            return self._supervisor.pop(0), TokenUsage(total_tokens=5)
        transcript = "\n".join(str(m.content) for m in messages)
        key = next(k for k in self._workers if f"Objective: {k}" in transcript)
        return self._workers[key].pop(0), TokenUsage(total_tokens=5)


def _plan_two(alpha: str, beta: str) -> str:
    return (
        '{"kind": "plan", "plan": "investigate", "subtasks": ['
        f'{{"label": "alpha", "objective": "{alpha}", "scope": "only alpha", '
        '"output_format": "prose"}, '
        f'{{"label": "beta", "objective": "{beta}", "scope": "only beta", '
        '"output_format": "prose"}]}'
    )


def _is_finalize_call(messages: list[BaseMessage]) -> bool:
    head = messages[0]
    return isinstance(head, SystemMessage) and "Write the finding now" in str(head.content)


async def test_zero_source_worker_does_not_reach_synthesis_content() -> None:
    """Run 10 shape: one worker reads a page and finalizes; the other answers from
    memory without a source. Only the sourced worker gets a finalize call, the
    report still completes, and the zero-source subtask reaches synthesis only as
    a gap, with none of its draft text."""
    alpha_objective = "find the alpha figure"
    beta_objective = "find the beta figure"
    beta_draft = "From memory, the beta figure is 42 and rising."
    admission = _ScriptedByWorker(
        supervisor=[
            AIMessage(content=_plan_two(alpha_objective, beta_objective)),
            AIMessage(content='{"kind": "done"}'),
            AIMessage(content="The report."),
        ],
        workers={
            alpha_objective: [
                _fetch_turn(),  # loop: fetch (records the source)
                AIMessage(content="alpha draft from the page"),  # loop: natural end
                AIMessage(content=_ok_worker_finalize("found the alpha figure")),  # finalize
            ],
            beta_objective: [
                AIMessage(content=beta_draft),  # loop: natural end, no page read
            ],
        },
    )
    graph = build_research_graph(_registry_with_fetch(), admission, _config())  # type: ignore[arg-type]

    result = await graph.ainvoke(_initial_state(), config=_run_config())

    # One finalize call in total: the zero-source worker never made one.
    finalize_calls = [
        m for role, m in admission.calls if role == "worker" and _is_finalize_call(m)
    ]
    assert len(finalize_calls) == 1
    assert f"Objective: {alpha_objective}" in "\n".join(str(m.content) for m in finalize_calls[0])

    # The run completed with a report, and the findings carry the two statuses.
    assert result["report"].startswith("The report.")
    by_subtask = {f.subtask: f for f in result["findings"]}
    assert by_subtask[alpha_objective].status is FindingStatus.OK
    assert by_subtask[beta_objective].status is FindingStatus.EMPTY
    assert by_subtask[beta_objective].content == ""

    # Synthesis saw the zero-source subtask only as a gap, and none of its draft.
    synthesize_human = str(admission.calls[-1][1][-1].content)
    _, rest = synthesize_human.split("Findings:", 1)
    findings_block, rest = rest.split("Numbered sources", 1)
    _, gaps_block = rest.split("Gaps to surface:", 1)
    assert alpha_objective in findings_block
    assert beta_objective not in findings_block
    assert f"Subtask came back empty: {beta_objective}" in gaps_block
    assert beta_draft not in synthesize_human
    assert "42" not in synthesize_human


# ---------------------------------------------------------------------------
# Request usage: every supervisor and worker call lands in one request tally
# ---------------------------------------------------------------------------


class _UsageRecordingAdmission:
    """Answers by role and records each call's usage, as LLMClient.chat does.

    The worker reply is chosen from the worker's own transcript (fetch first,
    then a finalize-grade result), so two workers interleaving on the gather
    cannot take each other's scripted turns.
    """

    CALL_USAGE = TokenUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10)

    def __init__(self, supervisor_replies: list[str]) -> None:
        self._supervisor = list(supervisor_replies)
        self.roles: list[str] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        **_kwargs: object,
    ) -> tuple[AIMessage, TokenUsage]:
        self.roles.append(role)
        record_usage(self.CALL_USAGE)
        if role == "supervisor":
            return AIMessage(content=self._supervisor.pop(0)), self.CALL_USAGE
        fetched = any(isinstance(m, ToolMessage) for m in messages)
        if not fetched:
            return _fetch_turn(), self.CALL_USAGE
        return AIMessage(content=_ok_worker_finalize("found it")), self.CALL_USAGE


def _plan_alpha_beta() -> str:
    return (
        '{"kind": "plan", "plan": "two angles", "subtasks": ['
        '{"label": "alpha", "objective": "find A", "scope": "only A", "output_format": "prose"},'
        '{"label": "beta", "objective": "find B", "scope": "only B", "output_format": "prose"}'
        "]}"
    )


async def test_request_tally_counts_supervisor_parallel_workers_and_finalize() -> None:
    admission = _UsageRecordingAdmission([_plan_alpha_beta(), '{"kind": "done"}', "The report."])
    config = _config()
    assert isinstance(config.limits, ResearchLimits)
    # The scripted drafts are valid; make the workers finalize them anyway.
    config.limits.finalize.accept_valid_draft = False
    graph = build_research_graph(_registry_with_fetch(), admission, config)  # type: ignore[arg-type]

    tally, token = activate_usage_tally()
    try:
        result = await graph.ainvoke(_initial_state(), config=_run_config())
    finally:
        deactivate_usage_tally(token)

    assert result["report"] is not None
    supervisor_calls = admission.roles.count("supervisor")
    worker_calls = admission.roles.count("worker")
    assert supervisor_calls == 3  # decompose, assess, synthesize
    # Per worker: a fetch turn, a draft turn, and the finalize call that the
    # worker budget deliberately leaves uncounted.
    assert worker_calls == 6
    # Every call, from both gathered workers included, reached the one tally.
    assert tally.llm_calls == len(admission.roles) == 9
    assert tally.snapshot().total_tokens == 90
    # The supervisor budget sees only its own three calls; usage reports them all.
    assert result["budget_usage"]["total_tokens"] == 30
