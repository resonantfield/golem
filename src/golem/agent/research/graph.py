"""The supervisor research graph for the research topology (golem-research).

The supervisor runs end to end: decompose the query, dispatch a round of
isolated workers, assess the findings over bounded rounds, then synthesize a
cited report. The structure is::

    START -> decompose
    decompose --answer--> finalize_direct -> END
    decompose --plan----> run_round
    run_round -> assess
    assess --continue---> run_round
    assess --done-------> synthesize -> END

Nodes are plain async functions with dependency injection via keyword arguments,
matching the M1 pattern in :mod:`golem.agent.nodes`; the builder wraps each in a
closure that injects the LangGraph ``writer`` and the closed-over dependencies.
Every supervisor LLM call routes through the :class:`AdmissionRouter` as the
``supervisor`` role and increments the run's ``budget_usage``.

Synthesis is cited and the run is continuable: synthesis builds a numbered
citable set from the findings' sources, instructs inline ``[n]`` citation, guards
citation integrity with one repair retry, splits used from referenced sources,
and surfaces gaps. A hard-limit stop (the round cap, the deadline, or the
supervisor budget) sets ``stopped_on_limit`` and ends the report with a
deterministic continuation offer; :func:`parse_continuation` detects that offer
on a follow-up request so the run carries the prior report forward.
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import StreamWriter
from pydantic import TypeAdapter, ValidationError
from uuid_utils import uuid7

from golem.agent.research.citations import (
    build_numbered_sources,
    find_invalid_citations,
    render_sources_section,
    split_used_referenced,
    strip_invalid_citations,
)
from golem.agent.research.models import (
    AssessDecision,
    ContinueResearch,
    DirectAnswer,
    Finding,
    FindingStatus,
    FinishResearch,
    ResearchDecision,
    ResearchPlan,
    SubtaskSpec,
)
from golem.agent.research.prompts import (
    assess_messages,
    decompose_messages,
    synthesize_messages,
    synthesize_repair_messages,
)
from golem.agent.research.state import ResearchState

# These two parsers are shared with the worker boundary; reuse them so the
# supervisor and the workers tolerate fenced or prose-wrapped JSON identically.
from golem.agent.research.worker import (
    _extract_json_object,
    _message_text,
    build_research_worker,
    run_worker,
)
from golem.agent.state import BudgetUsage
from golem.config import ResearchLimits, ResearchRoleBudget, TopologyConfig
from golem.exceptions import ConfigurationError
from golem.llm.admission import AdmissionRouter
from golem.status import StatusEmitter, StreamingStatusEmitter
from golem.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Discriminated-union adapters for the two supervisor decisions.
_RESEARCH_DECISION: TypeAdapter[DirectAnswer | ResearchPlan] = TypeAdapter(ResearchDecision)
_ASSESS_DECISION: TypeAdapter[ContinueResearch | FinishResearch] = TypeAdapter(AssessDecision)

# Synthesis is the wrap-up, not part of the bounded research iteration, so its
# single final call gets a fresh slot-wait window. A deadline or budget stop
# routes to synthesize with the run deadline already passed; reusing it would
# make the admission slot wait raise DeadlineExceededError and lose the report.
# This names that knob; behavior is unchanged from the prior literal.
SYNTHESIS_SLOT_WAIT_SECONDS: float = 60.0

# The recognizable marker that ends a continuation offer. It is appended in
# plain text (not by the model) to every limit-stopped report, and detected on
# the prior assistant turn to seed a continuation (see _seed_research_state). It
# is non-numeric, so it never collides with an inline [n] citation marker.
CONTINUATION_MARKER = "[golem:continue]"

# The deterministic continuation offer appended to a limit-stopped report. It is
# constant (not model-generated) so it is always present on a limit stop.
CONTINUATION_OFFER = (
    f"{CONTINUATION_MARKER} This research run stopped at a limit (the round cap, "
    "the time budget, or the call budget), so the findings above may be "
    "incomplete. To pick up where this left off and close the remaining gaps, "
    'reply with what you would like investigated next (or simply "continue").'
)

# Fed back to the supervisor on a parse failure so it can repair its decision.
_SUPERVISOR_REPAIR_INSTRUCTION = (
    "Your previous answer could not be parsed as the required JSON object. Reply "
    "with ONLY a single corrected JSON object matching the schema you were given "
    "and nothing else: no prose, no code fence, no extra keys."
)

# Used when decompose cannot be parsed even after one repair: degrade to a
# direct answer rather than crash the run.
_DECOMPOSE_FALLBACK = (
    "I was unable to turn this request into a research plan. Please rephrase it or "
    "narrow it, and I will try again."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _supervisor_emitter(writer: StreamWriter, correlation_id: str) -> StatusEmitter:
    """Build the supervisor status emitter labelled ``Supervisor``."""
    return StreamingStatusEmitter(
        writer=writer,
        agent_name="Supervisor",
        agent_role="supervisor",
        correlation_id=correlation_id,
    )


def parse_continuation(messages: list[BaseMessage]) -> str | None:
    """Return the prior report to carry forward, if this is a continuation.

    A continuation is detected from the request's message history: the most
    recent assistant turn carrying :data:`CONTINUATION_MARKER` is a limit-stopped
    report the user chose to continue. Thread identity is per-request (the
    ``thread_id`` is the correlation id), so no checkpoint persists across turns;
    the resent history is the only signal. The carried-forward text is the report
    with its trailing continuation offer stripped, so the boilerplate does not
    accumulate across continuations.

    Args:
        messages: The converted request messages (full conversation history).

    Returns:
        The prior report to carry forward, or ``None`` when the latest assistant
        turn is absent, carries no marker (a fresh research run), or leaves no
        report body once the offer is stripped.
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
            if CONTINUATION_MARKER not in text:
                return None
            body = text[: text.rfind(CONTINUATION_MARKER)].rstrip()
            if body.endswith("---"):
                body = body[: -len("---")].rstrip()
            return body or None
    return None


def _latest_query(messages: list[BaseMessage]) -> str:
    """Return the most recent human turn as the research query.

    Args:
        messages: The run's message log.

    Returns:
        The latest ``HumanMessage`` content, or the last message's text as a
        fallback, or ``""`` when there are no messages.
    """
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _message_text(message)
    return _message_text(messages[-1]) if messages else ""


def _add_supervisor_usage(usage: BudgetUsage, calls: int, tokens: int) -> BudgetUsage:
    """Return ``usage`` advanced by ``calls`` supervisor LLM calls and ``tokens``."""
    return {
        "llm_calls": usage["llm_calls"] + calls,
        "tool_calls": usage["tool_calls"],
        "total_tokens": usage["total_tokens"] + tokens,
    }


def _supervisor_budget_spent(usage: BudgetUsage, budget: ResearchRoleBudget) -> bool:
    """Return whether the supervisor has spent its LLM-call or token budget."""
    return (
        usage["llm_calls"] >= budget.max_llm_calls
        or usage["total_tokens"] >= budget.max_total_tokens
    )


def _cap_subtasks(subtasks: list[SubtaskSpec], max_workers: int) -> list[SubtaskSpec]:
    """Trim a subtask list to the ``max_workers`` breadth cap, logging any trim.

    The cap is config-driven and deferred to parse time here (it is not enforced
    in the model). Trimming is preferred over rejection so a slightly oversized
    plan still runs rather than forcing another supervisor round.

    Args:
        subtasks: The subtasks the supervisor proposed.
        max_workers: The breadth cap.

    Returns:
        The subtasks, trimmed to at most ``max_workers`` entries.
    """
    if len(subtasks) > max_workers:
        logger.warning(
            "plan exceeds max_workers; trimming",
            extra={"proposed": len(subtasks), "max_workers": max_workers},
        )
        return subtasks[:max_workers]
    return subtasks


async def _decide[DecisionT](
    validate: Callable[[str], DecisionT],
    messages: list[BaseMessage],
    *,
    admission: AdmissionRouter,
    deadline: float,
) -> tuple[DecisionT | None, int, int]:
    """Run one supervisor decision call, repairing once on a parse failure.

    The validator is a bound ``TypeAdapter.validate_json`` (passed as a callable
    so its covariant return type infers cleanly, unlike the invariant adapter).

    Args:
        validate: Parses a JSON string into the decision model, raising
            ``ValidationError``/``ValueError`` on a bad reply.
        messages: The decision call's messages (system plus framing).
        admission: The admission router; the call is placed as ``supervisor``.
        deadline: The run's wall-clock deadline, bounding the slot wait.

    Returns:
        A ``(decision, calls, tokens)`` triple. ``decision`` is ``None`` when both
        the initial parse and the single repair failed; ``calls`` is the number of
        supervisor LLM calls made (1 or 2); ``tokens`` is their summed token usage.
    """
    ai_message, usage = await admission.chat("supervisor", list(messages), deadline=deadline)
    total_tokens = usage.total_tokens
    text = _message_text(ai_message)
    try:
        return validate(_extract_json_object(text)), 1, total_tokens
    except (ValidationError, ValueError):
        logger.warning("supervisor decision failed to parse; attempting one repair")

    repair_messages: list[BaseMessage] = [
        *messages,
        AIMessage(content=text),
        HumanMessage(content=_SUPERVISOR_REPAIR_INSTRUCTION),
    ]
    ai_repair, usage_repair = await admission.chat(
        "supervisor", repair_messages, deadline=deadline, temperature=0.0
    )
    total_tokens += usage_repair.total_tokens
    try:
        repaired = validate(_extract_json_object(_message_text(ai_repair)))
    except (ValidationError, ValueError):
        logger.warning("supervisor decision repair failed")
        return None, 2, total_tokens
    return repaired, 2, total_tokens


# ---------------------------------------------------------------------------
# Nodes (DI via kwargs; the builder closes over the dependencies)
# ---------------------------------------------------------------------------


async def decompose(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Decide whether to answer directly or plan a research round.

    A :class:`DirectAnswer` stores the answer in ``report`` and leaves ``plan``
    unset so routing goes to ``finalize_direct``; a :class:`ResearchPlan` is
    capped to ``max_workers`` and stored so routing goes to ``run_round``. An
    unparseable decision degrades to a direct fallback answer.

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        limits: The research topology's nested limits.
        emitter: The supervisor status emitter.

    Returns:
        A partial state update setting ``plan``/``report`` and ``budget_usage``.
    """
    await emitter.emit("thinking", "Deciding whether to answer directly or plan research.")
    query = _latest_query(state["messages"])
    messages = decompose_messages(
        query,
        state["golem_md"],
        max_workers=limits.max_workers,
        carry_forward=state["carry_forward"],
    )
    decision, calls, tokens = await _decide(
        _RESEARCH_DECISION.validate_json, messages, admission=admission, deadline=state["deadline"]
    )
    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)

    if decision is None:
        logger.warning("decompose could not be parsed; degrading to a direct answer")
        return {"plan": None, "report": _DECOMPOSE_FALLBACK, "budget_usage": usage}
    if isinstance(decision, DirectAnswer):
        await emitter.emit("speaking", "Answering directly; no research needed.")
        return {"plan": None, "report": decision.answer, "budget_usage": usage}

    subtasks = _cap_subtasks(decision.subtasks, limits.max_workers)
    plan = ResearchPlan(plan=decision.plan, subtasks=subtasks)
    await emitter.emit("delegating", f"Planned {len(subtasks)} subtask(s).")
    return {"plan": plan, "budget_usage": usage}


async def run_round(
    state: ResearchState,
    *,
    worker: Any,  # noqa: ANN401 -- the compiled worker graph from build_research_worker
    admission: AdmissionRouter,
    writer: StreamWriter,
    limits: ResearchLimits,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Dispatch one round of workers and barrier on their findings.

    Each subtask in the current plan is given a fresh UUID7 at dispatch and run
    through :func:`run_worker` with the run's deadline, correlation id, golem.md,
    and a writer threaded through config so worker status reaches the run's
    stream. The workers are gathered with ``return_exceptions=True``: a straggler
    exception that escaped ``run_worker``'s own containment becomes an errored
    Finding so one worker can never fail the round.

    Args:
        state: The current research state (must carry a plan).
        worker: The compiled worker graph reused across rounds.
        admission: The admission router (passed to workers for repair calls).
        writer: The run's status writer, threaded to each worker.
        limits: The research topology's nested limits; the worker call budget
            sizes each worker's recursion_limit.

    Returns:
        A partial state update appending ``findings`` and incrementing ``round``.
    """
    emitter = _supervisor_emitter(writer, state["correlation_id"])
    plan = state["plan"]
    if plan is None:
        logger.error("run_round reached without a plan")
        return {"round": state["round"] + 1}

    round_no = state["round"] + 1
    dispatched: list[tuple[SubtaskSpec, str]] = [(st, str(uuid7())) for st in plan.subtasks]
    await emitter.emit(
        "delegating", f"Dispatching {len(dispatched)} researcher(s) for round {round_no}."
    )

    tasks = [
        run_worker(
            subtask,
            subtask_id,
            worker=worker,
            admission=admission,
            deadline=state["deadline"],
            correlation_id=state["correlation_id"],
            project_context=state["golem_md"] or None,
            status_writer=writer,
            worker_max_llm_calls=limits.worker.max_llm_calls,
        )
        for subtask, subtask_id in dispatched
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    findings: list[Finding] = []
    for (subtask, subtask_id), result in zip(dispatched, results, strict=True):
        if isinstance(result, Finding):
            findings.append(result)
            continue
        # An exception that escaped run_worker's own containment (e.g. an
        # uncontained tool error, a programming error, or a cancellation) lands
        # here. Log its type, message, and traceback so this errored Finding is
        # diagnosable; the round still completes.
        logger.warning(
            "worker raised past run_worker containment; recording an errored finding",
            extra={
                "correlation_id": state["correlation_id"],
                "subtask_id": subtask_id,
                "error_type": type(result).__name__,
            },
            exc_info=result,
        )
        findings.append(
            Finding(
                subtask_id=subtask_id,
                subtask=subtask.objective,
                content="",
                sources=[],
                status=FindingStatus.ERRORED,
                uncovered=[],
            )
        )

    ok_count = sum(1 for finding in findings if finding.status is FindingStatus.OK)
    partial_count = sum(1 for finding in findings if finding.status is FindingStatus.PARTIAL)
    await emitter.emit(
        "synthesizing",
        f"Round {round_no} complete: {len(findings)} finding(s), "
        f"{ok_count} ok, {partial_count} partial.",
    )
    return {"findings": findings, "round": round_no}


async def assess(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Decide whether to run another round or synthesize, behind hard guards.

    The hard guards run first and give the model no vote past the bounds: the
    round cap, the wall-clock deadline, and the supervisor budget each route
    straight to synthesize. All three are hard-limit stops, so each sets
    ``stopped_on_limit``, which drives the continuation offer at synthesis. Only a
    model-chosen finish (FinishResearch) leaves the flag False. Otherwise the
    supervisor weighs the findings and either continues with a new capped plan or
    finishes. An unparseable assess decision finishes (bias to done).

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        limits: The research topology's nested limits.
        emitter: The supervisor status emitter.

    Returns:
        A partial state update setting ``plan`` (and ``stopped_on_limit`` /
        ``budget_usage`` as applicable).
    """
    if state["round"] >= limits.max_rounds:
        await emitter.emit("synthesizing", f"Round cap ({limits.max_rounds}) reached.")
        return {"plan": None, "stopped_on_limit": True}
    if asyncio.get_running_loop().time() >= state["deadline"]:
        await emitter.emit("synthesizing", "Wall-clock deadline reached; synthesizing.")
        return {"plan": None, "stopped_on_limit": True}
    if _supervisor_budget_spent(state["budget_usage"], limits.supervisor):
        await emitter.emit("synthesizing", "Supervisor budget spent; synthesizing.")
        return {"plan": None, "stopped_on_limit": True}

    await emitter.emit("thinking", "Assessing the findings gathered so far.")
    query = _latest_query(state["messages"])
    messages = assess_messages(
        query, state["findings"], state["golem_md"], max_workers=limits.max_workers
    )
    decision, calls, tokens = await _decide(
        _ASSESS_DECISION.validate_json, messages, admission=admission, deadline=state["deadline"]
    )
    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)

    if isinstance(decision, ContinueResearch):
        subtasks = _cap_subtasks(decision.subtasks, limits.max_workers)
        await emitter.emit("delegating", f"Continuing research with {len(subtasks)} subtask(s).")
        return {"plan": ResearchPlan(plan=decision.plan, subtasks=subtasks), "budget_usage": usage}

    # FinishResearch, or an unparseable decision (after the one repair): bias to
    # done. An unparseable decision is treated as a clean finish, not a hard-limit
    # stop, so it does not set stopped_on_limit: the run completed its rounds and a
    # garbled assess reply is not a reason to offer continuation.
    await emitter.emit("synthesizing", "Findings are sufficient; synthesizing.")
    return {"plan": None, "budget_usage": usage}


async def synthesize(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    emitter: StatusEmitter,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Write the cited report from the findings and return it as the answer.

    Builds the numbered, deduped citable set from all findings' sources and
    instructs inline ``[n]`` citation only from it. After the call, the integrity
    guard checks every ``[n]`` resolves to the set; an unresolved citation gets
    one repair retry of synthesis, and any marker still dangling after the repair
    is stripped so the report never ships a citation that points nowhere. The
    used/referenced split is then computed deterministically from the report
    text, the sources section is appended, and on a hard-limit stop the
    deterministic continuation offer is appended last. The final call gets a
    fresh slot-wait window (the run deadline may have passed), and it always runs
    (the supervisor budget guard lives in assess, not here).

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        emitter: The supervisor status emitter.

    Returns:
        A partial state update setting ``report``, the final ``messages``, and
        ``budget_usage``.
    """
    await emitter.emit("synthesizing", "Writing the research report.")
    query = _latest_query(state["messages"])
    findings = state["findings"]
    numbered = build_numbered_sources(findings)
    valid = {ns.number for ns in numbered}

    messages = synthesize_messages(query, findings, numbered, state["golem_md"])
    deadline = asyncio.get_running_loop().time() + SYNTHESIS_SLOT_WAIT_SECONDS
    ai_message, token_usage = await admission.chat("supervisor", messages, deadline=deadline)
    report = _message_text(ai_message)
    calls = 1
    tokens = token_usage.total_tokens

    # Integrity guard: one repair retry on an unresolved citation, then strip any
    # marker that still dangles so the report never ships a dead citation.
    invalid = find_invalid_citations(report, valid)
    if invalid:
        logger.warning(
            "synthesis emitted unresolved citations; one repair retry",
            extra={"invalid": sorted(invalid)},
        )
        repair_messages = synthesize_repair_messages(messages, report, invalid, valid)
        repair_message, repair_usage = await admission.chat(
            "supervisor", repair_messages, deadline=deadline, temperature=0.0
        )
        report = _message_text(repair_message)
        calls += 1
        tokens += repair_usage.total_tokens
        if find_invalid_citations(report, valid):
            logger.warning("citations still unresolved after repair; stripping dangling markers")
            report = strip_invalid_citations(report, valid)

    used, referenced = split_used_referenced(report, numbered)
    sources_section = render_sources_section(used, referenced)
    if sources_section:
        report = f"{report}\n\n{sources_section}"
    if state["stopped_on_limit"]:
        report = f"{report}\n\n{CONTINUATION_OFFER}"

    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)
    return {"report": report, "messages": [AIMessage(content=report)], "budget_usage": usage}


async def finalize_direct(
    state: ResearchState,
    *,
    emitter: StatusEmitter,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Return the direct answer (stored in ``report``) as the final message."""
    await emitter.emit("speaking", "Returning the direct answer.")
    return {"messages": [AIMessage(content=state["report"] or "")]}


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------


def route_after_decompose(state: ResearchState) -> str:
    """Route to ``plan`` (run_round) when decompose set a plan, else ``answer``."""
    return "plan" if state["plan"] is not None else "answer"


def route_after_assess(state: ResearchState) -> str:
    """Route to ``continue`` (run_round) when assess set a new plan, else ``done``."""
    return "continue" if state["plan"] is not None else "done"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def research_recursion_limit(limits: ResearchLimits) -> int:
    """Return a LangGraph recursion limit that fits ``max_rounds`` rounds.

    The longest path is decompose, then ``max_rounds`` of run_round plus assess,
    then synthesize. Headroom keeps the default 25-step limit from cutting the
    loop short.

    Args:
        limits: The research topology's nested limits.

    Returns:
        A supersteps budget sized to the configured round cap.
    """
    return 2 * limits.max_rounds + 5


def build_research_graph(
    registry: ToolRegistry,
    admission: AdmissionRouter,
    config: TopologyConfig,
) -> Any:  # noqa: ANN401 -- CompiledGraph type not exported from langgraph public API
    """Build and compile the supervisor research graph over ``ResearchState``.

    The worker graph is built once via :func:`build_research_worker` and reused
    across rounds. Each node is a closure that injects the LangGraph ``writer``
    and the closed-over dependencies into the module-level node functions. The
    graph is compiled with ``MemorySaver`` so the request ``thread_id`` works as
    it does for the react topology.

    Args:
        registry: The tool registry; ``research``-tagged tools reach the workers.
        admission: The admission router for supervisor and worker LLM calls.
        config: The research topology config (nested limits, stream flag).

    Returns:
        A compiled LangGraph ready for ``ainvoke`` / ``astream``.

    Raises:
        ConfigurationError: If ``config.limits`` is not the nested research shape.
    """
    limits = config.limits
    if not isinstance(limits, ResearchLimits):
        raise ConfigurationError(
            "The 'research' builder requires the nested limits shape (ResearchLimits), "
            f"got: {type(limits).__name__}"
        )
    worker = build_research_worker(registry, admission, config)

    async def decompose_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        return await decompose(state, admission=admission, limits=limits, emitter=emitter)

    async def run_round_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        return await run_round(
            state, worker=worker, admission=admission, writer=writer, limits=limits
        )

    async def assess_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        return await assess(state, admission=admission, limits=limits, emitter=emitter)

    async def synthesize_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        return await synthesize(state, admission=admission, emitter=emitter)

    async def finalize_direct_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        return await finalize_direct(state, emitter=emitter)

    workflow = StateGraph(ResearchState)
    workflow.add_node("decompose", decompose_node)
    workflow.add_node("run_round", run_round_node)
    workflow.add_node("assess", assess_node)
    workflow.add_node("synthesize", synthesize_node)
    workflow.add_node("finalize_direct", finalize_direct_node)

    workflow.set_entry_point("decompose")
    workflow.add_conditional_edges(
        "decompose",
        route_after_decompose,
        {"plan": "run_round", "answer": "finalize_direct"},
    )
    workflow.add_edge("run_round", "assess")
    workflow.add_conditional_edges(
        "assess",
        route_after_assess,
        {"continue": "run_round", "done": "synthesize"},
    )
    workflow.add_edge("finalize_direct", END)
    workflow.add_edge("synthesize", END)

    return workflow.compile(checkpointer=MemorySaver())
