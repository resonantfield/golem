"""The supervisor research graph for the research topology (golem-research).

The supervisor runs end to end: decompose the query, dispatch a round of
isolated workers, assess the findings over bounded rounds, then synthesize a
cited report. The structure is::

    START -> decompose
    decompose --answer--> finalize_direct -> END   (also a clarifying question)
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
and surfaces gaps. Each synthesis reply is checked before it is used: one with
no report text counts as a failed attempt, and one cut at its token cap is
trimmed and marked with a notice instead of shipping as if complete. A hard
stop (the round cap, the deadline, too little wall clock left for another
round, the supervisor budget, or a contained assess failure) sets
``stopped_on_limit`` and ends the report with a deterministic continuation
offer (a truncated report gets none); :func:`parse_continuation` detects that
offer on a follow-up request so the run carries the prior report forward.
"""

import asyncio
import logging
from collections import Counter
from collections.abc import Callable, Coroutine, Iterable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import StreamWriter
from pydantic import TypeAdapter, ValidationError
from uuid_utils import uuid7

from golem import tracing
from golem.agent.nodes import offers_view_image
from golem.agent.research.attempts import (
    named_but_unopened,
    opened_addresses,
    render_pictures_section,
    render_unopened_note,
)
from golem.agent.research.citations import (
    NumberedSource,
    apply_source_numbers,
    build_numbered_sources,
    cited_numbers,
    find_invalid_citations,
    length_without_citations,
    render_sources_section,
    split_used_referenced,
    strip_bare_citations,
    strip_gaps_markers,
    strip_invalid_citations,
)
from golem.agent.research.conversation import clarifying_reply, research_query, run_pictures
from golem.agent.research.interim import clean_interim_text
from golem.agent.research.models import (
    CONTENTLESS_STATUSES,
    AssessDecision,
    ClarifiableDecision,
    ClarifyingQuestion,
    ContinueResearch,
    DirectAnswer,
    Finding,
    FindingStatus,
    FinishResearch,
    ResearchDecision,
    ResearchPlan,
    Source,
    SubtaskSpec,
)
from golem.agent.research.pictures import AttachedPicture, named_pictures
from golem.agent.research.prompts import (
    assess_messages,
    decompose_messages,
    interim_messages,
    synthesize_messages,
    synthesize_repair_messages,
)
from golem.agent.research.report import (
    TRUNCATION_NOTICE,
    ReportOutcome,
    SynthesisOutcome,
    classify_synthesis_reply,
    trim_truncated_report,
)
from golem.agent.research.state import ResearchState

# These two parsers are shared with the worker boundary; reuse them so the
# supervisor and the workers tolerate fenced or prose-wrapped JSON identically.
from golem.agent.research.worker import (
    RESEARCH_TAG,
    _extract_json_object,
    _message_text,
    build_research_worker,
    run_worker,
)
from golem.agent.state import BudgetUsage
from golem.config import ResearchLimits, ResearchRoleBudget, SynthesisSettings, TopologyConfig
from golem.exceptions import (
    BackendsExhaustedError,
    ConfigurationError,
    DeadlineExceededError,
    LLMClientError,
)
from golem.llm.admission import AdmissionRouter
from golem.llm.models import ThinkingBudget, TokenUsage
from golem.status import StatusEmitter, StreamingStatusEmitter
from golem.tools.provenance import SourceOrigin
from golem.tools.registry import ToolRegistry
from golem.tracing import SpanAttributes
from golem.urls import extract_urls, extract_user_urls

logger = logging.getLogger(__name__)

# Discriminated-union adapters for the two supervisor decisions.
_RESEARCH_DECISION: TypeAdapter[DirectAnswer | ResearchPlan] = TypeAdapter(ResearchDecision)
_CLARIFIABLE_DECISION: TypeAdapter[DirectAnswer | ResearchPlan | ClarifyingQuestion] = TypeAdapter(
    ClarifiableDecision
)
_ASSESS_DECISION: TypeAdapter[ContinueResearch | FinishResearch] = TypeAdapter(AssessDecision)

# Synthesis is the wrap-up, not part of the bounded research iteration. It is
# deadline-exempt: its calls pass deadline=None so the admission layer waits for a
# slot under its own fixed window instead of an already-expired run remainder (a
# deadline or budget stop routes here with the run deadline passed). The report
# must always be produced.

# While a (streaming) synthesis call runs, re-emit the synthesis status at most
# this often so the SSE stream never sits silent through a multi-minute report.
_SYNTHESIS_HEARTBEAT_SECONDS: float = 15.0

# Runaway-generation cap for the decision repair call, sized as a backstop far
# above healthy behavior, not as a tight budget (one repair generated for ~887s
# until the run deadline killed it). The caps for the first decompose/assess
# call and for synthesis are settings: ``limits.decision.max_tokens`` and
# ``limits.synthesis.max_tokens``.
_SUPERVISOR_REPAIR_MAX_TOKENS: int = 3072

# What the backend appends to the reasoning when a thinking budget forces it to
# close, written in the model's voice so the answer follows naturally. Sent only
# with a configured ``thinking_budget_tokens`` to a backend that supports it.
_SYNTHESIS_THINKING_CLOSE = "\n\nPlanning is done. I will write the report now.\n"
_DECISION_THINKING_CLOSE = "\n\nI have planned enough. I will write the JSON object now.\n"

# How much of an unparseable supervisor reply to log so the model's actual
# output is finally visible when the decompose/assess parse lottery hits.
_RAW_TEXT_LOG_CHARS: int = 500

# Leads the modelless terminal report. One wording for every cause (a failed
# call or an empty reply); the logs record which it was.
_SYNTHESIS_DEGRADED_PREAMBLE = (
    "Note: the report-writing model could not produce a usable report after two "
    "attempts. The findings gathered during this run are compiled below directly, "
    "without model synthesis."
)

# Longest background note a plan may carry. It rides into every worker's first
# message, so a runaway one would cost its length once per worker.
_BACKGROUND_MAX_CHARS: int = 1200

# The recognizable marker that ends a continuation offer. It is appended in
# plain text (not by the model) to every limit-stopped report, and detected on
# the prior assistant turn to seed a continuation (see _seed_research_state). It
# is non-numeric, so it never collides with an inline [n] citation marker.
CONTINUATION_MARKER = "[golem:continue]"

# Stop-reason phrases. The synthesis continuation footer interpolates the one in
# state["stop_reason"], so it names the stop that actually happened (the old
# constant footer always said "round cap, time budget, or call budget"). The
# modelless report ignores state["stop_reason"] and always names
# _STOP_SYNTHESIS_FAILED, matching its fixed preamble.
_STOP_ROUND_CAP = "the round cap was reached"
_STOP_DEADLINE = "the time budget ran out"
_STOP_LOW_CLOCK = "the time budget was nearly spent"
_STOP_BUDGET = "the supervisor call budget was spent"
_STOP_STEP_FAILURE = "a supervisor step failed"
_STOP_SYNTHESIS_FAILED = (
    "the report-writing model could not produce a usable report after two attempts"
)

# A citation repair should change markers, not text. A repair reply shorter than
# this share of the original report (both measured without markers) is rejected.
_REPAIR_MIN_LENGTH_RATIO: float = 0.8

# Below this much remaining wall clock, a new round is not worth dispatching (it
# would deadline-stop mid-flight and waste a call); assess routes to synthesize
# instead.
_DISPATCH_FLOOR_SECONDS: float = 120.0

# The interim report: its completion cap, thinking included, and how long the run
# waits for it once assess has finished.
_INTERIM_MAX_TOKENS: int = 4096
_INTERIM_WAIT_SECONDS: float = 60.0

# Fed back to the supervisor on a parse failure so it can repair its decision.
_SUPERVISOR_REPAIR_INSTRUCTION = (
    "Your previous answer could not be parsed as the required JSON object. Reply "
    "with ONLY a single corrected JSON object matching the schema you were given "
    "and nothing else: no prose, no code fence, no extra keys."
)

# Used when decompose cannot be parsed even after one repair: degrade rather than
# crash the run. Honest about the internal cause: the prompt is not blamed,
# since it may have succeeded on prior runs; the fault is a parse failure.
_DECOMPOSE_FALLBACK = (
    "I hit an internal problem planning this research (the planning model's "
    "response could not be parsed twice). Please resubmit; if this recurs, the "
    "logs have details."
)

# Used when decompose degrades on a transport/admission failure (not a parse
# failure), so the message names the real cause rather than a parse.
_DECOMPOSE_TRANSPORT_FALLBACK = (
    "I hit an internal problem reaching the planning model. Please resubmit; if "
    "this recurs, the logs have details."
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
    ``thread_id`` is a fresh server-generated id for every request, separate from
    the correlation id), so no checkpoint persists across turns; the resent
    history is the only signal. The carried-forward text is the report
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


def _continuation_offer(reason: str) -> str:
    """Return the continuation offer naming the real stop reason.

    Ends with :data:`CONTINUATION_MARKER` so a follow-up turn is detectable, and
    interpolates ``reason`` so the footer states why the run actually stopped
    instead of a fixed guess.

    Args:
        reason: A short phrase naming why the run stopped.

    Returns:
        The continuation-offer text to append to a report.
    """
    return (
        f"{CONTINUATION_MARKER} This research run stopped ({reason}), so the "
        "findings above may be incomplete. To pick up where this left off and "
        "close the remaining gaps, reply with what you would like investigated "
        'next (or simply "continue").'
    )


def research_user_urls(
    query: str,
    carry_forward: str | None,
    *,
    previous_question: str | None = None,
    previous_answer: str | None = None,
) -> list[str]:
    """Return the URLs a research run should attribute to the user.

    Taken from the query and the earlier conversation, never from this run's
    plan: the supervisor may paraphrase or drop a link, and a user-supplied URL
    must classify as ``USER`` regardless.

    ``carry_forward`` is included because a continuation seed keeps only the
    latest human turn (the approval message) and carries the prior report
    separately. Without this, a URL the user pasted in their first message would
    look model-originated on the continuation. It closes the case whenever the
    URL survived into the report text.

    The previous question and answer are included for the same reason on a
    follow-up: without them a worker could not open a page the earlier report
    cited.

    Args:
        query: What the user wrote (after a clarifying question, the original
            question and the reply).
        carry_forward: The prior run's report on a continuation, else ``None``.
        previous_question: The previous question on a follow-up, else ``None``.
        previous_answer: The answer it received, else ``None``.

    Returns:
        The URLs to seed the provenance registry with, deduplicated in order.
    """
    urls: dict[str, None] = {}  # insertion-ordered set
    # An address without https:// counts only in the user's own words: in a report,
    # a name such as Node.js is not a page to open.
    for text, extract in (
        (query, extract_user_urls),
        (carry_forward, extract_urls),
        (previous_question, extract_user_urls),
        (previous_answer, extract_urls),
    ):
        if text:
            urls.update(dict.fromkeys(extract(text)))
    return list(urls)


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


# The supervisor-step failures contained the way run_worker contains a worker's:
# a transport/admission failure costs one step, never the run.
_SUPERVISOR_STEP_FAILURES = (DeadlineExceededError, BackendsExhaustedError, LLMClientError)


def _log_step_degraded(step: str, exc: Exception, round_no: int) -> None:
    """Emit the structured 'supervisor step degraded' event (worker-stopping shape).

    Args:
        step: The supervisor step that degraded (``"decompose"`` or ``"assess"``).
        exc: The contained transport/admission failure.
        round_no: The current round number, for the log payload.
    """
    logger.info(
        "supervisor step degraded",
        extra={"step": step, "error_type": type(exc).__name__, "round": round_no},
    )


def _finding_census(findings: list[Finding]) -> str:
    """Render the round's finding counts, naming every status.

    Shape ``"N ok, M partial, K empty, E errored"``, omitting zero-count
    categories so no finding is left unaccounted (a lone errored finding reads
    "1 errored", not "0 ok, 0 partial"). Empty when there are no findings.

    Args:
        findings: The round's findings.

    Returns:
        The comma-joined census, or ``""`` when there are no findings.
    """
    counts = [
        ("ok", sum(1 for f in findings if f.status is FindingStatus.OK)),
        ("partial", sum(1 for f in findings if f.status is FindingStatus.PARTIAL)),
        ("empty", sum(1 for f in findings if f.status is FindingStatus.EMPTY)),
        ("errored", sum(1 for f in findings if f.status is FindingStatus.ERRORED)),
    ]
    return ", ".join(f"{n} {label}" for label, n in counts if n)


def _origin_counts(sources: Iterable[Source]) -> dict[str, int]:
    """Count sources by how their URL was obtained, as structured log fields.

    The ``sources_model`` count was the fabrication signal. ``fetch_webpage`` now
    refuses a model-originated URL before a Source is minted, so this count is
    zero by construction and the ``rejected a model-originated URL`` warning is
    the remaining measure. Counting only; nothing gates on the result and nothing
    aggregates across runs.

    Args:
        sources: The sources to tally.

    Returns:
        ``sources_total`` plus one ``sources_<origin>`` key per
        :class:`~golem.tools.provenance.SourceOrigin` member, zeros included so
        the field set is stable across log lines.
    """
    counts = {f"sources_{origin.value}": 0 for origin in SourceOrigin}
    total = 0
    for source in sources:
        counts[f"sources_{source.origin.value}"] += 1
        total += 1
    return {"sources_total": total, **counts}


def _plan_background(background: str, *, previous: str = "") -> str:
    """Return the background note to store in a plan, limited in length.

    Logs a warning when the planner wrote none, because its workers then start
    from the previous plan's note or, without one, from their subtask alone.

    Args:
        background: The background the planner wrote, possibly blank.
        previous: The previous plan's background, reused when this one is blank.

    Returns:
        The stripped background, at most :data:`_BACKGROUND_MAX_CHARS` long and
        cut at a sentence end where there is one; ``""`` when there is none.
    """
    text = background.strip()
    if not text:
        logger.warning(
            "plan has no background for its workers", extra={"reused_previous": bool(previous)}
        )
        return previous
    if len(text) <= _BACKGROUND_MAX_CHARS:
        return text
    return trim_truncated_report(text[:_BACKGROUND_MAX_CHARS]).rstrip()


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


def _thinking_budget(
    tokens: int | None, message: str, *, at_most: int | None = None
) -> ThinkingBudget | None:
    """Build a call's thinking budget from a configured token count.

    Args:
        tokens: The configured ``thinking_budget_tokens``, or ``None`` for no
            separate thinking cap.
        message: The closing message the backend appends on a forced close.
        at_most: An upper limit on the budget for this call, when the call's
            own completion cap is smaller than the configured budget allows.

    Returns:
        The budget to pass to the admission layer, or ``None`` when none is
        configured.
    """
    if tokens is None:
        return None
    if at_most is not None:
        tokens = min(tokens, at_most)
    return ThinkingBudget(tokens=tokens, message=message)


async def _decide[DecisionT](
    validate: Callable[[str], DecisionT],
    messages: list[BaseMessage],
    *,
    admission: AdmissionRouter,
    deadline: float,
    max_tokens: int,
    repair_max_tokens: int,
    thinking_budget_tokens: int | None,
) -> tuple[DecisionT | None, int, int]:
    """Run one supervisor decision call, repairing once on a parse failure.

    The validator is a bound ``TypeAdapter.validate_json`` (passed as a callable
    so its covariant return type infers cleanly, unlike the invariant adapter).
    Both calls carry a runaway cap, and every parse/repair failure logs the
    stripped-but-unparseable text truncated to :data:`_RAW_TEXT_LOG_CHARS` so
    the model's actual output is visible (llama-server logs no request body).

    Args:
        validate: Parses a JSON string into the decision model, raising
            ``ValidationError``/``ValueError`` on a bad reply.
        messages: The decision call's messages (system plus framing).
        admission: The admission router; the call is placed as ``supervisor``.
        deadline: The run's wall-clock deadline, bounding the slot wait.
        max_tokens: Runaway cap for the initial decision call.
        repair_max_tokens: Runaway cap for the (smaller) repair call.
        thinking_budget_tokens: The configured cap on the decision's thinking,
            or ``None``. The repair call sends the same budget limited to half
            of ``repair_max_tokens``, so thinking can never use the whole of
            the smaller cap.

    Returns:
        A ``(decision, calls, tokens)`` triple. ``decision`` is ``None`` when both
        the initial parse and the single repair failed; ``calls`` is the number of
        supervisor LLM calls made (1 or 2); ``tokens`` is their summed token usage.
    """
    with tracing.labels(phase="decide"):
        ai_message, usage = await admission.chat(
            "supervisor",
            list(messages),
            deadline=deadline,
            max_tokens=max_tokens,
            thinking_budget=_thinking_budget(thinking_budget_tokens, _DECISION_THINKING_CLOSE),
        )
    total_tokens = usage.total_tokens
    text = _message_text(ai_message)
    try:
        return validate(_extract_json_object(text)), 1, total_tokens
    except (ValidationError, ValueError):
        logger.warning(
            "supervisor decision failed to parse; attempting one repair",
            extra={"raw_text": text[:_RAW_TEXT_LOG_CHARS]},
        )

    repair_messages: list[BaseMessage] = [
        *messages,
        AIMessage(content=text),
        HumanMessage(content=_SUPERVISOR_REPAIR_INSTRUCTION),
    ]
    with tracing.labels(phase="decide_repair"):
        ai_repair, usage_repair = await admission.chat(
            "supervisor",
            repair_messages,
            deadline=deadline,
            temperature=0.0,
            max_tokens=repair_max_tokens,
            thinking_budget=_thinking_budget(
                thinking_budget_tokens, _DECISION_THINKING_CLOSE, at_most=repair_max_tokens // 2
            ),
        )
    total_tokens += usage_repair.total_tokens
    repair_text = _message_text(ai_repair)
    try:
        repaired = validate(_extract_json_object(repair_text))
    except (ValidationError, ValueError):
        logger.warning(
            "supervisor decision repair failed",
            extra={"raw_text": repair_text[:_RAW_TEXT_LOG_CHARS]},
        )
        return None, 2, total_tokens
    return repaired, 2, total_tokens


# ---------------------------------------------------------------------------
# Nodes (DI via kwargs; the builder closes over the dependencies)
# ---------------------------------------------------------------------------


def _pictures_in_use(state: ResearchState) -> list[AttachedPicture]:
    """Return the pictures every step after decompose works with.

    Args:
        state: The current research state.

    Returns:
        The query's own pictures, and before them those of the previous question
        that the plan names.
    """
    return [
        picture
        for picture in run_pictures(state["messages"])
        if not picture.earlier or picture.name in state["earlier_pictures"]
    ]


async def decompose(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
    supervisor_vision: bool = False,
    view_image: bool = False,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Decide whether to answer directly, ask one question or plan a research round.

    A :class:`DirectAnswer` stores the answer in ``report`` and leaves ``plan``
    unset so routing goes to ``finalize_direct``; a :class:`ResearchPlan` is
    capped to ``max_workers`` and stored so routing goes to ``run_round``. An
    unparseable decision degrades to a direct fallback answer.

    A :class:`ClarifyingQuestion` is sent to the user the way a direct answer is.
    It is offered to the planner, and accepted, only when ``limits.clarify`` is
    on, the run is not a continuation and the user has not just answered one;
    otherwise such a reply fails validation and goes to the repair call.

    On a follow-up the planner also sees the previous question and answer. A
    direct answer then loses any bare ``[n]`` marker, since no source list
    follows it. On a follow-up, and when the user attached images, a plan's
    background is kept as ``query_context``, which tells assess and synthesize what
    the query refers to.

    The planner sees the pictures of the previous question before those of the
    query. The names of the earlier ones its plan mentions are kept in
    ``earlier_pictures``; the others go no further. A supervisor that cannot see
    images is told only about the query's own.

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        limits: The research topology's nested limits.
        emitter: The supervisor status emitter.
        supervisor_vision: Whether the supervisor backend can see the images the
            user attached.
        view_image: Whether workers are offered ``view_image``.

    Returns:
        A partial state update setting ``plan``/``report``, ``budget_usage``
        and, for a plan, ``query_context`` and ``earlier_pictures``.
    """
    await emitter.emit("thinking", "Deciding whether to answer directly or plan research.")
    asked = research_query(state["messages"])
    query = asked.text
    may_clarify = limits.clarify and state["carry_forward"] is None and not asked.clarified
    validate: Callable[[str], DirectAnswer | ResearchPlan | ClarifyingQuestion] = (
        _CLARIFIABLE_DECISION.validate_json if may_clarify else _RESEARCH_DECISION.validate_json
    )
    previous_answer = state["previous_answer"]
    follow_up = previous_answer is not None
    tracing.set_attributes(
        {
            SpanAttributes.INPUT_VALUE: query,
            "golem.follow_up": follow_up,
            "golem.previous_answer.chars": (
                len(previous_answer) if previous_answer is not None else None
            ),
        }
    )
    pictures = [
        picture
        for picture in run_pictures(state["messages"])
        if supervisor_vision or not picture.earlier
    ]
    messages = decompose_messages(
        query,
        state["golem_md"],
        max_workers=limits.max_workers,
        carry_forward=state["carry_forward"],
        previous_question=state["previous_question"],
        previous_answer=previous_answer,
        date_line=state["date_line"],
        may_clarify=may_clarify,
        clarified=asked.clarified,
        pictures=pictures,
        vision=supervisor_vision,
        view_image=view_image,
    )
    try:
        decision, calls, tokens = await _run_with_heartbeat(
            _decide(
                validate,
                messages,
                admission=admission,
                deadline=state["deadline"],
                max_tokens=limits.decision.max_tokens,
                repair_max_tokens=_SUPERVISOR_REPAIR_MAX_TOKENS,
                thinking_budget_tokens=limits.decision.thinking_budget_tokens,
            ),
            emitter,
            event_type="thinking",
            summary="Planning the research",
        )
    except _SUPERVISOR_STEP_FAILURES as exc:
        # Contain a transport/admission failure the way run_worker does: degrade
        # to a direct fallback answer rather than propagating and killing the run.
        _log_step_degraded("decompose", exc, state["round"])
        tracing.set_attributes(
            {
                "golem.decision": "transport_fallback",
                SpanAttributes.OUTPUT_VALUE: _DECOMPOSE_TRANSPORT_FALLBACK,
            }
        )
        return {
            "plan": None,
            "direct": True,
            "report": _DECOMPOSE_TRANSPORT_FALLBACK,
            "budget_usage": state["budget_usage"],
        }
    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)

    if decision is None:
        logger.warning("decompose could not be parsed; degrading to a direct answer")
        tracing.set_attributes(
            {"golem.decision": "parse_fallback", SpanAttributes.OUTPUT_VALUE: _DECOMPOSE_FALLBACK}
        )
        return {"plan": None, "direct": True, "report": _DECOMPOSE_FALLBACK, "budget_usage": usage}
    if isinstance(decision, ClarifyingQuestion):
        await emitter.emit("speaking", "Asking one question before researching.")
        reply = clarifying_reply(decision.question)
        tracing.set_attributes({"golem.decision": "clarify", SpanAttributes.OUTPUT_VALUE: reply})
        return {"plan": None, "direct": True, "report": reply, "budget_usage": usage}
    if isinstance(decision, DirectAnswer):
        await emitter.emit("speaking", "Answering directly; no research needed.")
        # The earlier report's [n] numbers point at nothing here: a direct
        # answer has no source list under it.
        answer = strip_bare_citations(decision.answer) if follow_up else decision.answer
        tracing.set_attributes({"golem.decision": "answer", SpanAttributes.OUTPUT_VALUE: answer})
        return {"plan": None, "direct": True, "report": answer, "budget_usage": usage}

    subtasks = _cap_subtasks(decision.subtasks, limits.max_workers)
    plan = ResearchPlan(
        plan=decision.plan,
        background=_plan_background(decision.background),
        subtasks=subtasks,
    )
    await emitter.emit("delegating", f"Planned {len(subtasks)} subtask(s).")
    if tracing.is_active():
        tracing.set_attributes(
            {
                "golem.decision": "plan",
                "golem.plan.subtasks": len(subtasks),
                "golem.plan.trimmed": len(subtasks) < len(decision.subtasks),
                SpanAttributes.OUTPUT_VALUE: plan.model_dump_json(),
                SpanAttributes.OUTPUT_MIME_TYPE: tracing.JSON_MIME_TYPE,
            }
        )
    named = named_pictures(plan.background, plan.subtasks)
    return {
        "plan": plan,
        "query_context": (plan.background or None) if follow_up or asked.images else None,
        "earlier_pictures": [p.name for p in pictures if p.earlier and p.name in named],
        "budget_usage": usage,
    }


async def run_round(
    state: ResearchState,
    *,
    worker: Any,  # noqa: ANN401 -- the compiled worker graph from build_research_worker
    admission: AdmissionRouter,
    writer: StreamWriter,
    limits: ResearchLimits,
    view_image: bool = False,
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
        admission: The admission router (passed to workers for their finalize
            and salvage calls).
        writer: The run's status writer, threaded to each worker.
        limits: The research topology's nested limits; the worker call budget
            sizes each worker's recursion_limit.
        view_image: Whether the worker graph offers ``view_image``. Only then do
            workers get the attached pictures.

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

    # Resolved once per round and handed to every worker, which installs it in
    # its own provenance registry.
    user_urls = research_user_urls(
        research_query(state["messages"]).user_text,
        state["carry_forward"],
        previous_question=state["previous_question"],
        previous_answer=state["previous_answer"],
    )

    attachments = (
        {picture.name: picture.address for picture in _pictures_in_use(state)}
        if view_image
        else {}
    )
    # What earlier rounds opened, so that a subtask can send a worker back there.
    opened = opened_addresses(state["findings"])

    tasks = [
        run_worker(
            subtask,
            subtask_id,
            worker=worker,
            admission=admission,
            deadline=state["deadline"],
            correlation_id=state["correlation_id"],
            project_context=state["golem_md"] or None,
            date_line=state["date_line"],
            background=plan.background,
            status_writer=writer,
            worker_max_llm_calls=limits.worker.max_llm_calls,
            user_urls=user_urls,
            finalize_settings=limits.finalize,
            view_image=view_image,
            attachments=attachments,
            opened=opened,
        )
        for subtask, subtask_id in dispatched
    ]
    tracing.set_attributes(
        {"golem.round.number": round_no, "golem.round.subtasks": len(dispatched)}
    )
    # The label must be active when gather creates the worker tasks, so every
    # span beneath a worker carries its round.
    with tracing.labels(round_number=round_no):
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

    logger.info(
        "round source provenance",
        extra={
            "correlation_id": state["correlation_id"],
            "round": round_no,
            **_origin_counts(source for finding in findings for source in finding.sources),
        },
    )

    if tracing.is_active():
        counts = Counter(finding.status for finding in findings)
        tracing.set_attributes(
            {f"golem.round.findings.{status.value}": counts[status] for status in FindingStatus}
        )
    census = _finding_census(findings)
    summary = f"Round {round_no} complete: {len(findings)} finding(s)"
    summary = f"{summary}, {census}." if census else f"{summary}."
    await emitter.emit("synthesizing", summary)
    return {"findings": findings, "round": round_no}


def _trace_assess_stop(
    stop_reason: str, *, guard: str | None = None, decision: str | None = None
) -> None:
    """Record a limit stop on the ``research.assess`` span. No-op when untraced.

    Args:
        stop_reason: The stop reason stored in state.
        guard: Which hard guard fired, when one did.
        decision: The decision value, when the stop came from the assess call
            itself failing instead of a guard.
    """
    tracing.set_attributes(
        {
            "golem.assess.guard": guard,
            "golem.decision": decision,
            "golem.stopped_on_limit": True,
            "golem.stop_reason": stop_reason,
        }
    )


async def assess(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
    supervisor_vision: bool = False,
    view_image: bool = False,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Decide whether to run another round or synthesize, behind hard guards.

    The hard guards run first and give the model no vote past the bounds: the
    round cap, the wall-clock deadline, less than ``_DISPATCH_FLOOR_SECONDS`` of
    wall clock left, and the supervisor budget each route straight to synthesize
    and set ``stopped_on_limit``, which drives the continuation offer at
    synthesis. A contained transport/admission failure of the assess call does
    the same. Otherwise the supervisor weighs the findings and either continues
    with a new capped plan or finishes. A model-chosen finish (FinishResearch)
    and an assess reply still unparseable after its repair both finish without
    setting the flag (bias to done).

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        limits: The research topology's nested limits.
        emitter: The supervisor status emitter.
        supervisor_vision: Whether the supervisor backend can see the images the
            user attached.
        view_image: Whether workers are offered ``view_image``.

    Returns:
        A partial state update setting ``plan`` (and ``stopped_on_limit`` /
        ``budget_usage`` as applicable).
    """
    # Read once on entry, ahead of the round-cap guard, so the span carries the
    # numbers behind the time guards whichever guard fires (or none). Nothing
    # awaits between here and the time guards unless the round cap returns.
    remaining = state["deadline"] - asyncio.get_running_loop().time()
    tracing.set_attributes(
        {
            "golem.assess.seconds_remaining": remaining,
            "golem.assess.dispatch_floor_seconds": _DISPATCH_FLOOR_SECONDS,
        }
    )
    if state["round"] >= limits.max_rounds:
        await emitter.emit("synthesizing", f"Round cap ({limits.max_rounds}) reached.")
        _trace_assess_stop(_STOP_ROUND_CAP, guard="round_cap")
        return {"plan": None, "stopped_on_limit": True, "stop_reason": _STOP_ROUND_CAP}
    if remaining <= 0:
        await emitter.emit("synthesizing", "Wall-clock deadline reached; synthesizing.")
        _trace_assess_stop(_STOP_DEADLINE, guard="deadline")
        return {"plan": None, "stopped_on_limit": True, "stop_reason": _STOP_DEADLINE}
    if remaining < _DISPATCH_FLOOR_SECONDS:
        # Too little wall clock left to finish another round; do not dispatch
        # workers that would deadline-stop mid-flight and waste calls.
        await emitter.emit(
            "synthesizing",
            f"Under {int(_DISPATCH_FLOOR_SECONDS)}s of wall clock remaining; "
            "synthesizing instead of another round.",
        )
        _trace_assess_stop(_STOP_LOW_CLOCK, guard="dispatch_floor")
        return {"plan": None, "stopped_on_limit": True, "stop_reason": _STOP_LOW_CLOCK}
    if _supervisor_budget_spent(state["budget_usage"], limits.supervisor):
        await emitter.emit("synthesizing", "Supervisor budget spent; synthesizing.")
        _trace_assess_stop(_STOP_BUDGET, guard="supervisor_budget")
        return {"plan": None, "stopped_on_limit": True, "stop_reason": _STOP_BUDGET}

    await emitter.emit("thinking", "Assessing the findings gathered so far.")
    messages = assess_messages(
        research_query(state["messages"]).text,
        state["findings"],
        state["golem_md"],
        max_workers=limits.max_workers,
        query_context=state["query_context"],
        date_line=state["date_line"],
        pictures=_pictures_in_use(state),
        vision=supervisor_vision,
        view_image=view_image,
    )
    try:
        decision, calls, tokens = await _run_with_heartbeat(
            _decide(
                _ASSESS_DECISION.validate_json,
                messages,
                admission=admission,
                deadline=state["deadline"],
                max_tokens=limits.decision.max_tokens,
                repair_max_tokens=_SUPERVISOR_REPAIR_MAX_TOKENS,
                thinking_budget_tokens=limits.decision.thinking_budget_tokens,
            ),
            emitter,
            event_type="thinking",
            summary="Assessing findings",
        )
    except _SUPERVISOR_STEP_FAILURES as exc:
        # Contain a transport/admission failure: route to synthesize with the
        # limit flag set. An assess failure costs one planning round, never the
        # run; the flag drives the continuation offer.
        _log_step_degraded("assess", exc, state["round"])
        _trace_assess_stop(_STOP_STEP_FAILURE, decision="transport_failure")
        return {"plan": None, "stopped_on_limit": True, "stop_reason": _STOP_STEP_FAILURE}
    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)

    if isinstance(decision, ContinueResearch):
        subtasks = _cap_subtasks(decision.subtasks, limits.max_workers)
        await emitter.emit("delegating", f"Continuing research with {len(subtasks)} subtask(s).")
        tracing.set_attributes({"golem.decision": "continue", "golem.stopped_on_limit": False})
        previous = state["plan"]
        plan = ResearchPlan(
            plan=decision.plan,
            background=_plan_background(
                decision.background, previous=previous.background if previous else ""
            ),
            subtasks=subtasks,
        )
        return {"plan": plan, "budget_usage": usage}

    # FinishResearch, or an unparseable decision (after the one repair): bias to
    # done. An unparseable decision is treated as a clean finish, not a hard-limit
    # stop, so it does not set stopped_on_limit: the run completed its rounds and a
    # garbled assess reply is not a reason to offer continuation.
    await emitter.emit("synthesizing", "Findings are sufficient; synthesizing.")
    tracing.set_attributes(
        {
            "golem.decision": "unparseable" if decision is None else "done",
            "golem.stopped_on_limit": False,
        }
    )
    return {"plan": None, "budget_usage": usage}


async def _write_interim_report(
    state: ResearchState, *, admission: AdmissionRouter, emitter: StatusEmitter
) -> str | None:
    """Have the worker model write the interim report and send it.

    Emits the report itself, as soon as it is written, so it can reach the user
    while assess is still running. The call is not charged to the supervisor
    budget.

    Args:
        state: The state after the first round.
        admission: The admission router; the call is placed as ``worker``.
        emitter: The supervisor status emitter.

    Returns:
        ``None`` when a report was sent, otherwise why there is none.
    """
    messages = interim_messages(
        research_query(state["messages"]).text,
        state["findings"],
        query_context=state["query_context"],
        date_line=state["date_line"],
    )
    with tracing.labels(phase="interim"):
        reply, _usage = await admission.chat(
            "worker", messages, deadline=state["deadline"], max_tokens=_INTERIM_MAX_TOKENS
        )
    if _finish_reason(reply) == "length":
        return "truncated"
    text = clean_interim_text(_message_text(reply))
    if not text:
        return "empty"
    await emitter.emit("interim_report", text)
    return None


async def _finish_interim_report(task: asyncio.Task[str | None], emitter: StatusEmitter) -> None:
    """Wait a limited time for the interim report and log when there is none.

    Never raises for a failed report: the task's exception, whatever it is, is
    read and logged, because the interim report must not change the run.

    Args:
        task: The running :func:`_write_interim_report` task.
        emitter: The supervisor status emitter, for the heartbeat.
    """
    if not task.done():
        await _run_with_heartbeat(
            asyncio.wait({task}, timeout=_INTERIM_WAIT_SECONDS),
            emitter,
            event_type="thinking",
            summary="Finishing the interim report",
        )
    error: BaseException | None = None
    reason: str | None
    if not task.done():
        reason = "timeout"
    elif task.cancelled():
        reason = "cancelled"
    elif (error := task.exception()) is not None:
        reason = type(error).__name__
    else:
        reason = task.result()
    if reason is not None:
        logger.info("no interim report", extra={"reason": reason}, exc_info=error)


async def assess_with_interim_report(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
    supervisor_vision: bool = False,
    view_image: bool = False,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Run :func:`assess` and, after the first round, the interim report beside it.

    The worker model normally finishes well before the supervisor, so the report
    adds no waiting. When it does not, the run waits for it at most
    :data:`_INTERIM_WAIT_SECONDS` after assess and then drops it.

    Args:
        state: The current research state.
        admission: The admission router for both calls.
        limits: The research topology's nested limits.
        emitter: The supervisor status emitter.
        supervisor_vision: Whether the supervisor backend can see the images the
            user attached.
        view_image: Whether workers are offered ``view_image``.

    Returns:
        The partial state update from :func:`assess`, unchanged.
    """
    wanted = (
        state["interim_requested"]
        and state["round"] == 1
        and any(finding.status not in CONTENTLESS_STATUSES for finding in state["findings"])
    )
    assessing = assess(
        state,
        admission=admission,
        limits=limits,
        emitter=emitter,
        supervisor_vision=supervisor_vision,
        view_image=view_image,
    )
    if not wanted:
        return await assessing
    task = asyncio.create_task(_write_interim_report(state, admission=admission, emitter=emitter))
    try:
        update = await assessing
        await _finish_interim_report(task, emitter)
        return update
    finally:
        task.cancel()  # no effect on a finished task


async def _run_with_heartbeat[T](
    coro: Coroutine[Any, Any, T],
    emitter: StatusEmitter,
    *,
    event_type: str,
    summary: str,
) -> T:
    """Await ``coro``, emitting a throttled status heartbeat while it runs.

    The supervisor calls stream internally (the admission layer streams every
    supervisor-role call under a stall timeout), so a multi-minute generation
    would otherwise leave the SSE stream silent. While awaiting the call, re-emit
    ``summary`` at most every :data:`_SYNTHESIS_HEARTBEAT_SECONDS`. (This is a
    timer while awaiting the streaming call, rather than a per-delta callback
    threaded through the client; the observable behavior, a heartbeat at least
    every interval during a long generation, is the same and stays in the graph
    layer. Repeated identical beats are collapsed to SSE keepalives downstream.)

    Args:
        coro: The awaitable to run to completion (a supervisor call).
        emitter: The supervisor status emitter for the heartbeat.
        event_type: The status event type for the heartbeat.
        summary: The heartbeat text, re-emitted on each throttle tick.

    Returns:
        The result of ``coro``.
    """
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            done, _pending = await asyncio.wait({task}, timeout=_SYNTHESIS_HEARTBEAT_SECONDS)
            if not done:
                await emitter.emit(event_type, summary)
        return await task
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _synthesis_call_with_heartbeat(
    admission: AdmissionRouter,
    emitter: StatusEmitter,
    messages: list[BaseMessage],
    *,
    temperature: float = 0.7,
    settings: SynthesisSettings,
) -> tuple[AIMessage, TokenUsage]:
    """Run one deadline-exempt synthesis call, emitting a throttled heartbeat.

    Deadline-exempt (``deadline=None``), capped by ``settings.max_tokens``, and
    carrying the synthesis thinking budget when one is configured.

    Args:
        admission: The admission router; the call is placed as ``supervisor``.
        emitter: The supervisor status emitter for the heartbeat.
        messages: The synthesis (or repair) messages.
        temperature: Sampling temperature.
        settings: The synthesis caps.

    Returns:
        The ``(AIMessage, TokenUsage)`` from the call.
    """
    return await _run_with_heartbeat(
        admission.chat(
            "supervisor",
            messages,
            deadline=None,
            temperature=temperature,
            max_tokens=settings.max_tokens,
            thinking_budget=_thinking_budget(
                settings.thinking_budget_tokens, _SYNTHESIS_THINKING_CLOSE
            ),
        ),
        emitter,
        event_type="synthesizing",
        summary="Writing the research report.",
    )


def _finish_reason(message: AIMessage) -> str | None:
    """Return the backend's finish reason for a reply, or ``None`` when absent."""
    reason = message.response_metadata.get("finish_reason")
    return reason if isinstance(reason, str) else None


def _reply_token_fields(usage: TokenUsage, settings: SynthesisSettings) -> dict[str, int]:
    """Build the token-count log fields for an empty or truncated synthesis reply."""
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "max_tokens": settings.max_tokens,
    }


@dataclass(frozen=True)
class _SynthesisResult:
    """What the synthesis attempts produced.

    Args:
        message: The reply to build the report from, or ``None`` when no
            attempt produced report text (the modelless fallback).
        outcome: The reply's classification: ``TRUNCATED`` or ``COMPLETE``;
            ``EMPTY`` when ``message`` is ``None``.
        usage: The token usage of ``message``'s own call, or ``None`` when
            ``message`` is ``None``.
        attempts: Synthesis calls attempted (1 or 2).
        replies: Of those, the calls that returned a reply, empty ones included.
        tokens: Token usage summed over the calls that returned a reply, since
            the backend served them.
    """

    message: AIMessage | None
    outcome: SynthesisOutcome
    usage: TokenUsage | None
    attempts: int
    replies: int
    tokens: int


async def _synthesize_with_retry(
    admission: AdmissionRouter,
    emitter: StatusEmitter,
    messages: list[BaseMessage],
    settings: SynthesisSettings,
) -> _SynthesisResult:
    """Run the synthesis call with one retry and classify what came back.

    Each attempt is a fresh deadline-exempt streaming call with a heartbeat. An
    attempt fails when the call raises (any admission/client failure, a stall
    included, since :class:`LLMStallError` is an :class:`LLMClientError`) or
    when the reply has no report text (thinking used the whole completion cap).
    Either kind of failure is contained and uses the one retry; after two
    failures the result carries no message, signaling the modelless fallback,
    so the node never raises.

    Args:
        admission: The admission router.
        emitter: The supervisor status emitter.
        messages: The synthesis messages.
        settings: The synthesis caps.

    Returns:
        The first reply with report text and its classification, or a result
        with no message when both attempts failed.
    """
    tokens = 0
    replies = 0
    last_failure = "none"
    for attempt in (1, 2):
        try:
            # The label must be active when the heartbeat creates the call's
            # task, so it wraps this outermost await.
            with tracing.labels(phase="synthesis"):
                ai_message, usage = await _synthesis_call_with_heartbeat(
                    admission, emitter, messages, settings=settings
                )
        except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
            last_failure = type(exc).__name__
            logger.warning(
                "synthesis call failed",
                extra={"attempt": attempt, "error_type": last_failure},
            )
            continue
        tokens += usage.total_tokens
        replies += 1
        finish_reason = _finish_reason(ai_message)
        outcome = classify_synthesis_reply(_message_text(ai_message), finish_reason)
        if outcome is SynthesisOutcome.EMPTY:
            # The backend answered but wrote no report: with one cap covering
            # thinking plus report, thinking can use all of it.
            last_failure = "empty_reply"
            logger.warning(
                "synthesis reply was empty",
                extra={
                    "attempt": attempt,
                    "finish_reason": finish_reason,
                    **_reply_token_fields(usage, settings),
                },
            )
            continue
        return _SynthesisResult(
            message=ai_message,
            outcome=outcome,
            usage=usage,
            attempts=attempt,
            replies=replies,
            tokens=tokens,
        )
    logger.error(
        "synthesis produced no report after retry; rendering a modelless report",
        extra={"last_failure": last_failure},
    )
    return _SynthesisResult(
        message=None,
        outcome=SynthesisOutcome.EMPTY,
        usage=None,
        attempts=2,
        replies=replies,
        tokens=tokens,
    )


def _build_modelless_report(findings: list[Finding], numbered: list[NumberedSource]) -> str:
    """Build a terminal report from the findings alone, without calling the model.

    Used when both synthesis attempts failed, whether the call failed or the
    reply had no report text. Compiles each finding's content under its subtask
    heading, with the worker's source numbers replaced by the report's, surfaces
    open gaps and empty/errored subtasks, and lists every gathered source, cited
    or not, and the pictures looked at, via the same helpers as normal synthesis.
    Leads with an honest degradation preamble and always appends the continuation
    offer, since a modelless degradation is itself a reason to continue. The
    findings carry real content, so this is a genuinely useful document rather
    than a stub.

    Args:
        findings: The findings accumulated across the run.
        numbered: The numbered, deduped citable source set.

    Returns:
        The complete modelless report text.
    """
    parts: list[str] = [_SYNTHESIS_DEGRADED_PREAMBLE]
    for finding in findings:
        heading = f"## {finding.subtask}"
        if finding.content:
            content = apply_source_numbers(finding.content, finding, numbered)
            parts.append(f"{heading}\n\n{content}")
        else:
            parts.append(
                f"{heading}\n\n(No usable content was gathered for this subtask: "
                f"{finding.status.value}.)"
            )
        if finding.uncovered:
            gaps = apply_source_numbers("; ".join(finding.uncovered), finding, numbered)
            parts.append(f"Open gaps: {gaps}")
    parts += filter(None, (render_sources_section(numbered), render_pictures_section(findings)))
    # The footer names the same cause as the preamble, not whatever limit may
    # also have been in play.
    return "\n\n".join(parts) + f"\n\n{_continuation_offer(_STOP_SYNTHESIS_FAILED)}"


async def synthesize(
    state: ResearchState,
    *,
    admission: AdmissionRouter,
    limits: ResearchLimits,
    emitter: StatusEmitter,
    supervisor_vision: bool = False,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Write the cited report from the findings and return it as the answer.

    Builds the numbered, deduped citable set from all findings' sources and
    instructs inline ``[n]`` citation only from it. The synthesis call is
    deadline-exempt and streams with a heartbeat, and it is bounded by a failure
    ladder: an attempt that raises (a stall included) or returns no report text
    is retried once, and after a second failure the node degrades to a modelless
    report built directly from the findings. Synthesize never raises out of the
    node.

    ``[Gaps]`` markers are removed from the report and from a repaired one. A
    complete report goes through the integrity guard: an unresolved ``[n]``
    gets one repair retry (itself contained, and discarded if its reply is empty,
    cut off or much shorter than the report), and any marker still dangling is
    stripped so the report never ships a citation that points nowhere. A
    report cut at the token cap is not repaired: it is trimmed to its last
    complete sentence or list item, its unresolved markers are stripped, and a
    code-written notice is put above it.

    The used/referenced split is then computed from the report text and the
    sources section is appended, followed by the pictures the workers looked at.
    A note above the report names the pages the user asked for that nobody could
    open. Code writes both, whatever the model wrote, on every report. On a
    hard-limit stop the deterministic continuation offer is appended last, except
    on a truncated report: a continued run would restart from the cut report,
    because the findings are not kept across runs.

    Args:
        state: The current research state.
        admission: The admission router for the supervisor call.
        limits: The research topology's nested limits; ``limits.synthesis``
            carries the call caps.
        emitter: The supervisor status emitter.
        supervisor_vision: Whether the supervisor backend can see the images the
            user attached.

    Returns:
        A partial state update setting ``report``, ``report_outcome``, the
        final ``messages``, and ``budget_usage``.
    """
    await emitter.emit("synthesizing", "Writing the research report.")
    settings = limits.synthesis
    asked = research_query(state["messages"])
    findings = state["findings"]
    numbered = build_numbered_sources(findings)
    valid = {ns.number for ns in numbered}
    unopened = named_but_unopened(asked.user_text, findings)
    unopened_note = render_unopened_note(unopened)
    tracing.set_attributes({"golem.report.named_unopened": len(unopened)})
    logger.info(
        "citable source provenance",
        extra={
            "correlation_id": state["correlation_id"],
            **_origin_counts(ns.source for ns in numbered),
        },
    )

    messages = synthesize_messages(
        asked.text,
        findings,
        numbered,
        state["golem_md"],
        query_context=state["query_context"],
        date_line=state["date_line"],
        pictures=_pictures_in_use(state),
        vision=supervisor_vision,
    )
    result = await _synthesize_with_retry(admission, emitter, messages, settings)
    report_outcome: ReportOutcome
    if result.message is None:
        # Both attempts failed: degrade to a modelless terminal report. Only an
        # attempt that returned an (empty) reply spent supervisor budget; a
        # call that raised reported no usage.
        report_outcome = "modelless"
        report = _build_modelless_report(findings, numbered)
        if unopened_note:
            report = f"{unopened_note}\n\n{report}"
        cited = {
            number
            for finding in findings
            for number in cited_numbers(apply_source_numbers(finding.content, finding, numbered))
        }
        tracing.set_attributes(
            {
                "golem.synthesis.modelless": True,
                "golem.synthesis.outcome": report_outcome,
                "golem.synthesis.attempts": result.attempts,
                "golem.citations.numbered": len(numbered),
                "golem.citations.cited": len(cited),
                "golem.citations.repaired": False,
                "golem.citations.stripped": 0,
                # The modelless report always ends with the offer.
                "golem.continuation_offered": True,
                SpanAttributes.OUTPUT_VALUE: report,
            }
        )
        return {
            "report": report,
            "report_outcome": report_outcome,
            "messages": [AIMessage(content=report)],
            "budget_usage": _add_supervisor_usage(
                state["budget_usage"], result.replies, result.tokens
            ),
        }

    report = strip_gaps_markers(_message_text(result.message))
    # Replies the backend served, not attempts: a call that raised reported no
    # usage and is not charged to the supervisor budget.
    calls = result.replies
    tokens = result.tokens
    truncated = result.outcome is SynthesisOutcome.TRUNCATED
    report_outcome = "truncated" if truncated else "complete"

    repaired = False
    stripped = 0
    if truncated:
        logger.warning(
            "synthesis report was truncated",
            extra={
                "finish_reason": _finish_reason(result.message),
                "attempt": result.attempts,
                "report_chars": len(report),
                **_reply_token_fields(result.usage or TokenUsage(), settings),
            },
        )
        # No repair call for a cut report: a rewrite under the same cap would
        # likely be cut again. Trim to a clean end and strip directly.
        report = trim_truncated_report(report)
        stripped = len(find_invalid_citations(report, valid))
        if stripped:
            report = strip_invalid_citations(report, valid)
    else:
        # Integrity guard: one repair retry on an unresolved citation, then strip
        # any marker that still dangles so the report never ships a dead
        # citation. The repair call is itself contained: a failure there, or an
        # unusable reply, degrades to stripping, not a raise.
        invalid = find_invalid_citations(report, valid)
        if invalid:
            logger.warning(
                "synthesis emitted unresolved citations; one repair retry",
                extra={"invalid": sorted(invalid)},
            )
            repair_messages = synthesize_repair_messages(messages, report, invalid, valid)
            try:
                with tracing.labels(phase="citation_repair"):
                    repair_message, repair_usage = await _synthesis_call_with_heartbeat(
                        admission,
                        emitter,
                        repair_messages,
                        temperature=0.0,
                        settings=settings,
                    )
            except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
                logger.warning(
                    "citation repair call failed; stripping dangling markers instead",
                    extra={"error_type": type(exc).__name__},
                )
            else:
                calls += 1
                tokens += repair_usage.total_tokens
                repair_text = strip_gaps_markers(_message_text(repair_message))
                repair_finish = _finish_reason(repair_message)
                repair_outcome = classify_synthesis_reply(repair_text, repair_finish)
                original_chars = length_without_citations(report)
                repair_chars = length_without_citations(repair_text)
                if (
                    repair_outcome is SynthesisOutcome.COMPLETE
                    and repair_chars >= _REPAIR_MIN_LENGTH_RATIO * original_chars
                ):
                    repaired = True
                    report = repair_text
                else:
                    # An empty, cut or much shorter rewrite is worse than the
                    # report it was meant to fix: keep the original and strip
                    # its markers.
                    logger.warning(
                        "citation repair reply unusable; keeping the original report",
                        extra={
                            "repair_outcome": repair_outcome.value,
                            "original_chars": original_chars,
                            "repair_chars": repair_chars,
                            "finish_reason": repair_finish,
                            **_reply_token_fields(repair_usage, settings),
                        },
                    )
            still_invalid = find_invalid_citations(report, valid)
            if still_invalid:
                logger.warning(
                    "citations still unresolved after repair; stripping dangling markers"
                )
                stripped = len(still_invalid)
                report = strip_invalid_citations(report, valid)

    # Only the cited half is rendered: a gathered-but-uncited page backed no
    # claim. When nothing survived as a citation (the model cited none, or the
    # integrity guard stripped the last marker), the body is in the same state as
    # a modelless report, so fall back to listing everything rather than shipping
    # a report with no sources at all. Everything in the numbered set has already
    # survived rejection, so that fallback is real pages, not error pages.
    used, _uncited = split_used_referenced(report, numbered)
    sources_section = render_sources_section(used or numbered)
    if truncated:
        report = f"{TRUNCATION_NOTICE}\n\n{report}"
    pictures_section = render_pictures_section(findings)
    report = "\n\n".join(filter(None, (unopened_note, report, sources_section, pictures_section)))
    # No offer on a truncated report: the findings are not kept across runs, so
    # a continuation would plan from the cut report instead of the research.
    offer_continuation = bool(state["stopped_on_limit"]) and not truncated
    if offer_continuation:
        reason = state.get("stop_reason") or _STOP_ROUND_CAP
        report = f"{report}\n\n{_continuation_offer(reason)}"

    tracing.set_attributes(
        {
            "golem.synthesis.modelless": False,
            "golem.synthesis.outcome": report_outcome,
            "golem.synthesis.attempts": result.attempts,
            "golem.citations.numbered": len(numbered),
            "golem.citations.cited": len(used),
            "golem.citations.repaired": repaired,
            "golem.citations.stripped": stripped,
            "golem.continuation_offered": offer_continuation,
            SpanAttributes.OUTPUT_VALUE: report,
        }
    )
    usage = _add_supervisor_usage(state["budget_usage"], calls, tokens)
    return {
        "report": report,
        "report_outcome": report_outcome,
        "messages": [AIMessage(content=report)],
        "budget_usage": usage,
    }


async def finalize_direct(
    state: ResearchState,
    *,
    emitter: StatusEmitter,
) -> dict[str, Any]:  # noqa: ANN401 -- LangGraph partial-state update
    """Return the text decompose stored in ``report`` as the final message."""
    await emitter.emit("speaking", "Returning the direct answer.")
    tracing.set_attributes({SpanAttributes.OUTPUT_VALUE: state["report"] or ""})
    return {"messages": [AIMessage(content=state["report"] or "")]}


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------


def route_after_decompose(state: ResearchState) -> str:
    """Route to ``answer`` (finalize_direct) on a direct/degraded decompose, else ``plan``.

    Keys on the explicit ``direct`` signal first, then falls back to ``plan is
    None`` (belt and suspenders, in that order). Routing to the answer whenever
    ``direct`` is set holds even if a non-None ``plan`` is present in the state,
    so a degrade can never fall through into a research round.
    """
    if state.get("direct") or state["plan"] is None:
        return "answer"
    return "plan"


def route_after_assess(state: ResearchState) -> str:
    """Route to ``continue`` (run_round) when assess set a new plan, else ``done``."""
    return "continue" if state["plan"] is not None else "done"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def research_recursion_limit(limits: ResearchLimits) -> int:
    """Return a LangGraph recursion limit that fits ``max_rounds`` rounds.

    The longest path is decompose, then ``max_rounds`` of run_round plus assess,
    then synthesize; the limit is that path plus headroom. It sits far below
    LangGraph's own default (10007 in the locked version), so it also bounds a
    runaway loop. Workers set their own limit (see ``run_worker``).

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
    *,
    worker_context_tokens: int | None = None,
    supervisor_vision: bool = False,
    worker_vision: bool = False,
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
        worker_context_tokens: The smallest context window among the worker
            backends, for the workers' wrap-up reminder, or ``None``.
        supervisor_vision: Whether the supervisor backend can see images. If not,
            it is told that the user attached some.
        worker_vision: Whether at least one configured worker backend can. Only
            then are workers offered ``view_image``.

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
    worker = build_research_worker(
        registry,
        admission,
        config,
        worker_context_tokens=worker_context_tokens,
        worker_vision=worker_vision,
    )
    view_image = offers_view_image(registry, vision=worker_vision, tags={RESEARCH_TAG})

    async def decompose_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        with tracing.span("research.decompose", kind=tracing.CHAIN):
            return await decompose(
                state,
                admission=admission,
                limits=limits,
                emitter=emitter,
                supervisor_vision=supervisor_vision,
                view_image=view_image,
            )

    async def run_round_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        with tracing.span("research.run_round", kind=tracing.CHAIN):
            return await run_round(
                state,
                worker=worker,
                admission=admission,
                writer=writer,
                limits=limits,
                view_image=view_image,
            )

    async def assess_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        with tracing.span("research.assess", kind=tracing.CHAIN):
            return await assess_with_interim_report(
                state,
                admission=admission,
                limits=limits,
                emitter=emitter,
                supervisor_vision=supervisor_vision,
                view_image=view_image,
            )

    async def synthesize_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        with tracing.span("research.synthesize", kind=tracing.CHAIN):
            return await synthesize(
                state,
                admission=admission,
                limits=limits,
                emitter=emitter,
                supervisor_vision=supervisor_vision,
            )

    async def finalize_direct_node(state: ResearchState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _supervisor_emitter(writer, state["correlation_id"])
        with tracing.span("research.finalize_direct", kind=tracing.CHAIN):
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
