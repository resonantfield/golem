"""The research worker: an isolated ReAct subgraph and its Finding assembly.

A worker investigates one :class:`~golem.agent.research.models.SubtaskSpec` in
isolation. It reuses the M1 ``execute_tools`` node but swaps the model node for
one that routes through the :class:`~golem.llm.admission.AdmissionRouter` as a
``worker`` role, replaces ``should_continue`` with its own budget-, deadline- and
headroom-aware routers, filters tools to the ``research`` tag, and is compiled
with no checkpointer so it nests cleanly under the research graph.

The graph is built once via :func:`build_research_worker` and reused across
rounds; the per-run wall-clock deadline and the worker's display label ride the
invocation ``RunnableConfig`` rather than build-time closures.
:func:`run_worker` drives one worker end to end and assembles a
:class:`~golem.agent.research.models.Finding`, never propagating a single
worker's failure.
"""

import asyncio
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.managed import RemainingSteps
from langgraph.types import StreamWriter
from pydantic import ValidationError

from golem import tracing
from golem.agent.nodes import TOOL_IMAGE_MARKER, execute_tools, offered_tool_schemas
from golem.agent.prompts import (
    FINALIZE_DRAFT_GUIDANCE,
    FINALIZE_SYSTEM_PROMPT,
    assemble_system_prompt,
)
from golem.agent.research.citations import count_source_refs
from golem.agent.research.models import (
    AttemptedAddress,
    DraftState,
    Finding,
    FindingStatus,
    Source,
    SubtaskSpec,
    WorkerResult,
)
from golem.agent.research.pictures import describe_names
from golem.agent.state import AgentState, BudgetUsage
from golem.config import FinalizeSettings, ResearchLimits, TopologyConfig, TopologyLimits
from golem.exceptions import (
    BackendsExhaustedError,
    ConfigurationError,
    DeadlineExceededError,
    LLMClientError,
)
from golem.llm.admission import AdmissionRouter
from golem.llm.models import TokenUsage, ToolSchema
from golem.status import StatusEmitter, StreamingStatusEmitter
from golem.tools.provenance import AttemptKind, activate, attempted, deactivate
from golem.tools.registry import ToolRegistry
from golem.tracing import SpanAttributes

logger = logging.getLogger(__name__)

RESEARCH_TAG = "research"

# Static worker instructions. run_worker prepends golem.md to it per invocation
# as the project context, in full (so keep golem.md short: it rides into every
# worker); this string carries only the role, the tools, and the WorkerResult
# contract.
WORKER_SYSTEM_PROMPT = (
    "You are a Golem research worker. You investigate one focused subtask and "
    "report what you found, grounded in pages you actually read.\n\n"
    "You have these tools:\n"
    "- web_search: find candidate sources (titles, URLs, snippets). This is "
    "discovery only; a search hit is not a citable source. Set category to "
    '"science" to find scholarly papers by topic, title or author. Take authors, '
    "year and journal from these results rather than from memory.\n"
    "- fetch_webpage: read a specific page in full as markdown. A page you "
    "successfully read becomes a source; a fetch that comes back missing or "
    "blocked produces nothing, so fetching is not itself how sources are made.\n"
    "- calculator: evaluate an arithmetic expression. Use it for every sum, "
    "percentage, difference or unit conversion you report.\n\n"
    "Each page you read has a source number, such as S3. In your answer, put it "
    "in brackets after every claim that page supports, like [S3], or [S1][S3] for "
    "two pages. Use only numbers of pages you read. Do not write page addresses in "
    "the answer.\n\n"
    "Never guess a URL. Fetch only addresses that appeared in a search result, in "
    "a page you already read, or in the request itself. Source hints name the "
    "kind of site worth looking for; they are not permission to invent an address "
    "on that domain. If search is unavailable, say so in `uncovered` rather than "
    "guessing addresses.\n\n"
    "Do not retry variants. If a URL comes back not-found, do not try other "
    "spellings, extensions, or paths for the same document: search for it, or "
    "move on.\n\n"
    "Work the subtask: search for the most relevant pages, read them with "
    "fetch_webpage, and base your answer on what you read. Conclude and report "
    "as soon as you can usefully address the subtask, or when further searching "
    "yields diminishing returns. A focused answer built on a few well-read "
    "sources beats exhaustive coverage. When you have that, stop, even if a "
    "small gap remains. Do not pad the "
    "answer with unverified claims.\n\n"
    "Your tool and token budget is limited. You may get one reminder when it "
    "is nearly spent. Favor concluding over marginal additional searches.\n\n"
    "When you are done, send ONE final message with NO tool call: a single JSON "
    "object matching this schema and nothing else.\n\n"
    '{"content": "<your findings, with [S#] after each claim>", "uncovered": []}\n\n'
    "- content: your answer to the subtask, grounded in the pages you read.\n"
    "- uncovered: facts the subtask asked for that you tried to find and could "
    "not. Name the missing fact, not the page that failed to load, for example "
    '["sold prices, only asking prices were found"]. If you found the fact '
    "elsewhere, there is no gap. Default to an empty list. Do not invent gaps. A "
    "book, article or page you could not open is not a gap. If a fact is missing "
    "because of it, name the fact.\n\n"
    "Emit that JSON object as your final answer, once, with no surrounding prose "
    "and no tool call."
)

# Added below the calculator line when the worker is offered the tool.
_VIEW_IMAGE_LINE = (
    "- view_image: look at one picture listed on a page you read. Use it when a "
    "chart, diagram, label or photo holds information the text does not. Say in your "
    "answer what you saw and cite the page it came from. Give exact values only when "
    "they are printed in the image; otherwise call them estimates. If you could not "
    "open the picture you were asked about, say so in the first sentence of your answer. "
    "Do not describe how it looks from data, code or other pages. You may describe an "
    "older version you did see, if you say how old it is."
)

# Ends that line when the user attached pictures the worker can open.
_ATTACHED_PICTURES_NOTE = (
    " The user attached {n} picture(s), named {names}. Open one by its name when your "
    "subtask needs a look at it. In your answer, call it the attached picture and give it no "
    "source number."
)

# A paragraph of its own after the tools, in the same case. A worker's searches go to
# an outside service.
_PRIVATE_DETAILS_NOTE = (
    "Do not put private details from an attached picture, such as account numbers, addresses "
    "or names of private people, into a search or a web address unless your subtask asks for it."
)


def worker_system_prompt(*, view_image: bool, pictures: Sequence[str] = ()) -> str:
    """Return the worker instructions for a run.

    Args:
        view_image: Whether the worker is offered ``view_image``.
        pictures: The names of the attached pictures the worker can open.

    Returns:
        :data:`WORKER_SYSTEM_PROMPT`, with the tool's line below the calculator's
        when it is offered. If there are attached pictures, the line names them and a
        paragraph about private details follows.
    """
    if not view_image:
        return WORKER_SYSTEM_PROMPT
    line = _VIEW_IMAGE_LINE
    if pictures:
        line += _ATTACHED_PICTURES_NOTE.format(n=len(pictures), names=describe_names(pictures))
        line += f"\n\n{_PRIVATE_DETAILS_NOTE}"
    tools, rest = WORKER_SYSTEM_PROMPT.split("\n\nEach page you read has", 1)
    return f"{tools}\n{line}\n\nEach page you read has{rest}"


# Fallback worker call budget used to size a worker's recursion_limit when the
# caller does not pass its own. Mirrors the shipped research worker role budget
# (golem.yaml); callers that hold the live budget should pass worker_max_llm_calls.
_DEFAULT_WORKER_MAX_LLM_CALLS = 12

# Recursion headroom at which the loop routes to termination so the finalize
# phase (a plain awaited call in run_worker, outside the graph's step budget) can
# always run before the recursion ceiling fires.
_REMAINING_STEPS_FLOOR = 2

# Transport attempts per finalize call: one retry on a transport/admission
# failure, then salvage from the transcript. Distinct from the thinking-off
# salvage retry, which is a second full finalize call on a classified failure.
# Call parameters (sampling, cap, floor, salvage switch) live in
# FinalizeSettings (golem.yaml research limits), not module constants.
_FINALIZE_ATTEMPTS = 2

# Point-of-need wrap-up nudge: appended to a loop call when exactly
# one LLM call of headroom remains, or token headroom drops below this floor or
# twice the previous call's tokens, whichever is larger, or the previous prompt
# filled more than _NUDGE_CONTEXT_SHARE of the context window (see _nudge_for).
# Delivered as a user-role message prefixed with _NUDGE_PREFIX, never a
# mid-conversation system message: vLLM's qwen3 chat template rejects a system
# message after the first position with HTTP 400 ("System message must be at the
# beginning"), which poisons the nudge-bearing call and every finalize replaying
# the transcript. The prefix also lets the finalize builder strip nudge turns
# regardless of their role.
_NUDGE_TOKEN_FLOOR = 12000
_NUDGE_CONTEXT_SHARE = 0.75
_NUDGE_PREFIX = "[budget reminder] "
_NUDGE_TEXT = "Budget nearly exhausted. Consolidate now: finish this turn without tool calls."

# Appended to a finding's uncovered list when the loop's terminal turn was cut
# by the per-turn token cap (DraftState.TRUNCATED): the supervisor sees the
# coverage gap as a code-authored fact, not something the model had to notice.
TRUNCATED_TURN_NOTE: Final = (
    "The research turn was cut off at the per-turn token limit; coverage may be incomplete."
)

# Loop-end labels for a terminal turn without tool calls, by its draft state.
# All three end the loop the same way; only the logged stop reason differs.
_TERMINAL_STOP_REASONS: Final[Mapping[DraftState, str]] = {
    DraftState.COMPLETE: "natural end",
    DraftState.TRUNCATED: "turn truncated",
    DraftState.ABSENT: "empty turn",
}

# Ends a tool result that the finalize trim had to shorten.
_SHORTENED_MARK = "\n\n[tool result shortened to fit]"

# What a picture takes from the finalize transcript's character budget. Only the newest
# ones are sent (BackendConfig.max_images_per_request, 4 by default).
_CHARS_PER_PICTURE = 20_000
_MAX_COUNTED_PICTURES = 4


class WorkerState(AgentState):
    """Worker graph state: the M1 :class:`AgentState` plus LangGraph's managed
    ``remaining_steps`` and a ``loop_error`` flag.

    The loop routers read ``remaining_steps`` to terminate before the recursion
    ceiling can fire, so the finalize phase always gets to run. ``loop_error`` is
    set by the agent node when it contains a loop-call failure, so the router can
    attribute the stop to ``loop_error`` in the loop-end telemetry rather than
    mislabelling it a natural end.
    """

    remaining_steps: RemainingSteps
    loop_error: bool


def _finalize_system_prompt(schema: dict[str, Any], draft_state: DraftState) -> str:  # noqa: ANN401
    """Build the finalize call's system instruction for one draft state.

    Args:
        schema: The WorkerResult JSON schema, embedded verbatim.
        draft_state: Selects the draft-guidance paragraph; chosen in code from
            the transcript, never by the model.

    Returns:
        The formatted system prompt.
    """
    return FINALIZE_SYSTEM_PROMPT.format(
        schema=json.dumps(schema), draft_guidance=FINALIZE_DRAFT_GUIDANCE[draft_state]
    )


type ParsePath = Literal["strict", "fenced", "brace", "prose"]
"""Which stage of the tolerant parser produced a WorkerResult.

``strict`` is a whole-text JSON parse, ``fenced`` a JSON code block, ``brace``
the first balanced object inside prose, and ``prose`` the fallback that wraps
any text (or empty text) as ``content`` because no stage parsed.
"""


class FinalizeOutcome(StrEnum):
    """Classification of one finalize attempt's result.

    There is no parse-failure outcome: the tolerant parser is total, so an
    unparseable body with text prose-wraps into ``content`` and reaches the
    classifier, which treats the ``prose`` parse path as a STUB.
    """

    OK = "ok"
    REASONING_ONLY = "reasoning_only"  # no usable content; model spent the budget thinking
    STUB = "stub"  # content parsed but is a stub


# A content tail that marks an answer cut off mid-structure: a colon or a
# bullet opener (a truncated production finding ended in a colon). Deliberately
# no digits-plus-period alternative: ordinary prose ends in a year or figure
# ("...in 2025.", "...at 4,500.") and must not classify as a stub.
STUB_TAIL = re.compile(r"(:|[-*•])\s*$")


def classify_finalize(
    result: WorkerResult,
    *,
    reasoning: str | None,
    finish_reason: str | None,
    floor: int,
    parse_path: ParsePath,
) -> FinalizeOutcome:
    """Classify one finalize attempt's parsed result. Pure, no I/O.

    Decision order, which is load-bearing because the parser reports ``prose``
    for empty text as well as for unparseable text:

    1. Empty (whitespace-only) content is REASONING_ONLY: the attempt produced
       no answer text at all, whatever the mechanism (``reasoning`` and
       ``finish_reason`` name the observed one, the model spending its budget
       thinking or a length stop, and ride the finalize-attempt log either way).
    2. A ``prose`` parse path is a STUB: the model did not follow the schema,
       however long or clean the text (run 10 produced tool-call markup through
       this path), so the salvage retry gets its turn.
    3. Non-empty content below ``floor`` characters, or ending in a
       :data:`STUB_TAIL` (a colon or a bullet opener), is a STUB: the failure
       shape where a model under a JSON grammar closed the content string at
       the first illegal raw newline.
    4. Otherwise OK.

    Args:
        result: The attempt's parsed result (never ``None``; the parser is total).
        reasoning: The attempt's reasoning text, if any.
        finish_reason: The attempt's finish reason, if reported.
        floor: ``FinalizeSettings.content_floor_chars``.
        parse_path: Which parser stage produced ``result``.

    Returns:
        The attempt's :class:`FinalizeOutcome`.
    """
    del reasoning, finish_reason  # for the record (logged by the caller), not the decision
    content = result.content.strip()
    if not content:
        return FinalizeOutcome.REASONING_ONLY
    if parse_path == "prose":
        return FinalizeOutcome.STUB
    if len(content) < floor or STUB_TAIL.search(content):
        return FinalizeOutcome.STUB
    return FinalizeOutcome.OK


def _frame_subtask(subtask: SubtaskSpec, background: str = "") -> str:
    """Render a subtask spec as the worker's opening human turn.

    Args:
        subtask: The subtask to investigate.
        background: The plan's background note, put first when not blank. It is
            the only context a worker gets beyond its subtask.

    Returns:
        A plain-text framing of the background, then the subtask's objective,
        scope, output format, and optional source hints.
    """
    parts: list[str] = []
    if background.strip():
        parts.append(
            "Background from the research lead (it may repeat claims from the user "
            f"that nobody has checked): {background}"
        )
    parts += [
        f"Objective: {subtask.objective}",
        f"Scope: {subtask.scope}",
        f"Output format: {subtask.output_format}",
    ]
    if subtask.source_hints:
        parts.append(f"Source hints: {subtask.source_hints}")
    return "\n\n".join(parts)


def _worker_limits(limits: ResearchLimits) -> TopologyLimits:
    """Adapt the nested per-worker budget to the flat shape the M1 nodes read.

    The M1 ``call_model``/``execute_tools`` budget checks take a
    :class:`~golem.config.TopologyLimits`; the research config carries the
    worker budget as a :class:`~golem.config.ResearchRoleBudget`. The wall-clock
    field is unused by those soft checks and is carried over for coherence only.

    Args:
        limits: The research topology's nested limits.

    Returns:
        A :class:`TopologyLimits` holding the per-worker call/token/tool caps.
    """
    return TopologyLimits(
        max_llm_calls=limits.worker.max_llm_calls,
        max_tool_calls=limits.worker.max_tool_calls,
        max_total_tokens=limits.worker.max_total_tokens,
        max_wall_clock_seconds=limits.max_wall_clock_seconds,
    )


def _worker_emitter(
    writer: StreamWriter,
    config: RunnableConfig,
    correlation_id: str,
) -> StatusEmitter:
    """Build a worker status emitter labelled ``Researcher:<label>``.

    The display label rides the invocation config so one reused graph can emit
    under a different label per subtask.

    Args:
        writer: The LangGraph stream writer injected into the node.
        config: The invocation config carrying ``worker_label`` and, when the
            worker runs nested under the research graph, ``status_writer``.
        correlation_id: The run's correlation id.

    Returns:
        A :class:`StreamingStatusEmitter` for the worker role.
    """
    configurable: dict[str, Any] = config.get("configurable") or {}
    label = configurable.get("worker_label", "worker")
    # Prefer a writer threaded explicitly through config (the research graph's
    # own writer). LangGraph does not propagate the custom StreamWriter across an
    # imperative subgraph ainvoke boundary, so the injected ``writer`` is inert
    # when the worker is nested; the config writer is how worker status reaches
    # the run's stream. Fall back to the injected writer for a directly streamed
    # worker (tests, standalone).
    effective_writer: StreamWriter = configurable.get("status_writer") or writer
    return StreamingStatusEmitter(
        writer=effective_writer,
        agent_name=f"Researcher:{label}",
        agent_role="worker",
        correlation_id=correlation_id,
    )


def _last_call_tokens(messages: Sequence[BaseMessage]) -> tuple[int, int]:
    """Return the latest loop call's prompt and total tokens, or zeros before the first."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            counts = message.response_metadata
            return int(counts.get("prompt_tokens", 0)), int(counts.get("total_tokens", 0))
    return 0, 0


def _nudge_for(
    usage: BudgetUsage,
    limits: TopologyLimits,
    *,
    last_call_tokens: int = 0,
    last_prompt_tokens: int = 0,
    context_tokens: int | None = None,
) -> str | None:
    """Return a point-of-need wrap-up reminder when a limit is close.

    Fires when exactly one LLM call of headroom remains, or when token headroom
    drops below :data:`_NUDGE_TOKEN_FLOOR` or twice the previous call's tokens,
    whichever is larger. Every call resends the whole transcript, so late calls
    are far larger than the floor and would otherwise jump right over it. Also
    fires when the previous prompt filled more than
    :data:`_NUDGE_CONTEXT_SHARE` of the context window. Cheap
    and best-effort: the loop routers finalize regardless if the model keeps
    looping.

    Args:
        usage: The current budget tally.
        limits: The per-worker budget caps.
        last_call_tokens: Prompt plus completion tokens of the previous loop
            call, or 0 when there was none.
        last_prompt_tokens: Prompt tokens of that call, or 0.
        context_tokens: The context window a worker call can count on, or
            ``None`` when it is not known.

    Returns:
        The nudge text, or ``None`` when there is still ample headroom.
    """
    one_call_left = limits.max_llm_calls - usage["llm_calls"] == 1
    tokens_left = limits.max_total_tokens - usage["total_tokens"]
    tokens_low = tokens_left < max(_NUDGE_TOKEN_FLOOR, 2 * last_call_tokens)
    context_low = (
        context_tokens is not None and last_prompt_tokens > _NUDGE_CONTEXT_SHARE * context_tokens
    )
    return _NUDGE_TEXT if one_call_left or tokens_low or context_low else None


async def call_worker_model(
    state: AgentState,
    *,
    admission: AdmissionRouter,
    tool_schemas: list[ToolSchema] | None,
    emitter: StatusEmitter,
    deadline: float,
    stream_thinking: bool = True,
    nudge: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:  # noqa: ANN401
    """Worker model node: route one LLM call through admission as a worker.

    Routes through the admission layer (placement, slot admission, failover) as
    the ``worker`` role and does not prepend a system prompt: the worker's system
    message is seeded at the head of ``state["messages"]`` by :func:`run_worker`.
    Budget enforcement lives in the loop routers (which terminate to the finalize
    phase), not here, so this node just makes the call. An optional point-of-need
    ``nudge`` is appended as a user-role reminder (prefixed :data:`_NUDGE_PREFIX`)
    for this call only, never a mid-conversation system message.

    Args:
        state: Current worker state.
        admission: The admission router; the call is placed as ``worker``.
        tool_schemas: Research tool schemas to bind, or ``None``.
        emitter: Status emitter for worker milestones.
        deadline: The run's wall-clock deadline; bounds the slot wait.
        stream_thinking: Whether to emit reasoning traces.
        nudge: Optional wrap-up reminder appended for this call only.
        max_tokens: Per-turn completion cap for this loop call, or ``None`` for no
            cap. Bounds one turn well under the context window so an edge turn
            length-stops cleanly rather than truncating or 400-ing.

    Returns:
        Partial state dict with ``messages``, ``budget_usage``, and
        ``status_updates`` keys.
    """
    usage = state["budget_usage"]
    messages = list(state["messages"])
    if nudge is not None:
        # User role, not a mid-conversation system message (see _NUDGE_PREFIX).
        messages.append(HumanMessage(content=f"{_NUDGE_PREFIX}{nudge}"))

    await emitter.emit("thinking", "Researching the subtask...")
    tracing.set_attributes({"golem.worker.nudged": nudge is not None})
    with tracing.labels(phase="worker_turn"):
        ai_message, token_usage = await admission.chat(
            "worker",
            messages,
            tools=tool_schemas,
            deadline=deadline,
            max_tokens=max_tokens,
            keep_thinking=True,
        )

    if stream_thinking:
        reasoning = ai_message.additional_kwargs.get("reasoning_content")
        if reasoning:
            await emitter.emit("thinking", str(reasoning).strip())

    # Ride the turn's token counts on the message (finish_reason is already
    # there from the client) so the loop-end telemetry can report the terminal
    # turn, and the reminder can size the next one, without carrying per-turn
    # usage in state.
    ai_message.response_metadata["completion_tokens"] = token_usage.completion_tokens
    ai_message.response_metadata["prompt_tokens"] = token_usage.prompt_tokens
    ai_message.response_metadata["total_tokens"] = token_usage.total_tokens

    updated_usage: BudgetUsage = {
        "llm_calls": usage["llm_calls"] + 1,
        "tool_calls": usage["tool_calls"],
        "total_tokens": usage["total_tokens"] + token_usage.total_tokens,
    }
    return {"messages": [ai_message], "budget_usage": updated_usage, "status_updates": []}


def build_research_worker(
    registry: ToolRegistry,
    admission: AdmissionRouter,
    config: TopologyConfig,
    *,
    worker_context_tokens: int | None = None,
    worker_vision: bool = False,
) -> Any:  # noqa: ANN401 -- CompiledGraph type not exported from langgraph public API
    """Build the reusable research-worker loop graph.

    Phase one only: the bounded agent/tools research loop. All termination paths
    route to ``END``; :func:`run_worker` then runs phase two (finalize) as a plain
    awaited call outside the graph's step budget. The loop's async routers
    terminate on a natural end (no tool calls), any of the three budgets
    (batch-aware), recursion headroom (``remaining_steps`` low), or an expired
    deadline, so no path can strand the worker without a finding. A loop LLM-call
    failure is contained (the loop ends and run_worker finalizes/salvages) rather
    than propagated, so gathered sources survive. A terminal turn without tool
    calls stops under the label of its draft state: ``natural end`` (a complete
    draft), ``turn truncated`` (cut by the per-turn cap), or ``empty turn``.

    Tools are filtered to the ``research`` tag and LLM calls route through
    ``admission`` as the ``worker`` role. Compiled with no checkpointer so it
    nests cleanly under the research graph; the per-run deadline and worker label
    ride the invocation config, not build-time closures.

    Args:
        registry: The tool registry; ``research``-tagged tools are bound.
        admission: The admission router worker calls route through.
        config: The research topology config (nested limits and stream flag).
        worker_context_tokens: The smallest context window among the worker
            backends, which sizes the wrap-up reminder, or ``None`` to leave the
            window out of it.
        worker_vision: Whether a configured worker backend can see images. If
            not, ``view_image`` is not offered.

    Returns:
        A compiled LangGraph ready for ``ainvoke``/``astream``.

    Raises:
        ConfigurationError: If ``config.limits`` is not the nested research shape.
    """
    limits = config.limits
    if not isinstance(limits, ResearchLimits):
        raise ConfigurationError(
            "The 'research' worker requires the nested limits shape (ResearchLimits), "
            f"got: {type(limits).__name__}"
        )
    worker_limits = _worker_limits(limits)
    worker_turn_max_tokens = limits.worker_turn_max_tokens
    tool_schemas = (
        offered_tool_schemas(registry, vision=worker_vision, tags={RESEARCH_TAG}) or None
    )
    offered_tools = [str(schema.function["name"]) for schema in tool_schemas or []]
    stream_thinking = config.stream_thinking

    async def worker_agent_node(
        state: WorkerState,
        config: RunnableConfig,
        writer: StreamWriter,
    ) -> dict[str, Any]:  # noqa: ANN401
        configurable: dict[str, Any] = config.get("configurable") or {}
        deadline: float = configurable["deadline"]
        emitter = _worker_emitter(writer, config, state.get("correlation_id", "unknown"))
        last_prompt_tokens, last_call_tokens = _last_call_tokens(state["messages"])
        with tracing.span("worker.agent", kind=tracing.CHAIN):
            try:
                return await call_worker_model(
                    state,
                    admission=admission,
                    tool_schemas=tool_schemas,
                    emitter=emitter,
                    deadline=deadline,
                    stream_thinking=stream_thinking,
                    nudge=_nudge_for(
                        state["budget_usage"],
                        worker_limits,
                        last_call_tokens=last_call_tokens,
                        last_prompt_tokens=last_prompt_tokens,
                        context_tokens=worker_context_tokens,
                    ),
                    max_tokens=worker_turn_max_tokens,
                )
            except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
                # Contain a loop-call failure: end the loop with what we have (the
                # accumulated transcript and sources) so run_worker can finalize or
                # salvage. Never propagate, so gathered sources are not lost. The
                # loop_error flag lets the router attribute the stop correctly.
                logger.warning(
                    "worker loop call failed; ending loop for finalize",
                    extra={
                        "correlation_id": state.get("correlation_id", "unknown"),
                        "error_type": type(exc).__name__,
                    },
                    exc_info=exc,
                )
                # Contained here, so the span helper never sees it leave.
                tracing.record_exception(exc)
                return {"messages": [], "status_updates": [], "loop_error": True}

    async def worker_tools_node(
        state: WorkerState,
        config: RunnableConfig,
        writer: StreamWriter,
    ) -> dict[str, Any]:  # noqa: ANN401
        emitter = _worker_emitter(writer, config, state.get("correlation_id", "unknown"))
        with tracing.span("worker.tools", kind=tracing.CHAIN):
            return await execute_tools(
                state,
                registry=registry,
                emitter=emitter,
                limits=worker_limits,
                offered_tools=offered_tools,
            )

    def _remaining_low(state: WorkerState) -> bool:
        remaining = state.get("remaining_steps")
        return remaining is not None and int(remaining) <= _REMAINING_STEPS_FLOOR

    def _agent_stop_reason(state: WorkerState, config: RunnableConfig) -> str | None:
        """Return why the loop should stop after the agent turn, or None to run tools.

        A turn without tool calls stops under its draft-state label (see
        ``_TERMINAL_STOP_REASONS``); routing is the same for all three labels.
        """
        if state.get("loop_error"):
            return "loop_error"
        if _remaining_low(state):
            return "remaining_steps"
        if _deadline_expired(config):
            return "deadline"
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            # Not reachable after the agent node (it appends a turn or sets
            # loop_error); labelled like a turn with nothing in it.
            return _TERMINAL_STOP_REASONS[DraftState.ABSENT]
        if last.tool_calls:
            usage = state["budget_usage"]
            # Batch-aware: a turn can request 4+ tool calls; do not execute a
            # batch that would overshoot the tool budget.
            if usage["tool_calls"] + len(last.tool_calls) > worker_limits.max_tool_calls:
                return "tool_calls"
            if usage["total_tokens"] >= worker_limits.max_total_tokens:
                return "tokens"
            return None  # room to run the requested tools
        # The model volunteered a final message with no tool call; the label says
        # what it left behind (a complete draft, a truncated one, or nothing).
        return _TERMINAL_STOP_REASONS[_terminal_turn_state(last)]

    def _tools_stop_reason(state: WorkerState, config: RunnableConfig) -> str | None:
        """Return why the loop should stop after tools, or None to loop to the agent."""
        if _remaining_low(state):
            return "remaining_steps"
        if _deadline_expired(config):
            return "deadline"
        usage = state["budget_usage"]
        if usage["llm_calls"] >= worker_limits.max_llm_calls:
            return "llm_calls"
        if usage["tool_calls"] >= worker_limits.max_tool_calls:
            return "tool_calls"
        if usage["total_tokens"] >= worker_limits.max_total_tokens:
            return "tokens"
        return None  # budget remains; loop back to the agent

    async def route_after_agent(state: WorkerState, config: RunnableConfig) -> str:
        reason = _agent_stop_reason(state, config)
        if reason is not None:
            _log_worker_stop(state, reason)
            return "finalize"
        return "tools"

    async def route_after_tools(state: WorkerState, config: RunnableConfig) -> str:
        reason = _tools_stop_reason(state, config)
        if reason is not None:
            _log_worker_stop(state, reason)
            return "finalize"
        return "agent"

    workflow = StateGraph(WorkerState)
    workflow.add_node("agent", worker_agent_node)
    workflow.add_node("tools", worker_tools_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "finalize": END})
    workflow.add_conditional_edges("tools", route_after_tools, {"agent": "agent", "finalize": END})

    # No checkpointer: the worker is a stateless subgraph invoked per subtask.
    return workflow.compile()


# The scope name run_worker registers its span under, for tracing.annotate.
WORKER_SCOPE: Final = "worker"


def _log_worker_stop(state: WorkerState, reason: str) -> None:
    """Emit the single loop-end telemetry event: why the worker stopped, plus usage.

    Restores the budget-warning telemetry the routing refactor dropped. Fires once
    per worker run, at the one router edge that terminates the loop. Carries the
    last loop turn's finish_reason and completion tokens so a run log can verify
    the loop turn cap is not being hit.

    Args:
        state: The worker state at loop end.
        reason: The stop reason (natural end / turn truncated / empty turn /
            llm_calls / tool_calls / tokens / deadline / remaining_steps /
            loop_error).
    """
    terminal_finish_reason: str | None = None
    terminal_completion_tokens: int | None = None
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage):
            terminal_finish_reason = message.response_metadata.get("finish_reason")
            terminal_completion_tokens = message.response_metadata.get("completion_tokens")
            break
    # The stop reason exists only here; the router that knows it runs beneath
    # the worker span, so it reaches that span through the upward channel.
    tracing.annotate(
        WORKER_SCOPE,
        {
            "golem.worker.stop_reason": reason,
            "golem.worker.terminal_finish_reason": terminal_finish_reason,
            "golem.worker.terminal_completion_tokens": terminal_completion_tokens,
        },
    )
    logger.info(
        "worker stopping",
        extra={
            "correlation_id": state.get("correlation_id", "unknown"),
            "stop_reason": reason,
            "budget_usage": state["budget_usage"],
            "terminal_finish_reason": terminal_finish_reason,
            "terminal_completion_tokens": terminal_completion_tokens,
        },
    )


def _deadline_expired(config: RunnableConfig) -> bool:
    """Return whether the run's wall-clock deadline (loop clock) has passed."""
    configurable: dict[str, Any] = config.get("configurable") or {}
    deadline = configurable.get("deadline")
    if deadline is None:
        return False
    return asyncio.get_running_loop().time() >= float(deadline)


def _extract_json_object(text: str) -> str:
    """Pull the JSON object out of a worker's final message text.

    Tolerates a ```json fenced block or surrounding prose by taking the span
    from the first ``{`` to the last ``}``. Returns the stripped text unchanged
    when no object delimiters are present, letting the caller's parse raise a
    clear error.

    Args:
        text: The raw final-message content.

    Returns:
        The best candidate JSON-object substring.
    """
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _first_json_object(text: str) -> str | None:
    """Return the first brace-balanced ``{...}`` span, or ``None`` if there is none.

    Scans from the first ``{`` to its matching ``}`` tracking nesting depth and
    string literals, so this is first-brace-to-matching-brace (not first-to-last):
    trailing prose or a second object after a complete one does not corrupt the
    candidate.

    Args:
        text: The text to scan.

    Returns:
        The first balanced object substring, or ``None``.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _json_candidates(text: str) -> list[tuple[str, ParsePath]]:
    """Ordered ``(candidate, parse_path)`` pairs: whole text, fenced block, first object."""
    candidates: list[tuple[str, ParsePath]] = [(text, "strict")]
    fenced = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    if fenced:
        candidates.append((fenced.group(1), "fenced"))
    first_obj = _first_json_object(text)
    if first_obj is not None:
        candidates.append((first_obj, "brace"))
    return candidates


def _parse_worker_result_with_path(content: str) -> tuple[WorkerResult, ParsePath]:
    """Parse a worker or finalize message, reporting which stage parsed it.

    Stages, in order: strict ``json.loads`` of the whole text (``strict``);
    fenced-JSON extraction (``fenced``); first-brace-to-matching-brace
    extraction (``brace``); then a prose fallback that wraps any non-empty text
    as ``content`` (``prose``, also reported for an empty text). Every failure
    (``json.JSONDecodeError``, ``ValidationError``, or an extraction error) is
    contained and routes to the next stage, so this is total: a prose finding is
    a finding, and no parse error escapes. The stage name feeds the
    ``finalize attempt`` log's ``parse_path``.

    Args:
        content: The raw final/finalize message content.

    Returns:
        ``(result, parse_path)``; ``result.content`` is empty only when the
        text is empty.
    """
    stripped = content.strip()
    for candidate, path in _json_candidates(stripped):
        try:
            # json.JSONDecodeError is a ValueError subclass; this contains both.
            data = json.loads(candidate)
        except ValueError:
            continue
        try:
            return WorkerResult.model_validate(data), path
        except ValidationError:
            continue
    if stripped:
        return WorkerResult(content=stripped, uncovered=[]), "prose"
    return WorkerResult(content=""), "prose"


def _parse_worker_result(content: str) -> WorkerResult:
    """Parse a worker or finalize message into a :class:`WorkerResult`, never raising.

    The parse-path-reporting :func:`_parse_worker_result_with_path` without the
    path, for callers that do not log it.

    Args:
        content: The raw final/finalize message content.

    Returns:
        A :class:`WorkerResult`; ``content`` is empty only when the text is empty.
    """
    return _parse_worker_result_with_path(content)[0]


def _message_text(message: BaseMessage) -> str:
    """Return a message's text: its text parts, joined with a blank line.

    Image data never comes out of here, so the text is safe to use as a query, to
    count and to log.
    """
    content = message.content
    if isinstance(content, str):
        return content
    texts = [
        part if isinstance(part, str) else str(part.get("text") or "")
        for part in content
        if isinstance(part, str) or part.get("type") == "text"
    ]
    return "\n\n".join(text for text in texts if text)


def _message_images(message: BaseMessage) -> list[dict[str, Any]]:
    """Return a message's ``image_url`` parts, unchanged and in order."""
    if isinstance(message.content, str):
        return []
    return [
        part
        for part in message.content
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


def _is_nudge(message: BaseMessage) -> bool:
    """Return whether a message is a wrap-up nudge, identified by its prefix.

    Keyed on :data:`_NUDGE_PREFIX` rather than the message role so the finalize
    builder strips nudge turns regardless of how a future nudge is shaped.
    """
    return _message_text(message).startswith(_NUDGE_PREFIX)


def _is_tool_images(message: BaseMessage) -> bool:
    """Return whether a message carries the pictures of the tool turn before it."""
    return isinstance(message, HumanMessage) and _message_text(message).startswith(
        TOOL_IMAGE_MARKER
    )


def _noop_writer(_event: object) -> None:
    """A StreamWriter that discards events, for a standalone (unnested) run."""


def _total_chars(messages: list[BaseMessage]) -> int:
    """Sum the character length of every message's text content."""
    return sum(len(_message_text(m)) for m in messages)


@dataclass(frozen=True)
class _TrimmedTranscript:
    """A transcript after the finalize trim, with what the trim removed.

    Args:
        messages: The messages kept, in order.
        messages_total: How many messages went in.
        messages_dropped: How many the trim removed.
        chars_total: Content characters that went in.
        chars_dropped: Content characters the trim removed.
        chars_limit: The character budget for the text, after what the pictures
            that are sent take from it.
    """

    messages: list[BaseMessage]
    messages_total: int
    messages_dropped: int
    chars_total: int
    chars_dropped: int
    chars_limit: int


def _drop_unanswered_call(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return the messages without a tool call at the end that nothing answered.

    A worker stopped by its budget leaves its last request unexecuted. The text
    of that turn is kept when it has any; a turn without text is dropped.

    Args:
        messages: The transcript. It is not modified.

    Returns:
        The transcript, never ending on a message with tool calls.
    """
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return list(messages)
    if not _message_text(last).strip():
        return messages[:-1]
    return [*messages[:-1], AIMessage(content=last.content)]


def _split_turns(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Group messages into turns: each message with the tool results after it.

    The message with a turn's pictures belongs to that turn as well.
    """
    turns: list[list[BaseMessage]] = []
    for message in messages:
        if (isinstance(message, ToolMessage) or _is_tool_images(message)) and turns:
            turns[-1].append(message)
        else:
            turns.append([message])
    return turns


def _shorten_results(turn: list[BaseMessage], room: int) -> list[BaseMessage]:
    """Shorten a turn's longest tool results until the turn fits in ``room``.

    The longest results are cut to one common length, so short ones stay whole.
    Only tool results are shortened: a turn whose other text is already larger
    than ``room`` stays over it.

    Args:
        turn: The turn's messages. They are not modified.
        room: The characters available for the turn.

    Returns:
        The turn, with every shortened result ending in
        :data:`_SHORTENED_MARK`.
    """
    lengths = sorted(len(_message_text(m)) for m in turn if isinstance(m, ToolMessage))
    available = room - (_total_chars(turn) - sum(lengths))
    keep = 0
    for index, length in enumerate(lengths):
        # The equal share of what the shorter results before this one left over.
        keep = max(available, 0) // (len(lengths) - index)
        if length > keep:
            break
        available -= length

    shortened: list[BaseMessage] = []
    for message in turn:
        text = _message_text(message)
        if isinstance(message, ToolMessage) and len(text) > keep:
            head = text[: max(keep - len(_SHORTENED_MARK), 0)]
            message = message.model_copy(update={"content": head + _SHORTENED_MARK})
        shortened.append(message)
    return shortened


def _pictures_cost(pictures: int) -> int:
    """Return the characters that ``pictures`` pictures take from the budget."""
    return min(pictures, _MAX_COUNTED_PICTURES) * _CHARS_PER_PICTURE


def _count_pictures(messages: list[BaseMessage]) -> int:
    """Return how many pictures the messages hold."""
    return sum(len(_message_images(message)) for message in messages)


def _trim_transcript(messages: list[BaseMessage], char_budget: int) -> _TrimmedTranscript:
    """Trim a cleaned transcript to ``char_budget``, keeping the subtask and newest turns.

    A tool call at the end that was never executed is removed first, whatever
    the size (see :func:`_drop_unanswered_call`). Over budget, the first message
    (the framed subtask; the system prompt is already gone) is always kept, and
    the turns after it are considered from the newest back. An assistant message
    and its tool results stay together. A turn that does not fit in the room left
    is dropped whole, and older ones that do fit are still kept. The newest turn
    is never dropped: its longest tool results are shortened instead.

    Each of the newest four pictures that stay lowers the budget by a fixed number of
    characters. The data of a picture never counts as text.

    Args:
        messages: The worker transcript without system and reminder messages.
        char_budget: The character ceiling for the finalize context.

    Returns:
        The trimmed transcript and the counts of what was removed.
    """
    kept = _drop_unanswered_call(messages)
    if _total_chars(kept) + _pictures_cost(_count_pictures(kept)) > char_budget:
        seed = kept[:1]
        room = char_budget - _total_chars(seed)
        pictures = 0
        newest_first: list[list[BaseMessage]] = []
        for turn in reversed(_split_turns(kept[1:])):
            with_turn = pictures + _count_pictures(turn)
            cost = _pictures_cost(with_turn) - _pictures_cost(pictures)
            size = _total_chars(turn) + cost
            if size > room:
                if newest_first:
                    continue
                turn = _shorten_results(turn, room - cost)
                size = _total_chars(turn) + cost
            newest_first.append(turn)
            pictures = with_turn
            room -= size
        kept = [*seed, *(message for turn in reversed(newest_first) for message in turn)]
    total = _total_chars(messages)
    return _TrimmedTranscript(
        messages=kept,
        messages_total=len(messages),
        messages_dropped=len(messages) - len(kept),
        chars_total=total,
        chars_dropped=total - _total_chars(kept),
        chars_limit=char_budget - _pictures_cost(_count_pictures(kept)),
    )


def _terminal_turn_state(message: AIMessage) -> DraftState:
    """Classify one assistant turn as the loop's draft.

    A turn with tool calls or without text is no draft (ABSENT). A text turn
    that stopped on ``length`` was cut by the per-turn token cap (TRUNCATED);
    any other or missing ``finish_reason`` is a complete draft (COMPLETE).

    Args:
        message: The assistant turn to classify.

    Returns:
        The turn's :class:`DraftState`.
    """
    if message.tool_calls or not _message_text(message).strip():
        return DraftState.ABSENT
    if message.response_metadata.get("finish_reason") == "length":
        return DraftState.TRUNCATED
    return DraftState.COMPLETE


def _draft_state(transcript: Sequence[BaseMessage]) -> DraftState:
    """Derive the draft state from a worker transcript.

    Scans back to the last assistant turn, skipping tool results, their pictures
    and wrap-up nudge turns, and classifies it with :func:`_terminal_turn_state`. A
    transcript with no assistant turn after the seed (a loop whose first call
    failed) is ABSENT.

    Args:
        transcript: The worker's loop transcript, seed included.

    Returns:
        The transcript's :class:`DraftState`.
    """
    for message in reversed(transcript):
        if isinstance(message, AIMessage):
            return _terminal_turn_state(message)
        if isinstance(message, ToolMessage) or _is_tool_images(message) or _is_nudge(message):
            continue
        break  # a seed turn: nothing after it was an assistant turn
    return DraftState.ABSENT


def _last_assistant_text(messages: list[BaseMessage]) -> str:
    """Return the last assistant message's text (for salvage), or ``""`` if none."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return _message_text(message)
    return ""


def _finalize_emitter(
    status_writer: StreamWriter | None,
    label: str,
    correlation_id: str,
) -> StatusEmitter:
    """Build a worker-labelled emitter for the finalize milestone (run_worker side)."""
    return StreamingStatusEmitter(
        writer=status_writer if status_writer is not None else _noop_writer,
        agent_name=f"Researcher:{label}",
        agent_role="worker",
        correlation_id=correlation_id,
    )


async def _finalize(
    transcript: list[BaseMessage],
    *,
    admission: AdmissionRouter,
    deadline: float,
    settings: FinalizeSettings,
    draft_state: DraftState,
    thinking: bool = True,
    date_line: str = "",
) -> tuple[AIMessage, TokenUsage] | None:
    """Run one finalize call: a dedicated toolless consolidation, one transport retry.

    A single bounded ``worker`` call over the (nudge-stripped, trimmed) research
    transcript, instructed to consolidate into a WorkerResult. Sampling, the
    completion cap, and the thinking switch come from ``settings`` and the
    ``thinking`` flag: thinking-mode-safe sampling, headroom reasoning cannot
    consume, and (for the salvage attempt) the placed backend's thinking-off
    kwargs resolved by the admission layer. Passes the WorkerResult JSON schema
    as the structured-output constraint (applied only on backends that declare
    support; otherwise the tolerant parser carries the weight). Uncounted
    against the worker budget and outside the graph's step budget. Returns
    ``None`` on total transport failure (after one retry), leaving run_worker to
    salvage from the transcript.

    Args:
        transcript: The worker's research transcript.
        admission: The admission router; the finalize call is a ``worker`` role.
        deadline: The run's wall-clock deadline.
        settings: The finalize call parameters from config.
        draft_state: The loop's draft state, selecting the prompt's draft
            guidance (the salvage retry reuses the same variant).
        thinking: ``False`` on the salvage attempt, so the admission layer sends
            the placed backend's ``thinking_off_kwargs``.
        date_line: The run's date line, put ahead of the finalize prompt, or
            ``""`` for none.

    Returns:
        The finalize response and its token usage, or ``None`` on total failure.
    """
    schema = WorkerResult.model_json_schema()
    # Drop wrap-up nudge turns and any SystemMessage (the worker's own seed
    # prompt): finalize supplies its own system prompt at position 0, and vLLM
    # rejects a second, mid-conversation system message with HTTP 400. Pictures
    # stay: a worker stopped before its draft has not written down what it saw.
    clean = [
        message
        for message in transcript
        if not _is_nudge(message) and not isinstance(message, SystemMessage)
    ]
    trimmed = _trim_transcript(clean, settings.transcript_max_chars)
    messages: list[BaseMessage] = [
        SystemMessage(
            content=assemble_system_prompt(
                _finalize_system_prompt(schema, draft_state), date_line=date_line
            )
        ),
        *trimmed.messages,
    ]
    if tracing.is_active():
        # Recorded on the worker.finalize span (the current span here). Counts
        # are over the cleaned transcript, so the finalize system prompt above
        # is not included. The salvage attempt sends the same messages and so
        # writes the same values again.
        last = trimmed.messages[-1] if trimmed.messages else None
        tracing.set_attributes(
            {
                "golem.finalize.transcript.messages_total": trimmed.messages_total,
                "golem.finalize.transcript.messages_dropped": trimmed.messages_dropped,
                "golem.finalize.transcript.chars_total": trimmed.chars_total,
                "golem.finalize.transcript.chars_dropped": trimmed.chars_dropped,
                "golem.finalize.transcript.chars_limit": trimmed.chars_limit,
                "golem.finalize.transcript.ends_on_tool_call": (
                    isinstance(last, AIMessage) and bool(last.tool_calls)
                ),
            }
        )
    phase = "finalize" if thinking else "finalize_salvage"
    for attempt in range(_FINALIZE_ATTEMPTS):
        try:
            with tracing.labels(phase=phase):
                return await admission.chat(
                    "worker",
                    messages,
                    deadline=deadline,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    structured_output=schema,
                    top_p=settings.top_p,
                    top_k=settings.top_k,
                    presence_penalty=settings.presence_penalty,
                    thinking=thinking,
                )
        except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
            if attempt + 1 >= _FINALIZE_ATTEMPTS:
                logger.warning(
                    "finalize call failed after retry; salvaging from transcript",
                    extra={"error_type": type(exc).__name__},
                    exc_info=exc,
                )
                return None
    return None


@dataclass(frozen=True)
class _FinalizeAttempt:
    """One classified finalize attempt: the parsed result and its telemetry."""

    result: WorkerResult
    outcome: FinalizeOutcome
    parse_path: ParsePath


@dataclass(frozen=True)
class _FinalizeFlow:
    """The finalize-and-salvage flow's resolution.

    ``forced`` means the accepted outcome was not OK, so the finding's status is
    capped at PARTIAL (via the stopped flag in :func:`_derive_status`); the
    EMPTY/ERRORED floors of the M2 status semantics still apply. ``salvage``
    carries ``(from_outcome, to_outcome)`` when attempt 2 ran, for the
    ``finalize salvage`` event.
    """

    result: WorkerResult
    forced: bool
    salvage: tuple[FinalizeOutcome, FinalizeOutcome] | None


def _classify_attempt(
    response: tuple[AIMessage, TokenUsage],
    *,
    attempt: int,
    settings: FinalizeSettings,
    draft_state: DraftState,
) -> _FinalizeAttempt:
    """Parse and classify one finalize response, emitting the ``finalize attempt`` event.

    Args:
        response: The finalize call's message and token usage.
        attempt: 1 for the first call, 2 for the salvage retry.
        settings: The finalize settings (the STUB floor).
        draft_state: The loop's draft state, recorded on the event.

    Returns:
        The classified attempt.
    """
    message, usage = response
    result, parse_path = _parse_worker_result_with_path(_message_text(message))
    reasoning = message.additional_kwargs.get("reasoning_content")
    reasoning_text = str(reasoning) if reasoning else ""
    finish_reason = message.response_metadata.get("finish_reason")
    outcome = classify_finalize(
        result,
        reasoning=reasoning_text or None,
        finish_reason=finish_reason,
        floor=settings.content_floor_chars,
        parse_path=parse_path,
    )
    logger.info(
        "finalize attempt",
        extra={
            "attempt": attempt,
            "backend": message.response_metadata.get("backend"),
            "outcome": outcome.value,
            "finish_reason": finish_reason,
            "reasoning_chars": len(reasoning_text),
            "content_chars": len(result.content.strip()),
            "completion_tokens": usage.completion_tokens,
            "thinking_off_sent": message.response_metadata.get("thinking_off_sent", False),
            "parse_path": parse_path,
            "draft_state": draft_state.value,
        },
    )
    tracing.add_event(
        "finalize_attempt",
        {
            "attempt": attempt,
            "outcome": outcome.value,
            "parse_path": parse_path,
            "content_chars": len(result.content.strip()),
        },
    )
    return _FinalizeAttempt(result=result, outcome=outcome, parse_path=parse_path)


def _trace_resolution(resolution: str) -> None:
    """Record how the finalize flow resolved on the ``worker.finalize`` span.

    Args:
        resolution: ``ok``, ``forced_no_salvage``, ``salvaged``,
            ``stub_longer_kept``, ``stub_first_kept``, ``first_kept``,
            ``salvage_transport_failure`` or ``transport_failure``.
    """
    tracing.set_attributes({"golem.finalize.resolution": resolution})


async def _finalize_with_salvage(
    transcript: list[BaseMessage],
    *,
    admission: AdmissionRouter,
    deadline: float,
    settings: FinalizeSettings,
    draft_state: DraftState,
    date_line: str = "",
) -> _FinalizeFlow | None:
    """Run the finalize flow: attempt 1, classify, at most one thinking-off salvage.

    Attempt 1 runs with thinking at the backend default. On REASONING_ONLY or
    STUB (and ``settings.salvage_retry``), attempt 2 re-sends the identical
    messages and schema with ``thinking=False``: attempt 1 failed, and attempt 2
    changes the one per-request variable we control (thinking) and records both
    attempts in full. For REASONING_ONLY this targets the observed mechanism;
    for STUB the cause is not known per call, and the logged pair is what
    decides whether thinking or the grammar is responsible. Exactly one retry,
    never branched by outcome. Worst case is two calls.

    Resolution when attempt 2 also fails its classification: STUB keeps the
    longer of the two contents (uncovered rides with the accepted attempt);
    REASONING_ONLY falls back to attempt 1's result, however thin.

    Args:
        transcript: The worker's research transcript.
        admission: The admission router.
        deadline: The run's wall-clock deadline.
        settings: The finalize call parameters and salvage switch.
        draft_state: The loop's draft state; both attempts use its prompt variant.
        date_line: The run's date line, or ``""`` for none.

    Returns:
        The flow's resolution, or ``None`` on total transport failure of
        attempt 1 (the caller salvages from the transcript).
    """
    first_response = await _finalize(
        transcript,
        admission=admission,
        deadline=deadline,
        settings=settings,
        draft_state=draft_state,
        thinking=True,
        date_line=date_line,
    )
    if first_response is None:
        _trace_resolution("transport_failure")
        return None
    first = _classify_attempt(
        first_response, attempt=1, settings=settings, draft_state=draft_state
    )
    if first.outcome is FinalizeOutcome.OK:
        _trace_resolution("ok")
        return _FinalizeFlow(result=first.result, forced=False, salvage=None)
    if not settings.salvage_retry:
        _trace_resolution("forced_no_salvage")
        return _FinalizeFlow(result=first.result, forced=True, salvage=None)

    second_response = await _finalize(
        transcript,
        admission=admission,
        deadline=deadline,
        settings=settings,
        draft_state=draft_state,
        thinking=False,
        date_line=date_line,
    )
    if second_response is None:
        # The salvage call itself transport-failed; keep attempt 1's result.
        _trace_resolution("salvage_transport_failure")
        return _FinalizeFlow(result=first.result, forced=True, salvage=None)
    second = _classify_attempt(
        second_response, attempt=2, settings=settings, draft_state=draft_state
    )
    salvage = (first.outcome, second.outcome)
    if second.outcome is FinalizeOutcome.OK:
        _trace_resolution("salvaged")
        return _FinalizeFlow(result=second.result, forced=False, salvage=salvage)
    if second.outcome is FinalizeOutcome.STUB:
        longer = (
            second.result
            if len(second.result.content.strip()) >= len(first.result.content.strip())
            else first.result
        )
        _trace_resolution("stub_longer_kept" if longer is second.result else "stub_first_kept")
        return _FinalizeFlow(result=longer, forced=True, salvage=salvage)
    # REASONING_ONLY: nothing new; attempt 1's content (possibly empty) stands.
    _trace_resolution("first_kept")
    return _FinalizeFlow(result=first.result, forced=True, salvage=salvage)


def _accept_draft(
    transcript: list[BaseMessage], *, draft_state: DraftState, settings: FinalizeSettings
) -> WorkerResult | None:
    """Return the loop's draft as the worker's result when it is already valid.

    A finalize call rewrites the whole draft and loses detail, so it only runs
    when the draft needs it.

    Args:
        transcript: The worker's loop transcript.
        draft_state: The loop's draft state; only COMPLETE can be accepted.
        settings: The finalize settings (the switch and the content floor).

    Returns:
        The parsed draft when it followed the schema (bare or fenced JSON) and
        classifies OK, otherwise ``None``, meaning finalize should run.
    """
    if not settings.accept_valid_draft or draft_state is not DraftState.COMPLETE:
        return None
    result, parse_path = _parse_worker_result_with_path(_last_assistant_text(transcript))
    if parse_path not in ("strict", "fenced"):
        return None
    outcome = classify_finalize(
        result,
        reasoning=None,
        finish_reason=None,
        floor=settings.content_floor_chars,
        parse_path=parse_path,
    )
    if outcome is not FinalizeOutcome.OK:
        return None
    logger.info(
        "draft accepted",
        extra={"content_chars": len(result.content.strip()), "parse_path": parse_path},
    )
    return result


def _derive_status(
    content: str,
    sources: list[Source],
    uncovered: list[str],
    *,
    errored: bool,
    stopped: bool,
    pictures_opened: bool = False,
) -> FindingStatus:
    """Derive a finding's status (restored M2 intent).

    Precedence: ``ERRORED`` only when a failure produced no content at all;
    ``EMPTY`` when there is no content, or when the worker neither read a page nor
    opened a picture, so that nothing backs the content; ``PARTIAL`` when the worker
    was cut short (budget/deadline/headroom) or flagged uncovered gaps; ``OK``
    otherwise. A budget-stopped worker that read real material and produced content
    is PARTIAL, not ERRORED.

    Args:
        content: The finding's content.
        sources: The pages the worker read.
        uncovered: Gaps the worker flagged.
        errored: Whether a failure (a raise, or finalize plus salvage) yielded
            nothing.
        stopped: Whether the loop was cut short (budget, deadline, or headroom).
        pictures_opened: Whether the worker opened a picture, attached or from the
            web.

    Returns:
        The derived :class:`FindingStatus`.
    """
    if errored and not content:
        return FindingStatus.ERRORED
    if not content or not (sources or pictures_opened):
        return FindingStatus.EMPTY
    if stopped or uncovered:
        return FindingStatus.PARTIAL
    return FindingStatus.OK


def _errored_finding(
    subtask: SubtaskSpec,
    subtask_id: str,
    *,
    sources: list[Source],
) -> Finding:
    """Build an ERRORED finding that still carries any pages already read."""
    return Finding(
        subtask_id=subtask_id,
        subtask=subtask.objective,
        content="",
        sources=sources,
        status=FindingStatus.ERRORED,
        uncovered=[],
    )


async def run_worker(
    subtask: SubtaskSpec,
    subtask_id: str,
    *,
    worker: Any,  # noqa: ANN401 -- the compiled worker graph from build_research_worker
    admission: AdmissionRouter,
    deadline: float,
    correlation_id: str,
    project_context: str | None = None,
    date_line: str = "",
    background: str = "",
    status_writer: StreamWriter | None = None,
    worker_max_llm_calls: int = _DEFAULT_WORKER_MAX_LLM_CALLS,
    user_urls: Sequence[str] = (),
    finalize_settings: FinalizeSettings | None = None,
    view_image: bool = False,
    attachments: Mapping[str, str] | None = None,
    opened: Sequence[str] = (),
) -> Finding:
    """Drive one worker end to end and assemble its Finding.

    Seeds an isolated worker state (the static worker instructions plus the per-run
    golem.md and date, then the plan's background and the framed subtask; a fresh zeroed
    budget; empty sources), runs the bounded research loop (phase one), then finalizes
    (phase two): a complete draft that already follows the schema is accepted as it is,
    and anything else goes to a dedicated toolless consolidation call, tolerant-parsed
    into a :class:`WorkerResult`, from which the :class:`Finding` is assembled. Phase two runs
    only when the loop read at least one page or opened at least one picture: without
    either nothing backs a finding, so the worker returns a contentless one (ERRORED when
    the loop itself failed, EMPTY otherwise) without a finalize call, and the supervisor
    decides whether to retry or accept the gap. A picture is evidence but not a source.
    Gathered sources survive on every termination path, and a single worker's failure never
    propagates; it is ERRORED only when nothing at all was recovered.

    Args:
        subtask: The subtask to investigate.
        subtask_id: The graph-assigned UUID7 tying the finding to its subtask.
        worker: The compiled worker graph from :func:`build_research_worker`.
        admission: The admission router for the finalize call and its salvage
            retry; the loop calls use the router the worker graph was built with.
        deadline: The run's wall-clock deadline (loop-clock base).
        correlation_id: The run's correlation id, threaded into worker state.
        project_context: The resolved golem.md content for this run, if any.
        date_line: The run's date line, sent in the loop and finalize system
            prompts, or ``""`` for none.
        background: The plan's background note, or ``""`` for none.
        status_writer: The research graph's status writer, threaded into the
            worker config so worker status reaches the run's stream when nested.
            ``None`` when the worker runs standalone (the injected writer is used).
        worker_max_llm_calls: The worker's own LLM-call budget, used to size the
            worker graph's ``recursion_limit`` (``2 * max_llm_calls + 3``) so it is
            not strangled by the supervisor graph's inherited limit. Defaults to
            the shipped research worker budget.
        user_urls: URLs from the user's own request, seeding this worker's
            provenance registry. The registry is installed for the whole worker
            run (``asyncio.gather`` copies the context per task, so each worker
            gets its own) and torn down in a ``finally``.
        finalize_settings: The finalize call's parameters and salvage switch
            (``limits.finalize`` in the research config). ``None`` uses the
            config defaults.
        view_image: Whether the worker graph offers ``view_image``, which adds
            its line to the worker's instructions and the list of pictures to the
            pages it reads.
        attachments: The address of each attached picture the worker may open, by
            name. Leave it out without ``view_image``.
        opened: The web addresses opened in earlier rounds, which this worker may
            open as well.

    Returns:
        The assembled :class:`Finding`.
    """
    # The labels ride the worker span and every span the worker opens below
    # it (as golem.subtask.id and golem.subtask.label): its loop turns, tool
    # calls and finalize calls receive no subtask argument. An
    # exception escaping here is recorded on the worker span before run_round
    # turns it into an errored finding.
    with (
        tracing.labels(subtask_id=subtask_id, subtask_label=subtask.label),
        tracing.span("research.worker", kind=tracing.AGENT, scope=WORKER_SCOPE) as sp,
    ):
        if sp is not None:
            tracing.set_attributes(
                {
                    SpanAttributes.AGENT_NAME: f"Researcher:{subtask.label}",
                    SpanAttributes.INPUT_VALUE: subtask.model_dump_json(),
                    SpanAttributes.INPUT_MIME_TYPE: tracing.JSON_MIME_TYPE,
                }
            )
        token = activate(
            user_urls,
            number_sources=True,
            view_image=view_image,
            attachments=attachments,
            opened=opened,
        )
        try:
            finding = await _run_worker_inner(
                subtask,
                subtask_id,
                worker=worker,
                admission=admission,
                deadline=deadline,
                correlation_id=correlation_id,
                project_context=project_context,
                date_line=date_line,
                background=background,
                status_writer=status_writer,
                worker_max_llm_calls=worker_max_llm_calls,
                finalize_settings=finalize_settings or FinalizeSettings(),
                view_image=view_image,
                attached=tuple(attachments or ()),
            )
            # Here rather than where a finding is built, so that every way a
            # worker can end carries what it tried.
            finding = finding.model_copy(
                update={"pages": _attempts("page"), "pictures": _attempts("picture")}
            )
        finally:
            deactivate(token)
        if sp is not None:
            refs, refs_unknown = count_source_refs(finding)
            pictures_opened = sum(picture.opened for picture in finding.pictures)
            tracing.set_attributes(
                {
                    "golem.finding.refs": refs,
                    "golem.finding.refs_unknown": refs_unknown,
                    "golem.finding.pictures.opened": pictures_opened,
                    "golem.finding.pictures.failed": len(finding.pictures) - pictures_opened,
                    SpanAttributes.OUTPUT_VALUE: finding.content,
                    "golem.finding.status": finding.status.value,
                    "golem.finding.sources": len(finding.sources),
                    "golem.finding.uncovered": list(finding.uncovered),
                }
            )
        return finding


def _attempts(kind: AttemptKind) -> list[AttemptedAddress]:
    """Return what the current run tried to open, as a finding carries it."""
    return [
        AttemptedAddress(url=attempt.url, opened=attempt.opened, final_url=attempt.final_url)
        for attempt in attempted(kind)
    ]


async def _run_worker_inner(
    subtask: SubtaskSpec,
    subtask_id: str,
    *,
    worker: Any,  # noqa: ANN401 -- the compiled worker graph from build_research_worker
    admission: AdmissionRouter,
    deadline: float,
    correlation_id: str,
    project_context: str | None,
    date_line: str,
    background: str,
    status_writer: StreamWriter | None,
    worker_max_llm_calls: int,
    finalize_settings: FinalizeSettings,
    view_image: bool,
    attached: Sequence[str],
) -> Finding:
    """Drive the worker loop and finalize, inside an active provenance registry.

    Split from :func:`run_worker` only so the registry's ``finally`` wraps every
    return path, including the contained-failure ones.

    Args:
        subtask: The subtask to investigate.
        subtask_id: The graph-assigned UUID7.
        worker: The compiled worker graph.
        admission: The admission router.
        deadline: The run's wall-clock deadline.
        correlation_id: The run's correlation id.
        project_context: The resolved golem.md content for this run, if any.
        date_line: The run's date line, sent in the loop and finalize system
            prompts, or ``""`` for none.
        background: The plan's background note, or ``""`` for none.
        status_writer: The research graph's status writer, or ``None``.
        worker_max_llm_calls: The worker's own LLM-call budget.
        finalize_settings: The finalize call's parameters and salvage switch.
        view_image: Whether the worker graph offers ``view_image``.
        attached: The names of the attached pictures the worker may open.

    Returns:
        The assembled :class:`Finding`.
    """
    system_prompt = assemble_system_prompt(
        worker_system_prompt(view_image=view_image, pictures=attached),
        project_context,
        date_line,
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=_frame_subtask(subtask, background)),
    ]
    initial_state: AgentState = {
        "messages": messages,
        "status_updates": [],
        "correlation_id": correlation_id,
        "date_line": date_line,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "sources": [],
    }
    config: RunnableConfig = {
        "configurable": {
            "deadline": deadline,
            "worker_label": subtask.label,
            "status_writer": status_writer,
        },
        # A child graph inherits the parent's recursion_limit unless it sets its
        # own. The research (supervisor) graph's limit is research_recursion_limit
        # (2 * max_rounds + 5), sized for the supervisor loop, which strangles a
        # worker at ~6 turns. Give the worker a limit sized to its own call budget.
        "recursion_limit": 2 * worker_max_llm_calls + 3,
    }

    emitter = _finalize_emitter(status_writer, subtask.label, correlation_id)

    try:
        final_state = await worker.ainvoke(initial_state, config=config)
    except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
        # Last resort: something escaped the loop's own containment before any
        # state was returned, so no sources can be preserved here. Log the cause
        # (type, message, traceback) so the errored Finding is diagnosable.
        logger.warning(
            "worker raised; returning an errored finding",
            extra={
                "correlation_id": correlation_id,
                "subtask_id": subtask_id,
                "error_type": type(exc).__name__,
            },
            exc_info=exc,
        )
        return _errored_finding(subtask, subtask_id, sources=[])

    # Phase two: finalize. Sources gathered by the loop survive on every path
    # because the loop contains its own failures (ainvoke returns state).
    sources: list[Source] = list(final_state.get("sources", []))
    transcript: list[BaseMessage] = list(final_state["messages"])
    pictures_opened = any(attempt.opened for attempt in attempted("picture"))
    evidence = bool(sources) or pictures_opened
    loop_error = bool(final_state.get("loop_error", False))
    usage: BudgetUsage = final_state["budget_usage"]
    # Derived once, before the guard, so the skipped event can record it too.
    draft_state = _draft_state(transcript)
    accepted = (
        _accept_draft(transcript, draft_state=draft_state, settings=finalize_settings)
        if evidence
        else None
    )
    if not evidence:
        finalize_path = "no_sources"
    else:
        finalize_path = "ran" if accepted is None else "draft_accepted"
    # The current span here is research.worker (finalize has not opened yet).
    tracing.set_attributes(
        {
            "golem.worker.loop_error": loop_error,
            "golem.worker.draft_state": draft_state.value,
            "golem.worker.budget.llm_calls": usage["llm_calls"],
            "golem.worker.budget.tool_calls": usage["tool_calls"],
            "golem.worker.budget.total_tokens": usage["total_tokens"],
            "golem.worker.finalize.skipped": not evidence,
            "golem.worker.finalize.path": finalize_path,
        }
    )

    if not evidence:
        # No page was read and no picture opened, so nothing backs what a finding
        # would say: do not call finalize at all. That is a normal outcome (searches that
        # failed, a budget hit before the first fetch, a model that answered from
        # memory), and the single status derivation still decides the label:
        # ERRORED when the loop itself failed, EMPTY otherwise. The transcript's
        # ToolMessage count is logged as tool_attempts because it includes soft
        # failures, which budget_usage["tool_calls"] also counts; only
        # ``evidence`` tracks successful ones.
        status = _derive_status("", [], [], errored=loop_error, stopped=True)
        logger.info(
            "finalize skipped",
            extra={
                "correlation_id": correlation_id,
                "subtask_id": subtask_id,
                "loop_error": loop_error,
                "draft_state": draft_state.value,
                "status": status.value,
                "tool_attempts": sum(isinstance(m, ToolMessage) for m in transcript),
                "llm_calls": usage["llm_calls"],
                "tool_calls": usage["tool_calls"],
                "tokens": usage["total_tokens"],
            },
        )
        return Finding(
            subtask_id=subtask_id,
            subtask=subtask.objective,
            content="",
            sources=[],
            status=status,
            uncovered=[],
        )

    # Natural end: the loop left a complete draft (a final message with text, no
    # tool calls, not cut by the per-turn cap). Anything else (pending tool calls,
    # a tool result, an empty or truncated turn, a contained failure) means the
    # loop was cut short -> PARTIAL, not OK.
    natural_end = draft_state is DraftState.COMPLETE

    flow: _FinalizeFlow | None
    if accepted is not None:
        # Same result as a finalize call whose first attempt was OK.
        flow = _FinalizeFlow(result=accepted, forced=False, salvage=None)
    else:
        await emitter.emit("synthesizing", "Writing up findings")
        with tracing.span("worker.finalize", kind=tracing.CHAIN):
            flow = await _finalize_with_salvage(
                transcript,
                admission=admission,
                deadline=deadline,
                settings=finalize_settings,
                draft_state=draft_state,
                date_line=date_line,
            )
    tracing.set_attributes(
        {
            "golem.worker.finalize.forced": flow.forced if flow is not None else False,
            # "<attempt 1 outcome>-><attempt 2 outcome>" when the salvage
            # attempt ran and was classified; absent otherwise.
            "golem.worker.finalize.salvage": (
                f"{flow.salvage[0].value}->{flow.salvage[1].value}"
                if flow is not None and flow.salvage is not None
                else None
            ),
        }
    )
    if flow is not None:
        result = flow.result
        finalize_failed = False
        forced = flow.forced
    else:
        # Total transport failure of the finalize call: salvage the loop's own
        # last write-up from the transcript, as before.
        result = _parse_worker_result(_last_assistant_text(transcript))
        finalize_failed = True
        forced = False

    content = result.content
    uncovered = list(result.uncovered)
    if draft_state is DraftState.TRUNCATED and TRUNCATED_TURN_NOTE not in uncovered:
        # A code-authored gap, after the model's own entries: the cut turn is a
        # fact about the run, not something the model had to notice.
        uncovered.append(TRUNCATED_TURN_NOTE)
    status = _derive_status(
        content,
        sources,
        uncovered,
        errored=finalize_failed and not content,
        # A non-OK finalize outcome caps the finding at PARTIAL, the same way a
        # cut-short loop does; the EMPTY/ERRORED floors still apply.
        stopped=(not natural_end) or forced,
        pictures_opened=pictures_opened,
    )
    if flow is not None and flow.salvage is not None:
        from_outcome, to_outcome = flow.salvage
        logger.info(
            "finalize salvage",
            extra={
                "from_outcome": from_outcome.value,
                "to_outcome": to_outcome.value,
                "status": status.value,
            },
        )
    try:
        return Finding(
            subtask_id=subtask_id,
            subtask=subtask.objective,
            content=content,
            sources=sources,
            status=status,
            uncovered=uncovered,
        )
    except ValidationError as exc:
        # The Finding invariant (EMPTY and ERRORED carry no content) is a bug
        # alarm, never control flow: a status derivation that disagrees with it
        # is contained here as an ERRORED finding that keeps the pages read, and
        # the run continues. Only the validator's messages are logged; the
        # offending content is unsourced and never reaches the log.
        logger.error(
            "finding invariant violated",
            extra={
                "correlation_id": correlation_id,
                "subtask_id": subtask_id,
                "status": status.value,
                "content_chars": len(content),
                "source_count": len(sources),
                "error": "; ".join(err["msg"] for err in exc.errors(include_input=False)),
            },
        )
        return _errored_finding(subtask, subtask_id, sources=sources)
