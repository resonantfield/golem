"""The research worker: an isolated ReAct subgraph and its Finding assembly.

A worker investigates one :class:`~golem.agent.research.models.SubtaskSpec` in
isolation. It reuses the M1 ReAct loop (the ``execute_tools`` node and the
``should_continue`` router) but swaps the model node for one that routes through
the :class:`~golem.llm.admission.AdmissionRouter` as a ``worker`` role, filters
tools to the ``research`` tag, and is compiled with no checkpointer so it nests
cleanly under the research graph.

The graph is built once via :func:`build_research_worker` and reused across
rounds; the per-run wall-clock deadline and the worker's display label ride the
invocation ``RunnableConfig`` rather than build-time closures.
:func:`run_worker` drives one worker end to end and assembles a
:class:`~golem.agent.research.models.Finding`, never propagating a single
worker's failure.
"""

import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import StreamWriter
from pydantic import ValidationError

from golem.agent.nodes import (
    _BUDGET_EXHAUSTED_KEY,
    _enforce_call_budget,
    execute_tools,
    should_continue,
)
from golem.agent.prompts import assemble_system_prompt
from golem.agent.research.models import Finding, FindingStatus, Source, SubtaskSpec, WorkerResult
from golem.agent.state import AgentState, BudgetUsage
from golem.config import ResearchLimits, TopologyConfig, TopologyLimits
from golem.exceptions import (
    BackendsExhaustedError,
    ConfigurationError,
    DeadlineExceededError,
    LLMClientError,
)
from golem.llm.admission import AdmissionRouter
from golem.llm.models import ToolSchema
from golem.status import StatusEmitter, StreamingStatusEmitter
from golem.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

RESEARCH_TAG = "research"

# Static worker instructions. golem.md is injected per-invocation as the project
# context (kept short, since it rides into every worker) by run_worker; this
# string carries only the role, the tools, and the WorkerResult contract.
WORKER_SYSTEM_PROMPT = (
    "You are a Golem research worker. You investigate one focused subtask and "
    "report what you found, grounded in pages you actually read.\n\n"
    "You have two tools:\n"
    "- web_search: find candidate sources (titles, URLs, snippets). This is "
    "discovery only; a search hit is not a citable source.\n"
    "- fetch_webpage: read a specific page in full as markdown. Only pages you "
    "fetch count as sources.\n\n"
    "Work the subtask: search for the most relevant pages, read them with "
    "fetch_webpage, and base your answer on what you read. Conclude and report "
    "as soon as you can usefully address the subtask, or when further searching "
    "yields diminishing returns. A focused answer built on a few well-read "
    "sources beats exhaustive coverage. List anything you did not cover in the "
    "`uncovered` field rather than continuing to research it. Do not pad the "
    "answer with unverified claims.\n\n"
    "Your tool and token budget is limited. You will not be told when it is "
    "nearly spent, so favor concluding over marginal additional searches.\n\n"
    "When you are done, send ONE final message with NO tool call: a single JSON "
    "object matching this schema and nothing else.\n\n"
    '{"content": "<your summarized findings for the subtask>", "uncovered": []}\n\n'
    "- content: your answer to the subtask, grounded in the pages you read.\n"
    "- uncovered: gaps you genuinely tried and could not close. Default to an "
    "empty list; only add an entry for a real gap you attempted and failed to "
    'reach, for example ["could not find 2025 figures"]. Do not invent gaps.\n\n'
    "Emit that JSON object as your final answer, once, with no surrounding prose "
    "and no tool call."
)

# Fed back on a parse failure so the worker can repair its final answer.
_REPAIR_INSTRUCTION = (
    "Your previous final answer could not be parsed as the required JSON object. "
    "Reply with ONLY a single corrected JSON object of the form "
    '{"content": "...", "uncovered": []} and nothing else: no prose, no code '
    "fence, no tool call."
)

# Fallback worker call budget used to size a worker's recursion_limit when the
# caller does not pass its own. Mirrors the shipped research worker role budget
# (golem.yaml); callers that hold the live budget should pass worker_max_llm_calls.
_DEFAULT_WORKER_MAX_LLM_CALLS = 12


def _frame_subtask(subtask: SubtaskSpec) -> str:
    """Render a subtask spec as the worker's opening human turn.

    Args:
        subtask: The subtask to investigate.

    Returns:
        A plain-text framing of the subtask's objective, scope, output format,
        and optional source hints.
    """
    parts = [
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


async def call_worker_model(
    state: AgentState,
    *,
    admission: AdmissionRouter,
    tool_schemas: list[ToolSchema] | None,
    emitter: StatusEmitter,
    limits: TopologyLimits,
    deadline: float,
    stream_thinking: bool = True,
) -> dict[str, Any]:  # noqa: ANN401
    """Worker model node: route one LLM call through admission as a worker.

    Mirrors :func:`~golem.agent.nodes.call_model` but routes through the
    admission layer (placement, slot admission, failover) as the ``worker`` role
    and does not prepend a system prompt: the worker's system message is seeded
    at the head of ``state["messages"]`` by :func:`run_worker`, so golem.md stays
    hot per run rather than baked into the build-time graph.

    Args:
        state: Current worker state.
        admission: The admission router; the call is placed as ``worker``.
        tool_schemas: Research tool schemas to bind, or ``None``.
        emitter: Status emitter for worker milestones.
        limits: The per-worker budget.
        deadline: The run's wall-clock deadline; bounds the slot wait.
        stream_thinking: Whether to emit reasoning traces.

    Returns:
        Partial state dict with ``messages``, ``budget_usage``, and
        ``status_updates`` keys.
    """
    usage = state["budget_usage"]

    budget_msg = await _enforce_call_budget(usage, limits, emitter)
    if budget_msg is not None:
        return {"messages": [budget_msg], "budget_usage": usage, "status_updates": []}

    await emitter.emit("thinking", "Researching the subtask...")
    ai_message, token_usage = await admission.chat(
        "worker",
        list(state["messages"]),
        tools=tool_schemas,
        deadline=deadline,
    )

    if stream_thinking:
        reasoning = ai_message.additional_kwargs.get("reasoning_content")
        if reasoning:
            await emitter.emit("thinking", str(reasoning))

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
) -> Any:  # noqa: ANN401 -- CompiledGraph type not exported from langgraph public API
    """Build the reusable research-worker ReAct graph.

    The graph reuses the M1 ``execute_tools`` node and ``should_continue`` router
    and swaps in :func:`call_worker_model` for the model node. Tools are filtered
    to the ``research`` tag and LLM calls route through ``admission`` as the
    ``worker`` role. It is compiled with no checkpointer so it nests cleanly
    under the research graph. The per-run deadline and worker label ride the
    invocation config (see :func:`run_worker`), not build-time closures, since
    one graph is reused across rounds.

    Args:
        registry: The tool registry; ``research``-tagged tools are bound.
        admission: The admission router worker calls route through.
        config: The research topology config (nested limits and stream flag).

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
    tool_schemas = registry.to_schemas(tags={RESEARCH_TAG}) or None
    stream_thinking = config.stream_thinking

    async def worker_agent_node(
        state: AgentState,
        config: RunnableConfig,
        writer: StreamWriter,
    ) -> dict[str, Any]:  # noqa: ANN401
        configurable: dict[str, Any] = config.get("configurable") or {}
        deadline: float = configurable["deadline"]
        emitter = _worker_emitter(writer, config, state.get("correlation_id", "unknown"))
        return await call_worker_model(
            state,
            admission=admission,
            tool_schemas=tool_schemas,
            emitter=emitter,
            limits=worker_limits,
            deadline=deadline,
            stream_thinking=stream_thinking,
        )

    async def worker_tools_node(
        state: AgentState,
        config: RunnableConfig,
        writer: StreamWriter,
    ) -> dict[str, Any]:  # noqa: ANN401
        emitter = _worker_emitter(writer, config, state.get("correlation_id", "unknown"))
        return await execute_tools(state, registry=registry, emitter=emitter, limits=worker_limits)

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", worker_agent_node)
    workflow.add_node("tools", worker_tools_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END, "budget_exceeded": END},
    )
    workflow.add_edge("tools", "agent")

    # No checkpointer: the worker is a stateless subgraph invoked per subtask.
    return workflow.compile()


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


def _parse_worker_result(content: str) -> WorkerResult:
    """Parse a worker's final message into a :class:`WorkerResult`.

    Args:
        content: The raw final-message content.

    Returns:
        The validated :class:`WorkerResult`.

    Raises:
        ValidationError: If the extracted JSON does not match the schema.
        ValueError: If no JSON object could be parsed from the content.
    """
    return WorkerResult.model_validate_json(_extract_json_object(content))


def _message_text(message: BaseMessage) -> str:
    """Return a message's content as a plain string."""
    content = message.content
    return content if isinstance(content, str) else str(content)


async def _repair_worker_result(
    content: str,
    *,
    admission: AdmissionRouter,
    deadline: float,
) -> WorkerResult:
    """Ask the worker to re-emit a valid WorkerResult, then parse it once.

    Args:
        content: The malformed final-message content.
        admission: The admission router for the repair call (worker role).
        deadline: The run's wall-clock deadline.

    Returns:
        The validated :class:`WorkerResult` from the repair attempt.

    Raises:
        ValidationError: If the repaired output still does not match the schema.
        ValueError: If the repaired output still has no parseable JSON object.
    """
    repair_messages: list[BaseMessage] = [
        SystemMessage(content=_REPAIR_INSTRUCTION),
        HumanMessage(content=f"Your previous final answer was:\n\n{content}"),
    ]
    ai_message, _usage = await admission.chat(
        "worker",
        repair_messages,
        deadline=deadline,
        temperature=0.0,
    )
    return _parse_worker_result(_message_text(ai_message))


async def _parse_or_repair(
    message: BaseMessage,
    *,
    admission: AdmissionRouter,
    deadline: float,
) -> tuple[WorkerResult, bool]:
    """Parse the final message, repairing once on a validation failure.

    Args:
        message: The worker's final message.
        admission: The admission router for the repair call.
        deadline: The run's wall-clock deadline.

    Returns:
        A ``(result, failed)`` pair. ``failed`` is ``True`` only when both the
        initial parse and the single repair failed, in which case ``result`` is
        an empty :class:`WorkerResult`.
    """
    text = _message_text(message)
    try:
        return _parse_worker_result(text), False
    except (ValidationError, ValueError):
        logger.warning("worker result failed to parse; attempting one repair")
    try:
        return await _repair_worker_result(text, admission=admission, deadline=deadline), False
    except (ValidationError, ValueError):
        logger.warning("worker result repair failed; treating as errored")
        return WorkerResult(content=""), True


def _derive_status(
    content: str,
    sources: list[Source],
    uncovered: list[str],
    *,
    errored: bool,
) -> FindingStatus:
    """Derive a finding's status from the worker's output.

    Precedence: an error (raised, budget-stopped with no content, or an
    unparseable result) is ``ERRORED``; otherwise no content or no sources is
    ``EMPTY``; otherwise any uncovered gap is ``PARTIAL``; otherwise ``OK``.

    Args:
        content: The worker's summarized answer.
        sources: The citable pages the worker read.
        uncovered: Gaps the worker flagged.
        errored: Whether the worker failed outright.

    Returns:
        The derived :class:`FindingStatus`.
    """
    if errored:
        return FindingStatus.ERRORED
    if not content or not sources:
        return FindingStatus.EMPTY
    if uncovered:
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
    status_writer: StreamWriter | None = None,
    worker_max_llm_calls: int = _DEFAULT_WORKER_MAX_LLM_CALLS,
) -> Finding:
    """Drive one worker end to end and assemble its Finding.

    Seeds an isolated worker state (a system message of the static worker
    instructions plus the per-run golem.md, then the framed subtask as the human
    turn; a fresh zeroed budget; empty sources), invokes the worker graph, parses
    the final :class:`WorkerResult` (repairing once on a validation failure), and
    builds a :class:`Finding`. A worker that raises an admission/transport error,
    stops on its budget, or returns an unparseable result yields an errored
    finding rather than propagating, so one worker can never crash a dispatch
    round.

    Args:
        subtask: The subtask to investigate.
        subtask_id: The graph-assigned UUID7 tying the finding to its subtask.
        worker: The compiled worker graph from :func:`build_research_worker`.
        admission: The admission router (used for the repair retry).
        deadline: The run's wall-clock deadline (loop-clock base).
        correlation_id: The run's correlation id, threaded into worker state.
        project_context: The resolved golem.md content for this run, if any.
        status_writer: The research graph's status writer, threaded into the
            worker config so worker status reaches the run's stream when nested.
            ``None`` when the worker runs standalone (the injected writer is used).
        worker_max_llm_calls: The worker's own LLM-call budget, used to size the
            worker graph's ``recursion_limit`` (``2 * max_llm_calls + 3``) so it is
            not strangled by the supervisor graph's inherited limit. Defaults to
            the shipped research worker budget.

    Returns:
        The assembled :class:`Finding`.
    """
    system_prompt = assemble_system_prompt(WORKER_SYSTEM_PROMPT, project_context)
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=_frame_subtask(subtask)),
    ]
    initial_state: AgentState = {
        "messages": messages,
        "status_updates": [],
        "correlation_id": correlation_id,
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

    try:
        final_state = await worker.ainvoke(initial_state, config=config)
    except (BackendsExhaustedError, DeadlineExceededError, LLMClientError) as exc:
        # One worker failing must never crash a dispatch round: an admission or
        # transport failure becomes an errored finding. LLMClientError (a
        # reachable backend's HTTP error) is included alongside the admission
        # exceptions so a single bad worker call cannot propagate. Log the actual
        # cause (type, message, traceback, and any chained transport error) so the
        # resulting errored Finding is diagnosable from the server logs.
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

    sources: list[Source] = list(final_state.get("sources", []))
    last = final_state["messages"][-1]

    # A budget stop replaces the final message with the budget notice (no
    # WorkerResult); that is an errored finding with no content.
    if isinstance(last, AIMessage) and last.additional_kwargs.get(_BUDGET_EXHAUSTED_KEY):
        logger.info("worker stopped on budget", extra={"subtask_id": subtask_id})
        return _errored_finding(subtask, subtask_id, sources=sources)

    result, parse_failed = await _parse_or_repair(last, admission=admission, deadline=deadline)
    status = _derive_status(result.content, sources, result.uncovered, errored=parse_failed)
    return Finding(
        subtask_id=subtask_id,
        subtask=subtask.objective,
        content=result.content,
        sources=sources,
        status=status,
        uncovered=result.uncovered,
    )
