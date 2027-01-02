"""ReAct node functions for the LangGraph agent loop.

Node functions are plain async functions that receive state and dependencies
via keyword arguments. The graph builder closes over the dependencies so
LangGraph sees the standard ``(state) -> dict`` signature.
"""

import asyncio
import json
import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import ToolCall

from golem import tracing
from golem.agent.prompts import merge_client_instructions
from golem.agent.research.models import Source
from golem.agent.state import AgentState, BudgetUsage
from golem.config import TopologyLimits
from golem.exceptions import ToolNotFoundError
from golem.llm.client import LLMClient
from golem.llm.models import ToolSchema
from golem.status import StatusEmitter
from golem.tools.base import ToolImage, ToolResult
from golem.tools.fetch_webpage import PROVENANCE_REJECTION
from golem.tools.registry import ToolRegistry
from golem.tools.view_image import VIEW_IMAGE_TOOL
from golem.tracing import SpanAttributes

logger = logging.getLogger(__name__)

# Sentinel stored in AIMessage.additional_kwargs when call_model hits a budget
# limit so that should_continue can distinguish a budget stop from a normal end.
_BUDGET_EXHAUSTED_KEY = "budget_exhausted"

# Opens the text in front of every picture a tool returned. The worker's transcript
# code recognizes the message that carries them by it.
TOOL_IMAGE_MARKER = "[tool image]"

# A tool name the model invented can be arbitrarily long; this much of it is
# quoted back to the model and shown in the status lines.
_UNKNOWN_TOOL_NAME_CHARS = 80
# The span of a call to a tool that does not exist. Fixed, so a model-invented
# name never becomes a span name; the requested name stays in ``tool.name``.
_UNKNOWN_TOOL_SPAN = "tool.unknown"


def _args_summary(args: dict[str, Any]) -> str:  # noqa: ANN401
    """Return a short human-readable summary of tool arguments."""
    try:
        return json.dumps(args, ensure_ascii=False)[:120]
    except (TypeError, ValueError):
        return str(args)[:120]


def _unknown_tool_error(name: str, offered: Sequence[str]) -> str:
    """Return the error text for a call to a tool that does not exist.

    Args:
        name: The tool name the model produced.
        offered: The names of the tools the model was offered in this run.

    Returns:
        The error, naming the (cut) requested tool and the offered ones. The
        tool message the model receives is this text behind ``Error: ``.
    """
    names = ", ".join(offered) or "none"
    return (
        f"there is no tool named '{name[:_UNKNOWN_TOOL_NAME_CHARS]}'. "
        f"Available tools: {names}. Call one of those, or answer without a tool call."
    )


def _sources_json(sources: list[Source]) -> str | None:
    """Render a tool result's citable sources for its span, or ``None`` when empty."""
    if not sources:
        return None
    return json.dumps(
        [source.model_dump(mode="json", include={"url", "title", "origin"}) for source in sources],
        ensure_ascii=False,
    )


def _system_text(message: SystemMessage) -> str:
    """Return a system message's text, joining the text blocks of list content."""
    content = message.content
    if isinstance(content, str):
        return content
    # List content may mix strings and typed blocks; only text belongs in a
    # merged system prompt, so non-text blocks are dropped rather than repr'd.
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def _build_model_messages(system_prompt: str, messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return the outbound message list with exactly one leading system message.

    Any system messages from the chat client are removed from their positions
    and merged beneath Golem's prompt via :func:`merge_client_instructions`, so
    the backend always receives a single system message at index 0. The relative
    order of every other message is preserved. The agent state is not modified.

    Args:
        system_prompt: Golem's assembled system prompt.
        messages: The conversation from the agent state.

    Returns:
        A new list: the merged system message followed by the non-system turns.
    """
    client_system = [m for m in messages if isinstance(m, SystemMessage)]
    turns = [m for m in messages if not isinstance(m, SystemMessage)]
    client_texts = [_system_text(m) for m in client_system]
    if client_system:
        # Lengths, not content: client system text can carry Memory/PII.
        logger.debug(
            "Merging client system messages",
            extra={
                "count": len(client_system),
                "chars": [len(text) for text in client_texts],
            },
        )
    merged = merge_client_instructions(system_prompt, client_texts)
    return [SystemMessage(content=merged), *turns]


async def _enforce_call_budget(
    usage: BudgetUsage,
    limits: TopologyLimits,
    emitter: StatusEmitter,
) -> AIMessage | None:
    """Return a budget-stop message if a per-call budget is exhausted, else None.

    Checks the LLM-call and token budgets before an LLM call. On exhaustion it
    emits a ``budget_warning`` and returns an ``AIMessage`` tagged with
    :data:`_BUDGET_EXHAUSTED_KEY` so :func:`should_continue` routes the loop to
    its end. Used by :func:`call_model` only; the research worker's model node
    does not call it, because the worker loop's routers enforce its budget and
    route to the finalize phase instead.

    Args:
        usage: The current budget tally.
        limits: The budget caps for this agent.
        emitter: Status emitter used to surface the budget warning.

    Returns:
        A budget-stop ``AIMessage`` if a budget is exhausted, otherwise ``None``.
    """
    if usage["llm_calls"] >= limits.max_llm_calls:
        logger.warning("LLM call budget exhausted", extra={"usage": usage})
        await emitter.emit("budget_warning", "LLM call budget exhausted.")
        return AIMessage(
            content="I have reached the maximum number of LLM calls for this request.",
            additional_kwargs={_BUDGET_EXHAUSTED_KEY: True},
        )
    if usage["total_tokens"] >= limits.max_total_tokens:
        logger.warning("Token budget exhausted", extra={"usage": usage})
        await emitter.emit("budget_warning", "Token budget exhausted.")
        return AIMessage(
            content="I have reached the maximum token budget for this request.",
            additional_kwargs={_BUDGET_EXHAUSTED_KEY: True},
        )
    return None


async def call_model(
    state: AgentState,
    *,
    client: LLMClient,
    system_prompt: str,
    tool_schemas: list[ToolSchema] | None,
    emitter: StatusEmitter,
    limits: TopologyLimits,
    stream_thinking: bool = True,
) -> dict[str, Any]:  # noqa: ANN401
    """Call the LLM and return state updates.

    Steps:
    1. Check LLM-call and token budgets; return a budget-warning message if
       either is exhausted.
    2. Prepend a SystemMessage to the conversation, merging any client
       system messages into it (see :func:`_build_model_messages`).
    3. Emit a ``"thinking"`` status event.
    4. Call ``client.chat()`` with the assembled messages, including the
       model's own thinking from the earlier steps of this request.
    5. If reasoning content is present and ``stream_thinking`` is True,
       emit it as a ``"thinking"`` status event.
    6. Update ``budget_usage`` with the latest token counts.
    7. Return updated ``messages``, ``budget_usage``, and ``status_updates``.

    Args:
        state: Current agent state.
        client: LLM client to call.
        system_prompt: Assembled system prompt string.
        tool_schemas: Tool schemas to bind, or ``None`` for no tools.
        emitter: Status emitter for intermediate updates.
        limits: Resource budget limits for this topology.
        stream_thinking: Whether to emit reasoning traces as status events.

    Returns:
        Partial state dict with ``messages``, ``budget_usage``, and
        ``status_updates`` keys.
    """
    usage = state["budget_usage"]

    budget_msg = await _enforce_call_budget(usage, limits, emitter)
    if budget_msg is not None:
        tracing.set_attributes({"golem.budget_exhausted": True})
        return {
            "messages": [budget_msg],
            "budget_usage": usage,
            "status_updates": [],
        }

    messages = _build_model_messages(system_prompt, state["messages"])

    await emitter.emit("thinking", "Calling LLM...")
    logger.debug("Calling LLM", extra={"backend": client.backend_name})

    ai_message, token_usage = await client.chat(
        messages,
        tools=tool_schemas,
        keep_thinking=True,
    )

    if stream_thinking:
        reasoning = ai_message.additional_kwargs.get("reasoning_content")
        if reasoning:
            await emitter.emit("thinking", str(reasoning).strip())

    updated_usage: BudgetUsage = {
        "llm_calls": usage["llm_calls"] + 1,
        "tool_calls": usage["tool_calls"],
        "total_tokens": usage["total_tokens"] + token_usage.total_tokens,
    }

    return {
        "messages": [ai_message],
        "budget_usage": updated_usage,
        "status_updates": [],
    }


def offered_tool_schemas(
    registry: ToolRegistry, *, vision: bool, tags: set[str] | None = None
) -> list[ToolSchema]:
    """Return the schemas of the tools to offer a model.

    Args:
        registry: The tool registry.
        vision: Whether a backend that serves the model can see images. If not,
            ``view_image`` is left out.
        tags: Only tools with one of these tags, or ``None`` for all.

    Returns:
        The schemas, in registration order.
    """
    return [
        schema
        for schema in registry.to_schemas(tags=tags)
        if vision or schema.function["name"] != VIEW_IMAGE_TOOL
    ]


def offers_view_image(
    registry: ToolRegistry, *, vision: bool, tags: set[str] | None = None
) -> bool:
    """Return whether :func:`offered_tool_schemas` offers ``view_image``."""
    schemas = offered_tool_schemas(registry, vision=vision, tags=tags)
    return any(schema.function["name"] == VIEW_IMAGE_TOOL for schema in schemas)


def _image_message(images: Sequence[ToolImage]) -> HumanMessage:
    """Return the message that shows a turn's pictures to the model.

    Args:
        images: The pictures, in the order of the tool calls.

    Returns:
        One user message with, for each picture, a text part naming its address,
        and the region if only a part is shown, and the picture itself.
    """
    parts: list[str | dict[str, Any]] = []
    for image in images:
        shown = image.url if image.region is None else f"{image.url}, {image.region}"
        parts.append({"type": "text", "text": f"{TOOL_IMAGE_MARKER} {shown}"})
        parts.append({"type": "image_url", "image_url": {"url": image.data_uri}})
    return HumanMessage(content=parts)


async def execute_tools(
    state: AgentState,
    *,
    registry: ToolRegistry,
    emitter: StatusEmitter,
    limits: TopologyLimits,
    offered_tools: Sequence[str] | None = None,
) -> dict[str, Any]:  # noqa: ANN401
    """Execute all tool calls from the last AIMessage concurrently.

    Steps:
    1. Extract ``tool_calls`` from the last ``AIMessage`` in state.
    2. Check the tool-call budget; return error ToolMessages if exhausted.
    3. For each tool call concurrently (via ``asyncio.gather``):
       a. Emit a ``"tool_call"`` status event.
       b. Invoke the tool via ``registry.invoke``.
       c. Emit a ``"tool_result"`` status event.
       d. Build a ``ToolMessage`` with the result.
    4. Append one ``HumanMessage`` with every picture the tools returned, if any
       (see :data:`TOOL_IMAGE_MARKER`). A tool message cannot carry one.
    5. Update ``budget_usage`` (every call is charged except a first-time
       provenance rejection, ``PROVENANCE_REJECTION``, which is refused before
       any network call, and a call to a tool that does not exist; a repeat
       rejection, an unconfigured-service message, and argument validation
       failures are charged even though they make no call) and return state
       updates.

    A tool name that is not registered does not end the run: the call becomes
    a failed tool result telling the model which tools it was offered, and the
    loop continues.

    Args:
        state: Current agent state.
        registry: Tool registry to invoke tools from.
        emitter: Status emitter for intermediate updates.
        limits: Resource budget limits for this topology.
        offered_tools: The names of the tools the model was offered in this
            run, listed in the unknown-tool error. ``None`` means every
            registered tool.

    Returns:
        Partial state dict with ``messages``, ``budget_usage``, and
        ``status_updates`` keys.
    """
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):
        logger.warning("execute_tools called but last message is not AIMessage")
        return {"messages": [], "budget_usage": state["budget_usage"], "status_updates": []}

    tool_calls = last_message.tool_calls or []
    usage = state["budget_usage"]

    if usage["tool_calls"] >= limits.max_tool_calls:
        logger.warning("Tool call budget exhausted", extra={"usage": usage})
        await emitter.emit("budget_warning", "Tool call budget exhausted.")
        if tracing.is_active():
            # One span per refused call, so a trace shows what the model asked
            # for and why nothing ran. A refusal is not an error of the tool.
            for tc in tool_calls:
                with tracing.tool_span(tc["name"], call_id=tc["id"], raw_args=tc["args"]):
                    tracing.set_attributes(
                        {
                            SpanAttributes.OUTPUT_VALUE: "Tool call budget exhausted.",
                            "golem.tool.refused": "tool_budget_exhausted",
                        }
                    )
        error_messages = [
            ToolMessage(
                content="Tool call budget exhausted.",
                tool_call_id=tc["id"],
                name=tc["name"],
            )
            for tc in tool_calls
        ]
        return {
            "messages": error_messages,
            "budget_usage": usage,
            "status_updates": [],
        }

    async def _invoke_one(tc: ToolCall) -> tuple[ToolMessage, ToolResult, bool]:
        name: str = tc["name"]
        args: dict[str, Any] = tc["args"]  # noqa: ANN401
        call_id: str = tc["id"] or ""

        # Registered names are short; the cut only bites on a name the model
        # invented, which must not flood the status stream.
        shown_name = name[:_UNKNOWN_TOOL_NAME_CHARS]
        await emitter.emit("tool_call", f"{shown_name}({_args_summary(args)})")
        # The span covers the whole invoke, including an external tool's permit
        # wait and re-probe: the time the agent waited, not service time.
        with tracing.tool_span(name, call_id=tc["id"], raw_args=args) as sp:
            known = True
            try:
                result = await registry.invoke(name, args, emitter)
            except ToolNotFoundError:
                # The model invented a tool name. That is the model's mistake,
                # not a broken run: tell it what exists and let the loop go on.
                known = False
                offered = (
                    [tool.metadata.name for tool in registry.list_tools()]
                    if offered_tools is None
                    else offered_tools
                )
                logger.warning(
                    "Model called a tool that does not exist",
                    extra={"tool": shown_name, "offered": list(offered)},
                )
                tracing.rename_current(_UNKNOWN_TOOL_SPAN)
                result = ToolResult(
                    success=False, data="", error=_unknown_tool_error(name, offered)
                )
            content = result.data if result.success else f"Error: {result.error}"
            # A provenance rejection is refused before any network call, so it
            # costs nothing to bill for. Charging it would push a worker toward
            # silence for attempting something the harness stopped before the wire.
            # A call to a tool that does not exist ran nothing either.
            billable = known and result.error != PROVENANCE_REJECTION
            if sp is not None:
                tracing.record_tool_result(
                    sp,
                    output=content,
                    success=result.success,
                    error=result.error,
                    sources_json=_sources_json(result.sources),
                )
                tracing.set_attributes({"golem.tool.billed": billable})
        status = "success" if result.success else f"error: {result.error}"
        await emitter.emit("tool_result", f"{shown_name} -> {status}")

        return (
            ToolMessage(content=content, tool_call_id=call_id, name=name),
            result,
            billable,
        )

    results = await asyncio.gather(*[_invoke_one(tc) for tc in tool_calls])
    messages: list[BaseMessage] = [message for message, _, _ in results]
    images = [image for _, result, _ in results for image in result.images]
    if images:
        messages.append(_image_message(images))
    # Accumulate citable sources read by the tools this round. Only fetch_webpage
    # returns any; golem-quick binds every registered tool, so it accumulates
    # them too when fetch_webpage is registered, but nothing in the react path
    # reads them.
    sources: list[Source] = [source for _, result, _ in results for source in result.sources]
    billable_calls = sum(1 for _, _, billable in results if billable)

    updated_usage: BudgetUsage = {
        "llm_calls": usage["llm_calls"],
        "tool_calls": usage["tool_calls"] + billable_calls,
        "total_tokens": usage["total_tokens"],
    }

    return {
        "messages": messages,
        "budget_usage": updated_usage,
        "status_updates": [],
        "sources": sources,
    }


def should_continue(state: AgentState) -> str:
    """Routing function for the ReAct loop.

    Returns:
        ``"budget_exceeded"`` if the last AIMessage carries a budget-exhausted
        flag set by :func:`call_model`.
        ``"tools"`` if the last message is an AIMessage with pending tool calls.
        ``"end"`` otherwise (final response or non-AI message).
    """
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        return "end"
    if last.additional_kwargs.get(_BUDGET_EXHAUSTED_KEY):
        return "budget_exceeded"
    if last.tool_calls:
        return "tools"
    return "end"
