"""ReAct graph builder for the M1 single-agent topology."""

import logging
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import StreamWriter

from golem import tracing
from golem.agent.nodes import (
    call_model,
    execute_tools,
    offered_tool_schemas,
    should_continue,
)
from golem.agent.prompts import assemble_system_prompt
from golem.agent.state import AgentState
from golem.config import GolemConfig, TopologyConfig, TopologyLimits
from golem.exceptions import ConfigurationError
from golem.llm.router import ModelRouter
from golem.status import StatusEmitter, StreamingStatusEmitter
from golem.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

REACT_SYSTEM_PROMPT = (
    "You are Golem, a helpful AI assistant. You have access to tools "
    "that you can use to answer questions and complete tasks.\n\n"
    "When you need information you don't have, use the available tools. "
    "When you have enough information to answer, respond directly.\n\n"
    "Always be accurate. If you are unsure about something and have a tool "
    "that could help, use it rather than guessing."
)


def build_react_graph(
    registry: ToolRegistry,
    router: ModelRouter,
    config: TopologyConfig,
    golem_config: GolemConfig,
) -> Any:  # noqa: ANN401 -- CompiledGraph type not exported from langgraph public API
    """Build and return a compiled ReAct agent graph.

    The graph has two nodes:

    - ``"agent"``: calls the LLM with tools bound.
    - ``"tools"``: executes tool calls from the LLM response.

    Conditional edges from ``"agent"``:

    - ``"tools"`` if the response contains tool calls.
    - ``END`` on final response or budget exhaustion.

    ``"tools"`` always returns to ``"agent"`` to continue the loop.

    Dependencies (client, registry, emitter) are closed over via inner
    async functions so LangGraph sees the standard ``(state) -> dict``
    node signature.

    Args:
        registry: Tool registry with all available tools.
        router: Model router used to select the LLM backend.
        config: Topology-level configuration (limits, role mappings, etc.).
        golem_config: Root Golem configuration.

    Returns:
        A compiled LangGraph ``StateGraph`` ready for ``ainvoke`` or
        ``astream_events``.
    """
    # role_backends values widened to ``str | list[str]`` for the research
    # worker role; the react builder uses a single ``default`` backend name.
    default_backend = config.role_backends["default"]
    if not isinstance(default_backend, str):
        raise ConfigurationError(
            "The 'react' builder requires a single 'default' backend name, got "
            f"a list: {default_backend!r}"
        )
    client = router.get(default_backend)

    project_context: str | None = None
    if golem_config.project_context_file and golem_config.project_context_file.exists():
        project_context = golem_config.project_context_file.read_text()
        logger.debug(
            "Loaded project context",
            extra={"path": str(golem_config.project_context_file)},
        )

    vision = "vision" in client.capabilities
    tool_schemas = offered_tool_schemas(registry, vision=vision) or None
    offered_tools = [str(schema.function["name"]) for schema in tool_schemas or []]
    # limits widened to a union for the research builder; react uses the flat shape.
    limits = config.limits
    if not isinstance(limits, TopologyLimits):
        raise ConfigurationError(
            "The 'react' builder requires the flat limits shape (TopologyLimits), "
            f"got: {type(limits).__name__}"
        )
    stream_thinking = config.stream_thinking

    def _make_emitter(writer: StreamWriter, correlation_id: str) -> StatusEmitter:
        return StreamingStatusEmitter(
            writer=writer,
            agent_name="golem",
            agent_role="default",
            correlation_id=correlation_id,
        )

    async def agent_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _make_emitter(writer, state.get("correlation_id", "unknown"))
        # Assembled per call, not at build time: the graph lives as long as the
        # process, so a date fixed here would go stale after a day.
        system_prompt = assemble_system_prompt(
            REACT_SYSTEM_PROMPT, project_context, state.get("date_line", "")
        )
        with tracing.span("quick.agent", kind=tracing.CHAIN):
            return await call_model(
                state,
                client=client,
                system_prompt=system_prompt,
                tool_schemas=tool_schemas,
                emitter=emitter,
                limits=limits,
                stream_thinking=stream_thinking,
            )

    async def tools_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:  # noqa: ANN401
        emitter = _make_emitter(writer, state.get("correlation_id", "unknown"))
        with tracing.span("quick.tools", kind=tracing.CHAIN):
            return await execute_tools(
                state,
                registry=registry,
                emitter=emitter,
                limits=limits,
                offered_tools=offered_tools,
            )

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END, "budget_exceeded": END},
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=MemorySaver())
