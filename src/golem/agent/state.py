"""Agent state definitions for LangGraph topologies."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from golem.agent.research.models import Source
from golem.status import StatusEvent


class BudgetUsage(TypedDict):
    """Tracks resource consumption for budget enforcement.

    Args:
        llm_calls: Number of LLM calls made so far.
        tool_calls: Number of tool calls made so far.
        total_tokens: Total tokens consumed (prompt + completion).
    """

    llm_calls: int
    tool_calls: int
    total_tokens: int


class AgentState(TypedDict):
    """Base state for all topologies.

    Args:
        messages: Conversation history. Uses LangGraph's ``add_messages``
            reducer for deduplication and append semantics.
        status_updates: Intermediate status events emitted during execution.
            Uses ``operator.add`` so each node's updates are concatenated.
        correlation_id: Request-scoped identifier for log correlation.
        date_line: The line stating today's date, computed once per request in
            the API layer so every call of a run sends the same text.
        budget_usage: Running tally of resource consumption.
        sources: Pages fetched during the run that may be cited. Uses
            ``operator.add`` to accumulate. Only ``fetch_webpage`` adds any. A
            research worker turns them into its finding's sources; golem-quick
            accumulates them too when ``fetch_webpage`` is registered, but
            nothing in the react path reads them.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    status_updates: Annotated[list[StatusEvent], operator.add]
    correlation_id: str
    date_line: str
    budget_usage: BudgetUsage
    sources: Annotated[list[Source], operator.add]
