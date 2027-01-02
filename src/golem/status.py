"""Status event system for streaming intermediate agent state to the user.

StatusEmitter is a Protocol so any class satisfying the interface can be
injected into nodes and tools without inheriting from a common base.
"""

import logging
from datetime import UTC, datetime
from typing import Literal, Protocol

import structlog
from langgraph.types import StreamWriter
from pydantic import BaseModel, Field
from uuid_utils import uuid7

logger = logging.getLogger(__name__)

# Valid event types, kept as a Literal so pydantic validates them at runtime.
# Every type is a status line except "interim_report", whose summary is text the
# API layer sends as part of the answer.
EventType = Literal[
    "thinking",
    "tool_call",
    "tool_result",
    "delegating",
    "speaking",
    "synthesizing",
    "error",
    "budget_warning",
    "interim_report",
]


def new_correlation_id() -> str:
    """Generate a new UUID7-based correlation ID.

    UUID7 is time-ordered, which makes log correlation easier than UUID4.

    Returns:
        A string representation of a UUID7.
    """
    return str(uuid7())


def current_correlation_id() -> str:
    """Return the correlation ID bound to the current request context.

    Reads the ``correlation_id`` bound via ``structlog.contextvars`` (set
    by the request middleware). Falls back to generating a fresh ID when
    none is bound, so callers outside a request context still get a usable
    value.

    Returns:
        The bound correlation ID, or a newly generated one if unbound.
    """
    bound = structlog.contextvars.get_contextvars().get("correlation_id")
    if isinstance(bound, str):
        return bound
    return new_correlation_id()


class StatusEvent(BaseModel):
    """A single intermediate status update, streamed to the user.

    Args:
        agent_name: Display name of the agent emitting the event.
        agent_role: Role of the agent (e.g. ``"default"``, ``"supervisor"``).
        event_type: Semantic category of the event.
        summary: Human-readable description of what is happening.
        timestamp: UTC timestamp of when the event was created.
        correlation_id: Request-scoped identifier for log correlation.
    """

    agent_name: str
    agent_role: str
    event_type: EventType
    summary: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    correlation_id: str


class StatusEmitter(Protocol):
    """Protocol for emitting status events. Injected into nodes and tools.

    Using a Protocol (not ABC) means any class that implements ``emit``
    satisfies the interface without requiring inheritance.
    """

    async def emit(self, event_type: str, summary: str) -> None:
        """Emit a status event.

        Args:
            event_type: Semantic category of the event.
            summary: Human-readable description of what is happening.
        """
        ...


class StreamingStatusEmitter:
    """Production implementation. Emits events to a LangGraph custom stream.

    Wraps the ``StreamWriter`` that LangGraph injects into a node. Each
    ``emit`` call pushes a ``StatusEvent`` onto the custom stream, where
    the SSE layer consumes it via ``graph.astream(stream_mode="custom")``.

    Args:
        writer: The LangGraph stream writer to push StatusEvent objects to.
        agent_name: Display name of the agent emitting events.
        agent_role: Role of the agent.
        correlation_id: Request-scoped identifier for log correlation.
    """

    def __init__(
        self,
        writer: StreamWriter,
        agent_name: str,
        agent_role: str,
        correlation_id: str,
    ) -> None:
        self._writer = writer
        self._agent_name = agent_name
        self._agent_role = agent_role
        self._correlation_id = correlation_id

    async def emit(self, event_type: str, summary: str) -> None:
        """Push a StatusEvent onto the LangGraph custom stream.

        Args:
            event_type: Semantic category of the event.
            summary: Human-readable description of what is happening.
        """
        event = StatusEvent(
            agent_name=self._agent_name,
            agent_role=self._agent_role,
            event_type=event_type,
            summary=summary,
            correlation_id=self._correlation_id,
        )
        self._writer(event)


class CollectingStatusEmitter:
    """Test implementation. Collects events in a list for assertions.

    Args:
        agent_name: Display name of the agent emitting events.
        agent_role: Role of the agent.
        correlation_id: Request-scoped identifier for log correlation.
    """

    def __init__(
        self,
        agent_name: str = "test",
        agent_role: str = "test",
        correlation_id: str = "test-id",
    ) -> None:
        self.events: list[StatusEvent] = []
        self._agent_name = agent_name
        self._agent_role = agent_role
        self._correlation_id = correlation_id

    async def emit(self, event_type: str, summary: str) -> None:
        """Append a StatusEvent to the events list.

        Args:
            event_type: Semantic category of the event.
            summary: Human-readable description of what is happening.
        """
        event = StatusEvent(
            agent_name=self._agent_name,
            agent_role=self._agent_role,
            event_type=event_type,
            summary=summary,
            correlation_id=self._correlation_id,
        )
        self.events.append(event)
