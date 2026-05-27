"""Status event system for streaming intermediate agent state to the user.

StatusEmitter is a Protocol so any class satisfying the interface can be
injected into nodes and tools without inheriting from a common base.
"""

import asyncio
import logging
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from uuid_utils import uuid7

logger = logging.getLogger(__name__)

# Valid event types, kept as a Literal so pydantic validates them at runtime.
EventType = Literal[
    "thinking",
    "tool_call",
    "tool_result",
    "delegating",
    "speaking",
    "synthesizing",
    "error",
    "budget_warning",
]


def new_correlation_id() -> str:
    """Generate a new UUID7-based correlation ID.

    UUID7 is time-ordered, which makes log correlation easier than UUID4.

    Returns:
        A string representation of a UUID7.
    """
    return str(uuid7())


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
    """Production implementation. Pushes events to an async queue for SSE.

    Args:
        queue: The async queue to push StatusEvent objects onto.
        agent_name: Display name of the agent emitting events.
        agent_role: Role of the agent.
        correlation_id: Request-scoped identifier for log correlation.
    """

    def __init__(
        self,
        queue: asyncio.Queue[StatusEvent],
        agent_name: str,
        agent_role: str,
        correlation_id: str,
    ) -> None:
        self._queue = queue
        self._agent_name = agent_name
        self._agent_role = agent_role
        self._correlation_id = correlation_id

    async def emit(self, event_type: str, summary: str) -> None:
        """Push a StatusEvent onto the queue.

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
        await self._queue.put(event)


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
