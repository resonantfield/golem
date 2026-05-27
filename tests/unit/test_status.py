"""Unit tests for golem.status."""

import asyncio
from datetime import UTC

import pytest
from pydantic import ValidationError

from golem.status import (
    CollectingStatusEmitter,
    StatusEvent,
    StreamingStatusEmitter,
    new_correlation_id,
)


class TestStatusEvent:
    """Tests for StatusEvent."""

    def test_creation_with_valid_event_type(self) -> None:
        """StatusEvent can be created with a valid event_type."""
        event = StatusEvent(
            agent_name="agent",
            agent_role="default",
            event_type="thinking",
            summary="Processing the request",
            correlation_id="abc-123",
        )
        assert event.agent_name == "agent"
        assert event.event_type == "thinking"
        assert event.summary == "Processing the request"

    def test_invalid_event_type_raises_validation_error(self) -> None:
        """StatusEvent raises pydantic ValidationError for an unknown event_type."""
        with pytest.raises(ValidationError):
            StatusEvent(
                agent_name="agent",
                agent_role="default",
                event_type="nonexistent_type",  # type: ignore[arg-type]
                summary="test",
                correlation_id="abc-123",
            )

    def test_all_valid_event_types_accepted(self) -> None:
        """All seven valid event types are accepted without error."""
        valid_types = [
            "thinking",
            "tool_call",
            "tool_result",
            "delegating",
            "speaking",
            "synthesizing",
            "error",
            "budget_warning",
        ]
        for event_type in valid_types:
            event = StatusEvent(
                agent_name="agent",
                agent_role="default",
                event_type=event_type,  # type: ignore[arg-type]
                summary="test",
                correlation_id="abc-123",
            )
            assert event.event_type == event_type

    def test_timestamp_is_utc(self) -> None:
        """Default timestamp is timezone-aware UTC."""
        event = StatusEvent(
            agent_name="agent",
            agent_role="default",
            event_type="thinking",
            summary="test",
            correlation_id="abc-123",
        )
        assert event.timestamp.tzinfo is not None
        assert event.timestamp.tzinfo == UTC

    def test_correlation_id_stored(self) -> None:
        """correlation_id is stored on the event."""
        event = StatusEvent(
            agent_name="agent",
            agent_role="default",
            event_type="thinking",
            summary="test",
            correlation_id="my-correlation-id",
        )
        assert event.correlation_id == "my-correlation-id"


class TestCollectingStatusEmitter:
    """Tests for CollectingStatusEmitter."""

    async def test_emit_appends_event(self) -> None:
        """emit() appends a StatusEvent to self.events."""
        emitter = CollectingStatusEmitter()
        await emitter.emit("thinking", "Processing")
        assert len(emitter.events) == 1
        assert emitter.events[0].summary == "Processing"

    async def test_multiple_emits_append_in_order(self) -> None:
        """Multiple emit() calls append events in order."""
        emitter = CollectingStatusEmitter()
        await emitter.emit("thinking", "first")
        await emitter.emit("tool_call", "second")
        await emitter.emit("tool_result", "third")
        assert len(emitter.events) == 3
        assert emitter.events[0].event_type == "thinking"
        assert emitter.events[1].event_type == "tool_call"
        assert emitter.events[2].event_type == "tool_result"

    async def test_event_has_correct_agent_name(self) -> None:
        """Emitted events carry the agent_name set at construction."""
        emitter = CollectingStatusEmitter(agent_name="Researcher")
        await emitter.emit("thinking", "test")
        assert emitter.events[0].agent_name == "Researcher"

    async def test_event_has_correct_agent_role(self) -> None:
        """Emitted events carry the agent_role set at construction."""
        emitter = CollectingStatusEmitter(agent_role="supervisor")
        await emitter.emit("thinking", "test")
        assert emitter.events[0].agent_role == "supervisor"

    async def test_event_has_correct_correlation_id(self) -> None:
        """Emitted events carry the correlation_id set at construction."""
        emitter = CollectingStatusEmitter(correlation_id="req-xyz-999")
        await emitter.emit("thinking", "test")
        assert emitter.events[0].correlation_id == "req-xyz-999"

    async def test_starts_with_empty_events(self) -> None:
        """A freshly constructed emitter has no events."""
        emitter = CollectingStatusEmitter()
        assert emitter.events == []


class TestStreamingStatusEmitter:
    """Tests for StreamingStatusEmitter."""

    async def test_emit_puts_event_on_queue(self) -> None:
        """emit() puts a StatusEvent onto the queue."""
        queue: asyncio.Queue[StatusEvent] = asyncio.Queue()
        emitter = StreamingStatusEmitter(
            queue=queue,
            agent_name="agent",
            agent_role="default",
            correlation_id="corr-1",
        )
        await emitter.emit("thinking", "Processing")
        assert queue.qsize() == 1
        event = queue.get_nowait()
        assert isinstance(event, StatusEvent)
        assert event.summary == "Processing"

    async def test_emit_event_has_correct_fields(self) -> None:
        """Event on queue has all fields set from emitter configuration."""
        queue: asyncio.Queue[StatusEvent] = asyncio.Queue()
        emitter = StreamingStatusEmitter(
            queue=queue,
            agent_name="MyAgent",
            agent_role="worker",
            correlation_id="corr-42",
        )
        await emitter.emit("tool_call", "Calling calculator")
        event = queue.get_nowait()
        assert event.agent_name == "MyAgent"
        assert event.agent_role == "worker"
        assert event.correlation_id == "corr-42"
        assert event.event_type == "tool_call"
        assert event.summary == "Calling calculator"

    async def test_multiple_emits_fill_queue_in_order(self) -> None:
        """Multiple emit() calls put events onto the queue in order."""
        queue: asyncio.Queue[StatusEvent] = asyncio.Queue()
        emitter = StreamingStatusEmitter(
            queue=queue,
            agent_name="agent",
            agent_role="default",
            correlation_id="corr-1",
        )
        await emitter.emit("thinking", "first")
        await emitter.emit("tool_call", "second")
        assert queue.qsize() == 2
        first = queue.get_nowait()
        second = queue.get_nowait()
        assert first.summary == "first"
        assert second.summary == "second"

    async def test_end_to_end_with_real_queue(self) -> None:
        """End-to-end: emit and consume events from a real asyncio.Queue."""
        queue: asyncio.Queue[StatusEvent] = asyncio.Queue()
        emitter = StreamingStatusEmitter(
            queue=queue,
            agent_name="e2e-agent",
            agent_role="default",
            correlation_id="e2e-corr",
        )

        await emitter.emit("thinking", "start")
        await emitter.emit("speaking", "done")

        collected: list[StatusEvent] = []
        while not queue.empty():
            collected.append(await queue.get())

        assert len(collected) == 2
        assert collected[0].event_type == "thinking"
        assert collected[1].event_type == "speaking"


class TestNewCorrelationId:
    """Tests for new_correlation_id."""

    def test_returns_string(self) -> None:
        """new_correlation_id returns a string."""
        cid = new_correlation_id()
        assert isinstance(cid, str)

    def test_returns_non_empty_string(self) -> None:
        """new_correlation_id returns a non-empty string."""
        cid = new_correlation_id()
        assert len(cid) > 0

    def test_returns_unique_values(self) -> None:
        """Successive calls return different values."""
        ids = {new_correlation_id() for _ in range(20)}
        assert len(ids) == 20
