"""Tests for golem.api.streaming."""

import json

from golem.api.streaming import format_done, format_status_event, format_token
from golem.status import StatusEvent


def _make_event(event_type: str = "tool_call", summary: str = "Running tool") -> StatusEvent:
    return StatusEvent(
        agent_name="golem",
        agent_role="default",
        event_type=event_type,
        summary=summary,
        correlation_id="test-id",
    )


# ---------------------------------------------------------------------------
# format_token
# ---------------------------------------------------------------------------


def test_format_token_is_sse_line() -> None:
    chunk = format_token("hello")
    assert chunk.startswith("data: ")
    assert chunk.endswith("\n\n")


def test_format_token_content_in_delta() -> None:
    chunk = format_token("world")
    payload = json.loads(chunk.removeprefix("data: ").strip())
    assert payload["choices"][0]["delta"]["content"] == "world"


def test_format_token_empty_string() -> None:
    chunk = format_token("")
    payload = json.loads(chunk.removeprefix("data: ").strip())
    assert payload["choices"][0]["delta"]["content"] == ""


# ---------------------------------------------------------------------------
# format_status_event
# ---------------------------------------------------------------------------


def test_format_status_event_is_sse_line() -> None:
    chunk = format_status_event(_make_event())
    assert chunk.startswith("data: ")
    assert chunk.endswith("\n\n")


def test_format_status_event_non_thinking_uses_agent_name() -> None:
    event = _make_event(event_type="tool_call", summary="Calling calc")
    chunk = format_status_event(event)
    payload = json.loads(chunk.removeprefix("data: ").strip())
    content = payload["choices"][0]["delta"]["content"]
    assert "**[golem]**" in content
    assert "Calling calc" in content


def test_format_status_event_thinking_uses_italic() -> None:
    event = _make_event(event_type="thinking", summary="Pondering")
    chunk = format_status_event(event)
    payload = json.loads(chunk.removeprefix("data: ").strip())
    content = payload["choices"][0]["delta"]["content"]
    assert "*[thinking]*" in content
    assert "Pondering" in content


def test_format_status_event_thinking_no_agent_name() -> None:
    event = _make_event(event_type="thinking", summary="Deep thoughts")
    chunk = format_status_event(event)
    payload = json.loads(chunk.removeprefix("data: ").strip())
    content = payload["choices"][0]["delta"]["content"]
    assert "**[golem]**" not in content


def test_format_status_event_tool_result_uses_blockquote() -> None:
    event = _make_event(event_type="tool_result", summary="Result: 42")
    chunk = format_status_event(event)
    payload = json.loads(chunk.removeprefix("data: ").strip())
    content = payload["choices"][0]["delta"]["content"]
    assert content.startswith(">")


# ---------------------------------------------------------------------------
# format_done
# ---------------------------------------------------------------------------


def test_format_done_sentinel() -> None:
    assert format_done() == "data: [DONE]\n\n"
