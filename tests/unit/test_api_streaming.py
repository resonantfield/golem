"""Tests for golem.api.streaming."""

import json
from typing import get_args

import pytest

from golem.api.models import CompletionUsage
from golem.api.streaming import (
    CompletionEnvelope,
    format_done,
    format_status_event,
    format_token,
    format_usage_chunk,
)
from golem.status import EventType, StatusEvent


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


# ---------------------------------------------------------------------------
# format_usage_chunk (stream_options.include_usage)
# ---------------------------------------------------------------------------


def test_format_usage_chunk_is_the_openai_terminal_usage_chunk() -> None:
    envelope = CompletionEnvelope(id="chatcmpl-abc", created=1764140000, model="Golem Research")
    chunk = format_usage_chunk(
        envelope,
        CompletionUsage(prompt_tokens=1200, completion_tokens=300, total_tokens=1500),
    )

    assert chunk.startswith("data: ")
    assert chunk.endswith("\n\n")
    payload = json.loads(chunk.removeprefix("data: ").strip())
    # The exact OpenAI shape: the request's id/created/model, an always-empty
    # choices array, and the usage object. No llama.cpp 'timings' (Open WebUI
    # drops a chunk whose timings is null) and no other keys.
    assert payload == {
        "id": "chatcmpl-abc",
        "object": "chat.completion.chunk",
        "created": 1764140000,
        "model": "Golem Research",
        "choices": [],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
    }


# ---------------------------------------------------------------------------
# Output escaping (PR-6): status lines and streamed tokens
# ---------------------------------------------------------------------------


def _decoded_content(chunk: str) -> str:
    """Return the delta content of one SSE chunk, as a client decodes it."""
    payload = json.loads(chunk.removeprefix("data: ").strip())
    content: str = payload["choices"][0]["delta"]["content"]
    return content


def test_status_line_escapes_think_tag() -> None:
    """The exact run 12 value: a thinking summary of ``<think>`` must not reach the
    client as a raw tag, or Open WebUI opens a reasoning block that swallows the
    rest of the stream, final report included."""
    content = _decoded_content(format_status_event(_make_event("thinking", "<think>")))

    assert content.startswith("> *[thinking]* ")
    assert "&lt;think&gt;" in content
    assert "<think>" not in content


def test_status_line_escapes_angle_brackets_in_tool_args() -> None:
    """Only ``<`` and ``>`` are escaped; ``&`` and quotes stay, so a URL with a
    query string in the model's tool arguments survives intact."""
    summary = 'web_search({"query": "a < b > c", "url": "https://x.org/?a=1&b=2"})'
    content = _decoded_content(format_status_event(_make_event("tool_call", summary)))

    assert "a &lt; b &gt; c" in content
    assert "https://x.org/?a=1&b=2" in content
    assert '"query"' in content
    # The only angle bracket left is the blockquote marker that opens the line.
    assert content.startswith("> ")
    assert "<" not in content
    assert ">" not in content[len("> ") :]


@pytest.mark.parametrize("event_type", get_args(EventType))
def test_status_line_escapes_all_event_types(event_type: str) -> None:
    content = _decoded_content(format_status_event(_make_event(event_type, "<x>")))

    assert "&lt;x&gt;" in content
    assert "<x>" not in content


def test_status_line_escapes_agent_name() -> None:
    """Worker labels are model-chosen (``SubtaskSpec.label``), so the agent name
    is escaped like the summary: a label of ``Researcher:<think>`` must not open
    a reasoning block either."""
    event = StatusEvent(
        agent_name="Researcher:<think>",
        agent_role="worker",
        event_type="tool_call",
        summary="web_search({})",
        correlation_id="test-id",
    )
    content = _decoded_content(format_status_event(event))

    assert "**[Researcher:&lt;think&gt;]**" in content
    assert "<think>" not in content


# (raw tag, neutralized form): every tag Open WebUI interprets, start and end
# forms, with attributes and mixed case. The last three use the U+25C1 / U+25B7
# bracket pair, written as escapes to keep the source ASCII.
_REASONING_TAG_CASES: list[tuple[str, str]] = [
    ("<think>", "&lt;think>"),
    ("</think>", "&lt;/think>"),
    ("<THINK>", "&lt;THINK>"),
    ("<thinking>", "&lt;thinking>"),
    ("</Thinking>", "&lt;/Thinking>"),
    ("<reason>", "&lt;reason>"),
    ("</reason>", "&lt;/reason>"),
    ("<reasoning>", "&lt;reasoning>"),
    ("</REASONING>", "&lt;/REASONING>"),
    ("<thought>", "&lt;thought>"),
    ("<Thought>", "&lt;Thought>"),
    ("</thought>", "&lt;/thought>"),
    ('<think type="reasoning">', '&lt;think type="reasoning">'),
    ('<details type="reasoning" done="false">', '&lt;details type="reasoning" done="false">'),
    ("</details>", "&lt;/details>"),
    ("<summary>", "&lt;summary>"),
    ("</summary>", "&lt;/summary>"),
    ("<|begin_of_thought|>", "&lt;|begin_of_thought|>"),
    ("<|end_of_thought|>", "&lt;|end_of_thought|>"),
    ("<|begin_of_solution|>", "&lt;|begin_of_solution|>"),
    ("<|end_of_solution|>", "&lt;|end_of_solution|>"),
    ("\u25c1think\u25b7", "&#9665;think\u25b7"),
    ("\u25c1/think\u25b7", "&#9665;/think\u25b7"),
    ("\u25c1 think\u25b7", "&#9665; think\u25b7"),
]


@pytest.mark.parametrize(("raw", "neutralized"), _REASONING_TAG_CASES)
def test_format_token_neutralizes_reasoning_tags(raw: str, neutralized: str) -> None:
    content = _decoded_content(format_token(f"before {raw} after"))

    assert content == f"before {neutralized} after"


def test_format_token_preserves_autolinks_and_comparisons() -> None:
    """Every other angle bracket is left alone: markdown autolinks, comparisons,
    and ordinary HTML tags pass through unchanged."""
    text = "see <https://x.org/?a=1&b=2> and 2 < 3 > 1 and <b>bold</b>"

    assert _decoded_content(format_token(text)) == text
