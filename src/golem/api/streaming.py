"""SSE streaming helpers for the Golem API.

Status events are formatted as visible markdown inline in the response
stream (Option A), making them readable in Open WebUI without any
frontend changes.
"""

import json
import logging
from typing import Any

from golem.status import StatusEvent

logger = logging.getLogger(__name__)


def _sse_chunk(content: str) -> str:
    """Format a single SSE data line with an OpenAI-compatible delta payload.

    Args:
        content: Text to include in the delta content field.

    Returns:
        A ``data: {...}\\n\\n`` SSE line ready to send.
    """
    payload: dict[str, Any] = {  # noqa: ANN401
        "choices": [{"delta": {"content": content}}]
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_status_event(event: StatusEvent) -> str:
    """Format a StatusEvent as a visible markdown SSE chunk.

    Thinking events use italic formatting; all others use bold agent name.

    Args:
        event: The status event to format.

    Returns:
        An SSE ``data:`` line with markdown-formatted content.
    """
    if event.event_type == "thinking":
        text = f"> *[thinking]* {event.summary}\n"
    else:
        text = f"> **[{event.agent_name}]** {event.summary}\n"
    return _sse_chunk(text)


def format_token(token: str) -> str:
    """Format a response token as an SSE chunk.

    Args:
        token: A streamed token from the LLM.

    Returns:
        An SSE ``data:`` line containing the token.
    """
    return _sse_chunk(token)


def format_done() -> str:
    """Return the terminal SSE sentinel.

    Returns:
        The ``data: [DONE]\\n\\n`` line that signals end of stream.
    """
    return "data: [DONE]\n\n"
