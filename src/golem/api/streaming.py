"""SSE streaming helpers for the Golem API.

Status events are sent as ``delta.reasoning_content``, which Open WebUI shows in
one collapsible block. The answer, an interim report and a failure text are sent
as ``delta.content``.

This module is also the output boundary's only sanitization. Open WebUI
opens a collapsed reasoning block when streamed assistant content contains
``<think>`` (or one of its other reasoning tags) and holds every later chunk
inside it until the end tag arrives, so status text is angle-bracket escaped
(:func:`escape_status_text`) and streamed content has those tags neutralized
(:func:`neutralize_reasoning_tags`), whatever a model or engine emits.

A chat client stores everything sent as content and sends it back on the next
turn. That includes an interim report and, in chats from before status moved to
``reasoning_content``, the status lines. :func:`final_answer_text` takes the
answer out again.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from golem.agent.research.interim import frame_interim_report, strip_interim_report
from golem.api.models import ChatCompletionUsageChunk, CompletionUsage
from golem.status import StatusEvent

logger = logging.getLogger(__name__)

# Older chats only: status lines used to be sent as content, as blockquote lines,
# with this between them and the answer. Nothing sends either any more.
ANSWER_SEPARATOR = "\n\n---\n\n"

# The start of a status line in both of its old forms.
_STATUS_LINE_RE = re.compile(r"> (?:\*\*\[.*?\]\*\*|\*\[thinking\]\*) ")

# The tags Open WebUI interprets in streamed assistant content: its
# DEFAULT_REASONING_TAGS and DEFAULT_SOLUTION_TAGS (backend/open_webui/utils/
# middleware.py) plus the <details>/<summary> blocks its frontend renders as
# collapsibles. Case-insensitive with
# attributes allowed, since Open WebUI's own start-tag regex is ``<name(\s.*?)?>``.
# Each alternative matches only the tag's opening character, so the replacement
# neutralizes that character and leaves the rest of the text untouched. The
# third alternative is the U+25C1 / U+25B7 bracket pair, written as an escape
# to keep this file ASCII.
_REASONING_TAG_RE = re.compile(
    r"<(?=/?(?:think|thinking|reason|reasoning|thought|details|summary)\b)"
    r"|<(?=\|(?:begin|end)_of_(?:thought|solution)\|>)"
    r"|\u25c1(?=\s*/?think\b)",
    re.IGNORECASE,
)

# HTML entity for each opening character the pattern above can match.
_NEUTRALIZED: dict[str, str] = {"<": "&lt;", "\u25c1": "&#9665;"}


def escape_status_text(text: str) -> str:
    """Escape angle brackets in status text so no tag reaches the client.

    Replaces ``<`` with ``&lt;`` and ``>`` with ``&gt;``, and nothing else:
    ``&`` and quotes are left alone so URLs with query strings in tool
    arguments stay intact. Status summaries carry model-derived text (a
    worker's reasoning, tool arguments, tool errors), and so do worker agent
    names (the supervisor chooses each ``Researcher:<label>``); a bare
    ``<think>`` in either makes Open WebUI open a reasoning block that swallows
    the rest of the stream, final report included. Applied by
    :func:`format_status_event` to the summary and the agent name of every
    event type. Together with :func:`neutralize_reasoning_tags` this is the
    only sanitization on the output path.

    Args:
        text: A status event summary.

    Returns:
        The summary with both angle brackets replaced by HTML entities.
    """
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _neutralize(match: re.Match[str]) -> str:
    """Return the HTML entity for the single opening character ``match`` holds."""
    return _NEUTRALIZED[match.group(0)]


def neutralize_reasoning_tags(text: str) -> str:
    """Neutralize the tags Open WebUI interprets; leave every other bracket alone.

    Replaces the leading ``<`` with ``&lt;`` on any start or end tag named
    ``think``, ``thinking``, ``reason``, ``reasoning``, ``thought``,
    ``details`` or ``summary`` (case-insensitive, attributes allowed), on
    ``<|begin_of_thought|>``, ``<|end_of_thought|>``, ``<|begin_of_solution|>``
    and ``<|end_of_solution|>``, and replaces the U+25C1 bracket with
    ``&#9665;`` when it opens ``think`` or ``/think``. Open WebUI treats any of
    these in streamed content as the start of a reasoning or collapsible block
    and holds the rest of the stream inside it until the end tag. Every other
    angle bracket passes through unchanged, so markdown autolinks such as
    ``<https://example.org>`` and comparisons keep working. Applied by
    :func:`format_token` to streamed content and by the blocking response to
    the final message, so both modes return the same text. Together with
    :func:`escape_status_text` this is the only sanitization on the output
    path.

    Args:
        text: Model-produced content bound for the client.

    Returns:
        The text with each interpreted tag's opening character neutralized.
    """
    return _REASONING_TAG_RE.sub(_neutralize, text)


def _sse_chunk(text: str, *, field: Literal["content", "reasoning_content"] = "content") -> str:
    """Format a single SSE data line with an OpenAI-compatible delta payload.

    Args:
        text: The text to send.
        field: The delta field that carries it.

    Returns:
        A ``data: {...}\\n\\n`` SSE line ready to send.
    """
    payload: dict[str, Any] = {  # noqa: ANN401
        "choices": [{"delta": {field: text}}]
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_status_event(event: StatusEvent) -> str:
    """Format a StatusEvent as a reasoning SSE chunk.

    Thinking events use italic formatting; all others use bold agent name. The
    summary and the agent name are both angle-bracket escaped via
    :func:`escape_status_text` for every event type (worker labels are
    model-chosen, so the name is model-derived text too): this is the single
    point every status line passes through. The entry ends with a blank line, so
    each renders as its own paragraph.

    Args:
        event: The status event to format.

    Returns:
        An SSE ``data:`` line whose delta carries ``reasoning_content`` only.
    """
    summary = escape_status_text(event.summary)
    if event.event_type == "thinking":
        text = f"*[thinking]* {summary}\n\n"
    else:
        text = f"**[{escape_status_text(event.agent_name)}]** {summary}\n\n"
    return _sse_chunk(text, field="reasoning_content")


def format_interim_report(text: str) -> str:
    """Format an interim report as an SSE content chunk, in its fixed frame.

    Args:
        text: The interim report.

    Returns:
        An SSE ``data:`` line, neutralized the way the answer is.
    """
    return format_token(frame_interim_report(text))


def final_answer_text(text: str) -> str:
    """Return the answer from a streamed reply.

    Drops a leading interim report with its frame, and the status lines an older
    chat holds in front of the answer. There the answer follows the first
    separator, which was kept out of the status block. A model that has seen status
    lines may imitate them, so a further block made up only of status lines and
    closed by a separator is dropped too. Status-like lines anywhere else belong
    to the answer and are kept. A chat from before the separator was kept out of
    status blocks can keep some old thinking text.

    Args:
        text: An assistant turn as the client stored it.

    Returns:
        ``text`` unchanged when it starts with neither, otherwise
        the stripped answer, or ``""`` when the run never answered.
    """
    after_interim = strip_interim_report(text)
    if after_interim is not None:
        return after_interim
    if _STATUS_LINE_RE.match(text) is None:
        return text
    _status, _separator, answer = text.partition(ANSWER_SEPARATOR)
    while True:
        block, separator, rest = answer.partition(ANSWER_SEPARATOR)
        lines = [line for line in block.splitlines() if line.strip()]
        if not separator or not all(_STATUS_LINE_RE.match(line) for line in lines):
            return answer.strip()
        answer = rest


def format_token(token: str) -> str:
    """Format response text as an SSE content chunk.

    The text passes through :func:`neutralize_reasoning_tags` first, so a
    reasoning tag in the final answer cannot open a block on the client.

    Args:
        token: Response text, for example the complete final answer, which is
            sent as one chunk.

    Returns:
        An SSE ``data:`` line containing the neutralized text.
    """
    return _sse_chunk(neutralize_reasoning_tags(token))


@dataclass(frozen=True)
class CompletionEnvelope:
    """The identity every chunk of one streamed completion shares.

    Today only the terminal usage chunk carries it; the content chunks still use
    the minimal ``choices``-only shape.

    Args:
        id: The completion identifier (``chatcmpl-...``), the same one the
            blocking path returns.
        created: Unix timestamp (seconds) when the request was accepted.
        model: The model name the request asked for, echoed back.
    """

    id: str
    created: int
    model: str


def format_usage_chunk(envelope: CompletionEnvelope, usage: CompletionUsage) -> str:
    """Format the terminal usage chunk for a stream that asked for ``include_usage``.

    Args:
        envelope: The completion's shared id, created timestamp and model.
        usage: The request's summed token usage.

    Returns:
        A ``data: {...}\\n\\n`` SSE line with an empty ``choices`` array and the
        usage object, to be sent once before :func:`format_done`.
    """
    chunk = ChatCompletionUsageChunk(
        id=envelope.id,
        created=envelope.created,
        model=envelope.model,
        usage=usage,
    )
    return f"data: {chunk.model_dump_json()}\n\n"


def format_done() -> str:
    """Return the terminal SSE sentinel.

    Returns:
        The ``data: [DONE]\\n\\n`` line that signals end of stream.
    """
    return "data: [DONE]\n\n"
