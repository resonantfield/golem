"""Span attribute builders and the per-attribute size cap.

The builders turn the values Golem already has (OpenAI wire message dicts, the
as-sent request payload, reasoning text) into flat OpenInference attribute
mappings. They copy content, so a call site must run them only for a traced
request (see :func:`golem.tracing.is_active`).

The wire-dict builders (``openai_messages_attributes``, ``tools_attributes``,
``invocation_parameters``) are called only from ``LLMClient``, which keeps the
rule that OpenAI wire dicts stay inside the client. ``messages_json`` is used
by the API layer on the request body it already holds in that shape.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from openinference.semconv.trace import (
    MessageAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

logger = logging.getLogger(__name__)

# What a span attribute may hold here: a scalar or a list of strings. Narrower
# than OpenTelemetry's own AnyValue on purpose, so every value is one the size
# cap knows how to handle.
AttributeValue = str | bool | int | float | Sequence[str]

# Golem's own attribute keys. OpenInference keys always come from the
# openinference.semconv constants, never from a literal.
TRUNCATION_COUNT = "golem.truncation.count"
REASONING = "golem.llm.reasoning"
REASONING_KEY = "golem.llm.reasoning_key"

_DATA_URI_PREFIX = "data:"


def truncate(value: str, limit: int) -> tuple[str, bool]:
    """Cut a string to the size cap, leaving a visible marker.

    Args:
        value: The string to cap.
        limit: Maximum characters to keep.

    Returns:
        The value (cut and marked when it was over the limit) and whether it
        was cut.
    """
    total = len(value)
    if total <= limit:
        return value, False
    return f"{value[:limit]}\n...[golem: truncated, kept {limit} of {total} chars]", True


def _strip_images(content: Any) -> Any:  # noqa: ANN401 -- OpenAI content blocks are open-shaped JSON
    """Return message content with every ``image_url`` data URI replaced.

    Args:
        content: A message's ``content``: a string, a list of content blocks,
            or ``None``.

    Returns:
        The content unchanged unless it is a block list, in which case a copy
        whose inline image data is replaced by ``[image: <n> chars]``.
    """
    if not isinstance(content, list):
        return content
    blocks: list[Any] = []
    for block in content:
        image = block.get("image_url") if isinstance(block, dict) else None
        if isinstance(image, dict):
            url = image.get("url")
            if isinstance(url, str) and url.startswith(_DATA_URI_PREFIX):
                block = {**block, "image_url": {**image, "url": f"[image: {len(url)} chars]"}}
        blocks.append(block)
    return blocks


def content_text(content: Any) -> str | None:  # noqa: ANN401 -- OpenAI content is str, list or null
    """Render message content as one attribute string.

    Args:
        content: A message's ``content``.

    Returns:
        The string itself, a JSON rendering of a block list with images
        replaced, or ``None`` when there is no content.
    """
    if content is None:
        return None
    if isinstance(content, str):
        return content
    return json.dumps(_strip_images(content), ensure_ascii=False, default=str)


def messages_json(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render a whole OpenAI message list as JSON with image data replaced.

    Args:
        messages: OpenAI-format message dicts.

    Returns:
        A JSON array string. The input is not modified.
    """
    rendered = [
        {**message, "content": _strip_images(message.get("content"))}
        if "content" in message
        else dict(message)
        for message in messages
    ]
    return json.dumps(rendered, ensure_ascii=False, default=str)


def openai_messages_attributes(
    prefix: str, messages: Sequence[Mapping[str, Any]]
) -> dict[str, AttributeValue]:
    """Flatten OpenAI wire messages into OpenInference message attributes.

    Args:
        prefix: The message-list key (the input or output messages attribute).
        messages: OpenAI-format message dicts, in order.

    Returns:
        Flat attributes: per message its role, content, tool call id and name
        where present, and for each tool call its id, function name and
        arguments JSON.
    """
    out: dict[str, AttributeValue] = {}
    for index, message in enumerate(messages):
        base = f"{prefix}.{index}"
        role = message.get("role")
        if isinstance(role, str):
            out[f"{base}.{MessageAttributes.MESSAGE_ROLE}"] = role
        content = content_text(message.get("content"))
        if content is not None:
            out[f"{base}.{MessageAttributes.MESSAGE_CONTENT}"] = content
        tool_call_id = message.get("tool_call_id")
        if isinstance(tool_call_id, str):
            out[f"{base}.{MessageAttributes.MESSAGE_TOOL_CALL_ID}"] = tool_call_id
        name = message.get("name")
        if isinstance(name, str):
            out[f"{base}.{MessageAttributes.MESSAGE_NAME}"] = name
        for call_index, call in enumerate(message.get("tool_calls") or []):
            if not isinstance(call, Mapping):
                continue
            call_base = f"{base}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{call_index}"
            call_id = call.get("id")
            if isinstance(call_id, str):
                out[f"{call_base}.{ToolCallAttributes.TOOL_CALL_ID}"] = call_id
            function = call.get("function")
            if not isinstance(function, Mapping):
                continue
            function_name = function.get("name")
            if isinstance(function_name, str):
                out[f"{call_base}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] = function_name
            arguments = function.get("arguments")
            if arguments is not None:
                out[f"{call_base}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"] = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False, default=str)
                )
    return out


def tools_attributes(tools: Sequence[Mapping[str, Any]]) -> dict[str, AttributeValue]:
    """Build one tool JSON schema attribute per offered tool.

    Args:
        tools: The ``tools`` array of the as-sent payload.

    Returns:
        Flat attributes, one JSON schema string per tool.
    """
    return {
        f"{SpanAttributes.LLM_TOOLS}.{index}.{ToolAttributes.TOOL_JSON_SCHEMA}": json.dumps(
            tool, ensure_ascii=False, default=str
        )
        for index, tool in enumerate(tools)
    }


def invocation_parameters(payload: Mapping[str, Any]) -> str:
    """Render the as-sent request payload without its messages and tools.

    Args:
        payload: The request body actually sent to the backend.

    Returns:
        A JSON object string of every other field (model, sampling
        parameters, ``max_tokens``, stream flags, template kwargs, schema).
    """
    params = {key: value for key, value in payload.items() if key not in ("messages", "tools")}
    return json.dumps(params, ensure_ascii=False, default=str)


def reasoning_attributes(text: str, wire_key: str | None) -> dict[str, AttributeValue]:
    """Build the attributes that carry an LLM call's reasoning text.

    Reasoning placement lives in this one function on purpose: it is revisited
    once a real trace shows how the trace store renders it.

    Args:
        text: The reasoning text.
        wire_key: The response key the backend used for server-split
            reasoning (``reasoning`` or ``reasoning_content``), or ``None``
            when the reasoning came only from inline think blocks.

    Returns:
        The reasoning attributes.
    """
    out: dict[str, AttributeValue] = {REASONING: text}
    if wire_key is not None:
        out[REASONING_KEY] = wire_key
    return out
