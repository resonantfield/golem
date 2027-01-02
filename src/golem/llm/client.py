"""Async HTTP client for a single OpenAI-compatible LLM backend."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from opentelemetry.semconv.attributes.http_attributes import HTTP_RESPONSE_STATUS_CODE

from golem import tracing
from golem.config import BackendConfig
from golem.exceptions import (
    LLMClientError,
    LLMIncompleteStreamError,
    LLMStallError,
    LLMTimeoutError,
)
from golem.health.checkable import probe_http_health
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.llm.models import ThinkingBudget, TokenUsage, ToolSchema
from golem.llm.usage import record_usage
from golem.tracing import AttributeValue, SpanAttributes
from golem.tracing import attributes as attr

# Default per-probe timeout for the backend health check, in seconds.
_HEALTH_TIMEOUT: float = 5.0

# How many characters of an HTTP error response body to keep in the raised error
# and the error log. Backends return the actionable cause here (e.g. a vLLM 400
# "System message must be at the beginning"); dropping it has obscured incidents.
_ERROR_BODY_CHARS: int = 500

logger = logging.getLogger(__name__)

# What stands in a request in place of an image that is not sent.
_OLDER_IMAGE = "[image no longer shown]"
_UNSEEN_IMAGE = "[image not shown: this model cannot see images]"

# Matches <think>...</think> blocks produced by deepseek reasoning format.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# OpenAI-compatible JSON payloads are open dicts. Using a type alias keeps
# ANN401 suppressions out of every individual function signature.
_JsonDict = dict[str, Any]


def _ms(seconds: float) -> float:
    """Convert a loop-clock interval to milliseconds, rounded for a span attribute."""
    return round(seconds * 1000, 1)


class LLMClient:
    """Async client for a single LLM backend.

    Accepts and returns langchain-core message types directly.
    The conversion to/from OpenAI wire format is internal to this class.

    Args:
        name: Backend key as defined in ``golem.yaml`` (e.g. ``"qwen-27b"``).
        config: Backend configuration.
        timeout: Optional per-request HTTP timeout override in seconds. When
            ``None`` (the default), the timeout comes from
            ``config.llm_request_timeout_seconds``.
    """

    def __init__(
        self,
        name: str,
        config: BackendConfig,
        timeout: float | None = None,
    ) -> None:
        self._name = name
        self._config = config
        resolved_timeout = timeout if timeout is not None else config.llm_request_timeout_seconds
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(resolved_timeout))
        self._health = HealthStatus()  # UNKNOWN until first probe
        # The name of the thinking field in this server's last reply that had one.
        # Kept thinking is sent back under the same name.
        self._reasoning_field = "reasoning_content"

    @property
    def name(self) -> str:
        """Backend identifier, satisfying the ``HealthCheckable`` protocol."""
        return self._name

    @property
    def backend_name(self) -> str:
        """Backend key name as configured in golem.yaml."""
        return self._name

    @property
    def health(self) -> HealthStatus:
        """Return the last cached health snapshot."""
        return self._health

    @property
    def capabilities(self) -> frozenset[str]:
        """Capability tags for this backend (e.g. ``{"text", "vision"}``)."""
        return self._config.capabilities

    @property
    def server_type(self) -> str:
        """The backend's server type, selecting its health-probe strategy."""
        return self._config.server_type

    @property
    def health_base_url(self) -> str:
        """Base URL with any ``/v1`` suffix stripped.

        The health monitor's probe strategies resolve ``{base}/health`` and
        ``{base}/metrics`` from this, so it drops the OpenAI ``/v1`` path segment
        (llama-server and vLLM serve their probe endpoints off the root).
        """
        base = self._config.url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _message_to_dict(self, msg: BaseMessage, *, keep_thinking: bool = False) -> _JsonDict:
        """Convert a langchain-core message to an OpenAI-format dict.

        langchain-core content format is compatible with the OpenAI wire format
        (both accept ``str`` or a list of content blocks), so it is passed through
        unchanged for text and vision messages. :meth:`_limit_images` then
        applies the backend's image limit.

        Args:
            msg: A langchain-core BaseMessage subclass.
            keep_thinking: Whether an assistant message that holds thinking
                carries it, unchanged, in a field of its own.

        Returns:
            Dict with at minimum ``role`` and ``content`` keys.
        """
        if isinstance(msg, SystemMessage):
            return {"role": "system", "content": msg.content}

        if isinstance(msg, HumanMessage):
            return {"role": "user", "content": msg.content}

        if isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
            return {
                "role": "tool",
                "content": content,
                "tool_call_id": msg.tool_call_id,
            }

        if isinstance(msg, AIMessage):
            d: _JsonDict = {
                "role": "assistant",
                "content": msg.content,
            }
            if msg.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if keep_thinking:
                thinking = str(msg.additional_kwargs.get("reasoning_content") or "")
                if thinking.strip():
                    d[self._reasoning_field] = thinking
            return d

        # Fallback for any other BaseMessage subtype.
        return {"role": "user", "content": str(msg.content)}

    def _limit_images(self, messages: list[_JsonDict]) -> list[_JsonDict]:
        """Keep the images this backend accepts and replace the others by a text.

        Args:
            messages: The converted messages. They are not modified: their
                content lists are the conversation's own.

        Returns:
            The messages with at most ``max_images_per_request`` images, the
            newest ones, or with none when the backend has no ``vision``.
        """
        vision = self._config.vision
        room = self._config.max_images_per_request if vision else 0
        replacement = {"type": "text", "text": _OLDER_IMAGE if vision else _UNSEEN_IMAGE}
        newest_first: list[_JsonDict] = []
        for message in reversed(messages):
            content = message["content"]
            if isinstance(content, list):
                parts: list[Any] = []
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        if room == 0:
                            part = replacement
                        else:
                            room -= 1
                    parts.append(part)
                message = {**message, "content": parts[::-1]}
            newest_first.append(message)
        return newest_first[::-1]

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: list[ToolSchema] | None,
        temperature: float,
        max_tokens: int | None,
        structured_output: dict[str, Any] | None = None,
        stream: bool = False,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        chat_template_kwargs: dict[str, bool | int | str] | None = None,
        thinking_budget: ThinkingBudget | None = None,
        keep_thinking: bool = False,
    ) -> _JsonDict:
        """Assemble the OpenAI-compatible chat completion request body.

        Args:
            messages: Conversation history.
            tools: Optional tool schemas to bind.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.
            structured_output: Optional JSON schema; carried as the vLLM
                ``structured_outputs`` request parameter only when this backend
                declares ``supports_structured_output``.
            stream: Whether to request a streaming response.
            top_p: Optional nucleus sampling cap; serialized only when set.
            top_k: Optional top-k sampling cap; serialized only when set.
            presence_penalty: Optional presence penalty; serialized only when set.
            chat_template_kwargs: Optional chat-template switches (e.g. a
                backend's thinking-off kwargs); serialized only when set.
            thinking_budget: Optional cap on the call's thinking; serialized as
                llama.cpp's ``reasoning_budget_tokens`` and
                ``reasoning_budget_message`` only when this backend declares
                ``supports_thinking_budget``.
            keep_thinking: Whether to send the thinking the assistant messages
                hold. It is left out when this backend's ``keep_thinking`` is off
                or the call switches thinking off.

        Returns:
            Dict ready for JSON encoding.
        """
        # Only the thinking-off switch sets chat_template_kwargs.
        keep = keep_thinking and self._config.keep_thinking and chat_template_kwargs is None
        payload: _JsonDict = {
            "model": self._config.model_name,
            "messages": self._limit_images(
                [self._message_to_dict(m, keep_thinking=keep) for m in messages]
            ),
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if tools:
            payload["tools"] = [t.model_dump() for t in tools]
        if structured_output is not None and self._config.supports_structured_output:
            payload["structured_outputs"] = {"json": structured_output}
        if thinking_budget is not None and self._config.supports_thinking_budget:
            payload["reasoning_budget_tokens"] = thinking_budget.tokens
            payload["reasoning_budget_message"] = thinking_budget.message
        return payload

    def _extract_reasoning(self, content: str) -> tuple[str, str | None]:
        """Strip deepseek reasoning from content regardless of tag well-formedness.

        Handles three shapes, so contaminated output never reaches a parser:
        a well-formed ``<think>...</think>`` pair (as before); an unterminated
        ``<think>`` with no close, which strips from the tag to end-of-text into
        reasoning; and a stray leading ``</think>`` (the chat template pre-opened
        the block, so the body has a close with no open), which strips everything
        up to and including it into reasoning. Idempotent on already-clean text:
        text with no think tags is returned unchanged with ``None`` reasoning.

        Args:
            content: Raw model output string.

        Returns:
            Tuple of ``(cleaned_content, reasoning_content)``. ``reasoning_content``
            is ``None`` when there was no reasoning to extract.
        """
        text = content
        reasoning_parts: list[str] = []

        # Stray leading </think>: a close with no preceding open (template
        # pre-opened the block). Everything up to and including it is reasoning.
        open_idx = text.find("<think>")
        close_idx = text.find("</think>")
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            reasoning_parts.append(text[:close_idx])
            text = text[close_idx + len("</think>") :]

        # Well-formed <think>...</think> pairs.
        def _capture(match: re.Match[str]) -> str:
            reasoning_parts.append(match.group(1))
            return ""

        text = _THINK_RE.sub(_capture, text)

        # Unterminated <think>: opened, never closed. From the tag to end of text.
        open_idx = text.find("<think>")
        if open_idx != -1:
            reasoning_parts.append(text[open_idx + len("<think>") :])
            text = text[:open_idx]

        if not reasoning_parts:
            return content, None
        reasoning = "\n".join(part.strip() for part in reasoning_parts).strip()
        return text.strip(), (reasoning or None)

    @staticmethod
    def _merge_reasoning(server: str | None, inline: str | None) -> str | None:
        """Combine server-split and inline-stripped reasoning into one string.

        Either or both may be present: a deepseek stream splits reasoning into a
        separate channel, while a stray or inline ``<think>`` block is stripped
        from content. Non-empty parts are joined; ``None`` means no reasoning.
        The server's part is not changed, because it may be sent back.

        Args:
            server: Reasoning the server delivered as a separate field/channel.
            inline: Reasoning stripped from the content by ``_extract_reasoning``.

        Returns:
            The combined reasoning text, or ``None`` when neither part has content.
        """
        parts = [part for part in (server, inline) if part and part.strip()]
        return "\n".join(parts) if parts else None

    def _request_span_attributes(
        self, payload: _JsonDict, *, streaming: bool
    ) -> dict[str, AttributeValue | None]:
        """Build the ``llm.chat`` span's request attributes from the as-sent payload.

        Copies every message, so call it only for a traced request.

        Args:
            payload: The request body actually sent to the backend.
            streaming: Whether the call uses the streaming path.

        Returns:
            The request attributes.
        """
        # Counts only: the span of the step that produced a thought holds its text.
        thinking_sent = [
            len(message[field])
            for message in payload["messages"]
            for field in ("reasoning", "reasoning_content")
            if field in message
        ]
        out: dict[str, AttributeValue | None] = {
            SpanAttributes.LLM_MODEL_NAME: payload["model"],
            SpanAttributes.LLM_INVOCATION_PARAMETERS: attr.invocation_parameters(payload),
            "golem.backend.name": self._name,
            "golem.backend.server_type": self._config.server_type,
            "golem.llm.streaming": streaming,
            "golem.llm.thinking": "off" if "chat_template_kwargs" in payload else "default",
            "golem.llm.structured_output": "structured_outputs" in payload,
            "golem.llm.thinking_sent.messages": len(thinking_sent),
            "golem.llm.thinking_sent.chars": sum(thinking_sent),
        }
        out.update(
            attr.openai_messages_attributes(SpanAttributes.LLM_INPUT_MESSAGES, payload["messages"])
        )
        if payload.get("tools"):
            out.update(attr.tools_attributes(payload["tools"]))
        return out

    def _parse_response(
        self,
        data: _JsonDict,
        wire_reasoning_key: str | None = None,
    ) -> tuple[AIMessage, TokenUsage]:
        """Parse a chat completion JSON response into langchain-core types.

        Also records the call's usage into the active request tally
        (:mod:`golem.llm.usage`), before parsing anything else, so a reply that
        fails to parse still counts toward the request's reported usage.

        Args:
            data: Decoded JSON response from the backend.
            wire_reasoning_key: The reasoning key actually seen on the wire, when
                the caller knows it. The streaming path must pass it: it rebuilds
                a synthetic message keyed ``reasoning_content`` regardless of what
                the deltas used, so deriving the key here would mislabel a vLLM
                stream. ``None`` means derive it from the message.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``.
        """
        # Usage first, and recorded into the request tally before anything else
        # is parsed: the backend has served this call and spent the tokens, so a
        # reply whose message or tool-call arguments fail to parse below must
        # still count toward the request's reported usage. Both chat paths (plain
        # and streamed) converge here, so this is the one recording point.
        raw_usage: _JsonDict = data.get("usage") or {}
        if not raw_usage:
            # Debug, not warning: llama-server and vLLM always report usage, so
            # this firing means a backend change worth looking at. The call still
            # counts in the tally (as calls_without_usage), at zero tokens.
            logger.debug("backend reported no usage", extra={"backend": self._name})
        token_usage = TokenUsage(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )
        record_usage(token_usage)
        # Set here, where usage is parsed, so the counts survive a parse failure
        # below. Both chat paths call this method inside their llm.chat span.
        traced = tracing.is_active()
        if traced:
            tracing.set_attributes(
                {
                    SpanAttributes.LLM_TOKEN_COUNT_PROMPT: token_usage.prompt_tokens,
                    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: token_usage.completion_tokens,
                    SpanAttributes.LLM_TOKEN_COUNT_TOTAL: token_usage.total_tokens,
                    "golem.llm.usage_reported": bool(raw_usage),
                }
            )

        choice: _JsonDict = data["choices"][0]
        message: _JsonDict = choice["message"]
        # Surfaced on AIMessage.response_metadata so callers (the finalize
        # outcome classification, the worker stop telemetry) can read it; None
        # when the backend omits it.
        finish_reason: str | None = choice.get("finish_reason")
        content: str = message.get("content") or ""
        # One field, two wire names: llama.cpp emits `reasoning_content` (the
        # DeepSeek-era name), vLLM 0.22.1 renamed it to `reasoning` to follow
        # OpenAI's chain-of-thought guidance. Both serve the worker pool and
        # upgrading will not converge them, so read both and prefer the new name:
        # a server emitting both is emitting `reasoning` authoritatively.
        server_reasoning = message.get("reasoning") or message.get("reasoning_content")
        if wire_reasoning_key is None and server_reasoning is not None:
            wire_reasoning_key = "reasoning" if message.get("reasoning") else "reasoning_content"
        if wire_reasoning_key is not None:
            self._reasoning_field = wire_reasoning_key

        additional_kwargs: _JsonDict = {}
        # Only the inline strip is gated: `reasoning_format` governs how to read
        # <think> tags out of content and says nothing about a server-split field,
        # so gating the latter on it silently drops reasoning from any backend
        # configured without deepseek.
        if self._config.reasoning_format == "deepseek":
            content, inline_reasoning = self._extract_reasoning(content)
        else:
            inline_reasoning = None
        # _merge_reasoning joins rather than prefers. The dual-key read above
        # yields at most one wire field, so joining can never double-count it.
        reasoning = self._merge_reasoning(server_reasoning, inline_reasoning)
        if reasoning is not None:
            additional_kwargs["reasoning_content"] = reasoning

        if traced:
            # Before the tool-call arguments are parsed, so a call that fails
            # there still shows what the model said.
            span_attributes: dict[str, AttributeValue | None] = {
                SpanAttributes.LLM_FINISH_REASON: finish_reason
            }
            if reasoning is not None:
                span_attributes.update(attr.reasoning_attributes(reasoning, wire_reasoning_key))
            span_attributes.update(
                attr.openai_messages_attributes(
                    SpanAttributes.LLM_OUTPUT_MESSAGES,
                    [
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": message.get("tool_calls"),
                        }
                    ],
                )
            )
            tracing.set_attributes(span_attributes)

        tool_calls: list[_JsonDict] = []
        for tc in message.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                if traced:
                    tracing.set_attributes(
                        {
                            "golem.llm.raw_message": json.dumps(
                                message, ensure_ascii=False, default=str
                            )
                        }
                    )
                raise
            tool_calls.append(
                {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "args": args,
                    "type": "tool_call",
                }
            )

        if reasoning is not None:
            # Debug level, and deliberately untruncated: the interesting part of a
            # decision trace is usually at the end. The tool calls ride the same
            # record because reasoning without the decision it produced is hard to
            # interpret. `wire_reasoning_key` is what makes a future rename show up
            # as a change in the logs rather than as reasoning quietly vanishing;
            # it is None when the text came only from an inline <think> block, so
            # no wire field was involved. Correlation id rides the contextvars.
            logger.debug(
                "llm reasoning",
                extra={
                    "backend": self._name,
                    "wire_reasoning_key": wire_reasoning_key,
                    "reasoning": reasoning,
                    "tool_calls": [{"name": tc["name"], "args": tc["args"]} for tc in tool_calls],
                },
            )

        ai_message = AIMessage(
            content=content,
            tool_calls=tool_calls,
            additional_kwargs=additional_kwargs,
            response_metadata={"finish_reason": finish_reason},
        )

        return ai_message, token_usage

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[BaseMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: dict[str, Any] | None = None,
        stall_timeout_seconds: float | None = None,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        chat_template_kwargs: dict[str, bool | int | str] | None = None,
        thinking_budget: ThinkingBudget | None = None,
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        """Send a chat completion request and return the full response.

        When ``stall_timeout_seconds`` is ``None`` (the default) this is a plain
        non-streaming POST, unchanged from before, subject to the configured
        transport timeout. When it is set, the request is issued with
        ``stream: true`` and consumed by :meth:`_chat_streaming`, which aggregates
        the deltas into the identical ``(AIMessage, TokenUsage)`` shape while
        bounding the call by liveness (silence since the last event) rather than
        total duration. The two return the same shape; callers cannot tell which
        path ran.

        Args:
            messages: Conversation history in langchain-core format.
            tools: Optional tools to make available to the model.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.
            structured_output: Optional JSON schema constraining the response.
                Applied to the request only when this backend declares
                ``supports_structured_output``; otherwise ignored.
            stall_timeout_seconds: When set, stream the call and abort it if no
                SSE event arrives within this many seconds. ``None`` keeps the
                non-streaming path.
            top_p: Optional nucleus sampling cap; sent only when set.
            top_k: Optional top-k sampling cap; sent only when set.
            presence_penalty: Optional presence penalty; sent only when set.
            chat_template_kwargs: Optional chat-template switches (e.g. this
                backend's thinking-off kwargs); sent only when set.
            thinking_budget: Optional cap on the call's thinking; sent only
                when this backend declares ``supports_thinking_budget``.
            keep_thinking: Whether to send the thinking the assistant messages
                hold back to the model, unless this backend's ``keep_thinking``
                is off or ``chat_template_kwargs`` is set.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``.

        Raises:
            LLMTimeoutError: If the request exceeds the configured timeout.
            LLMStallError: If a streamed call goes silent past the stall timeout.
            LLMIncompleteStreamError: If a streamed call ends with neither a
                finish reason nor ``[DONE]``.
            LLMClientError: If the server returns an HTTP error, or reports an
                error inside a stream.
            httpx.RequestError: If the connection to the backend fails.
                Transport errors other than timeouts are not wrapped; the
                admission layer catches them to fail over.
        """
        if stall_timeout_seconds is not None:
            return await self._chat_streaming(
                messages,
                tools,
                temperature,
                max_tokens,
                structured_output,
                stall_timeout_seconds,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                chat_template_kwargs=chat_template_kwargs,
                thinking_budget=thinking_budget,
                keep_thinking=keep_thinking,
            )

        url = f"{self._config.url}/chat/completions"
        payload = self._build_payload(
            messages,
            tools,
            temperature,
            max_tokens,
            structured_output,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            chat_template_kwargs=chat_template_kwargs,
            thinking_budget=thinking_budget,
            keep_thinking=keep_thinking,
        )
        logger.debug("chat request", extra={"backend": self._name})

        # One span per HTTP attempt, opened here because the as-sent payload
        # exists only in the client.
        with tracing.span("llm.chat", kind=tracing.LLM) as sp:
            if sp is not None:
                tracing.set_attributes(self._request_span_attributes(payload, streaming=False))
            try:
                response = await self._http.post(url, json=payload)
                response.raise_for_status()
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"Request to '{self._name}' timed out",
                    backend_name=self._name,
                ) from exc
            except httpx.HTTPStatusError as exc:
                # A non-streamed POST has already read the body, so
                # exc.response.text is available for the error message and log.
                raise self._status_error(exc.response, "chat request failed") from exc

            return self._parse_response(response.json())

    async def _chat_streaming(
        self,
        messages: list[BaseMessage],
        tools: list[ToolSchema] | None,
        temperature: float,
        max_tokens: int | None,
        structured_output: dict[str, Any] | None,
        stall_timeout_seconds: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        chat_template_kwargs: dict[str, bool | int | str] | None = None,
        thinking_budget: ThinkingBudget | None = None,
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        """Stream a chat completion and aggregate it into the non-streaming shape.

        Consumes SSE deltas, aggregating ``content`` and ``reasoning_content``
        fragments separately and tool-call fragments by index, and taking usage
        and finish_reason from the final chunk. A monotonic stall clock resets on
        every event; if the gap exceeds ``stall_timeout_seconds`` the stream is
        closed (closing the stream is what frees the backend's slot) and
        :class:`LLMStallError` is raised. The stall clock also covers
        time-to-first-event: a 17K-token prefill at the Spark's ~650 tok/s is
        ~27s, well inside the default threshold. There is no total-duration cap:
        the per-request read timeout is disabled (``read=None``) so a healthy
        multi-minute stream is never cut, while connect/write/pool stay finite.
        The assembled result is routed through :meth:`_parse_response`, so its
        shape is identical to the non-streaming path field for field (text,
        reasoning, tool_calls, usage); finish_reason from the final delta is
        surfaced on ``response_metadata``, as on the non-streaming path.

        Args:
            messages: Conversation history in langchain-core format.
            tools: Optional tool schemas to bind.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.
            structured_output: Optional JSON schema; applied only on a supporting
                backend.
            stall_timeout_seconds: Maximum silence tolerated between SSE events.
            top_p: Optional nucleus sampling cap; sent only when set.
            top_k: Optional top-k sampling cap; sent only when set.
            presence_penalty: Optional presence penalty; sent only when set.
            chat_template_kwargs: Optional chat-template switches; sent only
                when set.
            thinking_budget: Optional cap on the call's thinking; sent only on
                a supporting backend.
            keep_thinking: As in :meth:`chat`.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``, identical in shape to
            :meth:`chat`'s non-streaming return.

        Raises:
            LLMStallError: If no SSE event arrives within the stall timeout.
            LLMIncompleteStreamError: If the stream ends with neither a finish
                reason nor ``[DONE]``.
            LLMTimeoutError: On a connect/transport timeout.
            LLMClientError: If the server returns an HTTP error, or reports an
                error inside the stream.
            httpx.RequestError: If the connection to the backend fails (not
                wrapped, as in :meth:`chat`).
        """
        url = f"{self._config.url}/chat/completions"
        payload = self._build_payload(
            messages,
            tools,
            temperature,
            max_tokens,
            structured_output,
            stream=True,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            chat_template_kwargs=chat_template_kwargs,
            thinking_budget=thinking_budget,
            keep_thinking=keep_thinking,
        )
        # Ask the server to emit a usage record in the final chunk so the streamed
        # result carries real token counts, matching the non-streaming path.
        payload["stream_options"] = {"include_usage": True}
        # Liveness, not duration: disable the read timeout so a healthy long
        # generation is bounded only by the stall clock; keep connect/write/pool
        # finite so a dead socket still fails fast.
        timeout = httpx.Timeout(self._config.llm_request_timeout_seconds, read=None)
        logger.debug("streaming chat request", extra={"backend": self._name})

        # One span around the whole streamed exchange, as on the plain path.
        with tracing.span("llm.chat", kind=tracing.LLM) as sp:
            if sp is not None:
                tracing.set_attributes(self._request_span_attributes(payload, streaming=True))
            return await self._stream_exchange(
                url, payload, timeout, stall_timeout_seconds, traced=sp is not None
            )

    async def _stream_exchange(
        self,
        url: str,
        payload: _JsonDict,
        timeout: httpx.Timeout,
        stall_timeout_seconds: float,
        *,
        traced: bool,
    ) -> tuple[AIMessage, TokenUsage]:
        """Run one streamed exchange and aggregate it; the body of :meth:`_chat_streaming`.

        Runs inside the caller's ``llm.chat`` span when the request is traced.

        Args:
            url: The chat completions URL.
            payload: The request body, already carrying the stream flags.
            timeout: The transport timeout, read disabled.
            stall_timeout_seconds: Maximum silence tolerated between SSE events.
            traced: Whether the request is traced; gates the span timings and
                the partial text kept on a stall or an error event.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``.

        Raises:
            LLMStallError: If no SSE event arrives within the stall timeout.
            LLMIncompleteStreamError: If the stream ends with neither a finish
                reason nor ``[DONE]``.
            LLMTimeoutError: On a connect/transport timeout.
            LLMClientError: If the server returns an HTTP error, or reports an
                error inside the stream.
            httpx.RequestError: If the connection to the backend fails.
        """
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        # Which time-to-first marks are already on the span (traced calls only).
        seen_event = seen_token = seen_content = False
        started = asyncio.get_running_loop().time()
        # The key the first non-empty reasoning delta used, threaded to
        # _parse_response so the log names what was on the wire rather than the
        # synthetic key the message below is rebuilt with.
        wire_reasoning_key: str | None = None
        tool_calls_acc: dict[int, _JsonDict] = {}
        finish_reason: str | None = None
        usage_raw: _JsonDict = {}
        events = 0
        done_seen = False

        try:
            async with self._http.stream("POST", url, json=payload, timeout=timeout) as response:
                if response.is_error:
                    await response.aread()
                    raise self._status_error(response, "streaming supervisor chat failed")
                line_iter = response.aiter_lines()
                last_event = asyncio.get_running_loop().time()
                while True:
                    try:
                        line = await asyncio.wait_for(
                            line_iter.__anext__(), timeout=stall_timeout_seconds
                        )
                    except StopAsyncIteration:
                        break
                    except TimeoutError as exc:
                        gap = asyncio.get_running_loop().time() - last_event
                        chars = sum(len(p) for p in content_parts) + sum(
                            len(p) for p in reasoning_parts
                        )
                        logger.warning(
                            "streaming supervisor call stalled; aborting",
                            extra={
                                "backend": self._name,
                                "seconds_since_last_event": round(gap, 2),
                                "events_received": events,
                                "chars_aggregated": chars,
                            },
                        )
                        if traced:
                            # The text aggregated so far is otherwise discarded.
                            tracing.set_attributes(
                                {
                                    "golem.llm.stall.seconds_since_last_event": round(gap, 3),
                                    "golem.llm.stall.events_received": events,
                                    "golem.llm.stall.chars_aggregated": chars,
                                    "golem.llm.partial_output": "".join(content_parts),
                                    "golem.llm.partial_reasoning": "".join(reasoning_parts),
                                }
                            )
                        raise LLMStallError(
                            f"Stream from '{self._name}' silent for {gap:.1f}s "
                            f"(threshold {stall_timeout_seconds:.0f}s)",
                            backend_name=self._name,
                            seconds_since_last_event=gap,
                            events_received=events,
                            chars_aggregated=chars,
                        ) from exc
                    last_event = asyncio.get_running_loop().time()
                    payload_json = self._sse_data(line)
                    if payload_json is None:
                        continue
                    if payload_json == "[DONE]":
                        done_seen = True
                        break
                    events += 1
                    if traced and not seen_event:
                        seen_event = True
                        tracing.set_attributes(
                            {"golem.llm.time_to_first_event_ms": _ms(last_event - started)}
                        )
                    try:
                        chunk: _JsonDict = json.loads(payload_json)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error") is not None:
                        # The reply failed after the 200 was sent. Raise now: a
                        # [DONE] may still follow and would make the partial
                        # text look complete.
                        if traced:
                            tracing.set_attributes(
                                {
                                    "golem.llm.partial_output": "".join(content_parts),
                                    "golem.llm.partial_reasoning": "".join(reasoning_parts),
                                }
                            )
                        raise self._stream_event_error(
                            chunk["error"],
                            events_received=events,
                            chars_aggregated=sum(len(p) for p in content_parts)
                            + sum(len(p) for p in reasoning_parts),
                        )
                    if chunk.get("usage"):
                        usage_raw = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        # Dual key, as in _parse_response: vLLM streams
                        # `reasoning`, llama.cpp streams `reasoning_content`.
                        delta_reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                        if delta_reasoning:
                            if wire_reasoning_key is None:
                                wire_reasoning_key = (
                                    "reasoning" if delta.get("reasoning") else "reasoning_content"
                                )
                            reasoning_parts.append(delta_reasoning)
                        if traced and not seen_token and (delta.get("content") or delta_reasoning):
                            seen_token = True
                            tracing.set_attributes(
                                {"golem.llm.time_to_first_token_ms": _ms(last_event - started)}
                            )
                        if traced and not seen_content and delta.get("content"):
                            seen_content = True
                            tracing.set_attributes(
                                {"golem.llm.time_to_first_content_ms": _ms(last_event - started)}
                            )
                        for tc in delta.get("tool_calls") or []:
                            self._accumulate_tool_call(tool_calls_acc, tc)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Streaming request to '{self._name}' timed out",
                backend_name=self._name,
            ) from exc

        if finish_reason is None and not done_seen:
            # The server closed the stream without saying the reply was
            # finished, so the text may be a fragment. Accepting it would pass
            # a cut reply on as a complete one.
            chars = sum(len(p) for p in content_parts) + sum(len(p) for p in reasoning_parts)
            logger.warning(
                "stream ended without a finish reason or [DONE]",
                extra={
                    "backend": self._name,
                    "events_received": events,
                    "chars_aggregated": chars,
                },
            )
            raise LLMIncompleteStreamError(
                f"Stream from '{self._name}' ended without a finish reason or [DONE]",
                backend_name=self._name,
                events_received=events,
                chars_aggregated=chars,
            )

        message: _JsonDict = {"content": "".join(content_parts)}
        reasoning_joined = "".join(reasoning_parts)
        if reasoning_joined:
            message["reasoning_content"] = reasoning_joined
        if tool_calls_acc:
            message["tool_calls"] = [
                self._finalize_tool_call(slot) for _, slot in sorted(tool_calls_acc.items())
            ]
        data: _JsonDict = {
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": usage_raw,
        }
        return self._parse_response(data, wire_reasoning_key)

    @staticmethod
    def _sse_data(line: str) -> str | None:
        """Return the payload of a ``data:`` SSE line, or ``None`` for other lines.

        Args:
            line: One raw line from the SSE stream.

        Returns:
            The text after ``data:`` (stripped), or ``None`` for blank lines and
            non-data lines (comments, event fields).
        """
        if not line.startswith("data:"):
            return None
        return line[len("data:") :].strip()

    @staticmethod
    def _accumulate_tool_call(acc: dict[int, _JsonDict], fragment: _JsonDict) -> None:
        """Fold one streamed tool-call fragment into the per-index accumulator.

        OpenAI streams a tool call across chunks: the first fragment carries the
        id and function name, later fragments append ``arguments`` text, all keyed
        by the same ``index``.

        Args:
            acc: The index-keyed accumulator, mutated in place.
            fragment: One ``tool_calls`` delta entry from a chunk.
        """
        index = fragment.get("index", 0)
        slot = acc.setdefault(index, {"id": None, "name": None, "arguments": ""})
        if fragment.get("id"):
            slot["id"] = fragment["id"]
        function = fragment.get("function") or {}
        if function.get("name"):
            slot["name"] = function["name"]
        if function.get("arguments"):
            slot["arguments"] += function["arguments"]

    @staticmethod
    def _finalize_tool_call(slot: _JsonDict) -> _JsonDict:
        """Render an accumulated tool call into the non-streaming message shape."""
        return {
            "id": slot["id"],
            "type": "function",
            "function": {"name": slot["name"], "arguments": slot["arguments"]},
        }

    async def chat_stream(
        self,
        messages: list[BaseMessage],
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream raw SSE lines from the chat completion endpoint.

        Each yielded string is a raw ``data: ...`` SSE line. The streaming
        layer is responsible for parsing these into delta chunks.

        Unlike :meth:`chat`, this does not record usage into the request tally
        (:mod:`golem.llm.usage`) and does not ask the backend for a usage chunk.
        A caller wiring it into a graph must request ``include_usage`` and pass
        the final chunk's usage to :func:`~golem.llm.usage.record_usage`, or that
        call drops out of the request's reported usage.

        Args:
            messages: Conversation history in langchain-core format.
            tools: Optional tools to make available to the model.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.

        Yields:
            Raw SSE data lines from the server.

        Raises:
            LLMTimeoutError: If the connection or streaming exceeds the timeout.
            LLMClientError: If the server returns an HTTP error.
        """
        url = f"{self._config.url}/chat/completions"
        payload = self._build_payload(messages, tools, temperature, max_tokens, stream=True)

        try:
            async with self._http.stream("POST", url, json=payload) as response:
                if response.is_error:
                    # Read the body inside the stream context (it is closed once
                    # the context exits) so the error carries the server's cause.
                    await response.aread()
                    raise self._status_error(response, "streaming chat request failed")
                async for line in response.aiter_lines():
                    if line:
                        yield line
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Streaming request to '{self._name}' timed out",
                backend_name=self._name,
            ) from exc

    def _status_error(self, response: httpx.Response, log_message: str) -> LLMClientError:
        """Build a logged :class:`LLMClientError` from an errored HTTP response.

        The caller must have read the body already (a non-streamed POST has;
        the streaming path calls ``aread`` first). Truncates the body to
        :data:`_ERROR_BODY_CHARS`, logs an error event carrying the status code and
        body, and returns the exception to raise with both folded into its message
        and the truncated body also kept as ``response_body``.

        Args:
            response: The errored HTTP response, its body already read.
            log_message: The error-log event message.

        Returns:
            The :class:`LLMClientError` to raise.
        """
        status_code = response.status_code
        # Both chat paths call this inside their llm.chat span.
        tracing.set_attributes({HTTP_RESPONSE_STATUS_CODE: status_code})
        body = response.text[:_ERROR_BODY_CHARS]
        logger.error(
            log_message,
            extra={"backend": self._name, "status_code": status_code, "response_body": body},
        )
        return LLMClientError(
            f"HTTP {status_code} from '{self._name}': {body}",
            backend_name=self._name,
            status_code=status_code,
            response_body=body,
        )

    def _stream_event_error(
        self,
        error: object,
        *,
        events_received: int,
        chars_aggregated: int,
    ) -> LLMClientError:
        """Build a logged :class:`LLMClientError` from an ``error`` event in a stream.

        The counterpart of :meth:`_status_error` for a failure the server
        reports after it has already answered 200, so the exception carries no
        status code.

        Args:
            error: The event's ``error`` value: usually an object, sometimes a
                plain string.
            events_received: SSE events received, this one included.
            chars_aggregated: Characters aggregated (content plus reasoning)
                before the error.

        Returns:
            The :class:`LLMClientError` to raise, with the error truncated to
            :data:`_ERROR_BODY_CHARS` in its message and ``response_body``.
        """
        text = error if isinstance(error, str) else json.dumps(error, ensure_ascii=False)
        body = text[:_ERROR_BODY_CHARS]
        logger.error(
            "streaming chat returned an error",
            extra={
                "backend": self._name,
                "response_body": body,
                "events_received": events_received,
                "chars_aggregated": chars_aggregated,
            },
        )
        return LLMClientError(
            f"Error in the stream from '{self._name}': {body}",
            backend_name=self._name,
            response_body=body,
        )

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        """Probe the backend's liveness endpoint and cache the result.

        Calls ``GET {base_url}/health`` (stripping the ``/v1`` suffix from the
        configured URL) via the shared :func:`probe_http_health`, so backends
        and tools classify identically. This endpoint does not consume an
        inference slot, which matters under MTP and ``--parallel 1``. Never
        raises.

        Args:
            timeout: Per-probe timeout in seconds, or ``None`` for the default.

        Returns:
            The freshly cached :class:`HealthStatus`.
        """
        self._health = await probe_http_health(
            f"{self.health_base_url}/health", timeout or _HEALTH_TIMEOUT
        )
        return self._health

    def mark_unavailable(self, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        """Invalidate the cached health from the request path.

        The admission layer calls this when a live call reveals the backend is
        unreachable, so placement stops routing here before the next periodic
        probe runs. The monitor's periodic probe restores the backend when it
        answers again. Satisfies the :class:`SupportsMarkUnavailable` protocol.

        Args:
            reason: Why the backend is unavailable; defaults to ``UNREACHABLE``.
        """
        self._health = HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=reason,
            checked_at=datetime.now(UTC),
        )

    async def close(self) -> None:
        """Close the underlying httpx client and release connections."""
        await self._http.aclose()
