"""Async HTTP client for a single llama-server backend."""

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

from golem.config import BackendConfig
from golem.exceptions import LLMClientError, LLMTimeoutError
from golem.health.checkable import probe_http_health
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.llm.models import TokenUsage, ToolSchema

# Default per-probe timeout for the backend health check, in seconds.
_HEALTH_TIMEOUT: float = 5.0

# How many characters of an HTTP error response body to keep in the raised error
# and the error log. Backends return the actionable cause here (e.g. a vLLM 400
# "System message must be at the beginning"); dropping it has obscured incidents.
_ERROR_BODY_CHARS: int = 500

logger = logging.getLogger(__name__)

# Matches <think>...</think> blocks produced by deepseek reasoning format.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# OpenAI-compatible JSON payloads are open dicts. Using a type alias keeps
# ANN401 suppressions out of every individual function signature.
_JsonDict = dict[str, Any]


class LLMClient:
    """Async client for a single llama-server backend.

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

    def _message_to_dict(self, msg: BaseMessage) -> _JsonDict:
        """Convert a langchain-core message to an OpenAI-format dict.

        langchain-core content format is compatible with the OpenAI wire format
        (both accept ``str`` or a list of content blocks), so it is passed through
        unchanged for text and vision messages.

        Args:
            msg: A langchain-core BaseMessage subclass.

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
            return d

        # Fallback for any other BaseMessage subtype.
        return {"role": "user", "content": str(msg.content)}

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: list[ToolSchema] | None,
        temperature: float,
        max_tokens: int | None,
        structured_output: dict[str, Any] | None = None,
        stream: bool = False,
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

        Returns:
            Dict ready for JSON encoding.
        """
        payload: _JsonDict = {
            "model": self._config.model_name,
            "messages": [self._message_to_dict(m) for m in messages],
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [t.model_dump() for t in tools]
        if structured_output is not None and self._config.supports_structured_output:
            payload["structured_outputs"] = {"json": structured_output}
        return payload

    def _extract_reasoning(self, content: str) -> tuple[str, str | None]:
        """Strip ``<think>...</think>`` blocks from content and return them separately.

        Args:
            content: Raw model output string.

        Returns:
            Tuple of ``(cleaned_content, reasoning_content)``. ``reasoning_content``
            is ``None`` if no ``<think>`` block was present.
        """
        match = _THINK_RE.search(content)
        if not match:
            return content, None
        reasoning = match.group(1).strip()
        cleaned = _THINK_RE.sub("", content).strip()
        return cleaned, reasoning

    def _parse_response(self, data: _JsonDict) -> tuple[AIMessage, TokenUsage]:
        """Parse a chat completion JSON response into langchain-core types.

        Args:
            data: Decoded JSON response from llama-server.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``.
        """
        message: _JsonDict = data["choices"][0]["message"]
        content: str = message.get("content") or ""

        additional_kwargs: _JsonDict = {}
        if self._config.reasoning_format == "deepseek":
            content, reasoning = self._extract_reasoning(content)
            if reasoning is not None:
                additional_kwargs["reasoning_content"] = reasoning

        tool_calls: list[_JsonDict] = []
        for tc in message.get("tool_calls") or []:
            tool_calls.append(
                {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "args": json.loads(tc["function"]["arguments"]),
                    "type": "tool_call",
                }
            )

        ai_message = AIMessage(
            content=content,
            tool_calls=tool_calls,
            additional_kwargs=additional_kwargs,
        )

        raw_usage: _JsonDict = data.get("usage") or {}
        token_usage = TokenUsage(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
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
    ) -> tuple[AIMessage, TokenUsage]:
        """Send a chat completion request and return the full response.

        Args:
            messages: Conversation history in langchain-core format.
            tools: Optional tools to make available to the model.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.
            structured_output: Optional JSON schema constraining the response.
                Applied to the request only when this backend declares
                ``supports_structured_output``; otherwise ignored.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)``.

        Raises:
            LLMTimeoutError: If the request exceeds the configured timeout.
            LLMClientError: If the server returns an HTTP error.
        """
        url = f"{self._config.url}/chat/completions"
        payload = self._build_payload(messages, tools, temperature, max_tokens, structured_output)
        logger.debug("chat request", extra={"backend": self._name})

        try:
            response = await self._http.post(url, json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Request to '{self._name}' timed out",
                backend_name=self._name,
            ) from exc
        except httpx.HTTPStatusError as exc:
            # A non-streamed POST has already read the body, so exc.response.text
            # is available for the error message and log.
            raise self._status_error(exc.response, "chat request failed") from exc

        return self._parse_response(response.json())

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
        body, and returns the exception to raise with both folded into its message.

        Args:
            response: The errored HTTP response, its body already read.
            log_message: The error-log event message.

        Returns:
            The :class:`LLMClientError` to raise.
        """
        status_code = response.status_code
        body = response.text[:_ERROR_BODY_CHARS]
        logger.error(
            log_message,
            extra={"backend": self._name, "status_code": status_code, "response_body": body},
        )
        return LLMClientError(
            f"HTTP {status_code} from '{self._name}': {body}",
            backend_name=self._name,
            status_code=status_code,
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
