"""OpenAI-compatible request/response models for the Golem API."""

import logging
from typing import Any, Literal, Self

from pydantic import BaseModel

from golem.health.models import HealthStatus
from golem.llm.models import TokenUsage

logger = logging.getLogger(__name__)


class StreamOptions(BaseModel):
    """OpenAI ``stream_options`` for a streaming request.

    Unknown sub-keys (for example ``include_obfuscation``) are ignored, so a
    client sending newer options keeps working.

    Args:
        include_usage: When true, the stream ends with a usage chunk before
            ``data: [DONE]``. ``None`` (the wire's ``null``) means false.
    """

    include_usage: bool | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request.

    Args:
        model: Topology name, e.g. ``"quick"`` or ``"research"``.
        messages: Conversation history in OpenAI message format.
        stream: If ``True``, stream the response as SSE chunks.
        stream_options: Streaming options; only ``include_usage`` is honored,
            and only when ``stream`` is true.
        temperature: Accepted for OpenAI compatibility and ignored; each
            topology sets its own sampling.
        max_tokens: Accepted for OpenAI compatibility and ignored.
    """

    model: str
    messages: list[dict[str, Any]]  # noqa: ANN401
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float = 0.7
    max_tokens: int | None = None


class CompletionUsage(BaseModel):
    """OpenAI-compatible token usage for one request.

    For Golem the figures are the sum over every successful backend call the
    request made (all ReAct turns, or every supervisor, worker, repair and
    finalize call of a research run), so ``prompt_tokens`` counts re-sent context
    once per call and is not the conversation's size. See the token usage
    section of docs/architecture.md.

    Args:
        prompt_tokens: Prompt tokens summed over every backend call.
        completion_tokens: Completion tokens summed over every backend call.
        total_tokens: ``prompt_tokens + completion_tokens``.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def from_token_usage(cls, usage: TokenUsage) -> Self:
        """Build the wire usage object from Golem's internal usage.

        Args:
            usage: The request's summed usage (a request tally snapshot).

        Returns:
            The same figures as the OpenAI wire model.
        """
        return cls(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )


class ChatCompletionUsageChunk(BaseModel):
    """The terminal usage chunk of a stream that asked for ``include_usage``.

    OpenAI's shape: the completion's ``id``, ``created`` and ``model``, a
    ``choices`` array that is always empty, and the request's usage. It is sent
    once, after the final content and before ``data: [DONE]``.

    Args:
        id: The completion identifier shared by the response.
        object: Always ``"chat.completion.chunk"``.
        created: Unix timestamp (seconds) when the completion was created.
        model: The model name the request asked for, echoed back.
        choices: Always empty for the usage chunk.
        usage: The request's summed token usage.
    """

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: tuple[()] = ()
    usage: CompletionUsage


class ChatCompletionChoice(BaseModel):
    """A single choice in a chat completion response.

    Args:
        index: Choice index (always 0: Golem returns a single choice).
        message: The assistant message dict.
        finish_reason: Reason the generation stopped.
    """

    index: int = 0
    message: dict[str, Any]  # noqa: ANN401
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible non-streaming chat completion response.

    Args:
        id: Unique response identifier.
        object: Always ``"chat.completion"``.
        model: The topology name that handled the request.
        choices: List of generated choices.
        usage: The request's summed token usage; the endpoint always sets it.
    """

    id: str
    object: str = "chat.completion"
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage | None = None


class GolemRunSummary(BaseModel):
    """How one run ended, returned to an eval harness beside the answer.

    Args:
        trace_id: The request's trace id, as in the ``x-golem-trace-id`` header.
        topology: The resolved topology key.
        duration_ms: Wall-clock time the endpoint spent on the request.
        direct: Research: whether decompose answered directly. ``None`` for Quick.
        rounds: Research: rounds completed. ``None`` for Quick.
        stop_reason: Research: the limit that stopped the run, if one did.
        stopped_on_limit: Research: a hard limit stopped the run. Quick: the
            loop ended on its LLM-call or token budget.
        report_outcome: Research: how the report came to be: ``"complete"``,
            ``"truncated"`` (cut at its token cap, trimmed and marked) or
            ``"modelless"`` (compiled from the findings). ``None`` for Quick
            and for a research run that answered directly.
        findings: Research: finding counts by status. ``None`` for Quick.
        usage: The request's summed token usage.
        llm_calls: Backend calls that returned a response.
        calls_without_usage: Of those, the calls whose backend reported no usage.
    """

    trace_id: str
    topology: str
    duration_ms: int
    direct: bool | None
    rounds: int | None
    stop_reason: str | None
    stopped_on_limit: bool
    report_outcome: str | None
    findings: dict[str, int] | None
    usage: CompletionUsage | None
    llm_calls: int
    calls_without_usage: int


class TracedChatCompletionResponse(ChatCompletionResponse):
    """A blocking response that also carries the run summary.

    Returned only for a request forced with ``x-golem-trace`` that was traced
    and is non-streaming; every other response is a plain
    :class:`ChatCompletionResponse`, so ordinary clients never see the field.

    Args:
        golem: The run summary.
    """

    golem: GolemRunSummary


class ErrorDetail(BaseModel):
    """One error in the OpenAI error shape.

    Args:
        message: A fixed, human-readable description written by Golem.
        type: The error class: ``invalid_request_error`` or ``server_error``.
        param: The request field the error is about, when there is one.
        code: A stable machine-readable code.
    """

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    """The body of every error reply Golem writes.

    Args:
        error: The error.
    """

    error: ErrorDetail


class ModelObject(BaseModel):
    """OpenAI-compatible model listing entry.

    Args:
        id: Topology display name shown in the model selector.
        object: Always ``"model"``.
        owned_by: Identifies the system serving the model.
    """

    id: str
    object: str = "model"
    owned_by: str = "golem"


class HealthResponse(BaseModel):
    """Health payload for the liveness endpoint.

    ``status`` is ``"degraded"`` only when a backend is not available
    (unavailable, or not yet probed since startup). A down tool is listed
    in ``components`` but does NOT degrade overall status.

    Args:
        status: ``"ok"`` or ``"degraded"`` for the system as a whole.
        components: Per-component health, keyed by component name. Includes
            both backends and tools; a tool here may be unavailable without
            flipping ``status``.
    """

    status: Literal["ok", "degraded"]
    # NOTE: components reuses the internal HealthStatus DTO directly, coupling
    # the public /health schema to our internal health representation. Fine
    # while HealthStatus stays a clean wire-safe DTO. If it ever gains
    # internal-only fields (raw exceptions, connection handles, internal
    # timing), split a separate ComponentHealth response shape so they do not
    # leak onto the wire.
    components: dict[str, HealthStatus]
