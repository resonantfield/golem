"""OpenAI-compatible request/response models for the Golem API."""

import logging
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request.

    Args:
        model: Topology name, e.g. ``"quick"`` or ``"research"``.
        messages: Conversation history in OpenAI message format.
        stream: If ``True``, stream the response as SSE chunks.
        temperature: Sampling temperature passed to the LLM.
        max_tokens: Maximum tokens to generate, or ``None`` for the
            backend default.
    """

    model: str
    messages: list[dict[str, Any]]  # noqa: ANN401
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int | None = None


class ChatCompletionChoice(BaseModel):
    """A single choice in a chat completion response.

    Args:
        index: Choice index (always 0 in M1).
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
        usage: Token usage statistics, or ``None`` if not tracked.
    """

    id: str
    object: str = "chat.completion"
    model: str
    choices: list[ChatCompletionChoice]
    usage: dict[str, Any] | None = None  # noqa: ANN401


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
