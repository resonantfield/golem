"""Golem-specific LLM data types.

Message types (HumanMessage, AIMessage, etc.) are sourced from langchain-core
and used directly throughout the codebase without wrapping.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ToolSchema(BaseModel):
    """OpenAI function-calling schema for tool binding.

    Args:
        type: Schema type; always ``"function"`` for OpenAI-compatible schemas.
        function: Function definition containing ``name``, ``description``,
            and ``parameters`` (JSON Schema object).
    """

    type: Literal["function"] = "function"
    function: dict[str, Any]


class TokenUsage(BaseModel):
    """Token consumption for a single LLM call.

    Args:
        prompt_tokens: Tokens consumed by the prompt.
        completion_tokens: Tokens generated in the completion.
        total_tokens: Sum of prompt and completion tokens.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ThinkingBudget(BaseModel):
    """A per-request cap on a call's thinking, for backends that support one.

    Thinking stays on: when the model has spent ``tokens`` on reasoning the
    backend closes the reasoning with ``message`` and the model goes on to its
    answer.

    Args:
        tokens: The most tokens the call may spend on thinking.
        message: Text the backend appends to the reasoning when it forces the
            close, written in the model's voice.
    """

    model_config = ConfigDict(frozen=True)

    tokens: int
    message: str
