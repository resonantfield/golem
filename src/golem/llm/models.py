"""Golem-specific LLM data types.

Message types (HumanMessage, AIMessage, etc.) are sourced from langchain-core
and used directly throughout the codebase without wrapping.
"""

from typing import Any, Literal

from pydantic import BaseModel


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
