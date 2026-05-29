"""Tests for golem.llm.models."""

import pytest
from pydantic import ValidationError

from golem.llm.models import TokenUsage, ToolSchema


class TestToolSchema:
    def test_default_type_is_function(self) -> None:
        schema = ToolSchema(function={"name": "foo", "description": "bar", "parameters": {}})
        assert schema.type == "function"

    def test_type_field_is_literal(self) -> None:
        with pytest.raises(ValidationError):
            ToolSchema(type="invalid", function={})  # type: ignore[arg-type]

    def test_function_field_accepts_any_dict(self) -> None:
        fn = {"name": "calc", "description": "...", "parameters": {"type": "object"}}
        schema = ToolSchema(function=fn)
        assert schema.function["name"] == "calc"

    def test_serialises_to_openai_shape(self) -> None:
        schema = ToolSchema(function={"name": "f", "description": "d", "parameters": {}})
        d = schema.model_dump()
        assert d["type"] == "function"
        assert "function" in d


class TestTokenUsage:
    def test_defaults_are_zero(self) -> None:
        usage = TokenUsage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0

    def test_fields_can_be_set(self) -> None:
        usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        assert usage.prompt_tokens == 10
        assert usage.completion_tokens == 20
        assert usage.total_tokens == 30

    def test_partial_construction(self) -> None:
        usage = TokenUsage(prompt_tokens=5)
        assert usage.prompt_tokens == 5
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0
