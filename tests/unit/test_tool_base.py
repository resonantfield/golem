"""Tests for golem.tools.base."""

import pytest
from pydantic import BaseModel

from golem.status import CollectingStatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult

# ---------------------------------------------------------------------------
# Concrete test double
# ---------------------------------------------------------------------------


class _Args(BaseModel):
    value: int


class _GoodTool(BaseTool[_Args]):
    """Tool that succeeds normally."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="good_tool",
            description="A well-behaved test tool.",
            args_schema=_Args,
            tags=frozenset({"test"}),
        )

    async def execute(self, args: _Args, emitter: CollectingStatusEmitter) -> ToolResult:  # type: ignore[override]
        return ToolResult(success=True, data=str(args.value))


class _RaisingTool(BaseTool[_Args]):
    """Tool whose execute() always raises."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="raising_tool",
            description="A tool that always explodes.",
            args_schema=_Args,
            tags=frozenset(),
        )

    async def execute(self, args: _Args, emitter: CollectingStatusEmitter) -> ToolResult:  # type: ignore[override]
        raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# ToolResult
# ---------------------------------------------------------------------------


class TestToolResult:
    def test_success_result(self) -> None:
        r = ToolResult(success=True, data="hello")
        assert r.success is True
        assert r.data == "hello"
        assert r.error is None

    def test_failure_result(self) -> None:
        r = ToolResult(success=False, data="", error="oops")
        assert r.success is False
        assert r.error == "oops"


# ---------------------------------------------------------------------------
# ToolMetadata
# ---------------------------------------------------------------------------


class TestToolMetadata:
    def test_tags_default_empty(self) -> None:
        m = ToolMetadata(name="t", description="d", args_schema=_Args)
        assert m.tags == frozenset()

    def test_tags_stored_as_frozenset(self) -> None:
        m = ToolMetadata(name="t", description="d", args_schema=_Args, tags=frozenset({"a", "b"}))
        assert isinstance(m.tags, frozenset)


# ---------------------------------------------------------------------------
# BaseTool.run() -- the harness entry point
# ---------------------------------------------------------------------------


@pytest.fixture
def emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


async def test_run_with_valid_args_calls_execute(emitter: CollectingStatusEmitter) -> None:
    tool = _GoodTool()
    result = await tool.run({"value": 42}, emitter)
    assert result.success is True
    assert result.data == "42"


async def test_run_with_invalid_args_returns_failure(emitter: CollectingStatusEmitter) -> None:
    tool = _GoodTool()
    result = await tool.run({"value": "not-an-int"}, emitter)
    assert result.success is False
    assert result.error is not None
    assert "Invalid arguments" in result.error


async def test_run_with_missing_args_returns_failure(emitter: CollectingStatusEmitter) -> None:
    tool = _GoodTool()
    result = await tool.run({}, emitter)
    assert result.success is False
    assert result.error is not None


async def test_run_never_raises_when_execute_raises(emitter: CollectingStatusEmitter) -> None:
    tool = _RaisingTool()
    result = await tool.run({"value": 1}, emitter)
    assert result.success is False
    assert result.error is not None
    assert "RuntimeError" in result.error
    assert "boom" in result.error


async def test_run_wraps_exception_class_name(emitter: CollectingStatusEmitter) -> None:
    tool = _RaisingTool()
    result = await tool.run({"value": 1}, emitter)
    assert "Tool execution failed" in (result.error or "")


async def test_run_returns_tool_result_not_raises(emitter: CollectingStatusEmitter) -> None:
    """run() must return ToolResult under all circumstances."""
    tool = _RaisingTool()
    try:
        result = await tool.run({"value": 99}, emitter)
    except Exception:
        pytest.fail("run() raised an exception -- it should always return ToolResult")
    assert isinstance(result, ToolResult)
