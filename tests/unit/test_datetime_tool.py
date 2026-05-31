"""Tests for golem.tools.datetime_tool.DatetimeTool."""

from datetime import datetime

import pytest

from golem.status import CollectingStatusEmitter
from golem.tools.datetime_tool import DatetimeArgs, DatetimeTool


@pytest.fixture
def tool() -> DatetimeTool:
    return DatetimeTool()


@pytest.fixture
def emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_metadata_name(tool: DatetimeTool) -> None:
    assert tool.metadata.name == "get_current_datetime"


def test_metadata_has_utility_tag(tool: DatetimeTool) -> None:
    assert "utility" in tool.metadata.tags


def test_metadata_args_schema(tool: DatetimeTool) -> None:
    assert tool.metadata.args_schema is DatetimeArgs


# ---------------------------------------------------------------------------
# execute()
# ---------------------------------------------------------------------------


async def test_utc_default_returns_iso_string(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(DatetimeArgs(timezone="UTC"), emitter)
    assert result.success is True
    # Must be parseable as ISO 8601
    parsed = datetime.fromisoformat(result.data)
    assert parsed.tzinfo is not None


async def test_timezone_new_york(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(DatetimeArgs(timezone="America/New_York"), emitter)
    assert result.success is True
    parsed = datetime.fromisoformat(result.data)
    assert parsed.tzinfo is not None


async def test_timezone_london(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(DatetimeArgs(timezone="Europe/London"), emitter)
    assert result.success is True


async def test_invalid_timezone_returns_failure(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(DatetimeArgs(timezone="Not/ATimezone"), emitter)
    assert result.success is False
    assert result.error is not None
    assert "Not/ATimezone" in result.error


async def test_default_timezone_is_utc(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    args = DatetimeArgs()
    assert args.timezone == "UTC"
    result = await tool.execute(args, emitter)
    assert result.success is True


async def test_run_with_valid_args(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.run({"timezone": "UTC"}, emitter)
    assert result.success is True


async def test_run_with_invalid_timezone_via_run(
    tool: DatetimeTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.run({"timezone": "Fake/Zone"}, emitter)
    assert result.success is False
