"""Tests for golem.agent.prompts."""

from datetime import UTC, datetime

import pytest

from golem.agent.prompts import assemble_system_prompt, current_date_line


def test_no_project_context_returns_topology_prompt() -> None:
    result = assemble_system_prompt("Be helpful.")
    assert result == "Be helpful."


def test_with_project_context_prepends_it() -> None:
    result = assemble_system_prompt("Be helpful.", project_context="Project: Golem")
    assert result.startswith("Project: Golem")
    assert "Be helpful." in result


def test_separator_present_when_context_given() -> None:
    result = assemble_system_prompt("topology", project_context="context")
    assert "\n\n---\n\n" in result


def test_context_before_topology_prompt() -> None:
    result = assemble_system_prompt("topology", project_context="context")
    assert result.index("context") < result.index("topology")


def test_none_context_returns_only_topology() -> None:
    result = assemble_system_prompt("only this", project_context=None)
    assert result == "only this"
    assert "---" not in result


def test_empty_topology_prompt_with_context() -> None:
    result = assemble_system_prompt("", project_context="ctx")
    assert result.startswith("ctx")


@pytest.mark.parametrize(
    "topology,context,expected_separator",
    [
        ("tp", "ctx", True),
        ("tp", None, False),
    ],
)
def test_separator_only_when_context_present(
    topology: str, context: str | None, expected_separator: bool
) -> None:
    result = assemble_system_prompt(topology, project_context=context)
    assert ("---" in result) == expected_separator


def test_date_line_sits_between_context_and_topology_prompt() -> None:
    result = assemble_system_prompt("topology", project_context="ctx", date_line="DATE")
    assert result == "ctx\n\n---\n\nDATE\n\n---\n\ntopology"


def test_date_line_leads_when_there_is_no_context() -> None:
    assert assemble_system_prompt("topology", None, "DATE") == "DATE\n\n---\n\ntopology"


def test_blank_date_line_adds_nothing() -> None:
    assert assemble_system_prompt("topology", "ctx", "") == "ctx\n\n---\n\ntopology"


def test_date_line_format() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    assert current_date_line("UTC", now=now) == "Today's date is Thursday, 24 December 2026."


def test_date_line_day_has_no_leading_zero() -> None:
    now = datetime(2027, 1, 3, 12, 0, tzinfo=UTC)
    assert current_date_line("UTC", now=now) == "Today's date is Sunday, 3 January 2027."


def test_date_line_near_midnight_follows_the_timezone() -> None:
    # 02:30 UTC on New Year's Day is still 21:30 the evening before in New York.
    now = datetime(2027, 1, 1, 2, 30, tzinfo=UTC)
    assert current_date_line("UTC", now=now) == "Today's date is Friday, 1 January 2027."
    assert (
        current_date_line("America/New_York", now=now)
        == "Today's date is Thursday, 31 December 2026."
    )


def test_date_line_uses_the_current_time_by_default() -> None:
    before = current_date_line("UTC", now=datetime.now(UTC))
    line = current_date_line("UTC")
    assert line in {before, current_date_line("UTC", now=datetime.now(UTC))}
