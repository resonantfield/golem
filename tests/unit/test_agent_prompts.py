"""Tests for golem.agent.prompts."""

import pytest

from golem.agent.prompts import assemble_system_prompt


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
