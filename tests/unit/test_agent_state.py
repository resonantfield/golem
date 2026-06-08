"""Tests for golem.agent.state."""

from golem.agent.state import AgentState, BudgetUsage


def test_budget_usage_keys() -> None:
    usage: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    assert usage["llm_calls"] == 0
    assert usage["tool_calls"] == 0
    assert usage["total_tokens"] == 0


def test_agent_state_keys() -> None:
    keys = AgentState.__annotations__.keys()
    assert "messages" in keys
    assert "status_updates" in keys
    assert "correlation_id" in keys
    assert "budget_usage" in keys
    assert "sources" in keys
