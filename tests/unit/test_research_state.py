"""Tests for golem.agent.research.state."""

from golem.agent.research.state import ResearchState


def test_research_state_keys() -> None:
    keys = ResearchState.__annotations__.keys()
    for expected in (
        "messages",
        "findings",
        "plan",
        "round",
        "deadline",
        "budget_usage",
        "stopped_on_limit",
        "report",
        "carry_forward",
        "previous_question",
        "previous_answer",
        "interim_requested",
        "query_context",
        "earlier_pictures",
        "correlation_id",
        "status_updates",
    ):
        assert expected in keys
