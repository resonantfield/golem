"""Integration test: the research topology end to end with a fake admission.

Drives the compiled research graph (real supervisor nodes and a real worker
subgraph) over a scripted ``FakeAdmission``. The worker runs with an empty tool
registry, so each worker makes exactly one LLM call (its WorkerResult) and the
scripted sequence stays deterministic. Stage 4's report is uncited: the test
asserts a report comes out, not citation structure.
"""

import asyncio
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.agent.research.graph import build_research_graph, research_recursion_limit
from golem.agent.research.state import ResearchState
from golem.config import ResearchLimits, ResearchRoleBudget, TopologyConfig
from golem.llm.models import TokenUsage
from golem.status import StatusEvent
from golem.tools.registry import ToolRegistry


class FakeAdmission:
    """Scripts supervisor and worker admission.chat calls in sequence."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[BaseMessage]]] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        return self._responses.pop(0), TokenUsage(total_tokens=5)


def _config() -> TopologyConfig:
    return TopologyConfig(
        display_name="Research",
        builder="research",
        stream_thinking=False,
        role_backends={"supervisor": "sup", "worker": ["w"]},
        limits=ResearchLimits(
            supervisor=ResearchRoleBudget(
                max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
            ),
            worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
            max_workers=9,
            max_rounds=4,
            max_wall_clock_seconds=600,
            max_call_retries=2,
        ),
    )


def _initial_state(query: str = "What is the state of X?") -> ResearchState:
    limits = _config().limits
    assert isinstance(limits, ResearchLimits)
    return {
        "messages": [HumanMessage(content=query)],
        "findings": [],
        "plan": None,
        "round": 0,
        "deadline": asyncio.get_running_loop().time() + limits.max_wall_clock_seconds,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "stopped_on_budget": False,
        "report": None,
        "correlation_id": "e2e",
        "golem_md": "",
        "status_updates": [],
    }


def _run_config() -> dict[str, Any]:
    limits = _config().limits
    assert isinstance(limits, ResearchLimits)
    return {
        "configurable": {"thread_id": "e2e"},
        "recursion_limit": research_recursion_limit(limits),
    }


def _plan_one(label: str = "alpha") -> str:
    return (
        '{"kind": "plan", "plan": "investigate", "subtasks": '
        f'[{{"label": "{label}", "objective": "find X", "scope": "only X", '
        '"output_format": "prose"}]}'
    )


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


async def test_research_run_produces_a_report() -> None:
    admission = FakeAdmission(
        [
            AIMessage(content=_plan_one()),  # decompose -> plan, one subtask
            AIMessage(content='{"content": "found some X", "uncovered": []}'),  # worker
            AIMessage(content='{"kind": "done"}'),  # assess -> done
            AIMessage(content="Here is the final report on X."),  # synthesize
        ]
    )
    graph = build_research_graph(ToolRegistry(), admission, _config())  # type: ignore[arg-type]

    result = await graph.ainvoke(_initial_state(), config=_run_config())

    assert result["messages"][-1].content == "Here is the final report on X."
    assert result["report"] == "Here is the final report on X."
    assert len(result["findings"]) == 1
    # Supervisor calls: decompose, assess, synthesize. The worker call is the
    # fourth scripted response, so all four were consumed.
    assert admission._responses == []  # noqa: SLF001 -- assert the script was exhausted


async def test_direct_answer_dispatches_no_workers() -> None:
    admission = FakeAdmission([AIMessage(content='{"kind": "answer", "answer": "X is 42."}')])
    graph = build_research_graph(ToolRegistry(), admission, _config())  # type: ignore[arg-type]

    result = await graph.ainvoke(_initial_state(), config=_run_config())

    assert result["messages"][-1].content == "X is 42."
    assert result["findings"] == []
    # Exactly one supervisor call (decompose); no worker was ever dispatched.
    assert len(admission.calls) == 1
    assert admission.calls[0][0] == "supervisor"


async def test_supervisor_and_worker_status_reach_one_stream() -> None:
    admission = FakeAdmission(
        [
            AIMessage(content=_plan_one("alpha")),
            AIMessage(content='{"content": "found some X", "uncovered": []}'),
            AIMessage(content='{"kind": "done"}'),
            AIMessage(content="The report."),
        ]
    )
    graph = build_research_graph(ToolRegistry(), admission, _config())  # type: ignore[arg-type]

    events: list[StatusEvent] = []
    async for event in graph.astream(_initial_state(), config=_run_config(), stream_mode="custom"):
        if isinstance(event, StatusEvent):
            events.append(event)

    names = {e.agent_name for e in events}
    # Both the supervisor and the worker emitted through the one run stream.
    assert "Supervisor" in names
    assert "Researcher:alpha" in names
