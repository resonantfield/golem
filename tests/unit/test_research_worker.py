"""Tests for the research worker: graph build, source capture, and Finding.

Network and the LLM are faked. ``FakeAdmission`` scripts the worker's model
calls; tiny in-process tools stand in for the research tools where a real
service would otherwise be required.
"""

import asyncio
import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from golem.agent.nodes import _BUDGET_EXHAUSTED_KEY
from golem.agent.prompts import assemble_system_prompt
from golem.agent.research.models import Finding, FindingStatus, Source, SubtaskSpec
from golem.agent.research.worker import (
    WORKER_SYSTEM_PROMPT,
    _derive_status,
    _parse_worker_result,
    build_research_worker,
    run_worker,
)
from golem.agent.state import AgentState
from golem.config import ResearchLimits, ResearchRoleBudget, TopologyConfig
from golem.exceptions import BackendsExhaustedError
from golem.llm.models import TokenUsage
from golem.status import StatusEvent
from golem.tools.base import BaseTool, ToolMetadata, ToolResult
from golem.tools.calculator import CalculatorTool
from golem.tools.fetch_webpage import FetchWebpageTool
from golem.tools.registry import ToolRegistry
from golem.tools.web_search import WebSearchTool

SOURCE_URL = "https://example.test/article"
SUBTASK = SubtaskSpec(
    label="climate",
    objective="Find the headline number",
    scope="Only the headline number",
    output_format="One sentence",
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeAdmission:
    """Scripts the worker's admission.chat calls with canned AIMessages."""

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
        return self._responses.pop(0), TokenUsage()


class _NoArgs(BaseModel):
    pass


class _FakeWebSearch(BaseTool[_NoArgs]):
    """A web_search stand-in that returns results but no citable source."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="web_search",
            description="fake search",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        return ToolResult(success=True, data="search hits", sources=[])


class _FakeFetch(BaseTool[_NoArgs]):
    """A fetch_webpage stand-in that returns content and one citable source."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="fetch_webpage",
            description="fake fetch",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        return ToolResult(
            success=True,
            data="page content",
            sources=[Source(url=SOURCE_URL, title="Article")],
        )


class _StubWorker:
    """A compiled-graph stand-in whose ainvoke returns a fixed final state."""

    def __init__(self, final_state: AgentState) -> None:
        self._final_state = final_state

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        return self._final_state


class _RaisingWorker:
    """A compiled-graph stand-in whose ainvoke raises an admission error."""

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        raise BackendsExhaustedError("no reachable backend")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _research_config(*, stream_thinking: bool = False) -> TopologyConfig:
    return TopologyConfig(
        display_name="Research",
        builder="research",
        stream_thinking=stream_thinking,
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


def _dl(seconds: float = 10.0) -> float:
    return asyncio.get_running_loop().time() + seconds


def _worker_state() -> AgentState:
    return {
        "messages": [SystemMessage(content="sys"), HumanMessage(content="do the subtask")],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "sources": [],
    }


def _final_state(*, last: AIMessage, sources: list[Source]) -> AgentState:
    return {
        "messages": [HumanMessage(content="q"), last],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 10},
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# Worker system prompt contract
# ---------------------------------------------------------------------------


def test_worker_prompt_carries_conclude_when_ready_contract() -> None:
    """The assembled worker prompt carries the conclude-when-ready contract and
    the budget-awareness line, and no longer tells the worker to attempt fully."""
    prompt = assemble_system_prompt(WORKER_SYSTEM_PROMPT, project_context=None)
    assert "Conclude and report as soon as you can usefully address" in prompt
    assert "diminishing returns" in prompt
    assert "beats exhaustive coverage" in prompt
    assert "List anything you did not cover in the `uncovered` field" in prompt
    assert "Your tool and token budget is limited" in prompt
    assert "favor concluding over marginal additional searches" in prompt
    # The suppress-conclusion instruction is gone.
    assert "Attempt the subtask fully before reporting" not in prompt


# ---------------------------------------------------------------------------
# Tool filtering and graph build
# ---------------------------------------------------------------------------


def test_research_tag_returns_exactly_the_two_research_tools() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(WebSearchTool(base_url=None))
    registry.register(FetchWebpageTool(base_url=None))
    names = {schema.function["name"] for schema in registry.to_schemas(tags={"research"})}
    assert names == {"web_search", "fetch_webpage"}


def test_worker_graph_compiles_without_a_checkpointer() -> None:
    worker = build_research_worker(ToolRegistry(), FakeAdmission([]), _research_config())
    assert worker.checkpointer is None


# ---------------------------------------------------------------------------
# Source capture
# ---------------------------------------------------------------------------


async def test_sources_accumulate_from_fetch_and_not_from_search() -> None:
    registry = ToolRegistry()
    registry.register(_FakeWebSearch())
    registry.register(_FakeFetch())
    admission = FakeAdmission(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {}, "id": "t1"},
                    {"name": "fetch_webpage", "args": {}, "id": "t2"},
                ],
            ),
            AIMessage(content='{"content": "done", "uncovered": []}'),
        ]
    )
    worker = build_research_worker(registry, admission, _research_config())

    final = await worker.ainvoke(
        _worker_state(),
        config={"configurable": {"deadline": _dl(), "worker_label": "x", "subtask_id": "s1"}},
    )

    # Only the fetched page is a source; the search hit is not.
    assert [str(s.url) for s in final["sources"]] == [SOURCE_URL]


# ---------------------------------------------------------------------------
# Status labelling
# ---------------------------------------------------------------------------


async def test_worker_emits_under_researcher_label() -> None:
    admission = FakeAdmission([AIMessage(content='{"content": "done", "uncovered": []}')])
    worker = build_research_worker(ToolRegistry(), admission, _research_config())

    events: list[StatusEvent] = []
    config = {"configurable": {"deadline": _dl(), "worker_label": "climate", "subtask_id": "s1"}}
    async for event in worker.astream(_worker_state(), config=config, stream_mode="custom"):
        events.append(event)

    assert events
    assert all(e.agent_name == "Researcher:climate" for e in events)
    assert all(e.agent_role == "worker" for e in events)


# ---------------------------------------------------------------------------
# WorkerResult parsing and repair
# ---------------------------------------------------------------------------


def test_parse_worker_result_plain_json() -> None:
    result = _parse_worker_result('{"content": "answer", "uncovered": ["gap"]}')
    assert result.content == "answer"
    assert result.uncovered == ["gap"]


def test_parse_worker_result_tolerates_fence_and_prose() -> None:
    fenced = _parse_worker_result('```json\n{"content": "a", "uncovered": []}\n```')
    assert fenced.content == "a"
    prosed = _parse_worker_result('Here it is:\n{"content": "b", "uncovered": []}\nThanks.')
    assert prosed.content == "b"


async def test_run_worker_repairs_a_malformed_final_message() -> None:
    stub = _StubWorker(
        _final_state(
            last=AIMessage(content="sorry, no JSON here"),
            sources=[Source(url=SOURCE_URL, title="Article")],
        )
    )
    admission = FakeAdmission([AIMessage(content='{"content": "repaired", "uncovered": []}')])

    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert finding.content == "repaired"
    assert finding.status is FindingStatus.OK  # content + a source, no uncovered
    assert len(admission.calls) == 1  # exactly one repair attempt


class _CapturingWorker:
    """A worker stand-in that records the config passed to each ainvoke."""

    def __init__(self) -> None:
        self.configs: list[object] = []

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        self.configs.append(config)
        return _final_state(
            last=AIMessage(content='{"content": "done", "uncovered": []}'), sources=[]
        )


async def test_run_worker_sets_worker_sized_recursion_limit() -> None:
    """The worker gets its own top-level recursion_limit sized to its call budget,
    2 * max_llm_calls + 3, rather than inheriting the supervisor graph's limit."""
    # Representative worker budget: the shipped research worker role budget.
    worker_budget = ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000)
    worker = _CapturingWorker()

    await run_worker(
        SUBTASK,
        "s1",
        worker=worker,
        admission=FakeAdmission([]),
        deadline=_dl(),
        correlation_id="c",
    )

    config = worker.configs[-1]
    assert isinstance(config, dict)
    assert config.get("recursion_limit") == 2 * worker_budget.max_llm_calls + 3  # 27
    # Top level, not nested under "configurable".
    assert "recursion_limit" not in (config.get("configurable") or {})


# ---------------------------------------------------------------------------
# Status derivation
# ---------------------------------------------------------------------------


def test_derive_status_ok() -> None:
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("answer", src, [], errored=False) is FindingStatus.OK


def test_derive_status_partial_on_uncovered() -> None:
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("answer", src, ["a gap"], errored=False) is FindingStatus.PARTIAL


def test_derive_status_empty_without_content_or_sources() -> None:
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("", src, [], errored=False) is FindingStatus.EMPTY
    assert _derive_status("answer", [], [], errored=False) is FindingStatus.EMPTY


def test_derive_status_errored_takes_precedence() -> None:
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("answer", src, [], errored=True) is FindingStatus.ERRORED


async def test_run_worker_ok_finding_end_to_end() -> None:
    stub = _StubWorker(
        _final_state(
            last=AIMessage(content='{"content": "the answer", "uncovered": []}'),
            sources=[Source(url=SOURCE_URL, title="Article")],
        )
    )
    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=FakeAdmission([]), deadline=_dl(), correlation_id="c"
    )
    assert finding.status is FindingStatus.OK
    assert finding.content == "the answer"
    assert finding.subtask_id == "s1"
    assert finding.subtask == SUBTASK.objective


async def test_run_worker_partial_finding_end_to_end() -> None:
    stub = _StubWorker(
        _final_state(
            last=AIMessage(content='{"content": "partial", "uncovered": ["a gap"]}'),
            sources=[Source(url=SOURCE_URL)],
        )
    )
    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=FakeAdmission([]), deadline=_dl(), correlation_id="c"
    )
    assert finding.status is FindingStatus.PARTIAL
    assert finding.uncovered == ["a gap"]


# ---------------------------------------------------------------------------
# Failure containment
# ---------------------------------------------------------------------------


async def test_backends_exhausted_yields_errored_finding_not_raise() -> None:
    finding = await run_worker(
        SUBTASK,
        "s1",
        worker=_RaisingWorker(),
        admission=FakeAdmission([]),
        deadline=_dl(),
        correlation_id="c",
    )
    assert isinstance(finding, Finding)
    assert finding.status is FindingStatus.ERRORED
    assert finding.content == ""
    assert finding.subtask_id == "s1"


async def test_worker_containment_logs_the_cause_with_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The errored Finding must be diagnosable: the contained exception's type and
    # traceback are recorded (exc_info), not flattened to a bare string.
    with caplog.at_level(logging.WARNING, logger="golem.agent.research.worker"):
        await run_worker(
            SUBTASK,
            "s1",
            worker=_RaisingWorker(),
            admission=FakeAdmission([]),
            deadline=_dl(),
            correlation_id="corr-9",
        )

    record = next(r for r in caplog.records if "returning an errored finding" in r.getMessage())
    assert record.exc_info is not None
    assert record.exc_info[0] is BackendsExhaustedError  # the actual cause
    assert record.correlation_id == "corr-9"
    assert record.subtask_id == "s1"
    assert record.error_type == "BackendsExhaustedError"


async def test_budget_stop_with_no_content_is_errored_but_keeps_sources() -> None:
    budget_msg = AIMessage(
        content="I have reached the maximum number of LLM calls for this request.",
        additional_kwargs={_BUDGET_EXHAUSTED_KEY: True},
    )
    stub = _StubWorker(_final_state(last=budget_msg, sources=[Source(url=SOURCE_URL)]))

    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=FakeAdmission([]), deadline=_dl(), correlation_id="c"
    )

    assert finding.status is FindingStatus.ERRORED
    assert finding.content == ""
    assert [str(s.url) for s in finding.sources] == [SOURCE_URL]
