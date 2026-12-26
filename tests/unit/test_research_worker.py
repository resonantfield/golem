"""Tests for the research worker: graph build, source capture, and Finding.

Network and the LLM are faked. ``FakeAdmission`` scripts the worker's model
calls; tiny in-process tools stand in for the research tools where a real
service would otherwise be required.
"""

import asyncio
import json
import logging
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel

from golem.agent.prompts import assemble_system_prompt
from golem.agent.research.models import (
    DraftState,
    Finding,
    FindingStatus,
    Source,
    SubtaskSpec,
    WorkerResult,
)
from golem.agent.research.worker import (
    _NUDGE_TEXT,
    WORKER_SYSTEM_PROMPT,
    _derive_status,
    _finalize,
    _finalize_system_prompt,
    _frame_subtask,
    _nudge_for,
    _parse_worker_result,
    _trim_transcript,
    build_research_worker,
    call_worker_model,
    run_worker,
)
from golem.agent.state import AgentState
from golem.config import (
    FinalizeSettings,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
    TopologyLimits,
)
from golem.exceptions import BackendsExhaustedError
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter, StatusEvent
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

# A finding body that clears the finalize classification's default 400-char
# floor (and has no stub tail), so a scripted finalize reply classifies OK and
# triggers no salvage retry.
LONG_TEXT = ("lorem " * 80).strip()


def _ok_finalize(uncovered: list[str] | None = None) -> AIMessage:
    """A fresh finalize reply that classifies OK under the default settings."""
    return AIMessage(content=json.dumps({"content": LONG_TEXT, "uncovered": uncovered or []}))


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeAdmission:
    """Scripts the worker's admission.chat calls with canned AIMessages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[BaseMessage]]] = []
        self.max_tokens_seen: list[int | None] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append((role, list(messages)))
        self.max_tokens_seen.append(max_tokens)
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


class _NotOffered(BaseTool[_NoArgs]):
    """A registered tool without the research tag, so workers are not offered it."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="calculator", description="fake calc", args_schema=_NoArgs, tags=frozenset()
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        return ToolResult(success=True, data="4")


class _FailingWebSearch(BaseTool[_NoArgs]):
    """A web_search stand-in whose service is down: a soft failure, no source."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="web_search",
            description="failing search",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        return ToolResult(success=False, data="", error="web_search: service unreachable.")


class _CountingFetch(BaseTool[_NoArgs]):
    """A fetch_webpage stand-in that counts how many times it is executed."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="fetch_webpage",
            description="counting fetch",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: Any) -> ToolResult:  # noqa: ANN401
        self.calls += 1
        return ToolResult(success=True, data="page content", sources=[])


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


def _research_config(
    *,
    stream_thinking: bool = False,
    worker_max_llm_calls: int = 12,
    worker_max_tool_calls: int = 20,
    worker_max_total_tokens: int = 32000,
    worker_turn_max_tokens: int = 2048,
) -> TopologyConfig:
    return TopologyConfig(
        display_name="Research",
        builder="research",
        stream_thinking=stream_thinking,
        role_backends={"supervisor": "sup", "worker": ["w"]},
        limits=ResearchLimits(
            supervisor=ResearchRoleBudget(
                max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
            ),
            worker=ResearchRoleBudget(
                max_llm_calls=worker_max_llm_calls,
                max_tool_calls=worker_max_tool_calls,
                max_total_tokens=worker_max_total_tokens,
            ),
            max_workers=9,
            max_rounds=4,
            max_wall_clock_seconds=600,
            max_call_retries=2,
            worker_turn_max_tokens=worker_turn_max_tokens,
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


async def test_unknown_tool_name_does_not_end_the_worker() -> None:
    # The model invents a tool, is told so, then fetches and concludes. Before
    # this was contained, the ToolNotFoundError left the worker graph and the
    # round's gather backstop turned all the worker's work into ERRORED.
    registry = ToolRegistry()
    registry.register(_FakeWebSearch())
    registry.register(_FakeFetch())
    registry.register(_NotOffered())
    admission = FakeAdmission(
        [
            AIMessage(content="", tool_calls=[{"name": "browse", "args": {}, "id": "t1"}]),
            AIMessage(content="", tool_calls=[{"name": "fetch_webpage", "args": {}, "id": "t2"}]),
            AIMessage(content="draft answer"),
            _ok_finalize(),
        ]
    )
    worker = build_research_worker(registry, admission, _research_config())

    finding = await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert finding.status is FindingStatus.OK
    assert [str(s.url) for s in finding.sources] == [SOURCE_URL]
    # The model's next input carries the error, naming only the offered tools.
    second_call = admission.calls[1][1]
    tool_message = second_call[-1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == (
        "Error: there is no tool named 'browse'. Available tools: web_search, "
        "fetch_webpage. Call one of those, or answer without a tool call."
    )


async def test_unknown_tool_call_is_not_billed_to_the_worker() -> None:
    registry = ToolRegistry()
    registry.register(_FakeWebSearch())
    registry.register(_FakeFetch())
    admission = FakeAdmission(
        [
            AIMessage(content="", tool_calls=[{"name": "browse", "args": {}, "id": "t1"}]),
            AIMessage(content="", tool_calls=[{"name": "fetch_webpage", "args": {}, "id": "t2"}]),
            AIMessage(content="done"),
        ]
    )
    worker = build_research_worker(registry, admission, _research_config())

    final = await worker.ainvoke(
        _worker_state(),
        config={"configurable": {"deadline": _dl(), "worker_label": "x", "subtask_id": "s1"}},
    )

    assert final["budget_usage"]["tool_calls"] == 1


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


def test_parse_worker_result_contains_json_errors_and_prose_wraps() -> None:
    """Red-first: today the parser raises on brace-y non-JSON (a JSONDecodeError
    the strict path lets escape); the tolerant parser must contain every parse
    error and prose-wrap, never raising."""
    # An unterminated object: json.loads/model_validate_json raise on this.
    result = _parse_worker_result("Findings: the value is { unterminated and no close")
    assert isinstance(result, WorkerResult)
    assert "unterminated" in result.content  # prose preserved, not lost to a raise


def test_parse_worker_result_first_brace_to_matching_brace() -> None:
    """Brace extraction takes the first object, not first-brace-to-last-brace."""
    text = 'noise {"content": "x", "uncovered": []} trailing {ignored} more'
    result = _parse_worker_result(text)
    assert result.content == "x"


def test_parse_worker_result_prose_fallback_and_empty() -> None:
    prose = _parse_worker_result("just a plain-language finding, no json at all")
    assert prose.content == "just a plain-language finding, no json at all"
    assert prose.uncovered == []
    empty = _parse_worker_result("   ")
    assert empty.content == ""


async def test_run_worker_finalize_output_prose_wraps() -> None:
    # If finalize returns prose (not JSON), the tolerant parser wraps it as content
    # (no separate repair call), but the prose parse path classifies as STUB: the
    # model did not follow the schema. So the thinking-off salvage retry fires, and
    # with prose on both attempts the longer content is kept and the status is
    # capped at PARTIAL (forced). A prose finding is still a finding.
    stub = _StubWorker(
        _final_state(
            last=AIMessage(content="draft notes"),
            sources=[Source(url=SOURCE_URL, title="Article")],
        )
    )
    shorter_prose = LONG_TEXT[: len(LONG_TEXT) // 2]
    admission = FakeAdmission([AIMessage(content=shorter_prose), AIMessage(content=LONG_TEXT)])

    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert finding.content == LONG_TEXT  # the longer of the two prose attempts
    assert finding.status is FindingStatus.PARTIAL  # a STUB outcome caps at PARTIAL
    assert len(admission.calls) == 2  # attempt 1 prose -> STUB -> one salvage retry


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
        # One response for the finalize call every worker now makes.
        admission=FakeAdmission([_ok_finalize()]),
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
    assert _derive_status("answer", src, [], errored=False, stopped=False) is FindingStatus.OK


def test_derive_status_partial_on_uncovered() -> None:
    src = [Source(url=SOURCE_URL)]
    got = _derive_status("answer", src, ["a gap"], errored=False, stopped=False)
    assert got is FindingStatus.PARTIAL


def test_derive_status_partial_on_stopped() -> None:
    # A budget/deadline/headroom-stopped worker with content and sources is PARTIAL.
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("answer", src, [], errored=False, stopped=True) is FindingStatus.PARTIAL


def test_derive_status_empty_without_content_or_sources() -> None:
    src = [Source(url=SOURCE_URL)]
    assert _derive_status("", src, [], errored=False, stopped=False) is FindingStatus.EMPTY
    assert _derive_status("answer", [], [], errored=False, stopped=False) is FindingStatus.EMPTY


def test_derive_status_errored_only_when_no_content_recovered() -> None:
    src = [Source(url=SOURCE_URL)]
    # A failure that still recovered content is not ERRORED (content wins).
    assert _derive_status("answer", src, [], errored=True, stopped=True) is FindingStatus.PARTIAL
    # A failure with nothing recovered is ERRORED.
    assert _derive_status("", src, [], errored=True, stopped=True) is FindingStatus.ERRORED


async def test_run_worker_ok_finding_end_to_end() -> None:
    # Natural end (a final message with no tool calls) then finalize: the finalize
    # call produces the content; content + sources + no uncovered + not stopped -> OK.
    stub = _StubWorker(
        _final_state(
            last=AIMessage(content="draft: I believe the answer is X"),
            sources=[Source(url=SOURCE_URL, title="Article")],
        )
    )
    admission = FakeAdmission([_ok_finalize()])
    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
    )
    assert finding.status is FindingStatus.OK
    assert finding.content == LONG_TEXT  # from the finalize consolidation
    assert finding.subtask_id == "s1"
    assert finding.subtask == SUBTASK.objective
    assert len(admission.calls) == 1  # exactly one finalize call, no repair


async def test_run_worker_partial_finding_end_to_end() -> None:
    stub = _StubWorker(
        _final_state(last=AIMessage(content="draft"), sources=[Source(url=SOURCE_URL)])
    )
    admission = FakeAdmission([_ok_finalize(uncovered=["a gap"])])
    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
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


async def test_budget_stopped_worker_is_partial_with_content_and_sources() -> None:
    # A worker cut short mid-turn (the loop's last message still has pending tool
    # calls) is stopped, not naturally ended. Finalize consolidates what it read;
    # the finding is PARTIAL with content and sources, not ERRORED with content
    # dropped (the restored M2 intent).
    cut_off = AIMessage(content="", tool_calls=[{"name": "fetch_webpage", "args": {}, "id": "t9"}])
    stub = _StubWorker(_final_state(last=cut_off, sources=[Source(url=SOURCE_URL)]))
    admission = FakeAdmission([_ok_finalize(uncovered=["the rest"])])

    finding = await run_worker(
        SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert finding.status is FindingStatus.PARTIAL
    assert finding.content == LONG_TEXT
    assert [str(s.url) for s in finding.sources] == [SOURCE_URL]


class _RaisingAdmission:
    """Returns scripted messages, then raises BackendsExhaustedError on every call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append(role)
        if self._responses:
            return self._responses.pop(0), TokenUsage()
        raise BackendsExhaustedError("backend down")


def _tool_call_message(tool: str = "fetch_webpage", n: int = 1) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": tool, "args": {}, "id": f"t{i}"} for i in range(n)],
    )


async def test_sources_preserved_when_loop_and_finalize_fail() -> None:
    """Red-first: today a loop-call raise drops gathered sources; the contained
    loop + salvage keeps them, and a total finalize failure with no content is
    ERRORED but still carries the sources it read."""
    registry = ToolRegistry()
    registry.register(_FakeFetch())
    # call 1 -> a fetch (accumulates a source); call 2 and the finalize call raise.
    admission = _RaisingAdmission([_tool_call_message()])
    worker = build_research_worker(registry, admission, _research_config())

    finding = await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert finding.status is FindingStatus.ERRORED  # nothing usable recovered
    assert [str(s.url) for s in finding.sources] == [SOURCE_URL]  # sources survived the raise


async def test_finding_invariant_violation_is_contained(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The Finding validator is a bug alarm, not control flow: a derivation that
    labels contentful output EMPTY is contained as an ERRORED finding that keeps
    the pages read, logged at ERROR, and the worker returns normally."""
    import golem.agent.research.worker as worker_module

    monkeypatch.setattr(worker_module, "_derive_status", lambda *_a, **_k: FindingStatus.EMPTY)
    stub = _StubWorker(
        _final_state(last=AIMessage(content="draft"), sources=[Source(url=SOURCE_URL)])
    )
    admission = FakeAdmission([_ok_finalize()])

    with caplog.at_level(logging.ERROR, logger="golem.agent.research.worker"):
        finding = await run_worker(
            SUBTASK, "s1", worker=stub, admission=admission, deadline=_dl(), correlation_id="c"
        )

    assert finding.status is FindingStatus.ERRORED
    assert finding.content == ""
    assert [str(s.url) for s in finding.sources] == [SOURCE_URL]  # sources kept
    record = next(r for r in caplog.records if r.getMessage() == "finding invariant violated")
    assert record.levelno == logging.ERROR
    assert record.__dict__["subtask_id"] == "s1"
    assert record.__dict__["status"] == "empty"
    assert record.__dict__["content_chars"] == len(LONG_TEXT)
    assert record.__dict__["source_count"] == 1
    assert "must not carry content" in record.__dict__["error"]
    assert LONG_TEXT not in record.__dict__["error"]  # the content never reaches the log


async def test_loop_error_on_first_call_is_errored_without_finalize() -> None:
    """A worker whose first loop call fails has a seed-only transcript and no
    sources: it is not sent to finalize. One admission call in total."""
    admission = _RaisingAdmission([])  # raises on call 1
    worker = build_research_worker(ToolRegistry(), admission, _research_config())

    finding = await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert admission.calls == ["worker"]  # the failed loop call; no finalize attempts
    assert finding.status is FindingStatus.ERRORED
    assert finding.content == ""
    assert finding.sources == []


async def test_failed_searches_then_natural_end_skips_finalize() -> None:
    """Soft tool failures leave no sources: a draft written after them is not
    finalized, and the finding is EMPTY (a normal outcome, not an error)."""
    registry = ToolRegistry()
    registry.register(_FailingWebSearch())
    admission = FakeAdmission(
        [
            _tool_call_message("web_search"),  # loop: a search that soft-fails
            AIMessage(content="draft from memory"),  # loop: natural end, no sources
            _ok_finalize(),  # must stay unconsumed
        ]
    )
    worker = build_research_worker(registry, admission, _research_config())

    finding = await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert [role for role, _ in admission.calls] == ["worker", "worker"]
    assert finding.status is FindingStatus.EMPTY
    assert finding.content == ""
    assert finding.sources == []


async def test_tool_budget_routes_to_finalize() -> None:
    """Red-first: today the tool-call budget does not stop the worker (it loops to
    a recursion error); the router terminates at the tool budget and finalizes."""
    registry = ToolRegistry()
    registry.register(_FakeFetch())
    # A model that only ever calls tools, never volunteering a final message.
    admission = FakeAdmission([_tool_call_message() for _ in range(30)])
    worker = build_research_worker(registry, admission, _research_config(worker_max_tool_calls=1))

    finding = await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert isinstance(finding, Finding)  # a finding, not a runaway loop / recursion error
    assert len(admission.calls) <= 3  # one tool batch then finalize, not a loop


async def test_remaining_steps_floor_routes_to_finalize() -> None:
    """Red-first: today a worker at the recursion ceiling raises GraphRecursionError;
    the RemainingSteps floor routes to finalize first so it still yields a finding."""
    registry = ToolRegistry()
    registry.register(_FakeFetch())
    admission = FakeAdmission([_tool_call_message() for _ in range(30)])
    worker = build_research_worker(registry, admission, _research_config())

    # A small recursion budget (2 * 2 + 3 = 7): the floor must fire before it.
    finding = await run_worker(
        SUBTASK,
        "s1",
        worker=worker,
        admission=admission,
        deadline=_dl(),
        correlation_id="c",
        worker_max_llm_calls=2,
    )

    assert isinstance(finding, Finding)  # a finding at the ceiling, not a raise


async def test_batch_aware_tool_budget_does_not_overshoot() -> None:
    """Red-first: today a 4-call tool batch near the limit executes and overshoots;
    the batch-aware router finalizes instead of running the batch."""
    registry = ToolRegistry()
    counter = _CountingFetch()
    registry.register(counter)
    # First model turn requests a batch of 4 tool calls; tool budget is 3.
    admission = FakeAdmission([_tool_call_message(n=4), _ok_finalize()])
    worker = build_research_worker(registry, admission, _research_config(worker_max_tool_calls=3))

    await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    assert counter.calls == 0  # the overshooting batch was never executed


# ---------------------------------------------------------------------------
# Finalize call: transcript trim, nudge, status event
# ---------------------------------------------------------------------------


def test_trim_transcript_keeps_seed_and_newest() -> None:
    seed = [SystemMessage(content="SYSTEM-SEED"), HumanMessage(content="SUBTASK-SEED")]
    middle = [AIMessage(content="x" * 50) for _ in range(4)]
    newest = AIMessage(content="NEWEST-RESULT")
    transcript: list[BaseMessage] = [*seed, *middle, newest]

    trimmed = _trim_transcript(transcript, char_budget=60).messages

    texts = [m.content for m in trimmed]
    assert "SYSTEM-SEED" in texts and "SUBTASK-SEED" in texts  # seed preserved
    assert "NEWEST-RESULT" in texts  # newest preserved
    assert len(trimmed) < len(transcript)  # middle dropped
    # An under-budget transcript is returned unchanged.
    assert _trim_transcript(seed, char_budget=10_000).messages == seed


def test_nudge_fires_at_headroom_thresholds() -> None:
    limits = TopologyLimits(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000)
    one_left = {"llm_calls": 11, "tool_calls": 0, "total_tokens": 0}
    tokens_low = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 21000}  # 11000 < 12000 floor
    ample = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    assert _nudge_for(one_left, limits) == _NUDGE_TEXT
    assert _nudge_for(tokens_low, limits) == _NUDGE_TEXT
    assert _nudge_for(ample, limits) is None


async def test_finalize_emits_writing_up_findings_under_worker_label() -> None:
    events: list[StatusEvent] = []
    stub = _StubWorker(
        _final_state(last=AIMessage(content="draft"), sources=[Source(url=SOURCE_URL)])
    )
    admission = FakeAdmission([_ok_finalize()])

    await run_worker(
        SUBTASK,
        "s1",
        worker=stub,
        admission=admission,
        deadline=_dl(),
        correlation_id="c",
        status_writer=events.append,
    )

    assert any("Writing up findings" in e.summary for e in events)
    assert all(e.agent_name == "Researcher:climate" for e in events)


# ---------------------------------------------------------------------------
# Per-turn completion cap (worker_turn_max_tokens)
# ---------------------------------------------------------------------------


async def test_worker_loop_turn_carries_configured_max_tokens() -> None:
    """Red-first: the worker loop call sends no max_tokens today. It must carry the
    configured worker_turn_max_tokens, while the finalize call keeps its own cap."""
    registry = ToolRegistry()
    registry.register(_FakeFetch())  # a read page, so the worker reaches finalize
    admission = FakeAdmission(
        [
            _tool_call_message(),  # loop call: fetch (records the source)
            AIMessage(content='{"content": "done", "uncovered": []}'),  # loop call (natural end)
            _ok_finalize(),  # finalize call
        ]
    )
    worker = build_research_worker(
        registry, admission, _research_config(worker_turn_max_tokens=1234)
    )

    await run_worker(
        SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
    )

    # First call is the worker loop turn; last is finalize (its own configured cap).
    assert admission.max_tokens_seen[0] == 1234  # the per-turn cap reached the request
    assert admission.max_tokens_seen[-1] == FinalizeSettings().max_tokens


# ---------------------------------------------------------------------------
# Nudge role and finalize transcript hygiene (production 2026-08-19)
# ---------------------------------------------------------------------------


async def test_nudge_is_user_role_leaving_only_the_seed_system_message() -> None:
    """Red-first: the nudge is injected as a mid-conversation system message today,
    which vLLM's qwen3 chat template rejects (HTTP 400). It must ride as a user-role
    '[budget reminder] ' message, so the seed prompt stays the only system message."""
    admission = FakeAdmission([AIMessage(content="ok")])
    emitter = CollectingStatusEmitter(
        agent_name="Researcher:x", agent_role="worker", correlation_id="c"
    )

    await call_worker_model(
        _worker_state(),
        admission=admission,  # type: ignore[arg-type]
        tool_schemas=None,
        emitter=emitter,
        deadline=_dl(),
        stream_thinking=False,
        nudge=_NUDGE_TEXT,
    )

    sent = admission.calls[0][1]
    system_positions = [i for i, m in enumerate(sent) if isinstance(m, SystemMessage)]
    assert system_positions == [0]  # only the seed system prompt, none injected later
    assert isinstance(sent[-1], HumanMessage)
    assert str(sent[-1].content).startswith("[budget reminder] ")


async def test_finalize_transcript_excludes_nudge_messages() -> None:
    """Red-first: the finalize builder must drop any nudge message (identified by
    the '[budget reminder] ' prefix) so the replayed transcript stays clean
    regardless of the nudge's future shape."""
    transcript: list[BaseMessage] = [
        SystemMessage(content="worker system prompt"),
        HumanMessage(content="the subtask"),
        AIMessage(content="draft findings"),
        HumanMessage(content="[budget reminder] wrap up now"),
    ]
    admission = FakeAdmission([AIMessage(content='{"content": "c", "uncovered": []}')])

    await _finalize(
        transcript,
        admission=admission,  # type: ignore[arg-type]
        deadline=_dl(),
        settings=FinalizeSettings(),
        draft_state=DraftState.COMPLETE,
    )

    sent = admission.calls[0][1]
    assert not any(str(m.content).startswith("[budget reminder] ") for m in sent)


async def test_finalize_drops_worker_system_message_leaving_only_finalize_prompt() -> None:
    """Red-first: the finalize builder retains the worker's own SystemMessage, so the
    request carries two system messages (finalize's at 0, the worker's seed prompt
    mid-conversation), which vLLM rejects with HTTP 400. Only the finalize prompt may
    remain, at position 0."""
    transcript: list[BaseMessage] = [
        SystemMessage(content="worker system prompt"),
        HumanMessage(content="the subtask"),
        AIMessage(content="draft findings"),
    ]
    admission = FakeAdmission([AIMessage(content='{"content": "c", "uncovered": []}')])

    await _finalize(
        transcript,
        admission=admission,  # type: ignore[arg-type]
        deadline=_dl(),
        settings=FinalizeSettings(),
        draft_state=DraftState.COMPLETE,
    )

    sent = admission.calls[0][1]
    system_positions = [i for i, m in enumerate(sent) if isinstance(m, SystemMessage)]
    assert system_positions == [0]  # exactly one, at the head
    assert str(sent[0].content) == _finalize_system_prompt(
        WorkerResult.model_json_schema(), DraftState.COMPLETE
    )


# ---------------------------------------------------------------------------
# Worker stop telemetry (production 2026-08-19)
# ---------------------------------------------------------------------------


async def test_worker_stop_event_carries_reason_and_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Red-first: the new routing silently replaced the old budget warnings. At loop
    end the worker logs one 'worker stopping' info event carrying the stop_reason
    and the budget usage payload."""
    registry = ToolRegistry()
    registry.register(_FakeFetch())
    admission = FakeAdmission([_tool_call_message() for _ in range(30)])
    worker = build_research_worker(registry, admission, _research_config(worker_max_tool_calls=1))

    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        await run_worker(
            SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
        )

    stop = next(r for r in caplog.records if r.getMessage() == "worker stopping")
    assert stop.__dict__["stop_reason"] == "tool_calls"
    assert stop.__dict__["budget_usage"]["tool_calls"] >= 1


@pytest.mark.parametrize(
    ("loop_turn", "expected_reason"),
    [
        (
            AIMessage(
                content='{"content": "done", "uncovered": []}',
                response_metadata={"finish_reason": "stop"},
            ),
            "natural end",
        ),
        (
            AIMessage(
                content="a draft cut off mid", response_metadata={"finish_reason": "length"}
            ),
            "turn truncated",
        ),
        (AIMessage(content="", response_metadata={"finish_reason": "stop"}), "empty turn"),
    ],
)
async def test_agent_stop_reason_labels_terminal_turns(
    loop_turn: AIMessage, expected_reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A terminal turn without tool calls ends the loop under a label that says
    what it left behind: a complete draft, a truncated one, or nothing. Routing is
    the same in all three cases; only the logged reason differs."""
    admission = FakeAdmission([loop_turn])
    worker = build_research_worker(ToolRegistry(), admission, _research_config())

    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        finding = await run_worker(
            SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
        )

    stop = next(r for r in caplog.records if r.getMessage() == "worker stopping")
    assert stop.__dict__["stop_reason"] == expected_reason
    assert finding.status is FindingStatus.EMPTY  # no page read: finalize skipped


async def test_worker_stop_event_reports_natural_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A worker that volunteers a final message (no tool call) stops on 'natural end'."""
    admission = FakeAdmission(
        [
            AIMessage(content='{"content": "done", "uncovered": []}'),  # loop: natural end
            _ok_finalize(),  # finalize call
        ]
    )
    worker = build_research_worker(ToolRegistry(), admission, _research_config())

    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        await run_worker(
            SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
        )

    stop = next(r for r in caplog.records if r.getMessage() == "worker stopping")
    assert stop.__dict__["stop_reason"] == "natural end"


def test_frame_subtask_puts_the_background_first() -> None:
    plain = _frame_subtask(SUBTASK)
    assert plain.startswith("Objective: ")
    assert _frame_subtask(SUBTASK, "It is about Freedonia.") == (
        "Background from the research lead (it may repeat claims from the user that nobody "
        f"has checked): It is about Freedonia.\n\n{plain}"
    )


@pytest.mark.parametrize("background", ["", "  \n "])
def test_frame_subtask_omits_a_blank_background(background: str) -> None:
    assert _frame_subtask(SUBTASK, background) == _frame_subtask(SUBTASK)
