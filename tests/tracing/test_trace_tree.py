"""End-to-end span trees: a two-round research run and a Quick run.

Drives the FastAPI app with real ``LLMClient`` instances and a real
``AdmissionRouter``; only the backends' HTTP endpoints are mocked (respx), so
every span seam between the request and the wire is exercised.
"""

import json
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode

from golem.api.app import create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.config import (
    BackendConfig,
    GolemConfig,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
    TopologyLimits,
)
from tests.tracing.fake_tools import SOURCE_URL
from tests.tracing.support import MemoryTracing, attrs, events
from tests.tracing.test_request_lifecycle import _ScriptedProbe

CHAT = "/v1/chat/completions"
SUP_URL = "http://sup.test/v1/chat/completions"
WRK_URL = "http://wrk.test/v1/chat/completions"
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

AGENT = OpenInferenceSpanKindValues.AGENT.value
CHAIN = OpenInferenceSpanKindValues.CHAIN.value
LLM = OpenInferenceSpanKindValues.LLM.value
TOOL = OpenInferenceSpanKindValues.TOOL.value


def _config(*, max_rounds: int = 4, quick_llm_calls: int = 5) -> GolemConfig:
    return GolemConfig(
        backends={
            "sup": BackendConfig(
                url="http://sup.test/v1",
                model_name="sup-model",
                capabilities=frozenset({"text"}),
                server_type="llama-server",
                slots=1,
            ),
            "wrk": BackendConfig(
                url="http://wrk.test/v1",
                model_name="wrk-model",
                capabilities=frozenset({"text"}),
                server_type="vllm",
                slots=4,
            ),
        },
        topologies={
            "quick": TopologyConfig(
                display_name="Golem Quick",
                builder="react",
                role_backends={"default": "wrk"},
                limits=TopologyLimits(max_llm_calls=quick_llm_calls),
            ),
            "research": TopologyConfig(
                display_name="Golem Research",
                builder="research",
                stream_thinking=False,
                role_backends={"supervisor": "sup", "worker": ["wrk"]},
                limits=ResearchLimits(
                    supervisor=ResearchRoleBudget(
                        max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
                    ),
                    worker=ResearchRoleBudget(
                        max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000
                    ),
                    max_workers=9,
                    max_rounds=max_rounds,
                    max_wall_clock_seconds=600,
                    max_call_retries=2,
                ),
            ),
        },
        tools_manifest=[
            "golem.tools.calculator.CalculatorTool",
            "tests.tracing.fake_tools.FakeFetchTool",
        ],
        project_context_file=None,
    )


def _sse(text: str) -> httpx.Response:
    """A streamed supervisor reply carrying ``text`` and a usage record."""
    frames = [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": USAGE},
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def _reply(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> httpx.Response:
    """A plain worker reply."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}
            ],
            "usage": USAGE,
        },
    )


def _call(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _subtask(label: str) -> dict[str, str]:
    return {
        "label": label,
        "objective": f"find {label}",
        "scope": f"only {label}",
        "output_format": "prose",
    }


def _finalize_json(lead: str) -> str:
    # Long enough to clear the finalize stub floor, so no salvage retry fires.
    return json.dumps({"content": f"{lead} " + "lorem " * 80, "uncovered": []})


def _scripted(replies: list[httpx.Response]) -> Callable[[httpx.Request], httpx.Response]:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        return queue.pop(0)

    return handler


def _by_objective(
    scripts: dict[str, list[httpx.Response]],
) -> Callable[[httpx.Request], httpx.Response]:
    """Answer worker calls from a per-subtask queue, keyed by the framed objective.

    Workers run concurrently, so an order-scripted backend could hand one
    worker another's reply; the objective rides every worker call.
    """
    queues = {key: list(replies) for key, replies in scripts.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        text = "\n".join(str(message.get("content")) for message in sent["messages"])
        key = next(k for k in queues if f"Objective: {k}" in text)
        return queues[key].pop(0)

    return handler


class _App:
    def __init__(self, client: AsyncClient, mem: MemoryTracing) -> None:
        self.client = client
        self.mem = mem

    async def chat(self, model: str, content: str) -> httpx.Response:
        return await self.client.post(
            CHAT,
            json={
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": content}],
            },
        )


@asynccontextmanager
async def _open_app(config: GolemConfig) -> AsyncIterator[_App]:
    """Run an app over real LLM clients, with tracing available and switched on."""
    mem = MemoryTracing(enabled=True)
    fastapi_app = create_app(config=config)
    await setup_dependencies(
        fastapi_app,
        config=config,
        probe_factory=lambda _server_type: _ScriptedProbe(),
        tracing=mem.runtime,
    )
    try:
        async with AsyncClient(
            transport=ASGITransport(app=fastapi_app), base_url="http://test"
        ) as client:
            yield _App(client, mem)
    finally:
        await teardown_dependencies(fastapi_app)


@pytest.fixture
async def app() -> AsyncIterator[_App]:
    """The default app, tracing switched on."""
    async with _open_app(_config()) as opened:
        yield opened


class _Tree:
    """Parent and child lookups over one trace's finished spans."""

    def __init__(self, spans: list[ReadableSpan]) -> None:
        self.spans = spans
        self._by_id = {s.context.span_id: s for s in spans if s.context is not None}

    @property
    def root(self) -> ReadableSpan:
        roots = [s for s in self.spans if s.parent is None]
        assert len(roots) == 1, [s.name for s in roots]
        return roots[0]

    def children(self, span: ReadableSpan, name: str | None = None) -> list[ReadableSpan]:
        assert span.context is not None
        found = [
            s
            for s in self.spans
            if s.parent is not None and s.parent.span_id == span.context.span_id
        ]
        found.sort(key=lambda s: s.start_time or 0)
        return found if name is None else [s for s in found if s.name == name]

    def child(self, span: ReadableSpan, name: str) -> ReadableSpan:
        matches = self.children(span, name)
        assert len(matches) == 1, (name, [s.name for s in self.children(span)])
        return matches[0]

    def descendants(self, span: ReadableSpan) -> list[ReadableSpan]:
        out: list[ReadableSpan] = []
        for child in self.children(span):
            out.append(child)
            out.extend(self.descendants(child))
        return out

    def path(self, span: ReadableSpan) -> str:
        names = [span.name]
        current = span
        while current.parent is not None:
            current = self._by_id[current.parent.span_id]
            names.append(current.name)
        return " < ".join(names)


def _kind(span: ReadableSpan) -> str:
    kind: str = attrs(span)[SpanAttributes.OPENINFERENCE_SPAN_KIND]
    return kind


RESEARCH_SUPERVISOR = [
    json.dumps(
        {"kind": "plan", "plan": "investigate", "subtasks": [_subtask("alpha"), _subtask("beta")]}
    ),
    json.dumps({"kind": "continue", "plan": "dig deeper", "subtasks": [_subtask("gamma")]}),
    json.dumps({"kind": "done"}),
    "The report body cites its source [1].",
]


def _research_workers() -> dict[str, list[httpx.Response]]:
    def reads_a_page(label: str) -> list[httpx.Response]:
        return [
            _reply(tool_calls=[_call("fetch_webpage", {}, f"call-{label}")]),
            _reply(f"Draft about {label}."),
            _reply(_finalize_json(f"{label} finding.")),
        ]

    return {
        "find alpha": reads_a_page("alpha"),
        "find beta": reads_a_page("beta"),
        # The round-two worker answers without reading a page: finalize is skipped.
        "find gamma": [_reply("Answered from memory.")],
    }


class TestResearchTree:
    """The tree in spec section 9.1 for a two-round run."""

    @pytest.fixture
    async def tree(self, app: _App) -> _Tree:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=_scripted([_sse(t) for t in RESEARCH_SUPERVISOR]))
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            response = await app.chat("research", "What is the state of X?")
        assert response.status_code == 200
        assert (
            "The report body cites its source [1]."
            in (response.json()["choices"][0]["message"]["content"])
        )
        spans = app.mem.spans()
        assert len({s.context.trace_id for s in spans if s.context is not None}) == 1
        return _Tree(spans)

    async def test_top_level_shape(self, tree: _Tree) -> None:
        root = tree.root
        assert root.name == "golem.research"
        assert _kind(root) == AGENT
        assert [s.name for s in tree.children(root)] == [
            "research.decompose",
            "research.run_round",
            "research.assess",
            "research.run_round",
            "research.assess",
            "research.synthesize",
        ]
        for span in tree.children(root):
            assert _kind(span) == CHAIN
        assert not [s for s in tree.spans if s.status.status_code is StatusCode.ERROR]

    async def test_every_llm_call_sits_under_an_admission_span(self, tree: _Tree) -> None:
        llm_spans = [s for s in tree.spans if s.name == "llm.chat"]
        # 4 supervisor calls, 3 calls for each of two workers, 1 for the third.
        assert len(llm_spans) == 4 + 3 + 3 + 1
        for span in llm_spans:
            assert _kind(span) == LLM
            assert tree.path(span).startswith("llm.chat < admission.chat < ")
        admissions = [s for s in tree.spans if s.name == "admission.chat"]
        assert len(admissions) == len(llm_spans)
        for span in admissions:
            assert _kind(span) == CHAIN
            assert len(tree.children(span, "llm.chat")) == 1

    async def test_decompose(self, tree: _Tree) -> None:
        decompose = tree.child(tree.root, "research.decompose")
        got = attrs(decompose)
        assert got[SpanAttributes.INPUT_VALUE] == "What is the state of X?"
        assert got["golem.decision"] == "plan"
        assert got["golem.plan.subtasks"] == 2
        assert got["golem.plan.trimmed"] is False
        plan = json.loads(got[SpanAttributes.OUTPUT_VALUE])
        assert [s["label"] for s in plan["subtasks"]] == ["alpha", "beta"]
        admission = tree.child(decompose, "admission.chat")
        assert attrs(admission)["golem.phase"] == "decide"
        assert attrs(admission)["golem.role"] == "supervisor"
        llm = tree.child(admission, "llm.chat")
        assert attrs(llm)["golem.phase"] == "decide"
        assert attrs(llm)["golem.llm.streaming"] is True
        assert attrs(llm)["golem.backend.name"] == "sup"
        # Supervisor spans carry no worker labels.
        assert "golem.subtask.id" not in attrs(llm)
        assert "golem.round.number" not in attrs(llm)

    async def test_rounds(self, tree: _Tree) -> None:
        first, second = tree.children(tree.root, "research.run_round")
        got = attrs(first)
        assert got["golem.round.number"] == 1
        assert got["golem.round.subtasks"] == 2
        assert got["golem.round.findings.ok"] == 2
        assert got["golem.round.findings.partial"] == 0
        assert got["golem.round.findings.empty"] == 0
        assert got["golem.round.findings.errored"] == 0
        assert [s.name for s in tree.children(first)] == ["research.worker"] * 2
        got = attrs(second)
        assert got["golem.round.number"] == 2
        assert got["golem.round.subtasks"] == 1
        assert got["golem.round.findings.empty"] == 1
        assert [s.name for s in tree.children(second)] == ["research.worker"]

    async def test_worker_that_reads_a_page(self, tree: _Tree) -> None:
        first = tree.children(tree.root, "research.run_round")[0]
        workers = {attrs(s)["golem.subtask.label"]: s for s in tree.children(first)}
        assert set(workers) == {"alpha", "beta"}
        worker = workers["alpha"]
        got = attrs(worker)
        assert _kind(worker) == AGENT
        assert got[SpanAttributes.AGENT_NAME] == "Researcher:alpha"
        assert json.loads(got[SpanAttributes.INPUT_VALUE])["objective"] == "find alpha"
        assert isinstance(got["golem.subtask.id"], str) and got["golem.subtask.id"]
        assert got["golem.round.number"] == 1
        assert got[SpanAttributes.OUTPUT_VALUE].startswith("alpha finding.")
        assert got["golem.finding.status"] == "ok"
        assert got["golem.finding.sources"] == 1
        assert got["golem.finding.uncovered"] == ()
        assert got["golem.worker.loop_error"] is False
        assert got["golem.worker.draft_state"] == "complete"
        assert got["golem.worker.budget.llm_calls"] == 2
        assert got["golem.worker.budget.tool_calls"] == 1
        assert got["golem.worker.budget.total_tokens"] == 30
        assert got["golem.worker.finalize.skipped"] is False
        assert got["golem.worker.finalize.forced"] is False
        assert got["golem.worker.stop_reason"] == "natural end"
        assert got["golem.worker.terminal_finish_reason"] == "stop"
        assert got["golem.worker.terminal_completion_tokens"] == 5

        assert [s.name for s in tree.children(worker)] == [
            "worker.agent",
            "worker.tools",
            "worker.agent",
            "worker.finalize",
        ]
        turns = tree.children(worker, "worker.agent")
        for turn in turns:
            assert _kind(turn) == CHAIN
            assert attrs(turn)["golem.worker.nudged"] is False
            admission = tree.child(turn, "admission.chat")
            assert attrs(admission)["golem.phase"] == "worker_turn"
            assert attrs(admission)["golem.role"] == "worker"
            llm = tree.child(admission, "llm.chat")
            assert attrs(llm)["golem.llm.streaming"] is False
            assert attrs(llm)["golem.backend.name"] == "wrk"
        tools = tree.child(worker, "worker.tools")
        tool = tree.child(tools, "tool.fetch_webpage")
        assert _kind(tool) == TOOL
        assert attrs(tool)[SpanAttributes.TOOL_ID] == "call-alpha"
        assert json.loads(attrs(tool)["golem.tool.sources"])[0]["url"] == SOURCE_URL
        finalize = tree.child(worker, "worker.finalize")
        assert attrs(finalize)["golem.finalize.resolution"] == "ok"
        attempts = events(finalize, "finalize_attempt")
        assert len(attempts) == 1
        assert attempts[0]["outcome"] == "ok"
        assert attempts[0]["attempt"] == 1
        assert attempts[0]["content_chars"] > 400
        assert "parse_path" in attempts[0]
        admission = tree.child(finalize, "admission.chat")
        assert attrs(admission)["golem.phase"] == "finalize"

    async def test_labels_on_every_span_beneath_a_worker(self, tree: _Tree) -> None:
        rounds = tree.children(tree.root, "research.run_round")
        seen = Counter[str]()
        for round_no, round_span in enumerate(rounds, start=1):
            for worker in tree.children(round_span):
                subtask_id = attrs(worker)["golem.subtask.id"]
                label = attrs(worker)["golem.subtask.label"]
                for span in tree.descendants(worker):
                    got = attrs(span)
                    assert got["golem.subtask.id"] == subtask_id, tree.path(span)
                    assert got["golem.subtask.label"] == label, tree.path(span)
                    assert got["golem.round.number"] == round_no, tree.path(span)
                    if span.name in ("admission.chat", "llm.chat"):
                        assert got["golem.phase"] in ("worker_turn", "finalize"), tree.path(span)
                    seen[span.name] += 1
        assert seen["admission.chat"] == 7
        assert seen["llm.chat"] == 7
        assert seen["tool.fetch_webpage"] == 2

    async def test_worker_that_skips_finalize(self, tree: _Tree) -> None:
        second = tree.children(tree.root, "research.run_round")[1]
        worker = tree.child(second, "research.worker")
        got = attrs(worker)
        assert got["golem.subtask.label"] == "gamma"
        assert got["golem.finding.status"] == "empty"
        assert got["golem.finding.sources"] == 0
        assert got["golem.worker.finalize.skipped"] is True
        assert got["golem.worker.stop_reason"] == "natural end"
        assert SpanAttributes.OUTPUT_VALUE not in got or got[SpanAttributes.OUTPUT_VALUE] == ""
        assert [s.name for s in tree.children(worker)] == ["worker.agent"]

    async def test_assess(self, tree: _Tree) -> None:
        first, second = tree.children(tree.root, "research.assess")
        assert attrs(first)["golem.decision"] == "continue"
        assert attrs(first)["golem.stopped_on_limit"] is False
        assert "golem.assess.guard" not in attrs(first)
        assert attrs(second)["golem.decision"] == "done"
        assert attrs(second)["golem.stopped_on_limit"] is False
        for span in (first, second):
            admission = tree.child(span, "admission.chat")
            assert attrs(admission)["golem.phase"] == "decide"
            # The guard numbers are recorded when no guard fires too.
            remaining = attrs(span)["golem.assess.seconds_remaining"]
            assert isinstance(remaining, float)
            assert 120.0 < remaining <= 600.0
            assert attrs(span)["golem.assess.dispatch_floor_seconds"] == 120.0

    async def test_synthesize(self, tree: _Tree) -> None:
        synthesize = tree.child(tree.root, "research.synthesize")
        got = attrs(synthesize)
        assert got["golem.synthesis.modelless"] is False
        assert got["golem.citations.numbered"] == 1
        assert got["golem.citations.cited"] == 1
        assert got["golem.citations.repaired"] is False
        assert got["golem.citations.stripped"] == 0
        assert got["golem.continuation_offered"] is False
        assert got[SpanAttributes.OUTPUT_VALUE].startswith("The report body cites its source [1].")
        assert "## Sources" in got[SpanAttributes.OUTPUT_VALUE]
        admission = tree.child(synthesize, "admission.chat")
        assert attrs(admission)["golem.phase"] == "synthesis"
        assert attrs(admission)["golem.admission.deadline_exempt"] is True
        assert attrs(tree.child(admission, "llm.chat"))["golem.phase"] == "synthesis"

    async def test_root_summary(self, tree: _Tree) -> None:
        got = attrs(tree.root)
        assert got["golem.rounds"] == 2
        assert got["golem.findings.ok"] == 2
        assert got["golem.findings.empty"] == 1
        assert got["golem.usage.llm_calls"] == 11


class TestResearchVariants:
    """Branches the two-round run does not reach."""

    async def test_direct_answer(self, app: _App) -> None:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_scripted([_sse(json.dumps({"kind": "answer", "answer": "Four."}))])
            )
            response = await app.chat("research", "What is 2+2?")
        assert response.status_code == 200
        tree = _Tree(app.mem.spans())
        assert [s.name for s in tree.children(tree.root)] == [
            "research.decompose",
            "research.finalize_direct",
        ]
        decompose = tree.child(tree.root, "research.decompose")
        assert attrs(decompose)["golem.decision"] == "answer"
        assert attrs(decompose)[SpanAttributes.OUTPUT_VALUE] == "Four."
        direct = tree.child(tree.root, "research.finalize_direct")
        assert attrs(direct)[SpanAttributes.OUTPUT_VALUE] == "Four."
        assert tree.children(direct) == []

    async def test_decide_repair_and_parse_fallback(self, app: _App) -> None:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_scripted([_sse("not json"), _sse("still not json")])
            )
            response = await app.chat("research", "q")
        assert response.status_code == 200
        tree = _Tree(app.mem.spans())
        decompose = tree.child(tree.root, "research.decompose")
        assert attrs(decompose)["golem.decision"] == "parse_fallback"
        phases = [attrs(s)["golem.phase"] for s in tree.children(decompose, "admission.chat")]
        assert phases == ["decide", "decide_repair"]

    async def test_round_cap_guard_and_citation_repair(self) -> None:
        async with _open_app(_config(max_rounds=1)) as app:
            await self._round_cap_run(
                app, repair="A claim [1] and still dangling [7].", accepted=True
            )

    async def test_rejected_citation_repair_is_not_recorded_as_repaired(self) -> None:
        async with _open_app(_config(max_rounds=1)) as app:
            await self._round_cap_run(app, repair="A claim [1].", accepted=False)

    async def _round_cap_run(self, app: _App, *, repair: str, accepted: bool) -> None:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_scripted(
                    [
                        _sse(
                            json.dumps(
                                {"kind": "plan", "plan": "p", "subtasks": [_subtask("alpha")]}
                            )
                        ),
                        _sse("A claim [1] and a dangling one [7]."),
                        _sse(repair),
                    ]
                )
            )
            respx.post(WRK_URL).mock(
                side_effect=_by_objective({"find alpha": _research_workers()["find alpha"]})
            )
            response = await app.chat("research", "q")
        assert response.status_code == 200
        tree = _Tree(app.mem.spans())
        assess = tree.child(tree.root, "research.assess")
        got = attrs(assess)
        assert got["golem.assess.guard"] == "round_cap"
        assert isinstance(got["golem.assess.seconds_remaining"], float)
        assert got["golem.assess.dispatch_floor_seconds"] == 120.0
        assert got["golem.stopped_on_limit"] is True
        assert got["golem.stop_reason"]
        assert "golem.decision" not in got
        # A hard guard stops the run without a model call.
        assert tree.children(assess) == []

        synthesize = tree.child(tree.root, "research.synthesize")
        got = attrs(synthesize)
        assert got["golem.citations.repaired"] is accepted
        assert got["golem.citations.stripped"] == 1
        assert got["golem.citations.cited"] == 1
        assert got["golem.continuation_offered"] is True
        phases = [attrs(s)["golem.phase"] for s in tree.children(synthesize, "admission.chat")]
        assert phases == ["synthesis", "citation_repair"]
        assert attrs(tree.root)["golem.stopped_on_limit"] is True


class TestQuickTree:
    """The Quick tree: node spans, LLM and tool spans, no admission span."""

    async def test_tree(self, app: _App) -> None:
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [
                        _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
                        _reply("The answer is 42."),
                    ]
                )
            )
            response = await app.chat("quick", "what is 6 times 7")
        assert response.status_code == 200
        tree = _Tree(app.mem.spans())
        root = tree.root
        assert root.name == "golem.quick"
        assert [s.name for s in tree.children(root)] == [
            "quick.agent",
            "quick.tools",
            "quick.agent",
        ]
        for agent in tree.children(root, "quick.agent"):
            assert _kind(agent) == CHAIN
            llm = tree.child(agent, "llm.chat")
            assert attrs(llm)["golem.backend.name"] == "wrk"
            assert "golem.budget_exhausted" not in attrs(agent)
        tools = tree.child(root, "quick.tools")
        assert _kind(tools) == CHAIN
        tool = tree.child(tools, "tool.calculator")
        assert attrs(tool)[SpanAttributes.OUTPUT_VALUE] == "42"
        assert attrs(tool)["golem.tool.billed"] is True
        assert not [s for s in tree.spans if s.name == "admission.chat"]
        assert sorted(Counter(s.name for s in tree.spans).items()) == [
            ("golem.quick", 1),
            ("llm.chat", 2),
            ("quick.agent", 2),
            ("quick.tools", 1),
            ("tool.calculator", 1),
        ]

    async def test_unknown_tool_name_is_answered_and_the_run_continues(self, app: _App) -> None:
        with respx.mock:
            route = respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [
                        _reply(tool_calls=[_call("look_it_up", {"q": "x"}, "c1")]),
                        _reply("The answer is 42."),
                    ]
                )
            )
            response = await app.chat("quick", "what is 6 times 7")
            second_request = json.loads(route.calls[1].request.content)
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "The answer is 42."
        # The model's next input holds the error, naming the tools it was offered.
        tool_turn = second_request["messages"][-1]
        assert tool_turn["role"] == "tool"
        assert tool_turn["content"] == (
            "Error: there is no tool named 'look_it_up'. Available tools: calculator, "
            "fetch_webpage. Call one of those, or answer without a tool call."
        )
        tree = _Tree(app.mem.spans())
        tool = tree.child(tree.child(tree.root, "quick.tools"), "tool.unknown")
        assert attrs(tool)[SpanAttributes.TOOL_NAME] == "look_it_up"
        assert attrs(tool)["golem.tool.success"] is False
        assert attrs(tool)["golem.tool.billed"] is False
        assert tool.status.status_code is StatusCode.ERROR
        assert tree.child(tree.root, "quick.tools").status.status_code is StatusCode.OK
        assert not [s for s in tree.spans if s.name == "tool.look_it_up"]
        assert tree.root.status.status_code is StatusCode.OK

    async def test_budget_exhausted_is_flagged(self) -> None:
        async with _open_app(_config(quick_llm_calls=1)) as app:
            await self._budget_run(app)

    async def _budget_run(self, app: _App) -> None:
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [_reply(tool_calls=[_call("calculator", {"expression": "1+1"}, "c1")])]
                )
            )
            response = await app.chat("quick", "loop")
        assert response.status_code == 200
        tree = _Tree(app.mem.spans())
        last = tree.children(tree.root, "quick.agent")[-1]
        assert attrs(last)["golem.budget_exhausted"] is True
        assert tree.children(last) == []
        assert attrs(tree.root)["golem.stopped_on_limit"] is True


def _raise(*args: object, **kwargs: object) -> None:
    raise AssertionError("an attribute payload was built for an untraced request")


class TestInactiveGuard:
    """An untraced request builds no attribute payload at any seam."""

    @pytest.fixture
    def builders_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from golem.api import app as app_module
        from golem.llm.client import LLMClient
        from golem.tracing import attributes, context

        for name in (
            "messages_json",
            "openai_messages_attributes",
            "tools_attributes",
            "invocation_parameters",
            "reasoning_attributes",
            "truncate",
        ):
            monkeypatch.setattr(attributes, name, _raise)
        for name in ("_apply", "_capped"):
            monkeypatch.setattr(context, name, _raise)
        for name in ("request_attributes", "summary_attributes", "usage_attributes"):
            monkeypatch.setattr(app_module, name, _raise)
        monkeypatch.setattr(LLMClient, "_request_span_attributes", _raise)

    @pytest.mark.usefixtures("builders_raise")
    async def test_untraced_quick_request_succeeds(self, app: _App) -> None:
        app.mem.runtime.set_enabled(False)
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [
                        _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
                        _reply("The answer is 42."),
                    ]
                )
            )
            response = await app.chat("quick", "what is 6 times 7")
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "The answer is 42."
        assert "x-golem-trace-id" not in response.headers
        assert app.mem.spans() == []

    @pytest.mark.usefixtures("builders_raise")
    async def test_untraced_research_request_succeeds(self, app: _App) -> None:
        app.mem.runtime.set_enabled(False)
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=_scripted([_sse(t) for t in RESEARCH_SUPERVISOR]))
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            response = await app.chat("research", "What is the state of X?")
        assert response.status_code == 200
        assert (
            "The report body cites its source [1]."
            in (response.json()["choices"][0]["message"]["content"])
        )
        assert "x-golem-trace-id" not in response.headers
        assert app.mem.spans() == []

    @pytest.mark.usefixtures("builders_raise")
    async def test_the_guard_itself_fires_when_traced(self, app: _App) -> None:
        """Proves the patched builders are on the traced path, so the two tests above bite."""
        with respx.mock, pytest.raises(AssertionError, match="untraced request"):
            respx.post(WRK_URL).mock(side_effect=_scripted([_reply("x")]))
            await app.chat("quick", "q")
