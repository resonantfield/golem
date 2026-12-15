"""Unit tests for golem.tracing.context: the ambient span API."""

import asyncio
import re
from collections.abc import Iterator

import pytest
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import StatusCode

from golem import tracing
from golem.tracing import TraceMode
from tests.tracing.support import MemoryTracing, attrs, events, parent_name

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime, shut down after the test."""
    memory = MemoryTracing(max_attribute_chars=1024)
    yield memory
    memory.close()


class TestInactive:
    """With no active trace every entry point is a no-op."""

    def test_everything_is_a_no_op(self) -> None:
        assert tracing.is_active() is False
        assert tracing.current_trace_id() is None
        assert tracing.current_mode() is None
        with tracing.span("x", kind=tracing.CHAIN, attributes={"a": 1}) as sp:
            assert sp is None
        with tracing.labels(round_number=1):
            pass
        with tracing.tool_span("calc", call_id="c", raw_args={"a": 1}) as tsp:
            assert tsp is None
        tracing.record_tool_result(None, output="o", success=True, error=None, sources_json=None)
        tracing.set_attributes({"a": 1})
        tracing.add_event("e", {"a": 1})
        tracing.annotate("worker", {"a": 1})
        tracing.rename("request", "y")

    def test_no_span_is_exported(self, mem: MemoryTracing) -> None:
        with tracing.span("x", kind=tracing.CHAIN):
            pass
        assert mem.spans() == []
        assert mem.spans(TraceMode.EVAL) == []


class TestRequestTrace:
    """request_trace opens the root and activates tracing for the block."""

    def test_root_span_and_trace_id(self, mem: MemoryTracing) -> None:
        with mem.request(name="golem.request"):
            assert tracing.is_active() is True
            assert tracing.current_mode() is TraceMode.AD_HOC
            trace_id = tracing.current_trace_id()
            assert trace_id is not None
            assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
        assert tracing.is_active() is False
        root = mem.one("golem.request")
        assert root.parent is None
        assert root.context is not None
        assert format(root.context.trace_id, "032x") == trace_id
        assert attrs(root)[KIND] == OpenInferenceSpanKindValues.AGENT.value

    def test_eval_mode_uses_the_eval_project(self, mem: MemoryTracing) -> None:
        with mem.request(TraceMode.EVAL):
            assert tracing.current_mode() is TraceMode.EVAL
        assert mem.spans() == []
        assert [s.name for s in mem.spans(TraceMode.EVAL)] == ["golem.request"]

    def test_root_is_registered_under_request_scope(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("child", kind=tracing.CHAIN):
            tracing.annotate("request", {"golem.topology": "quick"})
            tracing.rename("request", "golem.quick")
        root = mem.one("golem.quick")
        assert attrs(root)["golem.topology"] == "quick"


class TestSpan:
    """span nests, sets the kind, records failures."""

    def test_nesting_and_kind(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.span("outer", kind=tracing.CHAIN, attributes={"a": 1}) as outer,
        ):
            assert outer is not None
            with tracing.span("inner", kind=tracing.LLM):
                tracing.set_attributes({"b": "two", "skipped": None})
                tracing.add_event("ev", {"n": 3})
        spans = mem.spans()
        inner = mem.one("inner")
        outer_span = mem.one("outer")
        assert parent_name(inner, spans) == "outer"
        assert parent_name(outer_span, spans) == "golem.request"
        assert attrs(outer_span)[KIND] == "CHAIN"
        assert attrs(outer_span)["a"] == 1
        assert attrs(inner)[KIND] == "LLM"
        assert attrs(inner)["b"] == "two"
        assert "skipped" not in attrs(inner)
        assert events(inner, "ev") == [{"n": 3}]

    def test_siblings_share_a_parent(self, mem: MemoryTracing) -> None:
        with mem.request():
            with tracing.span("a", kind=tracing.CHAIN):
                pass
            with tracing.span("b", kind=tracing.CHAIN):
                pass
        spans = mem.spans()
        assert parent_name(mem.one("a"), spans) == "golem.request"
        assert parent_name(mem.one("b"), spans) == "golem.request"

    def test_exception_is_recorded_and_reraised(self, mem: MemoryTracing) -> None:
        with (
            pytest.raises(ValueError, match="boom"),
            mem.request(),
            tracing.span("failing", kind=tracing.CHAIN),
        ):
            raise ValueError("boom")
        failing = mem.one("failing")
        assert failing.status.status_code is StatusCode.ERROR
        recorded = events(failing, "exception")
        assert recorded[0]["exception.type"] == "ValueError"
        assert recorded[0]["exception.message"] == "boom"
        # The root saw the same exception leave its block.
        assert mem.one("golem.request").status.status_code is StatusCode.ERROR

    async def test_cancellation_is_marked_without_error_status(self, mem: MemoryTracing) -> None:
        started = asyncio.Event()

        async def work() -> None:
            with tracing.span("cancelled", kind=tracing.CHAIN):
                started.set()
                await asyncio.sleep(30)

        with mem.request():
            task = asyncio.create_task(work())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        cancelled = mem.one("cancelled")
        assert attrs(cancelled)["golem.cancelled"] is True
        assert cancelled.status.status_code is not StatusCode.ERROR
        assert events(cancelled, "exception") == []


class TestLabels:
    """labels flow downward only."""

    def test_descendants_carry_labels_and_siblings_do_not(self, mem: MemoryTracing) -> None:
        with mem.request():
            with (
                tracing.labels(round_number=2, phase="decide"),
                tracing.span("labelled", kind=tracing.CHAIN),
                tracing.labels(phase="repair"),
                tracing.span("deeper", kind=tracing.LLM),
            ):
                pass
            with tracing.span("sibling", kind=tracing.CHAIN):
                pass
        labelled = attrs(mem.one("labelled"))
        deeper = attrs(mem.one("deeper"))
        sibling = attrs(mem.one("sibling"))
        assert labelled["golem.round.number"] == 2
        assert labelled["golem.phase"] == "decide"
        assert deeper["golem.round.number"] == 2
        assert deeper["golem.phase"] == "repair"
        assert "golem.round.number" not in sibling
        assert "golem.phase" not in sibling

    def test_each_label_has_a_fixed_attribute_key(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.labels(round_number=3, subtask_id="id-1", subtask_label="alpha", phase="p"),
            tracing.span("all", kind=tracing.CHAIN),
        ):
            pass
        got = attrs(mem.one("all"))
        assert got["golem.round.number"] == 3
        assert got["golem.subtask.id"] == "id-1"
        assert got["golem.subtask.label"] == "alpha"
        assert got["golem.phase"] == "p"
        # The old golem.<label> spellings are gone.
        for old in ("golem.round", "golem.subtask_id", "golem.subtask_label"):
            assert old not in got

    def test_a_none_argument_leaves_the_label_as_it_was(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.labels(round_number=2, phase="decide"),
            tracing.labels(round_number=None, phase=None, subtask_id="id-9"),
            tracing.span("kept", kind=tracing.CHAIN),
        ):
            pass
        got = attrs(mem.one("kept"))
        assert got["golem.round.number"] == 2
        assert got["golem.phase"] == "decide"
        assert got["golem.subtask.id"] == "id-9"
        assert "golem.subtask.label" not in got

    async def test_labels_reach_gathered_tasks_separately(self, mem: MemoryTracing) -> None:
        async def worker(label: str) -> None:
            with tracing.labels(subtask_label=label):
                await asyncio.sleep(0)
                with tracing.span(f"w-{label}", kind=tracing.AGENT):
                    await asyncio.sleep(0)

        with mem.request(), tracing.labels(round_number=1):
            await asyncio.gather(worker("a"), worker("b"))
        for label in ("a", "b"):
            got = attrs(mem.one(f"w-{label}"))
            assert got["golem.subtask.label"] == label
            assert got["golem.round.number"] == 1


class TestAnnotate:
    """annotate is the upward channel to a scoped span."""

    def test_reaches_a_scoped_span_from_a_nested_span(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.span("worker", kind=tracing.AGENT, scope="worker"),
            tracing.span("deep", kind=tracing.CHAIN),
            tracing.span("deeper", kind=tracing.LLM),
        ):
            tracing.annotate("worker", {"golem.worker.stop_reason": "max_llm_calls"})
        assert attrs(mem.one("worker"))["golem.worker.stop_reason"] == "max_llm_calls"
        assert "golem.worker.stop_reason" not in attrs(mem.one("deeper"))

    async def test_reaches_a_scoped_span_from_a_gathered_task(self, mem: MemoryTracing) -> None:
        async def child(n: int) -> None:
            await asyncio.sleep(0)
            tracing.annotate("worker", {f"golem.child.{n}": True})

        with mem.request(), tracing.span("worker", kind=tracing.AGENT, scope="worker"):
            await asyncio.gather(child(1), child(2))
        got = attrs(mem.one("worker"))
        assert got["golem.child.1"] is True
        assert got["golem.child.2"] is True

    def test_scopes_are_isolated_between_sibling_workers(self, mem: MemoryTracing) -> None:
        with mem.request():
            with tracing.span("w1", kind=tracing.AGENT, scope="worker"):
                tracing.annotate("worker", {"mine": 1})
            with tracing.span("w2", kind=tracing.AGENT, scope="worker"):
                tracing.annotate("worker", {"mine": 2})
        assert attrs(mem.one("w1"))["mine"] == 1
        assert attrs(mem.one("w2"))["mine"] == 2

    def test_unknown_scope_is_a_no_op(self, mem: MemoryTracing) -> None:
        with mem.request():
            tracing.annotate("nope", {"a": 1})
        assert "a" not in attrs(mem.one("golem.request"))


class TestTruncation:
    """Every string value passes through the size cap."""

    def test_marker_and_flags(self, mem: MemoryTracing) -> None:
        big = "x" * 5000
        with mem.request(), tracing.span("big", kind=tracing.CHAIN, attributes={"first": big}):
            tracing.set_attributes({"second": big, "small": "ok", "listed": ["y" * 3000, "z"]})
        got = attrs(mem.one("big"))
        suffix = "\n...[golem: truncated, kept 1024 of 5000 chars]"
        assert got["first"] == "x" * 1024 + suffix
        assert got["second"] == "x" * 1024 + suffix
        assert got["small"] == "ok"
        assert got["listed"][0].endswith("[golem: truncated, kept 1024 of 3000 chars]")
        assert got["listed"][1] == "z"
        assert got["golem.truncation.count"] == 3
        # The count is the only truncation attribute: no key is also a namespace.
        assert not [key for key in got if key.startswith("golem.truncated")]

    def test_untruncated_span_has_no_flag(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("small", kind=tracing.CHAIN, attributes={"a": "b"}):
            pass
        got = attrs(mem.one("small"))
        assert "golem.truncation.count" not in got

    def test_annotate_truncates_on_the_target_span(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.span("target", kind=tracing.AGENT, scope="worker"),
            tracing.span("inner", kind=tracing.CHAIN),
        ):
            tracing.annotate("worker", {"big": "q" * 2000})
        assert attrs(mem.one("target"))["golem.truncation.count"] == 1
        assert "golem.truncation.count" not in attrs(mem.one("inner"))

    def test_a_thousand_message_attributes_are_all_kept(self, mem: MemoryTracing) -> None:
        prefix = SpanAttributes.LLM_INPUT_MESSAGES
        many = {f"{prefix}.{i}.{MessageAttributes.MESSAGE_CONTENT}": f"m{i}" for i in range(1000)}
        with mem.request(), tracing.span("wide", kind=tracing.LLM, attributes=many):
            pass
        got = attrs(mem.one("wide"))
        assert all(got[key] == value for key, value in many.items())


class TestToolSpan:
    """tool_span and record_tool_result build an OpenInference TOOL span."""

    def test_tool_span_attributes(self, mem: MemoryTracing) -> None:
        with (
            mem.request(),
            tracing.labels(subtask_label="s"),
            tracing.tool_span(
                "calculator", call_id="call-9", raw_args={"expression": "1+1"}
            ) as sp,
        ):
            assert sp is not None
            tracing.record_tool_result(
                sp, output="2", success=True, error=None, sources_json='[{"url": "u"}]'
            )
        got = attrs(mem.one("tool.calculator"))
        assert got[KIND] == "TOOL"
        assert got[SpanAttributes.TOOL_NAME] == "calculator"
        assert got[SpanAttributes.TOOL_ID] == "call-9"
        assert got[SpanAttributes.INPUT_VALUE] == '{"expression": "1+1"}'
        assert got[SpanAttributes.INPUT_MIME_TYPE] == "application/json"
        assert got[SpanAttributes.OUTPUT_VALUE] == "2"
        assert got["golem.tool.success"] is True
        assert "golem.tool.error" not in got
        assert got["golem.tool.sources"] == '[{"url": "u"}]'
        assert got["golem.subtask.label"] == "s"

    def test_failed_result(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.tool_span("t", call_id=None, raw_args={}) as sp:
            tracing.record_tool_result(
                sp, output="Error: nope", success=False, error="nope", sources_json=None
            )
        got = attrs(mem.one("tool.t"))
        assert got["golem.tool.success"] is False
        assert got["golem.tool.error"] == "nope"
        assert SpanAttributes.TOOL_ID not in got
        assert "golem.tool.sources" not in got


class TestLateSpans:
    """Work that outlives the request still attaches to its trace."""

    async def test_a_span_ending_after_the_root_keeps_the_trace_id(
        self, mem: MemoryTracing
    ) -> None:
        release = asyncio.Event()

        async def late() -> None:
            with tracing.span("late", kind=tracing.CHAIN):
                await release.wait()

        with mem.request():
            trace_id = tracing.current_trace_id()
            task = asyncio.create_task(late())
            await asyncio.sleep(0)
        assert tracing.is_active() is False
        release.set()
        await task
        late_span = mem.one("late")
        assert late_span.context is not None
        assert format(late_span.context.trace_id, "032x") == trace_id
        assert parent_name(late_span, mem.spans()) == "golem.request"
