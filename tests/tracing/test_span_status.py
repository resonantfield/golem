"""Span status: OK on a normal exit, ERROR kept, cancellation left unset."""

import asyncio
from collections.abc import Iterator

import pytest
from opentelemetry.trace import StatusCode

from golem import tracing
from tests.tracing.support import MemoryTracing, attrs


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime, shut down after the test."""
    memory = MemoryTracing()
    yield memory
    memory.close()


class TestChildSpanStatus:
    """The status a child span ends with, by how its block exits."""

    def test_normal_exit_ends_ok(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("child", kind=tracing.CHAIN):
            pass
        assert mem.one("child").status.status_code is StatusCode.OK

    def test_error_set_inside_the_block_stays_error(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("child", kind=tracing.CHAIN):
            tracing.record_exception(ValueError("handled"))
        status = mem.one("child").status
        assert status.status_code is StatusCode.ERROR
        assert status.description == "ValueError: handled"

    def test_mark_error_inside_the_block_stays_error(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("child", kind=tracing.CHAIN):
            tracing.mark_error("went wrong")
        status = mem.one("child").status
        assert status.status_code is StatusCode.ERROR
        assert status.description == "went wrong"

    def test_exception_exit_is_error_with_the_exception_recorded(self, mem: MemoryTracing) -> None:
        with pytest.raises(RuntimeError), mem.request(), tracing.span("child", kind=tracing.CHAIN):
            raise RuntimeError("boom")
        child = mem.one("child")
        assert child.status.status_code is StatusCode.ERROR
        assert child.status.description == "RuntimeError: boom"
        assert any(e.name == "exception" for e in child.events)

    def test_cancelled_exit_stays_unset(self, mem: MemoryTracing) -> None:
        with (
            pytest.raises(asyncio.CancelledError),
            mem.request(),
            tracing.span("child", kind=tracing.CHAIN),
        ):
            raise asyncio.CancelledError
        child = mem.one("child")
        assert child.status.status_code is StatusCode.UNSET
        assert attrs(child)["golem.cancelled"] is True


class TestRootSpanStatus:
    """The root span follows the same rule, plus the disconnect exception."""

    def test_normal_exit_ends_ok(self, mem: MemoryTracing) -> None:
        with mem.request():
            pass
        assert mem.one("golem.request").status.status_code is StatusCode.OK

    def test_mark_error_by_scope_reaches_the_root_from_a_child(self, mem: MemoryTracing) -> None:
        with mem.request(), tracing.span("child", kind=tracing.CHAIN):
            tracing.mark_error("HTTP 503", scope=tracing.REQUEST_SCOPE)
        root = mem.one("golem.request")
        assert root.status.status_code is StatusCode.ERROR
        assert root.status.description == "HTTP 503"
        assert mem.one("child").status.status_code is StatusCode.OK

    def test_a_disconnected_root_stays_unset(self, mem: MemoryTracing) -> None:
        with mem.request():
            tracing.annotate(tracing.REQUEST_SCOPE, {tracing.CLIENT_DISCONNECTED: True})
        assert mem.one("golem.request").status.status_code is StatusCode.UNSET

    def test_mark_error_is_a_noop_when_untraced(self) -> None:
        assert tracing.is_active() is False
        tracing.mark_error("nothing to mark")
        tracing.mark_error("nothing to mark", scope=tracing.REQUEST_SCOPE)
