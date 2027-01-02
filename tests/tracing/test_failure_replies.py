"""Replies for a run that fails: a JSON error when not streamed, a chat text in a stream.

Real ``LLMClient`` instances over a mocked wire (respx), so the backend's error
body travels the same path as in production: client, graph, route.
"""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode

from golem.api.app import _stream_graph, create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.exceptions import BackendsExhaustedError
from golem.status import StatusEvent
from golem.tracing import TraceMode
from tests.tracing.support import MemoryTracing, attrs, events
from tests.tracing.test_request_lifecycle import _ScriptedProbe
from tests.tracing.test_trace_tree import CHAT, WRK_URL, _config
from tests.unit.test_api_failures import VLLM_CONTEXT_BODY

FORCE = {"x-golem-trace": "1"}
CONTEXT_LENGTH_REPLY = {
    "error": {
        "message": "The request is longer than the model's context window.",
        "type": "invalid_request_error",
        "param": "messages",
        "code": "context_length_exceeded",
    }
}


class FailingApp:
    """An app over real clients whose worker backend the test scripts to fail."""

    def __init__(self, client: AsyncClient, mem: MemoryTracing) -> None:
        self.client = client
        self.mem = mem

    async def chat(
        self,
        *,
        model: str = "quick",
        headers: dict[str, str] | None = None,
        stream: bool = False,
        include_usage: bool = False,
    ) -> httpx.Response:
        """POST one chat completion request."""
        body: dict[str, Any] = {
            "model": model,
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        }
        if include_usage:
            body["stream_options"] = {"include_usage": True}
        return await self.client.post(CHAT, json=body, headers=headers or {})

    def root(self, mode: TraceMode = TraceMode.EVAL) -> ReadableSpan:
        """Return the single root span of one project."""
        roots = [s for s in self.mem.spans(mode) if s.parent is None]
        assert len(roots) == 1, [s.name for s in roots]
        return roots[0]


@asynccontextmanager
async def open_failing_app() -> AsyncIterator[FailingApp]:
    """Open the app with tracing available and the runtime switch off."""
    mem = MemoryTracing(enabled=False)
    config = _config()
    app = create_app(config=config)
    await setup_dependencies(
        app,
        config=config,
        probe_factory=lambda _server_type: _ScriptedProbe(),
        tracing=mem.runtime,
    )
    # The unexpected-error path re-raises after replying; the reply is what
    # these tests read.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield FailingApp(client, mem)
    finally:
        await teardown_dependencies(app)


@pytest.fixture
async def failing() -> AsyncIterator[FailingApp]:
    async with open_failing_app() as app:
        yield app


def context_length_400() -> httpx.Response:
    """The verbatim vLLM reply to an over-long prompt."""
    return httpx.Response(
        400, content=VLLM_CONTEXT_BODY, headers={"content-type": "application/json"}
    )


class TestBlockingReply:
    @respx.mock
    async def test_context_length_untraced(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        response = await failing.chat()
        assert response.status_code == 400
        assert response.json() == CONTEXT_LENGTH_REPLY
        assert response.headers["content-type"] == "application/json"
        assert response.headers["x-request-id"]
        assert "x-golem-trace-id" not in response.headers

    @respx.mock
    async def test_context_length_traced_carries_both_ids(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        response = await failing.chat(headers={**FORCE, "x-request-id": "rid-1"})
        assert response.status_code == 400
        assert response.json() == CONTEXT_LENGTH_REPLY
        assert response.headers["x-request-id"] == "rid-1"
        root = failing.root()
        assert root.context is not None
        assert response.headers["x-golem-trace-id"] == format(root.context.trace_id, "032x")

    @respx.mock
    async def test_connect_error_is_503(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(side_effect=httpx.ConnectError("refused"))
        response = await failing.chat()
        assert response.status_code == 503
        assert response.json() == {
            "error": {
                "message": "The model server is unavailable.",
                "type": "server_error",
                "param": None,
                "code": "backend_unavailable",
            }
        }

    @respx.mock
    async def test_timeout_is_504(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(side_effect=httpx.ReadTimeout("slow"))
        response = await failing.chat()
        assert response.status_code == 504
        assert response.json()["error"] == {
            "message": "The model server did not respond in time.",
            "type": "server_error",
            "param": None,
            "code": "backend_timeout",
        }

    @respx.mock
    async def test_backend_500_is_502_backend_error(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=httpx.Response(500, text="BACKEND-SECRET"))
        response = await failing.chat()
        assert response.status_code == 502
        assert response.json()["error"] == {
            "message": "The model server failed (upstream status 500).",
            "type": "server_error",
            "param": None,
            "code": "backend_error",
        }
        assert "BACKEND-SECRET" not in response.text

    @respx.mock
    async def test_backend_404_is_502_backend_rejected(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=httpx.Response(404, text="no such model"))
        response = await failing.chat()
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "backend_rejected"
        assert response.json()["error"]["message"] == (
            "The model server rejected the request (upstream status 404)."
        )

    @respx.mock
    async def test_root_span_is_error_with_the_exception_and_the_kind(
        self, failing: FailingApp
    ) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        await failing.chat(headers=FORCE)
        root = failing.root()
        assert root.name == "golem.quick"
        assert root.status.status_code is StatusCode.ERROR
        got = attrs(root)
        assert got["golem.failure.kind"] == "context_length_exceeded"
        assert got["golem.failure.upstream_status"] == 400
        assert got["http.response.status_code"] == 400
        recorded = events(root, "exception")
        assert len(recorded) == 1
        assert recorded[0]["exception.type"].endswith("LLMClientError")
        # The trace keeps the backend text the caller is not shown.
        assert "maximum context length" in recorded[0]["exception.message"]

    @respx.mock
    async def test_upstream_status_attribute_is_absent_when_unknown(
        self, failing: FailingApp
    ) -> None:
        respx.post(WRK_URL).mock(side_effect=httpx.ConnectError("refused"))
        await failing.chat(headers=FORCE)
        got = attrs(failing.root())
        assert got["golem.failure.kind"] == "backend_unavailable"
        assert "golem.failure.upstream_status" not in got

    @respx.mock
    async def test_run_failed_and_usage_are_logged(
        self, failing: FailingApp, caplog: pytest.LogCaptureFixture
    ) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        with caplog.at_level(logging.INFO, logger="golem.api.app"):
            await failing.chat()
        failed = [r for r in caplog.records if r.getMessage() == "run failed"]
        assert len(failed) == 1
        record = failed[0]
        assert record.levelno == logging.ERROR
        assert record.__dict__["failure_kind"] == "context_length_exceeded"
        assert record.__dict__["exception_type"] == "LLMClientError"
        assert record.__dict__["backend"] == "wrk"
        assert record.__dict__["upstream_status"] == 400
        assert record.exc_info is not None
        assert len([r for r in caplog.records if r.getMessage() == "request usage"]) == 1

    @respx.mock
    async def test_forced_request_that_fails_has_no_run_summary(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        response = await failing.chat(headers=FORCE)
        assert response.json() == CONTEXT_LENGTH_REPLY
        assert "golem" not in response.json()

    @respx.mock
    async def test_exception_outside_the_tuple_takes_the_unexpected_error_path(
        self, failing: FailingApp, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A 200 whose body is not JSON raises json.JSONDecodeError in the client.
        respx.post(WRK_URL).mock(return_value=httpx.Response(200, text="not json"))
        with caplog.at_level(logging.INFO, logger="golem.api.app"):
            response = await failing.chat(headers=FORCE)
        assert response.status_code == 500
        assert response.headers["x-request-id"]
        assert response.headers["x-golem-trace-id"]
        assert not [r for r in caplog.records if r.getMessage() == "run failed"]
        root = failing.root()
        assert root.status.status_code is StatusCode.ERROR
        assert "golem.failure.kind" not in attrs(root)


def _contents(sse_text: str) -> list[str]:
    """Return the payload of every SSE data line: delta text, or the raw line.

    Status text, which travels as ``reasoning_content``, is marked as such.
    """
    out: list[str] = []
    for line in sse_text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ")
        if payload == "[DONE]":
            out.append(payload)
            continue
        chunk = json.loads(payload)
        if not chunk["choices"]:
            out.append("<usage>")
            continue
        [(field, text)] = chunk["choices"][0]["delta"].items()
        out.append(text if field == "content" else f"<{field}>{text}")
    return out


CONTEXT_LENGTH_CHAT = (
    "I could not answer this. The conversation is longer than this model can read. "
    "Please start a new chat or shorten your message."
)
INTERNAL_CHAT = (
    "Something went wrong inside Golem. Please try again. If it keeps failing, "
    "pass the reference below to whoever runs this server."
)


class _SilentFailingGraph:
    """A graph that raises before emitting any status."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def astream(
        self, initial_state: object, config: object, stream_mode: str
    ) -> AsyncIterator[StatusEvent]:
        raise self._exc
        yield  # pragma: no cover -- makes this an async generator

    async def aget_state(self, config: object) -> Any:  # noqa: ANN401
        raise AssertionError("not reached: astream raised first")


async def _drain(graph: object, correlation_id: str) -> list[str]:
    return _contents("".join([c async for c in _stream_graph(graph, {}, "tid", correlation_id)]))


class TestStreamReply:
    @respx.mock
    async def test_context_length_text_follows_the_status_line(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        response = await failing.chat(stream=True, headers={"x-request-id": "rid-7"})
        assert response.status_code == 200
        assert _contents(response.text) == [
            "<reasoning_content>*[thinking]* Calling LLM...\n\n",
            f"{CONTEXT_LENGTH_CHAT}\n\nReference: rid-7",
            "[DONE]",
        ]

    @respx.mock
    async def test_no_backend_text_reaches_the_stream(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=httpx.Response(500, text="BACKEND-SECRET"))
        response = await failing.chat(stream=True)
        assert "BACKEND-SECRET" not in response.text
        assert "The model server hit an error of its own (it answered 500)." in response.text

    @respx.mock
    async def test_usage_chunk_is_still_sent_when_requested(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        response = await failing.chat(stream=True, include_usage=True)
        contents = _contents(response.text)
        assert contents[-3].startswith(CONTEXT_LENGTH_CHAT)
        assert contents[-2:] == ["<usage>", "[DONE]"]

    @respx.mock
    async def test_root_span_is_error_with_the_kind(self, failing: FailingApp) -> None:
        respx.post(WRK_URL).mock(return_value=context_length_400())
        await failing.chat(stream=True, headers=FORCE)
        root = failing.root()
        assert root.status.status_code is StatusCode.ERROR
        got = attrs(root)
        assert got["golem.failure.kind"] == "context_length_exceeded"
        assert got["golem.failure.upstream_status"] == 400
        assert got["http.response.status_code"] == 200
        assert len(events(root, "exception")) == 1

    @respx.mock
    async def test_unrelated_exception_in_a_real_run_gives_the_internal_text(
        self, failing: FailingApp
    ) -> None:
        respx.post(WRK_URL).mock(return_value=httpx.Response(200, text="not json"))
        response = await failing.chat(stream=True, headers={"x-request-id": "rid-8"})
        assert _contents(response.text)[-2:] == [
            f"{INTERNAL_CHAT}\n\nReference: rid-8",
            "[DONE]",
        ]

    async def test_failure_before_any_status_line(self) -> None:
        graph = _SilentFailingGraph(BackendsExhaustedError("BACKEND-SECRET"))
        assert await _drain(graph, "rid-9") == [
            "The model server cannot be reached right now. It may be restarting or busy. "
            "Please try again in a minute.\n\nReference: rid-9",
            "[DONE]",
        ]

    async def test_unrelated_exception_gives_the_internal_text(self) -> None:
        graph = _SilentFailingGraph(RuntimeError("BACKEND-SECRET"))
        assert await _drain(graph, "rid-9") == [
            f"{INTERNAL_CHAT}\n\nReference: rid-9",
            "[DONE]",
        ]

    async def test_reference_line_is_omitted_without_an_id(self) -> None:
        graph = _SilentFailingGraph(RuntimeError("boom"))
        assert await _drain(graph, "") == [INTERNAL_CHAT, "[DONE]"]

    async def test_text_passes_through_the_answer_sanitization(self) -> None:
        # The fixed texts hold no tag; the request id is the only caller-chosen
        # part, so it shows that the chunk goes through format_token.
        graph = _SilentFailingGraph(RuntimeError("boom"))
        contents = await _drain(graph, "<think>rid")
        assert contents[0].endswith("Reference: &lt;think>rid")
