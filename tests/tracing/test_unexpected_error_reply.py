"""Ids on the reply to an unexpected failure.

An exception that leaves a route passes both id middlewares and is answered by
Starlette's outermost error layer, whose reply never goes through their send
wrappers. The handler registered for unexpected errors puts the ids back on
that reply from what the middlewares recorded in the ASGI scope state.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from opentelemetry.trace import StatusCode
from starlette.requests import Request

from golem.api.app import CorrelationIdMiddleware, create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.api.error_reply import (
    CORRELATION_ID_STATE_KEY,
    TRACE_ID_STATE_KEY,
    unexpected_error_handler,
)
from golem.api.tracing_middleware import TracingMiddleware
from golem.tracing import TraceMode
from tests.conftest import make_scripted_client
from tests.tracing.support import MemoryTracing
from tests.tracing.test_request_lifecycle import CHAT, _ScriptedProbe, make_config

BODY = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}
INTERNAL_ERROR_BODY = {
    "error": {
        "message": "Something went wrong inside Golem.",
        "type": "server_error",
        "param": None,
        "code": "internal_error",
    }
}


@asynccontextmanager
async def _failing_app(
    *, raise_app_exceptions: bool = False
) -> AsyncIterator[tuple[AsyncClient, MemoryTracing, FastAPI]]:
    """An app whose backend raises ``RuntimeError`` inside the graph.

    It also has a test-only ``GET /boom`` route that raises, and ``GET /fine``
    that answers normally.
    """
    mem = MemoryTracing()
    config = make_config()
    mock_client = make_scripted_client([])
    mock_client.chat = AsyncMock(side_effect=RuntimeError("backend exploded"))
    mock_client.name = "mock"
    app = create_app(config=config)

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("route exploded")

    @app.get("/fine")
    async def fine() -> dict[str, str]:
        return {"ok": "yes"}

    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(
            app,
            config=config,
            probe_factory=lambda _server_type: _ScriptedProbe(),
            tracing=mem.runtime,
        )
    transport = ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, mem, app
    finally:
        await teardown_dependencies(app)


def _request(scope_extra: dict[str, Any] | None = None) -> Request:
    scope: dict[str, Any] = {"type": "http", "method": "GET", "path": "/", "headers": []}
    scope.update(scope_extra or {})
    return Request(scope)


class TestReplyThroughTheApp:
    """The 500 reply of a request that failed inside the app."""

    async def test_traced_failure_carries_both_ids(self) -> None:
        async with _failing_app() as (client, mem, _):
            mem.runtime.set_enabled(True)
            response = await client.post(CHAT, json=BODY, headers={"x-request-id": "cid-500"})
            assert response.status_code == 500
            assert response.headers["x-request-id"] == "cid-500"
            roots = [s for s in mem.spans(TraceMode.AD_HOC) if s.parent is None]
            assert len(roots) == 1
            root = roots[0]
            assert response.headers["x-golem-trace-id"] == format(root.context.trace_id, "032x")
            assert root.status.status_code is StatusCode.ERROR
            assert root.status.description == "RuntimeError: backend exploded"
            assert any(e.name == "exception" for e in root.events)

    async def test_untraced_failure_carries_only_the_request_id(self) -> None:
        async with _failing_app() as (client, mem, _):
            response = await client.post(CHAT, json=BODY, headers={"x-request-id": "cid-500"})
            assert response.status_code == 500
            assert response.headers["x-request-id"] == "cid-500"
            assert "x-golem-trace-id" not in response.headers
            assert mem.spans() == []

    async def test_generated_request_id_is_returned_too(self) -> None:
        async with _failing_app() as (client, _, _):
            response = await client.get("/boom")
            assert response.status_code == 500
            assert len(response.headers["x-request-id"]) == 36

    async def test_body_is_the_openai_error_shape(self) -> None:
        async with _failing_app() as (client, _, _):
            response = await client.get("/boom")
        assert response.status_code == 500
        assert response.json() == INTERNAL_ERROR_BODY
        assert "route exploded" not in response.text
        assert response.headers["content-type"] == "application/json"
        assert set(response.headers) == {"content-type", "content-length", "x-request-id"}

    async def test_exception_still_propagates_out_of_the_app(self) -> None:
        async with _failing_app(raise_app_exceptions=True) as (client, _, _):
            with pytest.raises(RuntimeError, match="route exploded"):
                await client.get("/boom")
            with pytest.raises(RuntimeError, match="backend exploded"):
                await client.post(CHAT, json=BODY)
        async with _failing_app(raise_app_exceptions=False) as (client, _, _):
            assert (await client.get("/boom")).status_code == 500

    async def test_successful_request_is_unaffected(self) -> None:
        async with _failing_app() as (client, _, _):
            response = await client.get("/fine", headers={"x-request-id": "cid-ok"})
        assert response.status_code == 200
        assert response.json() == {"ok": "yes"}
        assert response.headers.get_list("x-request-id") == ["cid-ok"]
        assert set(response.headers) == {"content-type", "content-length", "x-request-id"}

    async def test_unknown_model_reply_gets_its_id_from_the_middleware(self) -> None:
        async with _failing_app() as (client, _, _):
            response = await client.post(CHAT, json={**BODY, "model": "nope"})
        assert response.status_code == 404
        assert response.headers["content-type"] == "application/json"
        # Exactly one: this reply passes the middleware's send wrapper, and the
        # unexpected-error handler is not involved.
        assert len(response.headers.get_list("x-request-id")) == 1

    async def test_validation_error_is_400_with_one_request_id(self) -> None:
        async with _failing_app() as (client, _, _):
            response = await client.post(CHAT, json={"model": "mock"})
        assert response.status_code == 400
        assert response.headers["content-type"] == "application/json"
        assert len(response.headers.get_list("x-request-id")) == 1


class TestHandlerAlone:
    """The handler reads the ids defensively and never raises."""

    @pytest.mark.parametrize(
        "scope_extra",
        [
            {},
            {"state": {}},
            {"state": None},
            {"state": "not a mapping"},
            {"state": {CORRELATION_ID_STATE_KEY: None, TRACE_ID_STATE_KEY: 7}},
            {"state": {CORRELATION_ID_STATE_KEY: "", TRACE_ID_STATE_KEY: ""}},
            {"state": {CORRELATION_ID_STATE_KEY: "bad\r\nx: y", TRACE_ID_STATE_KEY: "snow\u2603"}},
        ],
    )
    async def test_missing_or_unusable_ids_are_omitted(self, scope_extra: dict[str, Any]) -> None:
        response = await unexpected_error_handler(_request(scope_extra), RuntimeError("x"))
        assert response.status_code == 500
        assert json.loads(response.body) == INTERNAL_ERROR_BODY
        assert "x-request-id" not in response.headers
        assert "x-golem-trace-id" not in response.headers

    async def test_known_ids_are_added(self) -> None:
        state = {CORRELATION_ID_STATE_KEY: "cid-1", TRACE_ID_STATE_KEY: "ab" * 16}
        response = await unexpected_error_handler(_request({"state": state}), RuntimeError("x"))
        assert response.headers["x-request-id"] == "cid-1"
        assert response.headers["x-golem-trace-id"] == "ab" * 16
        assert response.headers["content-type"] == "application/json"


class TestMiddlewaresRecordTheirIds:
    """Each middleware writes its id into the scope state at request start."""

    async def _run(self, middleware: Any, scope: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
        seen: dict[str, Any] = {}

        async def downstream(inner_scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
            seen.update(inner_scope.get("state") or {})

        async def receive() -> dict[str, Any]:
            return {"type": "http.request"}

        async def send(message: dict[str, Any]) -> None:
            return None

        await middleware(downstream)(scope, receive, send)
        return seen

    async def test_correlation_id_is_recorded(self) -> None:
        scope: dict[str, Any] = {"type": "http", "headers": [(b"x-request-id", b"cid-9")]}
        seen = await self._run(CorrelationIdMiddleware, scope)
        assert seen == {CORRELATION_ID_STATE_KEY: "cid-9"}

    async def test_existing_scope_state_is_kept(self) -> None:
        scope: dict[str, Any] = {
            "type": "http",
            "headers": [(b"x-request-id", b"cid-9")],
            "state": {"other": 1},
        }
        seen = await self._run(CorrelationIdMiddleware, scope)
        assert seen == {"other": 1, CORRELATION_ID_STATE_KEY: "cid-9"}

    async def test_trace_id_is_recorded_only_when_traced(self) -> None:
        mem = MemoryTracing()
        try:
            app_stub = type("App", (), {"state": type("S", (), {"tracing": mem.runtime})()})()

            def scope() -> dict[str, Any]:
                return {
                    "type": "http",
                    "method": "POST",
                    "path": CHAT,
                    "headers": [],
                    "app": app_stub,
                }

            assert await self._run(TracingMiddleware, scope()) == {}
            mem.runtime.set_enabled(True)
            seen = await self._run(TracingMiddleware, scope())
            root = mem.one("golem.request")
            assert seen == {TRACE_ID_STATE_KEY: format(root.context.trace_id, "032x")}
        finally:
            mem.close()
