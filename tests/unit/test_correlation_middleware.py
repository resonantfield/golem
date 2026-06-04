"""Tests for the per-request correlation-ID ASGI middleware."""

from typing import Any

import structlog

from golem.api.app import CorrelationIdMiddleware
from golem.status import current_correlation_id


def _http_scope(headers: list[tuple[bytes, bytes]] | None = None) -> dict[str, Any]:  # noqa: ANN401
    return {"type": "http", "headers": headers or []}


async def _noop_receive() -> dict[str, Any]:  # noqa: ANN401
    return {"type": "http.request"}


def _collecting_send(
    sink: list[dict[str, Any]],
) -> Any:  # noqa: ANN401
    async def _send(message: dict[str, Any]) -> None:  # noqa: ANN401
        sink.append(message)

    return _send


async def test_middleware_binds_id_visible_to_endpoint() -> None:
    """The bound ID is visible via contextvars and current_correlation_id()."""
    seen: dict[str, Any] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        seen["bound"] = structlog.contextvars.get_contextvars().get("correlation_id")
        seen["current"] = current_correlation_id()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = CorrelationIdMiddleware(downstream)
    await middleware(_http_scope(), _noop_receive, _collecting_send([]))

    assert seen["bound"]
    # State and status events read current_correlation_id(); it must match the
    # ID bound for logging so all three share one correlation ID.
    assert seen["current"] == seen["bound"]
    # The ID is cleared after the request so it cannot leak.
    assert "correlation_id" not in structlog.contextvars.get_contextvars()


async def test_middleware_reuses_inbound_request_id() -> None:
    """An inbound x-request-id header is reused and echoed in the response."""
    seen: dict[str, Any] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        seen["bound"] = structlog.contextvars.get_contextvars().get("correlation_id")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = CorrelationIdMiddleware(downstream)
    sent: list[dict[str, Any]] = []
    scope = _http_scope([(b"x-request-id", b"inbound-xyz")])
    await middleware(scope, _noop_receive, _collecting_send(sent))

    assert seen["bound"] == "inbound-xyz"
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert (b"x-request-id", b"inbound-xyz") in start["headers"]


async def test_middleware_reuses_inbound_correlation_id_header() -> None:
    """An inbound x-correlation-id header is also reused."""
    seen: dict[str, Any] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        seen["bound"] = structlog.contextvars.get_contextvars().get("correlation_id")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = CorrelationIdMiddleware(downstream)
    scope = _http_scope([(b"x-correlation-id", b"corr-from-client")])
    await middleware(scope, _noop_receive, _collecting_send([]))

    assert seen["bound"] == "corr-from-client"


async def test_two_requests_bind_different_ids() -> None:
    """Separate requests get different IDs with no leakage between them."""
    ids: list[str | None] = []

    async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        ids.append(structlog.contextvars.get_contextvars().get("correlation_id"))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = CorrelationIdMiddleware(downstream)
    await middleware(_http_scope(), _noop_receive, _collecting_send([]))
    await middleware(_http_scope(), _noop_receive, _collecting_send([]))

    assert ids[0] and ids[1]
    assert ids[0] != ids[1]
    assert "correlation_id" not in structlog.contextvars.get_contextvars()


async def test_non_http_scope_passes_through_without_binding() -> None:
    """Non-HTTP scopes are forwarded untouched and bind nothing."""
    seen: dict[str, Any] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        seen["type"] = scope["type"]
        seen["bound"] = "correlation_id" in structlog.contextvars.get_contextvars()

    middleware = CorrelationIdMiddleware(downstream)
    await middleware({"type": "lifespan"}, _noop_receive, _collecting_send([]))

    assert seen["type"] == "lifespan"
    assert seen["bound"] is False
