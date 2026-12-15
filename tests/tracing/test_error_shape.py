"""One shape for every error reply Golem writes: the OpenAI ``{"error": {...}}`` body."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from opentelemetry.trace import StatusCode

from golem.api.app import create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.config import TopologyConfig, TopologyLimits
from golem.tracing import TraceMode
from tests.tracing.support import MemoryTracing, attrs
from tests.tracing.test_request_lifecycle import _ScriptedProbe
from tests.tracing.test_trace_tree import CHAT, _config

USER = [{"role": "user", "content": "hi"}]
FORCE = {"x-golem-trace": "1"}


class ShapeApp:
    """The app, its tracing runtime and a client that reads error replies."""

    def __init__(self, app: FastAPI, client: AsyncClient, mem: MemoryTracing) -> None:
        self.app = app
        self.client = client
        self.mem = mem

    def root(self) -> Any:  # noqa: ANN401
        roots = [s for s in self.mem.spans(TraceMode.EVAL) if s.parent is None]
        assert len(roots) == 1, [s.name for s in roots]
        return roots[0]


@pytest.fixture
async def shape() -> AsyncIterator[ShapeApp]:
    """An app with Quick, Research and one topology whose builder is unsupported."""
    mem = MemoryTracing(enabled=False)
    config = _config()
    config.topologies["collab"] = TopologyConfig(
        display_name="Golem Collab",
        builder="collab",
        role_backends={"default": "wrk"},
        limits=TopologyLimits(max_llm_calls=5),
    )
    app = create_app(config=config)

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("route exploded SECRET")

    await setup_dependencies(
        app,
        config=config,
        probe_factory=lambda _server_type: _ScriptedProbe(),
        tracing=mem.runtime,
    )
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield ShapeApp(app, client, mem)
    finally:
        await teardown_dependencies(app)


def _error(message: str, *, param: str | None, code: str) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    }


class TestRequestErrors:
    async def test_unknown_model(self, shape: ShapeApp) -> None:
        response = await shape.client.post(CHAT, json={"model": "nope", "messages": USER})
        assert response.status_code == 404
        assert response.json() == _error(
            "Model 'nope' not found.", param="model", code="model_not_found"
        )
        assert response.headers["content-type"] == "application/json"
        assert response.headers["x-request-id"]

    async def test_no_messages(self, shape: ShapeApp) -> None:
        response = await shape.client.post(CHAT, json={"model": "quick", "messages": []})
        assert response.status_code == 400
        assert response.json() == _error(
            "No messages provided.", param="messages", code="invalid_request"
        )

    async def test_only_dropped_messages_count_as_none(self, shape: ShapeApp) -> None:
        body = {"model": "quick", "messages": [{"role": "tool", "content": "x"}]}
        response = await shape.client.post(CHAT, json=body)
        assert response.status_code == 400
        assert response.json()["error"]["message"] == "No messages provided."

    async def test_unsupported_builder(self, shape: ShapeApp) -> None:
        response = await shape.client.post(CHAT, json={"model": "collab", "messages": USER})
        assert response.status_code == 400
        assert response.json() == _error(
            "Topology 'collab' has no runnable graph (unsupported builder).",
            param="model",
            code="invalid_request",
        )

    @pytest.mark.parametrize("content", [5, True, 1.5, {"a": 1}, [1]])
    async def test_content_that_cannot_be_converted(
        self, shape: ShapeApp, content: object
    ) -> None:
        body = {
            "model": "quick",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": content}],
        }
        response = await shape.client.post(CHAT, json=body)
        assert response.status_code == 400
        assert response.json() == _error(
            "messages[1].content: must be a string or a list of content parts.",
            param="messages",
            code="invalid_request",
        )

    async def test_traced_request_error_marks_the_root_and_carries_both_ids(
        self, shape: ShapeApp
    ) -> None:
        response = await shape.client.post(
            CHAT, json={"model": "nope", "messages": USER}, headers=FORCE
        )
        assert response.status_code == 404
        root = shape.root()
        assert response.headers["x-golem-trace-id"] == format(root.context.trace_id, "032x")
        assert root.status.status_code is StatusCode.ERROR
        assert root.status.description == "HTTP 404"
        assert attrs(root)["http.response.status_code"] == 404


class TestValidationErrors:
    async def test_missing_model(self, shape: ShapeApp) -> None:
        response = await shape.client.post(CHAT, json={"messages": USER})
        assert response.status_code == 400
        assert response.json() == _error(
            "model: Field required", param="model", code="invalid_request"
        )
        assert response.headers["x-request-id"]

    async def test_request_input_is_not_echoed(self, shape: ShapeApp) -> None:
        body = {"model": "quick", "messages": "SECRET-INPUT", "note": "SECRET-EXTRA"}
        response = await shape.client.post(CHAT, json=body)
        assert response.status_code == 400
        assert response.json() == _error(
            "messages: Input should be a valid list", param="messages", code="invalid_request"
        )
        assert "SECRET" not in response.text
        assert "input" not in response.json()["error"]

    async def test_nested_field_is_named_by_its_path(self, shape: ShapeApp) -> None:
        body = {"model": "quick", "messages": USER, "stream_options": {"include_usage": "zz"}}
        response = await shape.client.post(CHAT, json=body)
        error = response.json()["error"]
        assert error["param"] == "stream_options.include_usage"
        assert error["message"].startswith("stream_options.include_usage: ")

    async def test_at_most_three_errors_are_named(self, shape: ShapeApp) -> None:
        body = {"model": 5, "messages": "x", "stream": "zz", "temperature": "hot"}
        response = await shape.client.post(CHAT, json=body)
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["param"] == "model"
        assert error["message"] == (
            "model: Input should be a valid string; "
            "messages: Input should be a valid list; "
            "stream: Input should be a valid boolean, unable to interpret input"
        )

    async def test_body_that_is_not_json(self, shape: ShapeApp) -> None:
        response = await shape.client.post(
            CHAT, content=b"{SECRET-INPUT", headers={"content-type": "application/json"}
        )
        assert response.status_code == 400
        assert response.json() == _error(
            "body: JSON decode error", param="body", code="invalid_request"
        )

    async def test_traced_validation_error_marks_the_root(self, shape: ShapeApp) -> None:
        response = await shape.client.post(CHAT, json={"messages": USER}, headers=FORCE)
        assert response.status_code == 400
        root = shape.root()
        assert root.status.status_code is StatusCode.ERROR
        assert root.status.description == "HTTP 400"


class TestUnexpectedError:
    async def test_500_has_the_same_shape_and_the_request_id(self, shape: ShapeApp) -> None:
        response = await shape.client.get("/boom", headers={"x-request-id": "cid-500"})
        assert response.status_code == 500
        assert response.json() == {
            "error": {
                "message": "Something went wrong inside Golem.",
                "type": "server_error",
                "param": None,
                "code": "internal_error",
            }
        }
        assert "SECRET" not in response.text
        assert response.headers["content-type"] == "application/json"
        assert response.headers["x-request-id"] == "cid-500"
        assert "x-golem-trace-id" not in response.headers


class TestUnchanged:
    async def test_unknown_path_keeps_starlettes_404(self, shape: ShapeApp) -> None:
        response = await shape.client.get("/no/such/path")
        assert response.status_code == 404
        assert response.json() == {"detail": "Not Found"}

    async def test_wrong_method_keeps_starlettes_405(self, shape: ShapeApp) -> None:
        response = await shape.client.get(CHAT)
        assert response.status_code == 405
        assert response.json() == {"detail": "Method Not Allowed"}

    async def test_tracing_switch_route_is_unchanged(self, shape: ShapeApp) -> None:
        shape.app.state.tracing = None
        response = await shape.client.post("/tracing/on")
        assert response.status_code == 409
        assert response.headers["content-type"].startswith("text/plain")
