"""Tests for the runtime tracing switch routes and the status page Tracing section."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage

from golem.api.app import create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.api.status_page import TracingStatus, render_status_page
from golem.config import GolemConfig, ObservabilityConfig, TracingConfig
from golem.tracing import EndpointCheck, ExportStatus, TraceMode, TracingRuntime
from tests.conftest import make_scripted_client
from tests.tracing.support import ENDPOINT, MemoryTracing
from tests.tracing.test_request_lifecycle import _ScriptedProbe, make_config

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
SECRET = "s3cr3t-token-value"


async def _app(config: GolemConfig, runtime: TracingRuntime | None) -> Any:  # noqa: ANN401
    app = create_app(config=config)
    with patch(
        "golem.api.dependencies.LLMClient",
        return_value=make_scripted_client([AIMessage(content="42")]),
    ):
        await setup_dependencies(
            app,
            config=config,
            probe_factory=lambda _server_type: _ScriptedProbe(),
            tracing=runtime,
        )
    return app


@pytest.fixture
async def switchable() -> AsyncIterator[tuple[AsyncClient, MemoryTracing, Any]]:
    """An app with an available tracing runtime, switch off."""
    mem = MemoryTracing()
    app = await _app(make_config(), mem.runtime)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, mem, app
    await teardown_dependencies(app)


class TestSwitchRoutes:
    """POST /tracing/on and /tracing/off flip the switch and redirect home."""

    @respx.mock
    async def test_on_then_off(self, switchable: tuple[AsyncClient, MemoryTracing, Any]) -> None:
        client, mem, app = switchable
        check = respx.post(ENDPOINT).mock(return_value=httpx.Response(200))
        assert mem.runtime.enabled is False

        response = await client.post("/tracing/on")
        assert response.status_code == 303
        assert response.headers["location"] == "/"
        assert mem.runtime.enabled is True
        assert mem.runtime.changed_at is not None
        # Switching on schedules an endpoint check.
        await app.state.tracing_check_task
        assert check.called
        assert mem.runtime.endpoint_check().outcome == "ok"

        calls_before = check.call_count
        response = await client.post("/tracing/off")
        assert response.status_code == 303
        assert response.headers["location"] == "/"
        assert mem.runtime.enabled is False
        assert check.call_count == calls_before

    @respx.mock
    async def test_switch_is_logged(
        self,
        switchable: tuple[AsyncClient, MemoryTracing, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        client, _, app = switchable
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200))
        with caplog.at_level("INFO", logger="golem.api.app"):
            await client.post("/tracing/on")
            await client.post("/tracing/off")
        await app.state.tracing_check_task
        messages = [r.getMessage() for r in caplog.records]
        assert "tracing switched on" in messages
        assert "tracing switched off" in messages

    @respx.mock
    async def test_switch_takes_effect_for_the_next_request(
        self, switchable: tuple[AsyncClient, MemoryTracing, Any]
    ) -> None:
        client, mem, app = switchable
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200))
        body = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}
        await client.post("/tracing/on")
        await app.state.tracing_check_task
        traced = await client.post("/v1/chat/completions", json=body)
        assert "x-golem-trace-id" in traced.headers
        assert [s.name for s in mem.spans() if s.parent is None] == ["golem.mock"]

    async def test_routes_are_not_in_the_openapi_schema(
        self, switchable: tuple[AsyncClient, MemoryTracing, Any]
    ) -> None:
        client, _, _ = switchable
        paths = (await client.get("/openapi.json")).json()["paths"]
        assert "/tracing/on" not in paths
        assert "/tracing/off" not in paths

    async def test_get_is_not_allowed(
        self, switchable: tuple[AsyncClient, MemoryTracing, Any]
    ) -> None:
        client, mem, _ = switchable
        assert (await client.get("/tracing/on")).status_code == 405
        assert mem.runtime.enabled is False

    @pytest.mark.parametrize("path", ["/tracing/on", "/tracing/off"])
    async def test_409_when_tracing_is_not_configured(self, path: str) -> None:
        app = await _app(make_config(), None)
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post(path)
            assert response.status_code == 409
            assert response.headers["content-type"].startswith("text/plain")
            assert "observability.tracing.endpoint" in response.text
            assert "\n" not in response.text.strip()
            assert app.state.tracing.enabled is False
        finally:
            await teardown_dependencies(app)

    async def test_restart_returns_to_the_config_default(self) -> None:
        """A new app builds a new runtime from config; the old switch state is gone."""
        config = make_config().model_copy(
            update={
                "observability": ObservabilityConfig(
                    tracing=TracingConfig(enabled=False, endpoint=ENDPOINT)
                )
            }
        )

        async def unreachable(self: TracingRuntime) -> EndpointCheck:
            return self.endpoint_check()

        with patch.object(TracingRuntime, "check_endpoint", unreachable):
            first = await _app(config, None)
            try:
                first.state.tracing.set_enabled(True)
                assert first.state.tracing.enabled is True
            finally:
                await teardown_dependencies(first)
            second = await _app(config, None)
            try:
                assert second.state.tracing.available is True
                assert second.state.tracing.enabled is False
                assert second.state.tracing.changed_at is None
            finally:
                await teardown_dependencies(second)


def _status(**overrides: Any) -> TracingStatus:  # noqa: ANN401
    values: dict[str, Any] = {
        "available": True,
        "enabled": False,
        "changed_at": None,
        "endpoint": ENDPOINT,
        "project": "golem",
        "eval_project": "golem-evals",
        "api_key_env": "PHOENIX_API_KEY",
        "api_key_present": True,
        "endpoint_check": EndpointCheck(outcome="ok", status_code=200, checked_at=NOW),
        "exports": {
            "golem": ExportStatus(
                last_result="ok",
                last_export_at=NOW,
                last_success_at=NOW,
                spans_exported=37,
                batches_failed=2,
                attr_chars_exported=123456,
            ),
            "golem-evals": ExportStatus(
                last_result="never",
                last_export_at=None,
                last_success_at=None,
                spans_exported=0,
                batches_failed=0,
                attr_chars_exported=0,
            ),
        },
    }
    values.update(overrides)
    return TracingStatus(**values)


def _page(status: TracingStatus | None) -> str:
    return render_status_page(degraded=False, backends={}, tools={}, now=NOW, tracing=status)


class TestStatusPageSection:
    """The Tracing section renders state, health and the switch."""

    def test_section_absent_without_a_status(self) -> None:
        assert "<h2>Tracing</h2>" not in _page(None)

    def test_section_follows_the_external_tools_table(self) -> None:
        page = _page(_status())
        assert page.index("<h2>External tools</h2>") < page.index("<h2>Tracing</h2>")

    def test_off_at_the_config_default(self) -> None:
        page = _page(_status())
        assert "OFF" in page
        assert "golem.yaml default" in page
        assert 'action="/tracing/on"' in page
        assert 'action="/tracing/off"' not in page
        assert 'method="post"' in page

    def test_on_and_changed_at_runtime(self) -> None:
        page = _page(_status(enabled=True, changed_at=NOW))
        assert "ON" in page
        assert "changed at runtime at 2026-12-08 12:00:00 UTC, reverts on restart" in page
        assert 'action="/tracing/off"' in page
        assert 'action="/tracing/on"' not in page

    def test_rows(self) -> None:
        page = _page(_status())
        assert ENDPOINT in page
        assert "golem-evals" in page
        assert "present" in page
        assert "PHOENIX_API_KEY" in page
        # Endpoint check: outcome, status code, time.
        assert "ok (HTTP 200)" in page
        # Export, per project.
        assert "37" in page
        assert "123456" in page
        assert "never" in page

    def test_absent_api_key(self) -> None:
        page = _page(_status(api_key_present=False))
        assert "absent" in page
        assert "PHOENIX_API_KEY" in page

    def test_failed_endpoint_check_and_export(self) -> None:
        exports = dict(_status().exports)
        exports["golem"] = ExportStatus(
            last_result="failed",
            last_export_at=NOW,
            last_success_at=None,
            spans_exported=0,
            batches_failed=5,
            attr_chars_exported=0,
        )
        page = _page(
            _status(
                endpoint_check=EndpointCheck(outcome="auth", status_code=401, checked_at=NOW),
                exports=exports,
            )
        )
        assert "auth (HTTP 401)" in page
        assert "failed" in page

    def test_not_configured_hides_the_switch(self) -> None:
        page = _page(
            _status(
                available=False,
                endpoint=None,
                endpoint_check=EndpointCheck(
                    outcome="unchecked", status_code=None, checked_at=None
                ),
                exports={},
            )
        )
        assert "not configured: set observability.tracing.endpoint" in page
        assert "<form" not in page
        assert "/tracing/on" not in page

    def test_values_are_escaped(self) -> None:
        page = _page(
            _status(
                endpoint="http://x/<script>alert(1)</script>",
                project="<b>p</b>",
                api_key_env="<i>ENV</i>",
            )
        )
        assert "<script>" not in page
        assert "&lt;script&gt;" in page
        assert "<b>p</b>" not in page
        assert "<i>ENV</i>" not in page

    def test_no_javascript(self) -> None:
        page = _page(_status())
        assert "<script" not in page
        assert "onclick" not in page
        assert "href=" not in page


class TestStatusPageRoute:
    """GET / builds the Tracing section from the live runtime."""

    async def test_page_shows_live_state_and_never_the_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PHOENIX_API_KEY", SECRET)
        mem = MemoryTracing()
        app = await _app(make_config(), mem.runtime)
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                off = (await client.get("/")).text
                mem.runtime.set_enabled(True)
                with mem.request(TraceMode.AD_HOC):
                    pass
                mem.runtime.flush()
                on = (await client.get("/")).text
        finally:
            await teardown_dependencies(app)
        assert "<h2>Tracing</h2>" in off
        assert "OFF" in off
        assert 'action="/tracing/on"' in off
        assert "present" in off
        assert 'action="/tracing/off"' in on
        assert "reverts on restart" in on
        assert SECRET not in off
        assert SECRET not in on

    async def test_unconfigured_runtime_renders_the_hint(self) -> None:
        app = await _app(make_config(), None)
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                page = (await client.get("/")).text
        finally:
            await teardown_dependencies(app)
        assert "not configured: set observability.tracing.endpoint" in page
        assert "<form" not in page
