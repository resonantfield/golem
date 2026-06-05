"""Tests for golem.health.checkable.probe_http_health."""

import httpx
import respx

from golem.health.checkable import HealthCheckable, probe_http_health
from golem.health.models import HealthReason, HealthState

URL = "http://service:8080/healthz"


@respx.mock
async def test_available_on_200_with_latency() -> None:
    respx.get(URL).mock(return_value=httpx.Response(200))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.status is HealthState.AVAILABLE
    assert status.reason is None
    assert status.latency_ms is not None
    assert status.checked_at is not None


@respx.mock
async def test_auth_on_401() -> None:
    respx.get(URL).mock(return_value=httpx.Response(401))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.AUTH


@respx.mock
async def test_auth_on_403() -> None:
    respx.get(URL).mock(return_value=httpx.Response(403))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.reason is HealthReason.AUTH


@respx.mock
async def test_error_on_other_status() -> None:
    respx.get(URL).mock(return_value=httpx.Response(500))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.ERROR
    assert status.latency_ms is None


@respx.mock
async def test_timeout_classified_before_request_error() -> None:
    respx.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.reason is HealthReason.TIMEOUT


@respx.mock
async def test_unreachable_on_connect_error() -> None:
    respx.get(URL).mock(side_effect=httpx.ConnectError("refused"))
    status = await probe_http_health(URL, timeout=5.0)
    assert status.reason is HealthReason.UNREACHABLE


@respx.mock
async def test_token_sent_as_query_param() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200))
    await probe_http_health(URL, timeout=5.0, token="secret")
    assert route.called
    assert route.calls[0].request.url.params.get("token") == "secret"


@respx.mock
async def test_no_token_param_when_absent() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200))
    await probe_http_health(URL, timeout=5.0)
    assert "token" not in route.calls[0].request.url.params


def test_probe_http_health_is_used_by_a_checkable() -> None:
    """A class with name/health/health_check satisfies the runtime protocol."""

    class _Component:
        name = "x"

        @property
        def health(self) -> object:
            return None

        async def health_check(self, timeout: float | None = None) -> object:
            return None

    assert isinstance(_Component(), HealthCheckable)
