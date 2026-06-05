"""Tests for golem.tools.fetch_webpage.FetchWebpageTool."""

import httpx
import pytest
import respx

from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.fetch_webpage import FetchWebpageTool

BASE_URL = "http://browserless:3000"
CONTENT_URL = f"{BASE_URL}/content"
TARGET = "https://target.test/page"

# A realistic single-article page with a link and a table for trafilatura.
ARTICLE_HTML = """
<html><body><article>
<h1>The Golem Project</h1>
<p>Golem is an expandable agentic harness for local language models. It
orchestrates agents across topologies and exposes an OpenAI compatible API so
existing chat frontends connect without modification. This paragraph is long
enough that the extractor keeps it as the main content of the page.</p>
<p>See the <a href="https://example.com/docs">project documentation</a> for the
full interface contracts and the milestone roadmap that drives development.</p>
<table>
<tr><th>Tool</th><th>Purpose</th></tr>
<tr><td>web_search</td><td>search the web</td></tr>
<tr><td>fetch_webpage</td><td>read a page</td></tr>
</table>
<p>The harness runs in a container separate from the inference hardware and
reaches the model server over the network, keeping the image small.</p>
</article></body></html>
"""


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


@respx.mock
async def test_successful_fetch_returns_markdown_with_link_and_table() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert result.success
    # Link rendered as markdown.
    assert "(https://example.com/docs)" in result.data
    # Table rendered with pipe separators.
    assert "|" in result.data
    assert "web_search" in result.data


@respx.mock
async def test_no_extraction_returns_informational_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html></html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert result.data == f"Could not extract readable content from {TARGET}"


@respx.mock
async def test_truncation_marker_has_correct_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: "A" * 100)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET, "max_chars": 500}, _emitter())
    # 100 chars <= 500, so no truncation.
    assert result.data == "A" * 100

    result2 = await tool.run({"url": TARGET, "max_chars": 600}, _emitter())  # still 100, no trunc
    assert "[content truncated" not in result2.data


@respx.mock
async def test_truncation_when_over_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: "A" * 1000)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET, "max_chars": 500}, _emitter())
    assert result.data.startswith("A" * 500)
    assert "showing 500 of 1000 characters" in result.data


async def test_max_chars_out_of_range_is_validation_error() -> None:
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET, "max_chars": 10}, _emitter())
    assert not result.success
    assert result.error is not None
    assert "Invalid arguments" in result.error


async def test_malformed_url_is_validation_error() -> None:
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": "not-a-url"}, _emitter())
    assert not result.success
    assert result.error is not None
    assert "Invalid arguments" in result.error


@respx.mock
async def test_timeout_returns_soft_message_and_updates_health() -> None:
    respx.post(CONTENT_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert result.data == "fetch_webpage timed out."
    assert tool.health.status is HealthState.UNAVAILABLE
    assert tool.health.reason is HealthReason.TIMEOUT


@respx.mock
async def test_connection_error_returns_soft_message() -> None:
    respx.post(CONTENT_URL).mock(side_effect=httpx.ConnectError("refused"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert result.data == "fetch_webpage: service unreachable."
    assert tool.health.reason is HealthReason.UNREACHABLE


@respx.mock
async def test_auth_error_returns_soft_message() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(401))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert result.data == "fetch_webpage: authentication failed."
    assert tool.health.reason is HealthReason.AUTH


@respx.mock
async def test_non_2xx_returns_soft_message() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(500))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert "request failed (HTTP 500)" in result.data
    assert tool.health.reason is HealthReason.ERROR


@respx.mock
async def test_not_configured_returns_soft_message_no_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BROWSERLESS_URL", raising=False)
    monkeypatch.delenv("BROWSERLESS_TOKEN", raising=False)
    tool = FetchWebpageTool(base_url=None)
    result = await tool.run({"url": TARGET}, _emitter())
    assert "fetch_webpage is currently unavailable" in result.data
    assert "not configured" in result.data
    assert respx.calls.call_count == 0


@respx.mock
async def test_token_sent_as_query_param() -> None:
    route = respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token="secret")
    await tool.run({"url": TARGET}, _emitter())
    assert route.calls[0].request.url.params.get("token") == "secret"
