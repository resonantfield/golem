"""Tests for golem.tools.web_search.WebSearchTool."""

import httpx
import pytest
import respx

from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.web_search import WebSearchTool

BASE_URL = "http://searxng:8080"
SEARCH_URL = f"{BASE_URL}/search"


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


def _results(n: int) -> dict[str, object]:
    return {
        "results": [
            {
                "title": f"Result {i}",
                "url": f"https://example.com/{i}",
                "content": f"Snippet {i}",
            }
            for i in range(1, n + 1)
        ]
    }


@respx.mock
async def test_successful_search_formats_numbered_list() -> None:
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=_results(3)))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "golem"}, _emitter())
    assert result.success
    assert "1. Result 1" in result.data
    assert "https://example.com/1" in result.data
    assert "Snippet 1" in result.data
    assert "3. Result 3" in result.data


@respx.mock
async def test_num_results_is_respected() -> None:
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=_results(8)))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "golem", "num_results": 2}, _emitter())
    assert "2. Result 2" in result.data
    assert "Result 3" not in result.data


@respx.mock
async def test_long_snippet_is_trimmed() -> None:
    long_content = "x" * 500
    payload = {"results": [{"title": "T", "url": "https://e.com", "content": long_content}]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "q"}, _emitter())
    assert result.data.endswith("...")
    assert "x" * 500 not in result.data


@respx.mock
async def test_empty_results_returns_informational_message() -> None:
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "obscure"}, _emitter())
    assert result.data == "No results found for: obscure"
    assert result.success  # a genuine zero-hit query is informational, not an error


@respx.mock
async def test_empty_with_unresponsive_engines_is_a_typed_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Search dropout: empty results AND unresponsive engines is engine dropout, not zero hits;
    return a typed tool error and log the query and the unresponsive engine list."""
    import logging

    payload = {
        "results": [],
        "unresponsive_engines": [["google", "timeout"], ["bing", "CAPTCHA"]],
    }
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)
    with caplog.at_level(logging.WARNING, logger="golem.tools.web_search"):
        result = await tool.run({"query": "hello"}, _emitter())

    assert not result.success  # typed error, not a soft "No results found"
    assert (
        result.error == "search engines unresponsive; retry later or proceed with fetched sources"
    )
    rec = next(r for r in caplog.records if "unresponsive engines" in r.getMessage())
    assert rec.query == "hello"
    assert rec.unresponsive_engines == ["google", "bing"]


@respx.mock
async def test_timeout_returns_soft_message_and_updates_health() -> None:
    respx.get(SEARCH_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "q"}, _emitter())
    assert result.data == "web_search timed out."
    assert tool.health.status is HealthState.UNAVAILABLE
    assert tool.health.reason is HealthReason.TIMEOUT


@respx.mock
async def test_connection_error_returns_soft_message() -> None:
    respx.get(SEARCH_URL).mock(side_effect=httpx.ConnectError("refused"))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "q"}, _emitter())
    assert result.data == "web_search: service unreachable."
    assert tool.health.reason is HealthReason.UNREACHABLE


@respx.mock
async def test_non_2xx_returns_soft_message() -> None:
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(502))
    tool = WebSearchTool(base_url=BASE_URL)
    result = await tool.run({"query": "q"}, _emitter())
    assert "request failed (HTTP 502)" in result.data
    assert tool.health.reason is HealthReason.ERROR


@respx.mock
async def test_not_configured_returns_soft_message_no_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    tool = WebSearchTool(base_url=None)
    result = await tool.run({"query": "q"}, _emitter())
    assert "web_search is currently unavailable" in result.data
    assert "not configured" in result.data
    assert respx.calls.call_count == 0
