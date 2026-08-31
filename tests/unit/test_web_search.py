"""Tests for golem.tools.web_search.WebSearchTool."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import httpx
import pytest
import respx

from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.fetch_webpage import FetchWebpageTool
from golem.tools.provenance import SourceOrigin, activate, classify, deactivate
from golem.tools.web_search import WebSearchTool

BASE_URL = "http://searxng:8080"
SEARCH_URL = f"{BASE_URL}/search"

BROWSERLESS_URL = "http://browserless:3000"
CONTENT_URL = f"{BROWSERLESS_URL}/content"


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


@contextmanager
def _registry(user_urls: Iterable[str] = ()) -> Iterator[None]:
    """Install a provenance registry for the duration of the block."""
    token = activate(user_urls)
    try:
        yield
    finally:
        deactivate(token)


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


# The observed production shape (SearXNG, 2026-08-28). The inert fields are kept
# verbatim because two of them are traps: ``title`` is the empty string (the real
# title is ``infobox``) and ``url`` is null (the primary URL is ``id``). A wrong
# key therefore fails these tests rather than silently rendering nothing.
def _infobox(
    *,
    title: str | None = "Baltic Dry Index",
    id_url: str | None = "https://en.wikipedia.org/wiki/Baltic_Dry_Index",
    content: str | None = (
        "The Baltic Dry Index (BDI) is a shipping freight-cost index issued daily "
        "by the London-based Baltic Exchange."
    ),
    urls: list[dict[str, str]] | None = None,
    engine: str | None = "wikipedia",
) -> dict[str, object]:
    box: dict[str, object] = {
        "img_src": None,
        "urls": (
            urls
            if urls is not None
            else [{"title": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Baltic_Dry_Index"}]
        ),
        "url": None,
        "template": "default.html",
        "parsed_url": None,
        "title": "",
        "thumbnail": "",
        "priority": "",
        "engines": ["wikipedia"],
        "positions": "",
        "score": 0,
        "category": "",
        "publishedDate": None,
        "attributes": [],
    }
    if title is not None:
        box["infobox"] = title
    if id_url is not None:
        box["id"] = id_url
    if content is not None:
        box["content"] = content
    if engine is not None:
        box["engine"] = engine
    return box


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


# ---------------------------------------------------------------------------
# Infoboxes
# ---------------------------------------------------------------------------


@respx.mock
async def test_infobox_is_rendered_above_the_results() -> None:
    """The worker is told the page exists rather than having to recall it."""
    payload = {**_results(2), "infoboxes": [_infobox()]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "Baltic Dry Index"}, _emitter())

    assert "Baltic Dry Index" in result.data
    assert "https://en.wikipedia.org/wiki/Baltic_Dry_Index" in result.data
    assert "shipping freight-cost index" in result.data
    # Above the numbered results, not below them.
    assert result.data.index("freight-cost") < result.data.index("1. Result 1")


@respx.mock
async def test_long_infobox_content_is_truncated() -> None:
    long_content = "y" * 900
    payload = {**_results(1), "infoboxes": [_infobox(content=long_content)]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())

    assert "y" * 900 not in result.data
    assert "y" * 400 in result.data  # the infobox budget, not the snippet budget


@respx.mock
async def test_infobox_primary_url_is_recorded_as_searched() -> None:
    """The regression for section 1.1: wikipedia answers, and now something reads it."""
    payload = {**_results(2), "infoboxes": [_infobox()]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        await tool.run({"query": "Baltic Dry Index"}, _emitter())
        origin = classify("https://en.wikipedia.org/wiki/Baltic_Dry_Index")

    assert origin is SourceOrigin.SEARCHED


@respx.mock
async def test_every_infobox_url_is_recorded_not_only_the_primary() -> None:
    """Some infoboxes carry an official site alongside the article."""
    urls = [
        {"title": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Baltic_Dry_Index"},
        {"title": "Official", "url": "https://www.balticexchange.com/"},
    ]
    payload = {**_results(1), "infoboxes": [_infobox(urls=urls)]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        await tool.run({"query": "q"}, _emitter())
        primary = classify("https://en.wikipedia.org/wiki/Baltic_Dry_Index")
        secondary = classify("https://www.balticexchange.com/")

    assert primary is SourceOrigin.SEARCHED
    assert secondary is SourceOrigin.SEARCHED


@respx.mock
async def test_non_http_infobox_url_is_not_recorded() -> None:
    urls = [
        {"title": "Wikidata", "url": "urn:wikidata:Q123"},
        {"title": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Baltic_Dry_Index"},
    ]
    payload = {**_results(1), "infoboxes": [_infobox(urls=urls)]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())
        good = classify("https://en.wikipedia.org/wiki/Baltic_Dry_Index")
        bad = classify("urn:wikidata:Q123")

    assert result.success  # a non-http(s) entry is skipped, not an error
    assert good is SourceOrigin.SEARCHED
    assert bad is SourceOrigin.MODEL  # never recorded


@respx.mock
async def test_infobox_without_content_still_contributes_urls() -> None:
    """Every field is optional; a missing summary must not cost the URL."""
    payload = {**_results(1), "infoboxes": [_infobox(content=None)]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())
        origin = classify("https://en.wikipedia.org/wiki/Baltic_Dry_Index")

    assert result.success
    assert origin is SourceOrigin.SEARCHED


@respx.mock
async def test_response_without_infoboxes_is_unchanged_byte_for_byte() -> None:
    """No infoboxes means today's output exactly, including no section header."""
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=_results(2)))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())

    assert result.data == (
        "1. Result 1\n   https://example.com/1\n   Snippet 1\n\n"
        "2. Result 2\n   https://example.com/2\n   Snippet 2"
    )


@respx.mock
async def test_at_most_two_infoboxes_render_but_all_urls_are_recorded() -> None:
    boxes = [
        _infobox(title=f"Box {i}", id_url=f"https://example.org/box{i}", urls=[])
        for i in range(1, 4)
    ]
    payload = {**_results(1), "infoboxes": boxes}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())
        origins = [classify(f"https://example.org/box{i}") for i in range(1, 4)]

    assert "Box 1" in result.data
    assert "Box 2" in result.data
    assert "Box 3" not in result.data  # rendering is capped at two
    assert origins == [SourceOrigin.SEARCHED] * 3  # recording is not


@respx.mock
async def test_infoboxes_contribute_no_sources() -> None:
    """An infobox is discovery material, not a page that was read."""
    payload = {**_results(1), "infoboxes": [_infobox()]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "q"}, _emitter())

    assert result.sources == []


@respx.mock
async def test_infobox_survives_an_otherwise_empty_result_set() -> None:
    """Wikipedia answering alone must not read as "no results".

    Section 1.1's evidence is a query where bing's ten results contained no
    wikipedia link at all; the inverse, where only the infobox engine answers,
    would otherwise discard the one real answer the substrate produced.
    """
    payload = {"results": [], "infoboxes": [_infobox()]}
    respx.get(SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))
    tool = WebSearchTool(base_url=BASE_URL)

    with _registry():
        result = await tool.run({"query": "Baltic Dry Index"}, _emitter())
        origin = classify("https://en.wikipedia.org/wiki/Baltic_Dry_Index")

    assert result.success
    assert "Baltic Dry Index" in result.data
    assert origin is SourceOrigin.SEARCHED


_WIKI_HTML = (
    "<html><head><title>Baltic Dry Index</title></head><body><article>"
    "<h1>Baltic Dry Index</h1><p>"
    + (
        "The Baltic Dry Index is a shipping freight-cost index issued daily by the "
        "Baltic Exchange, composed of Capesize, Panamax and Supramax averages. "
    )
    * 4
    + "</p></article></body></html>"
)


@respx.mock
async def test_infobox_url_can_then_be_fetched() -> None:
    """Regression for section 1.1: nine of run 5's twenty rejections were this.

    Before infobox parsing, the wikipedia URL reached no engine field anything
    read, so provenance enforcement refused every Wikipedia fetch however correct
    the URL was.
    """
    article = "https://en.wikipedia.org/wiki/Baltic_Dry_Index"
    respx.get(SEARCH_URL).mock(
        return_value=httpx.Response(200, json={**_results(1), "infoboxes": [_infobox()]})
    )
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_WIKI_HTML))
    search = WebSearchTool(base_url=BASE_URL)
    fetch = FetchWebpageTool(base_url=BROWSERLESS_URL, token=None)

    with _registry():
        await search.run({"query": "Baltic Dry Index"}, _emitter())
        result = await fetch.run({"url": article}, _emitter())

    assert result.success, result.error
    assert [str(s.url) for s in result.sources] == [article]
    assert result.sources[0].origin is SourceOrigin.SEARCHED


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
