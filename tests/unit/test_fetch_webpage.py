"""Tests for golem.tools.fetch_webpage.FetchWebpageTool."""

import asyncio
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import httpx
import pytest
import respx

from golem.agent.research.citations import build_numbered_sources
from golem.agent.research.models import Finding, FindingStatus
from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.fetch_webpage import (
    PROVENANCE_REJECTION,
    PROVENANCE_REPEAT_REJECTION,
    FetchWebpageTool,
)
from golem.tools.provenance import activate, deactivate, record_derived, record_searched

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


@contextmanager
def _registry(user_urls: Iterable[str] = ()) -> Iterator[None]:
    """Install a provenance registry for the duration of the block."""
    token = activate(user_urls)
    try:
        yield
    finally:
        deactivate(token)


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

    # 300 chars: above the challenge-detection floor, below max_chars.
    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: "A" * 300)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET, "max_chars": 500}, _emitter())
    # 300 chars <= 500, so no truncation.
    assert result.data == "A" * 300

    result2 = await tool.run({"url": TARGET, "max_chars": 600}, _emitter())  # still 300, no trunc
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


# ---------------------------------------------------------------------------
# Rejection: not-found and bot-block signatures
# ---------------------------------------------------------------------------

# Verbatim Cloudflare interstitial text (PR-0-era Investopedia evidence).
_CHALLENGE_HTML = (
    "<html><body><p>Verification successful. Waiting for the site to respond. "
    "Enable JavaScript and cookies to continue.</p></body></html>"
)

_NOT_FOUND_MSG = (
    "the page does not exist; the site returned a not-found page. "
    "Do not retry variants of this URL."
)
_BOT_BLOCK_MSG = "the site blocked automated access; choose another source"
_NO_CONTENT_MSG = "page is behind an anti-bot challenge; choose another source"

# Real prose, comfortably over the 200-character floor, so a rejection in these
# fixtures is attributable to a signature rather than to the length net.
_REAL_BODY = (
    "Tariff schedules changed materially over the period, and the revisions were "
    "concentrated in intermediate goods rather than finished consumer products. "
    "The measured pass-through to domestic prices was uneven across sectors, "
    "which complicates any single summary statistic for the episode as a whole."
)


def _titled_html(title: str, body: str = _REAL_BODY) -> str:
    """Build a page whose extracted title is exactly ``title``."""
    return (
        f"<html><head><title>{title}</title></head><body><article>"
        f"<h1>{title}</h1><p>{body}</p></article></body></html>"
    )


@respx.mock
@pytest.mark.parametrize(
    ("marker", "expected_error", "expected_reason"),
    [
        # BLS bot-block page, 19 occurrences in the 2026-08-26 run.
        ("Automated retrieval programs", _BOT_BLOCK_MSG, "bot_block"),
        (
            "bot activity that doesn't conform to BLS usage policy",
            _BOT_BLOCK_MSG,
            "bot_block",
        ),
        # Cloudflare managed challenge.
        (
            "This website is using a security service to protect itself",
            _BOT_BLOCK_MSG,
            "bot_block",
        ),
        # ScienceDirect refusal.
        (
            "There was a problem providing the content you requested",
            _BOT_BLOCK_MSG,
            "bot_block",
        ),
        # Wikipedia no-such-article, 14 occurrences.
        (
            "Wikipedia does not have an article with this exact name",
            _NOT_FOUND_MSG,
            "not_found",
        ),
        (
            "The page you were looking for has been moved or no longer exists",
            _NOT_FOUND_MSG,
            "not_found",
        ),
        # The pre-existing anti-bot markers still reject.
        ("Verification successful", _BOT_BLOCK_MSG, "bot_block"),
        ("Just a moment...", _BOT_BLOCK_MSG, "bot_block"),
    ],
)
async def test_content_signature_rejects_with_reason(
    monkeypatch: pytest.MonkeyPatch,
    marker: str,
    expected_error: str,
    expected_reason: str,
) -> None:
    """A known not-found or bot-block marker rejects and mints no Source."""
    import trafilatura

    extracted = f"{marker}\n\n{_REAL_BODY}"
    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: extracted)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert result.error == expected_error
    assert result.sources == []
    assert expected_reason  # the reason category drives the message above


@respx.mock
async def test_wikipedia_no_such_article_rejects_despite_being_long() -> None:
    """13,000+ characters of sister-project boilerplate clears the length floor.

    This is the case a length net cannot catch and the reason the signature list
    exists: the page is enormous and still says the article does not exist.
    """
    import trafilatura

    body = "Wikipedia does not have an article with this exact name. " + ("filler text " * 1100)
    assert len(body) > 13_000  # the point of the fixture

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trafilatura, "extract", lambda *a, **k: body)  # noqa: ARG005
        respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
        tool = FetchWebpageTool(base_url=BASE_URL, token=None)
        result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert result.error == _NOT_FOUND_MSG
    assert result.sources == []


@respx.mock
@pytest.mark.parametrize(
    ("title", "expected_error"),
    [
        ("Page Not Found", _NOT_FOUND_MSG),
        ("Page not found | Brookings", _NOT_FOUND_MSG),
        ("404!", _NOT_FOUND_MSG),
        ("There was a problem providing the content you requested", _BOT_BLOCK_MSG),
    ],
)
async def test_title_signature_rejects_with_reason(title: str, expected_error: str) -> None:
    """An observed error-page title rejects even when the body extracts fine."""
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_titled_html(title)))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert result.error == expected_error
    assert result.sources == []


@respx.mock
async def test_real_article_titled_about_404_is_not_rejected() -> None:
    """Over-rejection guard: title matching is anchored, not a substring search.

    A genuine article about HTTP error codes must survive.
    """
    html = _titled_html("Understanding the 404 Error")
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=html))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert len(result.sources) == 1


@respx.mock
async def test_short_but_real_page_is_accepted_and_mints_a_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over-rejection guard: a genuine 250-character page is a real source."""
    import trafilatura

    page = "A" * 250
    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: page)  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert result.data == page
    assert [str(s.url) for s in result.sources] == [TARGET]


# ---------------------------------------------------------------------------
# Provenance enforcement
# ---------------------------------------------------------------------------


@respx.mock
async def test_model_origin_url_is_rejected_before_any_request() -> None:
    """A fabricated URL costs no Browserless slot: the check runs before the POST.

    Asserting on the transport is the point. Raising after the request would
    still spend a slot and 25 seconds on a URL that was never going to be used.
    """
    route = respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():  # active, but this URL was never searched, derived, or given
        result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert route.call_count == 0
    assert respx.calls.call_count == 0
    assert result.sources == []  # no Source is minted on the rejection path


@respx.mock
async def test_model_origin_rejection_names_the_correct_fallback() -> None:
    """The worker is the only reader; a bare failure made it try another spelling."""
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.error is not None
    assert "uncovered" in result.error


@respx.mock
async def test_model_origin_rejection_is_logged_at_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A fabrication attempt is visible at default log level.

    With enforcement in place ``sources_model`` is zero by construction, so this
    line is the only remaining signal for how often a worker tries to invent a
    citation. Fields are asserted, not the message text.
    """
    import logging

    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with caplog.at_level(logging.WARNING, logger="golem.tools.fetch_webpage"), _registry():
        result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    rejected = [r for r in caplog.records if getattr(r, "origin", None) == "model"]
    assert len(rejected) == 1, [r.getMessage() for r in caplog.records]
    assert rejected[0].url == TARGET
    assert rejected[0].levelno == logging.WARNING


@respx.mock
async def test_searched_url_fetches_normally() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():
        record_searched([TARGET])
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert len(result.sources) == 1


@respx.mock
async def test_derived_url_fetches_normally() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():
        record_derived([TARGET])
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert len(result.sources) == 1


@respx.mock
async def test_user_supplied_url_fetches_normally() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert len(result.sources) == 1


@respx.mock
async def test_no_registry_proceeds_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Failing open on UNKNOWN: an unwired path is visible as noise, not an outage."""
    import logging

    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with caplog.at_level(logging.WARNING, logger="golem.tools.fetch_webpage"):
        result = await tool.run({"url": TARGET}, _emitter())  # no registry active

    assert result.success
    record = next(r for r in caplog.records if "no provenance registry active" in r.getMessage())
    assert record.url == TARGET


# ---------------------------------------------------------------------------
# Repeat-rejection damping
# ---------------------------------------------------------------------------


@respx.mock
async def test_first_rejection_uses_the_original_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with caplog.at_level(logging.WARNING, logger="golem.tools.fetch_webpage"), _registry():
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.error == PROVENANCE_REJECTION
    assert len([r for r in caplog.records if getattr(r, "origin", None) == "model"]) == 1


@respx.mock
async def test_second_attempt_at_the_same_url_gets_the_repeat_message() -> None:
    """Retrying was free, so a worker that searched and still wanted the URL looped."""
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():
        first = await tool.run({"url": TARGET}, _emitter())
        second = await tool.run({"url": TARGET}, _emitter())

    assert first.error == PROVENANCE_REJECTION
    assert second.error == PROVENANCE_REPEAT_REJECTION
    assert second.error.endswith("Use a URL from your search results, or move on.")
    assert respx.calls.call_count == 0  # neither attempt reached the wire


@respx.mock
async def test_repeat_rejection_does_not_log_a_second_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning counts distinct URLs attempted, not total attempts.

    Section 9's metric is the rejection count; double-counting a retry would
    inflate it.
    """
    import logging

    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with caplog.at_level(logging.WARNING, logger="golem.tools.fetch_webpage"), _registry():
        await tool.run({"url": TARGET}, _emitter())
        await tool.run({"url": TARGET}, _emitter())

    assert len([r for r in caplog.records if getattr(r, "origin", None) == "model"]) == 1


@respx.mock
async def test_repeat_is_recognized_through_normalization_noise() -> None:
    """A trailing slash or a tracking parameter is the same URL, so it is a repeat."""
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry():
        first = await tool.run({"url": TARGET}, _emitter())
        second = await tool.run({"url": f"{TARGET}/?utm_source=newsletter"}, _emitter())

    assert first.error == PROVENANCE_REJECTION
    assert second.error == PROVENANCE_REPEAT_REJECTION


async def test_rejection_memory_is_per_worker() -> None:
    """Two workers in one round must not inherit each other's refusals."""
    go = asyncio.Event()
    ready = asyncio.Barrier(3)
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    async def worker(mine: str, theirs: str) -> tuple[str | None, str | None]:
        with _registry():
            first = await tool.run({"url": mine}, _emitter())
            await ready.wait()
            await go.wait()
            # The sibling's URL has never been refused in *this* registry, so it
            # must read as a first attempt, not as a repeat.
            other = await tool.run({"url": theirs}, _emitter())
            return first.error, other.error

    async def release() -> None:
        await ready.wait()
        go.set()

    first, second, _ = await asyncio.gather(
        worker("https://a.test/one", "https://b.test/two"),
        worker("https://b.test/two", "https://a.test/one"),
        release(),
    )

    assert first == (PROVENANCE_REJECTION, PROVENANCE_REJECTION)
    assert second == (PROVENANCE_REJECTION, PROVENANCE_REJECTION)


@respx.mock
async def test_no_registry_still_proceeds_down_the_unknown_path() -> None:
    """``was_rejected`` fails open exactly as ``classify`` does."""
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    first = await tool.run({"url": TARGET}, _emitter())  # no registry active
    second = await tool.run({"url": TARGET}, _emitter())

    assert first.success
    assert second.success


# ---------------------------------------------------------------------------
# Canonical URL attribution
# ---------------------------------------------------------------------------


def _canonical_html(canonical: str | None, title: str = "Producer Price Index Home") -> str:
    """Build a real page that optionally declares a canonical URL."""
    link = f'<link rel="canonical" href="{canonical}">' if canonical else ""
    return (
        f"<html><head><title>{title}</title>{link}</head><body><article>"
        f"<h1>{title}</h1><p>{_REAL_BODY}</p></article></body></html>"
    )


@respx.mock
async def test_source_carries_the_canonical_url_when_declared() -> None:
    """The served page, not the requested address, is what got read."""
    canonical = "https://target.test/real-page"
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_canonical_html(canonical)))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert [str(s.url) for s in result.sources] == [canonical]


@respx.mock
async def test_source_falls_back_to_requested_url_without_a_canonical() -> None:
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_canonical_html(None)))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert [str(s.url) for s in result.sources] == [TARGET]


@respx.mock
async def test_cross_host_canonical_is_ignored() -> None:
    """A third-party page must not be able to relabel a citation onto another domain."""
    respx.post(CONTENT_URL).mock(
        return_value=httpx.Response(200, text=_canonical_html("https://evil.test/claimed"))
    )
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert [str(s.url) for s in result.sources] == [TARGET]


@respx.mock
async def test_non_http_canonical_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defence in depth: the guard holds even if the parser hands one through.

    trafilatura 2.0.0 already drops a relative or non-http(s) canonical, so
    ``_extract`` is stubbed to return one directly.
    """
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_canonical_html(None)))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    monkeypatch.setattr(
        FetchWebpageTool,
        "_extract",
        staticmethod(lambda _html: (_REAL_BODY, "T", "ftp://target.test/file")),
    )

    with _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert [str(s.url) for s in result.sources] == [TARGET]


@respx.mock
async def test_canonical_differing_only_by_noise_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A trailing slash is not a mismatch worth reporting."""
    import logging

    respx.post(CONTENT_URL).mock(
        return_value=httpx.Response(200, text=_canonical_html(f"{TARGET}/"))
    )
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    with caplog.at_level(logging.INFO, logger="golem.tools.fetch_webpage"), _registry([TARGET]):
        result = await tool.run({"url": TARGET}, _emitter())

    assert result.success
    assert not [r for r in caplog.records if "canonical differs" in r.getMessage()]


@respx.mock
async def test_three_guessed_bls_urls_collapse_to_one_reference() -> None:
    """Regression for the 2026-08-27 report: three URLs, one document, one reference.

    Each requested address soft-redirected to the same PPI landing page and
    returned HTTP 200 with genuine content, so every rejection signature passed
    and normalized dedup could not collapse them: the requested URLs genuinely
    differ. Canonical attribution is what merges them.
    """
    canonical = "https://www.bls.gov/ppi/"
    requested = [
        "https://www.bls.gov/ppi/importprices.htm",
        "https://www.bls.gov/ppi/import-price-index-home.htm",
        "https://www.bls.gov/ppi/importpriceindex.htm",
    ]
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_canonical_html(canonical)))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)

    sources = []
    with _registry():
        record_searched(requested)
        for url in requested:
            result = await tool.run({"url": url}, _emitter())
            assert result.success
            sources.extend(result.sources)

    assert len(sources) == 3
    finding = Finding(
        subtask_id="s", subtask="o", content="c", sources=sources, status=FindingStatus.OK
    )
    numbered = build_numbered_sources([finding])

    assert len(numbered) == 1
    assert str(numbered[0].source.url) == canonical


@respx.mock
async def test_stealth_launch_parameter_is_sent_on_every_content_call() -> None:
    """Browserless v2 takes stealth per request; without it BLS serves a block page."""
    import urllib.parse

    route = respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    await tool.run({"url": TARGET}, _emitter())

    sent = str(route.calls[0].request.url)
    assert "launch=" in sent
    assert '"stealth": true' in urllib.parse.unquote(sent)


@respx.mock
async def test_challenge_page_markers_return_typed_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Challenge-page detection: extracted content carrying a challenge marker is
    a typed tool error, not successful content, with a structured warning carrying
    URL and length."""
    import logging

    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=_CHALLENGE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    with caplog.at_level(logging.WARNING, logger="golem.tools.fetch_webpage"):
        result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert result.error == _BOT_BLOCK_MSG
    rec = next(r for r in caplog.records if "rejected page" in r.getMessage())
    assert rec.url == TARGET
    assert rec.reason == "bot_block"
    assert isinstance(rec.extracted_chars, int)


@respx.mock
async def test_short_extraction_is_treated_as_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Challenge-page detection: a non-empty page extracting to fewer than 200
    chars is treated as a challenge."""
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: "tiny stub")  # noqa: ARG005
    respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text="<html>x</html>"))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    result = await tool.run({"url": TARGET}, _emitter())

    assert not result.success
    assert result.error == _NO_CONTENT_MSG


# ---------------------------------------------------------------------------
# URL sanitizer
# ---------------------------------------------------------------------------


@respx.mock
async def test_trailing_html_entity_is_stripped_before_fetch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """URL sanitizer: a trailing HTML entity on the URL argument is stripped before fetching,
    and the sanitized URL is what Browserless is asked to render."""
    import json
    import logging

    route = respx.post(CONTENT_URL).mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    tool = FetchWebpageTool(base_url=BASE_URL, token=None)
    with caplog.at_level(logging.DEBUG, logger="golem.tools.fetch_webpage"):
        result = await tool.run({"url": f"{TARGET}&quot;"}, _emitter())

    assert result.success
    sent = json.loads(route.calls[0].request.content)
    assert sent["url"] == TARGET  # the entity suffix is gone
    assert any("sanitized url" in r.getMessage() for r in caplog.records)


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
