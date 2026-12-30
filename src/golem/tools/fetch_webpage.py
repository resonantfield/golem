"""External tool: fetch and extract a web page via Browserless + trafilatura."""

import asyncio
import json
import logging
import os
import re
import urllib.parse
from collections.abc import Sequence
from enum import StrEnum

import httpx
import trafilatura
from pydantic import BaseModel, Field, HttpUrl

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool
from golem.tools.provenance import (
    SourceOrigin,
    classify,
    record_attempt,
    record_derived,
    record_opened,
    record_rejected,
    source_number,
    view_image_offered,
    was_rejected,
)
from golem.urls import (
    PageImage,
    PageReferences,
    extract_links,
    html_references,
    normalize_url,
)

logger = logging.getLogger(__name__)

CONTENT_TIMEOUT: float = 30.0  # below Browserless's 60s session timeout, a deliberate latency cap
MAX_CHARS_CEILING: int = 50_000

# Browserless v2 removed DEFAULT_STEALTH and DEFAULT_LAUNCH_ARGS, so stealth is
# per-request and cannot be set in compose. Measured 2026-08-26: without it,
# Browserless advertises HeadlessChrome/151.0.0.0 and bls.gov serves a bot-block
# page; with it the same URL returns real content and the wire headers are fully
# browser-shaped. Do NOT also pass a --user-agent arg: stealth overrides it, so
# the arg would be dead weight that falsely implies Golem controls the UA.
_LAUNCH = urllib.parse.quote(json.dumps({"stealth": True}))

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403
_NOT_FOUND = 404
_GONE = 410
_FIRST_ERROR_STATUS = 400

# Browserless reports the target page's own status in this /content header.
_PAGE_STATUS_HEADER = "X-Response-Code"

# A page whose site answered with an error status is kept only from this many
# extracted characters on: some sites answer 403 first and then load.
_ERROR_PAGE_MIN_CHARS: int = 1500

# Below this many extracted chars from a non-empty page, treat the result as an
# interstitial rather than content. A secondary net only: the Wikipedia
# no-such-article page clears it by two orders of magnitude.
_MIN_CONTENT_CHARS: int = 200

# How much of the extracted markdown to scan for content signatures.
_SIGNATURE_SCAN_CHARS: int = 2000


class RejectReason(StrEnum):
    """Why a fetched page was refused rather than returned as content.

    Attributes:
        NOT_FOUND: The document does not exist; retrying variants is pointless.
        BOT_BLOCK: The site refused automated access; another source is needed.
        NO_CONTENT: Too little extractable text to be a real page.
    """

    NOT_FOUND = "not_found"
    BOT_BLOCK = "bot_block"
    NO_CONTENT = "no_content"


# Messages the worker sees. NOT_FOUND names the futility of retrying variants,
# because a worker permuting .htm/.html/.pdf across seven guesses was the
# observed failure. NO_CONTENT keeps its original wording.
# Raised when a URL classifies as MODEL: the model produced the address itself,
# having neither searched for it nor followed a link to it. Named so the tool node
# can recognize a rejection that cost no network call and skip charging the
# tool-call budget for it.
PROVENANCE_REJECTION = (
    "this URL did not come from a search result, a page you have already read, or "
    "the request itself, so it cannot be fetched. Search for the page instead. If "
    "search is unavailable, record this in `uncovered` rather than guessing an address."
)

# Raised when a URL that was already refused this run is attempted again. The
# first rejection tells the worker to search instead, which it does, and then it
# still wants the recalled URL; retrying was free, so it looped. Distinct from
# PROVENANCE_REJECTION so the tool node bills the repeat.
PROVENANCE_REPEAT_REJECTION = (
    "you already tried this URL in this run and it was refused. Do not retry it or "
    "variants of it. Use a URL from your search results, or move on."
)

_REJECT_MESSAGES: dict[RejectReason, str] = {
    RejectReason.NOT_FOUND: (
        "the page does not exist; the site returned a not-found page. "
        "Do not retry variants of this URL."
    ),
    RejectReason.BOT_BLOCK: "the site blocked automated access; choose another source",
    RejectReason.NO_CONTENT: "page is behind an anti-bot challenge; choose another source",
}

# Anchored title patterns. Anchoring is what keeps a real article titled
# "Understanding the 404 Error" from matching; a substring search would reject it.
# The patterns are the titles observed verbatim in the 2026-08-26 run.
_TITLE_PATTERNS: tuple[tuple[re.Pattern[str], RejectReason], ...] = (
    (re.compile(r"^\s*page not found\s*(\|.*)?$", re.IGNORECASE), RejectReason.NOT_FOUND),
    (re.compile(r"^\s*(error\s*)?404!?\s*(\|.*)?$", re.IGNORECASE), RejectReason.NOT_FOUND),
    (
        re.compile(
            r"^\s*there was a problem providing the content you requested\s*$", re.IGNORECASE
        ),
        RejectReason.BOT_BLOCK,
    ),
)

# Titles of block pages that answer 200, checked against the first heading as
# well: such a page often carries its message only there. Observed in the runs
# of 2026-12-27.
_BLOCK_NAME_RE = re.compile(
    r"^\s*(are you a robot\?|making sure you['\u2019]re not a bot!|client challenge"
    r"|service unavailable|403 error)\s*(\|.*)?$",
    re.IGNORECASE,
)
_FIRST_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)

# Verbatim content markers, checked against the first _SIGNATURE_SCAN_CHARS of
# extracted markdown. The first four entries are the pre-existing anti-bot
# markers; the last two are from the runs of 2026-12-27 and the rest from the
# 2026-08-26 run.
_CONTENT_MARKERS: tuple[tuple[str, RejectReason], ...] = (
    ("Verification successful", RejectReason.BOT_BLOCK),
    ("Enable JavaScript and cookies to continue", RejectReason.BOT_BLOCK),
    ("Just a moment...", RejectReason.BOT_BLOCK),
    ("Checking your browser", RejectReason.BOT_BLOCK),
    ("Automated retrieval programs", RejectReason.BOT_BLOCK),
    ("bot activity that doesn't conform to BLS usage policy", RejectReason.BOT_BLOCK),
    ("This website is using a security service to protect itself", RejectReason.BOT_BLOCK),
    ("There was a problem providing the content you requested", RejectReason.BOT_BLOCK),
    ("Wikipedia does not have an article with this exact name", RejectReason.NOT_FOUND),
    ("The page you were looking for has been moved or no longer exists", RejectReason.NOT_FOUND),
    ("Performing security verification", RejectReason.BOT_BLOCK),
    ("Please confirm you are a human by completing the captcha", RejectReason.BOT_BLOCK),
)

# The list of pictures below a page. The alt text comes from the page, so its
# length is limited like everything else that does.
_PICTURES_LEAD = "Pictures on this page that are not in the text above:"
_MAX_LISTED_PICTURES = 20
_MAX_PICTURE_NAME_CHARS = 100

# Trailing junk to strip from a URL argument: HTML entities (named or
# numeric) and stray quotes/angle brackets, but never legitimate URL punctuation
# such as the parentheses in Wikipedia article URLs.
_URL_TRAILING_JUNK_RE = re.compile(r"""(?:&[a-zA-Z][a-zA-Z0-9]*;|&\#[0-9]+;|["'<>])+$""")


class FetchWebpageArgs(BaseModel):
    """Arguments for the fetch_webpage tool.

    Args:
        url: The full URL of the page to fetch and read.
        max_chars: Maximum characters of extracted content to return, between
            500 and 50000. Raise it to get more of a truncated page.
    """

    url: HttpUrl = Field(description="The full URL of the page to fetch and read.")
    max_chars: int = Field(
        default=8000,
        ge=500,
        le=MAX_CHARS_CEILING,
        description=(
            "Maximum characters of extracted content to return "
            "(500 to 50000). Raise this to get more of a truncated page."
        ),
    )


class FetchWebpageTool(ExternalTool[FetchWebpageArgs]):
    """Fetch a page through a real browser and return its content as markdown."""

    health_path = "/active"

    max_concurrency = 3
    """Sized for the reference deployment's Browserless, which was configured
    CONCURRENT=5, QUEUED=5 when this value was set: 10 requests were accepted and
    the rest refused with HTTP 429. A research round issuing 9 workers times 3
    parallel fetches demands 27 slots at once; the 2026-08-26 run took 14 such
    rejections. 3 left headroom for Open WebUI, which shared that instance. This
    value is reasoned from that Browserless configuration, not measured against
    it like web_search's.
    """

    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        """Resolve Browserless connection config from arguments or the environment.

        Args:
            base_url: Explicit base URL; falls back to ``BROWSERLESS_URL``.
            token: Explicit auth token; falls back to ``BROWSERLESS_TOKEN``.
        """
        super().__init__(
            base_url=base_url or os.environ.get("BROWSERLESS_URL"),
            token=token or os.environ.get("BROWSERLESS_TOKEN"),
        )

    @property
    def metadata(self) -> ToolMetadata:
        """Return tool metadata.

        Returns:
            ToolMetadata for the fetch_webpage tool, tagged ``research``.
        """
        return ToolMetadata(
            name="fetch_webpage",
            description=(
                "Fetch a web page through a real browser and return its main "
                "content as markdown, including tables, links, and image "
                "references. If the result is truncated, call again with a "
                "higher max_chars."
            ),
            args_schema=FetchWebpageArgs,
            tags=frozenset({"research"}),
        )

    def _on_call(self, args: FetchWebpageArgs) -> None:
        """Record the page as tried, whatever becomes of the call."""
        record_attempt("page", self._sanitize_url(str(args.url)))

    async def _execute(self, args: FetchWebpageArgs) -> tuple[str, list[Source]]:
        """Render the page via Browserless and extract markdown, or soft-fail.

        A successful read of a page is a citable source, so the returned source
        list carries one :class:`~golem.agent.research.models.Source` for the
        fetched URL. Soft-failure and no-extraction paths read no usable page
        and return an empty source list.

        Args:
            args: Validated fetch arguments.

        Returns:
            A ``(text, sources)`` pair. ``text`` is extracted markdown (possibly
            truncated with a marker, headed by the page's source number when the
            run numbers its sources, and followed by the pictures the extraction
            left out when the run offers ``view_image``), an informational
            no-extraction message, or a soft failure message on a known network or
            HTTP error. ``sources`` holds the read page only on a successful
            extraction.
        """
        # The availability gate guarantees a base URL before _execute runs.
        assert self._base_url is not None
        # Sanitize the URL argument: models occasionally append a trailing HTML
        # entity or stray quote (e.g. "...development.html&quot;").
        target_url = self._sanitize_url(str(args.url))

        # Provenance is decided once, here, before any network call: a URL the
        # model invented is refused without spending a Browserless slot. The same
        # value is reused when minting the Source, because this call mutates the
        # derived set below and a second classify() could then disagree with the
        # one that gated the request.
        origin = classify(target_url)
        if origin is SourceOrigin.MODEL:
            if was_rejected(target_url):
                # No second warning: the log counts distinct URLs attempted, and
                # counting retries too would inflate that metric.
                raise ToolError(PROVENANCE_REPEAT_REJECTION)
            # Recorded before raising, or the first attempt is never remembered
            # and no retry is ever recognized.
            record_rejected(target_url)
            # Warning, not info: attempting to fabricate a citation is not
            # routine, and enforcement drives the sources_model count to zero by
            # construction, so this line is the only remaining measure of how
            # often it is tried. The correlation id rides the module logger's
            # existing contextvar plumbing.
            logger.warning(
                "fetch_webpage: rejected a model-originated URL",
                extra={"url": target_url, "origin": origin.value},
            )
            raise ToolError(PROVENANCE_REJECTION)
        if origin is SourceOrigin.UNKNOWN:
            # Both topologies activate a registry, so this should not happen.
            # Failing open keeps an unwired path visible as noise, not an outage.
            logger.warning(
                "fetch_webpage: no provenance registry active",
                extra={"url": target_url},
            )

        # The query is built by hand rather than passed as ``params``: httpx
        # replaces an existing query string instead of merging into it, which
        # would drop the pre-encoded launch parameter.
        url = f"{self._base_url.rstrip('/')}/content?launch={_LAUNCH}"
        if self._token is not None:
            url = f"{url}&token={urllib.parse.quote(self._token)}"
        try:
            async with httpx.AsyncClient(timeout=CONTENT_TIMEOUT) as client:
                resp = await client.post(url, json={"url": target_url})
        except httpx.TimeoutException:
            self._mark_unavailable(HealthReason.TIMEOUT)
            return f"{self.name} timed out.", []
        except httpx.RequestError:
            self._mark_unavailable(HealthReason.UNREACHABLE)
            return f"{self.name}: service unreachable.", []

        if resp.status_code in (_UNAUTHORIZED, _FORBIDDEN):
            self._mark_unavailable(HealthReason.AUTH)
            return f"{self.name}: authentication failed.", []
        if not resp.is_success:
            self._mark_unavailable(HealthReason.ERROR)
            return f"{self.name}: request failed (HTTP {resp.status_code}).", []

        # Run the parsing off the event loop so it does not block other tasks.
        markdown, title, accepted, references = await asyncio.to_thread(
            self._read, resp.text, target_url
        )
        rejection = self._status_reject_reason(
            resp.headers.get(_PAGE_STATUS_HEADER), len(markdown or "")
        )
        if rejection is None:
            if not markdown:
                return f"Could not extract readable content from {target_url}", []
            rejection = self._reject_reason(markdown, title)
        if rejection is not None:
            reason, detail = rejection
            logger.warning(
                "fetch_webpage: rejected page",
                extra={
                    "url": target_url,
                    "extracted_chars": len(markdown or ""),
                    "reason": reason.value,
                    "signature": detail,
                },
            )
            raise ToolError(_REJECT_MESSAGES[reason])
        assert markdown is not None  # an empty page was returned or refused above
        # Attribute the citation to the page that was actually served. Many sites
        # soft-redirect an unknown path to a section landing page and return 200
        # with genuine content, so three guessed addresses can be one document.
        final_url = accepted or target_url
        if accepted and normalize_url(accepted) != normalize_url(target_url):
            logger.info(
                "fetch_webpage: canonical differs from requested URL",
                extra={"requested": target_url, "canonical": accepted},
            )
        # Derived links are recorded only for a page actually read (a rejected page
        # must not license a later fetch) and resolved against the URL the content
        # actually came from. Pictures first: a page rarely has many, and a list
        # of links must not push them over the limit.
        text_links = extract_links(markdown, final_url)
        picture_urls = [url for image in references.images for url in image.urls]
        record_derived([*picture_urls, *text_links, *references.links])
        ref = source_number(final_url)
        if ref is not None:
            record_opened("page", target_url, final_url)
        source = Source(url=final_url, title=title, origin=origin, ref=ref)
        text = self._truncate(markdown, args.max_chars)
        if ref is not None:
            # Added after the truncation, so it does not use up max_chars.
            text = f"Source S{ref}: {title or 'untitled'}\n{final_url}\n\n{text}"
        if view_image_offered():
            text += self._picture_list(references.images, text_links)
        return text, [source]

    @classmethod
    def _read(
        cls, html: str, requested: str
    ) -> tuple[str | None, str | None, str | None, PageReferences]:
        """Read everything needed from a page's HTML. Runs in a worker thread.

        Args:
            html: The raw HTML returned by Browserless.
            requested: The URL that was fetched.

        Returns:
            The markdown and the title from :meth:`_extract`, the canonical URL
            if it is accepted, and what the HTML links to and shows. The last is
            empty for a page without readable text.
        """
        markdown, title, canonical = cls._extract(html)
        accepted = cls._accept_canonical(canonical, requested)
        references = html_references(html, accepted or requested) if markdown else PageReferences()
        return markdown, title, accepted, references

    @staticmethod
    def _picture_list(images: Sequence[PageImage], text_links: Sequence[str]) -> str:
        """Render the pictures that the extracted text does not contain.

        Args:
            images: The pictures in the page's HTML.
            text_links: Every address in the extracted text.

        Returns:
            The list with a blank line above it, or ``""`` when there is nothing
            to list.
        """
        in_text = {normalize_url(url) for url in text_links}
        lines: list[str] = []
        for image in images:
            if image.minor or any(normalize_url(url) in in_text for url in image.urls):
                continue
            url = image.urls[0]
            parts = urllib.parse.urlsplit(url)
            file_name = urllib.parse.unquote(parts.path.rstrip("/").rpartition("/")[2])
            name = " ".join((image.alt.strip() or file_name or parts.netloc).split())
            lines.append(f"- {name[:_MAX_PICTURE_NAME_CHARS].rstrip()}: {url}")
        if not lines:
            return ""
        return "\n\n" + "\n".join([_PICTURES_LEAD, *lines[:_MAX_LISTED_PICTURES]])

    @staticmethod
    def _accept_canonical(canonical: str | None, requested: str) -> str | None:
        """Return the canonical URL if it is safe to attribute to, else ``None``.

        The canonical is attacker-influenced content from a third-party page, so
        two guards apply: it must be an absolute http(s) URL, and it must be on
        the same host as the requested URL. Without the second, a page could
        relabel its citation onto another domain. Host equality is deliberately
        exact, with no public-suffix parsing, which also means a ``www`` to apex
        canonical is declined; that case is logged at debug so the fallback is
        diagnosable rather than silent.

        Args:
            canonical: The canonical URL the page declared, or ``None``.
            requested: The URL that was fetched.

        Returns:
            The canonical URL when both guards pass, else ``None``.
        """
        if not canonical:
            return None
        try:
            parsed = urllib.parse.urlsplit(canonical)
            requested_host = urllib.parse.urlsplit(requested).hostname
        except ValueError:
            return None
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return None
        if requested_host is None or parsed.hostname.lower() != requested_host.lower():
            logger.debug(
                "fetch_webpage: ignoring cross-host canonical",
                extra={"requested": requested, "canonical": canonical},
            )
            return None
        return canonical

    @staticmethod
    def _sanitize_url(raw: str) -> str:
        """Strip trailing HTML entities and stray quotes/angle brackets from a URL.

        Logs at debug when the URL changed. Leaves legitimate trailing URL
        punctuation (e.g. a Wikipedia ``..._(disambiguation)``) untouched.

        Args:
            raw: The URL string from the (already HttpUrl-validated) argument.

        Returns:
            The sanitized URL, unchanged when there was nothing to strip.
        """
        cleaned = _URL_TRAILING_JUNK_RE.sub("", raw)
        if cleaned != raw:
            logger.debug(
                "fetch_webpage: sanitized url", extra={"raw_url": raw, "clean_url": cleaned}
            )
        return cleaned

    @staticmethod
    def _status_reject_reason(code: str | None, chars: int) -> tuple[RejectReason, str] | None:
        """Return why the target site's status refuses this page, or ``None``.

        Args:
            code: The page status Browserless reported, or ``None``. A value
                that is not a number is ignored.
            chars: How many characters were extracted from the page.

        Returns:
            A ``(reason, signature)`` pair for an error status on a page with
            little text, else ``None``.
        """
        if code is None or not code.strip().isdecimal():
            return None
        status = int(code)
        if status < _FIRST_ERROR_STATUS or chars >= _ERROR_PAGE_MIN_CHARS:
            return None
        gone = status in (_NOT_FOUND, _GONE)
        return RejectReason.NOT_FOUND if gone else RejectReason.BOT_BLOCK, f"status: {status}"

    @staticmethod
    def _reject_reason(markdown: str, title: str | None) -> tuple[RejectReason, str] | None:
        """Return why this page must be refused, or ``None`` to accept it.

        Checks in order: anchored title patterns (the block page names also
        against the first heading), verbatim content markers over the first
        :data:`_SIGNATURE_SCAN_CHARS`, then the length floor. The
        title and marker families do the real work; the floor is a secondary net,
        since a not-found page can be enormous (Wikipedia's sister-project
        boilerplate ran to 13,128 characters).

        Signatures are specific rather than fuzzy on purpose. A false rejection
        destroys a real source; a false acceptance costs the worker one turn of
        reading.

        Args:
            markdown: The extracted markdown (already known non-empty).
            title: The extracted page title, if any.

        Returns:
            A ``(reason, signature)`` pair naming what matched, else ``None``.
        """
        if title:
            for pattern, reason in _TITLE_PATTERNS:
                if pattern.match(title):
                    return reason, f"title: {title}"
        head = markdown[:_SIGNATURE_SCAN_CHARS]
        heading = _FIRST_HEADING_RE.search(head)
        for name in (title, heading.group(1) if heading else None):
            if name and _BLOCK_NAME_RE.match(name):
                return RejectReason.BOT_BLOCK, f"block page: {name}"
        for marker, reason in _CONTENT_MARKERS:
            if marker in head:
                return reason, marker
        if len(markdown) < _MIN_CONTENT_CHARS:
            return RejectReason.NO_CONTENT, f"only {len(markdown)} chars extracted"
        return None

    @staticmethod
    def _extract(html: str) -> tuple[str | None, str | None, str | None]:
        """Extract markdown content, the page title, and the canonical URL.

        Runs in a worker thread (lxml parsing blocks). The title and canonical URL
        are best-effort metadata read from one ``extract_metadata`` call, which
        trafilatura populates from ``<link rel="canonical">`` or ``og:url``;
        neither costs an extra parse. Extraction is skipped when there is no main
        content to read.

        Args:
            html: The raw HTML returned by Browserless.

        Returns:
            A ``(markdown, title, canonical)`` triple. ``markdown`` is ``None``
            when no main content could be extracted; ``title`` and ``canonical``
            are ``None`` when the page declares neither.
        """
        markdown = trafilatura.extract(
            html,
            output_format="markdown",
            include_tables=True,
            include_comments=False,
            include_images=True,
            include_links=True,
        )
        if not markdown:
            return None, None, None
        metadata = trafilatura.extract_metadata(html)
        title = metadata.title if metadata is not None else None
        canonical = metadata.url if metadata is not None else None
        return markdown, title, canonical

    @staticmethod
    def _truncate(markdown: str, max_chars: int) -> str:
        """Return the markdown, truncated with a marker when over the limit.

        Args:
            markdown: The extracted markdown content.
            max_chars: Maximum characters to return before truncating.

        Returns:
            The content unchanged, or its first ``max_chars`` characters
            followed by a marker noting the full length.
        """
        total = len(markdown)
        if total <= max_chars:
            return markdown
        marker = (
            f"\n\n[content truncated; showing {max_chars} of {total} characters. "
            f"Call fetch_webpage again with a higher max_chars (up to "
            f"{MAX_CHARS_CEILING}) to get more.]"
        )
        return markdown[:max_chars] + marker
