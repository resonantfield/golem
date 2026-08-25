"""External tool: fetch and extract a web page via Browserless + trafilatura."""

import asyncio
import logging
import os
import re

import httpx
import trafilatura
from pydantic import BaseModel, Field, HttpUrl

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool

logger = logging.getLogger(__name__)

CONTENT_TIMEOUT: float = 30.0  # below Browserless's 60s session timeout, a deliberate latency cap
MAX_CHARS_CEILING: int = 50_000

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403

# Below this many extracted chars from a non-empty page, treat the result as an
# anti-bot challenge/interstitial rather than content.
_MIN_CONTENT_CHARS: int = 200

# Verbatim markers of anti-bot challenge/interstitial pages (Cloudflare et al.).
_CHALLENGE_MARKERS: tuple[str, ...] = (
    "Verification successful",
    "Enable JavaScript and cookies to continue",
    "Just a moment...",
    "Checking your browser",
)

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
            truncated with a marker), an informational no-extraction message, or
            a soft failure message on a known network or HTTP error. ``sources``
            holds the read page only on a successful extraction.
        """
        # The availability gate guarantees a base URL before _execute runs.
        assert self._base_url is not None
        # Sanitize the URL argument: models occasionally append a trailing HTML
        # entity or stray quote (e.g. "...development.html&quot;").
        target_url = self._sanitize_url(str(args.url))
        url = f"{self._base_url.rstrip('/')}/content"
        params = {"token": self._token} if self._token is not None else None
        try:
            async with httpx.AsyncClient(timeout=CONTENT_TIMEOUT) as client:
                resp = await client.post(url, params=params, json={"url": target_url})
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

        # Run lxml parsing off the event loop so it does not block other tasks.
        markdown, title = await asyncio.to_thread(self._extract, resp.text)
        if not markdown:
            return f"Could not extract readable content from {target_url}", []
        challenge = self._challenge_reason(markdown)
        if challenge is not None:
            logger.warning(
                "fetch_webpage: anti-bot challenge page",
                extra={"url": target_url, "extracted_chars": len(markdown), "reason": challenge},
            )
            raise ToolError("page is behind an anti-bot challenge; choose another source")
        source = Source(url=target_url, title=title)
        return self._truncate(markdown, args.max_chars), [source]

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
    def _challenge_reason(markdown: str) -> str | None:
        """Return why extracted content looks like a challenge page, or ``None``.

        Flags a verbatim anti-bot marker, or a non-empty page that extracted to
        fewer than :data:`_MIN_CONTENT_CHARS` (interstitials extract to almost
        nothing).

        Args:
            markdown: The extracted markdown (already known non-empty).

        Returns:
            A short reason string when the page is a challenge, else ``None``.
        """
        for marker in _CHALLENGE_MARKERS:
            if marker in markdown:
                return marker
        if len(markdown) < _MIN_CONTENT_CHARS:
            return f"only {len(markdown)} chars extracted"
        return None

    @staticmethod
    def _extract(html: str) -> tuple[str | None, str | None]:
        """Extract markdown content and the page title from raw HTML.

        Runs in a worker thread (lxml parsing blocks). The title is best-effort
        metadata; extraction is skipped when there is no main content to read.

        Args:
            html: The raw HTML returned by Browserless.

        Returns:
            A ``(markdown, title)`` pair. ``markdown`` is ``None`` when no main
            content could be extracted; ``title`` is ``None`` when unavailable.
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
            return None, None
        metadata = trafilatura.extract_metadata(html)
        title = metadata.title if metadata is not None else None
        return markdown, title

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
