"""External tool: fetch and extract a web page via Browserless + trafilatura."""

import asyncio
import os

import httpx
import trafilatura
from pydantic import BaseModel, Field, HttpUrl

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolMetadata
from golem.tools.external import ExternalTool

CONTENT_TIMEOUT: float = 30.0  # below Browserless's 60s session timeout, a deliberate latency cap
MAX_CHARS_CEILING: int = 50_000

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403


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
        url = f"{self._base_url.rstrip('/')}/content"
        params = {"token": self._token} if self._token is not None else None
        try:
            async with httpx.AsyncClient(timeout=CONTENT_TIMEOUT) as client:
                resp = await client.post(url, params=params, json={"url": str(args.url)})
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
            return f"Could not extract readable content from {args.url}", []
        source = Source(url=args.url, title=title)
        return self._truncate(markdown, args.max_chars), [source]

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
