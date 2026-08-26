"""External tool: web search over a SearXNG instance."""

import logging
import os

import httpx
from pydantic import BaseModel, Field

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool

logger = logging.getLogger(__name__)

SEARCH_TIMEOUT: float = 15.0  # headroom over SearXNG's multi-engine aggregation
_SNIPPET_MAX_CHARS: int = 200

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403


class WebSearchArgs(BaseModel):
    """Arguments for the web_search tool.

    Args:
        query: The search query. Concise keywords work best.
        num_results: How many results to return, between 1 and 10.
    """

    query: str = Field(description="The search query. Use concise keywords.")
    num_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many results to return (1 to 10).",
    )


class WebSearchTool(ExternalTool[WebSearchArgs]):
    """Search the web via SearXNG and return a numbered list of results."""

    health_path = "/healthz"

    max_concurrency = 3
    """Measured 2026-08-25. SearXNG fans each query out to every enabled engine,
    so this is also the concurrency seen by each upstream engine. DuckDuckGo's
    bot blocker serves a challenge page above 4 concurrent requests from one IP:
    40 sequential and 4-concurrent bursts were clean, 6 concurrent lost 2 of 6,
    8 and 10 concurrent failed completely and escalated to HTTP 403. Set to 3
    rather than 4 because exceeding the threshold costs minutes of blackout while
    staying under costs seconds per round.
    """

    def __init__(self, base_url: str | None = None) -> None:
        """Resolve the SearXNG base URL from the argument or ``SEARXNG_URL``.

        Args:
            base_url: Explicit base URL; falls back to the ``SEARXNG_URL``
                environment variable, then ``None`` (not configured).
        """
        super().__init__(base_url=base_url or os.environ.get("SEARXNG_URL"))

    @property
    def metadata(self) -> ToolMetadata:
        """Return tool metadata.

        Returns:
            ToolMetadata for the web_search tool, tagged ``research``.
        """
        return ToolMetadata(
            name="web_search",
            description=(
                "Search the web via SearXNG. Returns a numbered list of results "
                "with titles, URLs, and snippets. Use fetch_webpage to read a "
                "result in full."
            ),
            args_schema=WebSearchArgs,
            tags=frozenset({"research"}),
        )

    async def _execute(self, args: WebSearchArgs) -> tuple[str, list[Source]]:
        """Query SearXNG and format the results, or return a soft message.

        ``web_search`` is discovery, not a citable read, so it never returns
        sources; the source list is always empty.

        Args:
            args: Validated search arguments.

        Returns:
            A ``(text, [])`` pair: a numbered result list, an informational
            empty-result message, or a soft failure message on a known network
            or HTTP error. The source list is always empty.
        """
        # The availability gate guarantees a base URL before _execute runs.
        assert self._base_url is not None
        url = f"{self._base_url.rstrip('/')}/search"
        params = {"q": args.query, "format": "json"}
        try:
            async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT) as client:
                resp = await client.get(url, params=params)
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

        data = resp.json()
        results = data.get("results", [])[: args.num_results]
        if not results:
            # Distinguish engine dropout (success-shaped emptiness) from a genuine
            # zero-hit query: an empty result set with unresponsive engines is a
            # transient failure, not "no results".
            unresponsive = self._unresponsive_engines(data)
            if unresponsive:
                logger.warning(
                    "web_search: empty results with unresponsive engines",
                    extra={"query": args.query, "unresponsive_engines": unresponsive},
                )
                raise ToolError(
                    "search engines unresponsive; retry later or proceed with fetched sources"
                )
            return f"No results found for: {args.query}", []
        return self._format_results(results), []

    @staticmethod
    def _unresponsive_engines(data: dict[str, object]) -> list[str]:
        """Return the names of engines SearXNG reported as unresponsive.

        SearXNG's ``unresponsive_engines`` entries are ``[engine, reason]`` pairs
        (or bare strings on some versions); this normalizes to a list of names.

        Args:
            data: The decoded SearXNG JSON response.

        Returns:
            The unresponsive engine names, empty when the field is absent or empty.
        """
        raw = data.get("unresponsive_engines") or []
        if not isinstance(raw, list):
            return []
        names: list[str] = []
        for entry in raw:
            if isinstance(entry, list | tuple) and entry:
                names.append(str(entry[0]))
            else:
                names.append(str(entry))
        return names

    def _format_results(self, results: list[dict[str, object]]) -> str:
        """Format raw SearXNG result dicts as a numbered list.

        Args:
            results: The sliced ``results`` list from the SearXNG response.

        Returns:
            A numbered list with title, URL, and a trimmed snippet per entry.
        """
        entries: list[str] = []
        for i, result in enumerate(results, start=1):
            title = str(result.get("title", "")).strip()
            result_url = str(result.get("url", "")).strip()
            snippet = str(result.get("content", "")).strip()
            if len(snippet) > _SNIPPET_MAX_CHARS:
                snippet = snippet[:_SNIPPET_MAX_CHARS].rstrip() + "..."
            entries.append(f"{i}. {title}\n   {result_url}\n   {snippet}")
        return "\n\n".join(entries)
