"""External tool: web search over a SearXNG instance."""

import asyncio
import logging
import os
import re
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool
from golem.tools.provenance import record_searched

logger = logging.getLogger(__name__)

SEARCH_TIMEOUT: float = 15.0  # headroom over SearXNG's multi-engine aggregation
_SNIPPET_MAX_CHARS: int = 200

# Infobox prose (a Wikipedia lead section) is worth more per character than a
# search snippet, so it gets a larger budget. Kept distinct from
# _SNIPPET_MAX_CHARS so the two can be tuned independently.
_INFOBOX_MAX_CHARS: int = 400

# SearXNG typically returns zero or one infobox. Rendering is capped; recording
# is not, since every infobox URL came from an engine rather than from the model.
_MAX_INFOBOXES: int = 2

# A paper can have hundreds of authors; this many are named, then "et al.".
_MAX_AUTHORS: int = 3

# Sent when every scholarly engine is suspended. A suspension outlasts a run, so
# a retry only repeats the failure.
_SCIENCE_UNAVAILABLE = (
    "Scholarly search is unavailable for now. Do not retry it in this run. "
    'Use category "general" instead.'
)

_LEADING_YEAR = re.compile(r"\d{4}(?!\d)")

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403


class WebSearchArgs(BaseModel):
    """Arguments for the web_search tool.

    Args:
        query: The search query. Concise keywords work best.
        num_results: How many results to return, between 1 and 10.
        category: Which SearXNG engines to ask: the default ones, or the
            scholarly ones.
    """

    query: str = Field(description="The search query. Use concise keywords.")
    num_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many results to return (1 to 10).",
    )
    category: Literal["general", "science"] = Field(
        default="general",
        description='"science" searches scholarly papers; use "general" for everything else.',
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
    staying under costs seconds per round. Science searches ask other engines and
    have their own limit, so they do not count here.
    """

    max_science_concurrency = 1
    """The scholarly engines give out much sooner: in a run of 2026-12-27 SearXNG
    had suspended every one of them after about half a minute, and 40 of 60
    science searches failed.
    """

    def __init__(self, base_url: str | None = None) -> None:
        """Resolve the SearXNG base URL from the argument or ``SEARXNG_URL``.

        Args:
            base_url: Explicit base URL; falls back to the ``SEARXNG_URL``
                environment variable, then ``None`` (not configured).
        """
        super().__init__(base_url=base_url or os.environ.get("SEARXNG_URL"))
        self._science_gate = asyncio.Semaphore(self.max_science_concurrency)

    def _permits(self, args: WebSearchArgs) -> tuple[asyncio.Semaphore, int]:
        """Give science searches their own permits, so waiting ones block no other search.

        Args:
            args: Validated search arguments.

        Returns:
            The semaphore for the search's category and its size.
        """
        if args.category == "science":
            return self._science_gate, self.max_science_concurrency
        return super()._permits(args)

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
        if args.category == "science":
            params["categories"] = "science"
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
        # SearXNG puts an engine's structured answer (the wikipedia article, for
        # one) in a separate top-level array, not in ``results``. Parsing only
        # ``results`` made those URLs unreachable: the engine answered and nothing
        # read the field it answered in.
        infoboxes = self._infoboxes(data)
        results = data.get("results", [])[: args.num_results]
        if not results and not infoboxes:
            # Distinguish engine dropout (success-shaped emptiness) from a genuine
            # zero-hit query: an empty result set with unresponsive engines is a
            # transient failure, not "no results".
            unresponsive = self._unresponsive_engines(data)
            if unresponsive:
                logger.warning(
                    "web_search: empty results with unresponsive engines",
                    extra={"query": args.query, "unresponsive_engines": unresponsive},
                )
                if args.category == "science":
                    raise ToolError(_SCIENCE_UNAVAILABLE)
                raise ToolError(
                    "search engines unresponsive; retry later or proceed with fetched sources"
                )
            return f"No results found for: {args.query}", []
        # Record the result URLs as independently discovered, so a later fetch of
        # one of them classifies as SEARCHED rather than as a model invention.
        # Still no sources: a search hit is discovery, not a citable read, and an
        # infobox is discovery material too.
        record_searched(
            str(result.get("url", "")).strip() for result in results if result.get("url")
        )
        for result in results:
            record_searched(self._full_text_urls(result))
        record_searched(self._infobox_urls(infoboxes))
        return self._render(args.query, infoboxes, results), []

    @staticmethod
    def _infoboxes(data: dict[str, object]) -> list[dict[str, object]]:
        """Return the response's infoboxes, tolerating a missing or odd shape.

        Args:
            data: The decoded SearXNG JSON response.

        Returns:
            The infobox objects, empty when the key is absent or not a list.
        """
        raw = data.get("infoboxes")
        if not isinstance(raw, list):
            return []
        return [box for box in raw if isinstance(box, dict)]

    @staticmethod
    def _infobox_urls(boxes: list[dict[str, object]]) -> list[str]:
        """Return every absolute http(s) URL the infoboxes carry.

        The primary ``id`` plus each ``urls[].url``, across all infoboxes rather
        than only the rendered ones. Some infoboxes carry an official site or a
        Wikidata link alongside the article; those came from the engine, not the
        model, so recording them is consistent with the provenance rule. Anything
        that is not an absolute http(s) URL is skipped rather than raising.

        Args:
            boxes: The response's infoboxes.

        Returns:
            The recordable URLs, in first-appearance order.
        """
        urls: list[str] = []
        for box in boxes:
            candidates: list[object] = [box.get("id")]
            raw = box.get("urls")
            if isinstance(raw, list):
                candidates.extend(entry.get("url") for entry in raw if isinstance(entry, dict))
            for candidate in candidates:
                if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                    urls.append(candidate.strip())
        return urls

    @staticmethod
    def _infobox_primary_url(box: dict[str, object]) -> str:
        """Return the one URL to render for an infobox, preferring ``id``.

        Note the shape: ``id`` holds the primary URL, while the sibling ``url``
        field is null on a wikipedia infobox and is deliberately not read.

        Args:
            box: One infobox object.

        Returns:
            The primary absolute http(s) URL, or ``""`` when there is none.
        """
        for candidate in WebSearchTool._infobox_urls([box]):
            return candidate
        return ""

    @staticmethod
    def _format_infobox(box: dict[str, object]) -> str:
        """Render one infobox, omitting whatever fields it does not carry.

        Note the shape: the title lives in ``infobox``, while the sibling
        ``title`` field is the empty string on a wikipedia infobox.

        Args:
            box: One infobox object.

        Returns:
            The rendered block, or ``""`` when the infobox carries nothing usable.
        """
        title = str(box.get("infobox") or "").strip()
        engine = str(box.get("engine") or "").strip()
        content = str(box.get("content") or "").strip()
        url = WebSearchTool._infobox_primary_url(box)

        lines: list[str] = []
        if title:
            lines.append(f"Reference: {title} ({engine})" if engine else f"Reference: {title}")
        if url:
            lines.append(url)
        if content:
            if len(content) > _INFOBOX_MAX_CHARS:
                content = content[:_INFOBOX_MAX_CHARS].rstrip() + "..."
            lines.append(content)
        return "\n".join(lines)

    def _render(
        self,
        query: str,
        boxes: list[dict[str, object]],
        results: list[dict[str, object]],
    ) -> str:
        """Render infoboxes above the numbered results.

        With no infoboxes the output is the numbered list alone, byte for byte as
        before this existed; the section header only appears when there are two
        sections to separate.

        Args:
            query: The search query, used in the results header.
            boxes: The response's infoboxes.
            results: The sliced result list.

        Returns:
            The text returned to the agent.
        """
        blocks = [
            block
            for block in (self._format_infobox(box) for box in boxes[:_MAX_INFOBOXES])
            if block
        ]
        formatted = self._format_results(results) if results else ""
        if not blocks:
            return formatted
        parts = ["\n\n".join(blocks)]
        if formatted:
            parts.append(f'Results for "{query}":\n{formatted}')
        return "\n\n".join(parts)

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

    @staticmethod
    def _http_url(value: object) -> str:
        """Return ``value`` as a stripped absolute http(s) URL, or ``""``."""
        text = value.strip() if isinstance(value, str) else ""
        return text if text.startswith(("http://", "https://")) else ""

    @staticmethod
    def _full_text_urls(result: dict[str, object]) -> list[str]:
        """Return a result's full-text addresses, the web page and the PDF.

        Args:
            result: One raw SearXNG result.

        Returns:
            The absolute http(s) URLs among ``html_url`` and ``pdf_url``.
        """
        candidates = (WebSearchTool._http_url(result.get(key)) for key in ("html_url", "pdf_url"))
        return [url for url in candidates if url]

    @staticmethod
    def _paper_details(result: dict[str, object]) -> str:
        """Render a result's authors, year, journal and DOI on one line.

        Args:
            result: One raw SearXNG result. Any of the fields can be missing,
                ``None`` or empty.

        Returns:
            The details that are present, or ``""`` when there are none.
        """
        raw = result.get("authors")
        candidates = raw if isinstance(raw, list) else [raw]
        names = [name.strip() for name in candidates if isinstance(name, str) and name.strip()]
        authors = ", ".join(names[:_MAX_AUTHORS])
        if len(names) > _MAX_AUTHORS:
            authors += ", et al."
        # An ISO timestamp in SearXNG's JSON; anything else is not trusted.
        year = _LEADING_YEAR.match(str(result.get("publishedDate") or ""))
        journal = str(result.get("journal") or "").strip()
        doi = str(result.get("doi") or "").strip()
        parts = [authors, year.group() if year else "", journal, f"DOI {doi}" if doi else ""]
        return " | ".join(part for part in parts if part)

    def _format_results(self, results: list[dict[str, object]]) -> str:
        """Format raw SearXNG result dicts as a numbered list.

        Args:
            results: The sliced ``results`` list from the SearXNG response.

        Returns:
            A numbered list with title, URL, and a trimmed snippet per entry,
            plus the publication details and full-text page of a result that
            carries them.
        """
        entries: list[str] = []
        for i, result in enumerate(results, start=1):
            title = str(result.get("title", "")).strip()
            result_url = str(result.get("url", "")).strip()
            snippet = str(result.get("content", "")).strip()
            if len(snippet) > _SNIPPET_MAX_CHARS:
                snippet = snippet[:_SNIPPET_MAX_CHARS].rstrip() + "..."
            lines = [f"{i}. {title}"]
            details = self._paper_details(result)
            if details:
                lines.append(f"   {details}")
            lines.append(f"   {result_url}")
            html_url = self._http_url(result.get("html_url"))
            if html_url and html_url != result_url:
                lines.append(f"   Full text: {html_url}")
            lines.append(f"   {snippet}")
            entries.append("\n".join(lines))
        return "\n\n".join(entries)
