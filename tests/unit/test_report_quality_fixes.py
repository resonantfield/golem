"""Tests for section 4.11 of ``docs/spec-research-reports-chat-images.md``.

Block pages, odd source markers, the context reminder and the scholarly search
limit. Backends and services are faked; no network.
"""

import asyncio
from collections.abc import Iterator

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, BaseMessage

from golem.agent.research import citations
from golem.agent.research.worker import (
    _NUDGE_TEXT,
    WORKER_SYSTEM_PROMPT,
    _nudge_for,
    build_research_worker,
    run_worker,
)
from golem.api.app import create_app
from golem.config import TopologyLimits
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter
from golem.tools import provenance
from golem.tools.base import ToolResult
from golem.tools.calculator import CalculatorTool
from golem.tools.fetch_webpage import _REJECT_MESSAGES, FetchWebpageTool, RejectReason
from golem.tools.registry import ToolRegistry
from golem.tools.web_search import WebSearchTool
from tests.tracing.test_trace_tree import _config
from tests.unit.test_finalize_salvage import SUBTASK, _dl
from tests.unit.test_report_quality import BROWSERLESS, PLAIN, SEARXNG, _finding
from tests.unit.test_research_worker import _research_config

BLOCKED = _REJECT_MESSAGES[RejectReason.BOT_BLOCK]
NOT_FOUND = _REJECT_MESSAGES[RejectReason.NOT_FOUND]

# ---------------------------------------------------------------------------
# Block pages are not sources
# ---------------------------------------------------------------------------

SENTENCE = "This page has a long and readable paragraph about one subject. "
SHORT = SENTENCE * 8  # over the 200-character floor, under 1,500
LONG = SENTENCE * 40


@pytest.fixture(autouse=True)
def _numbering() -> Iterator[None]:
    token = provenance.activate([f"https://p.test/{name}" for name in "abc"], number_sources=True)
    yield
    provenance.deactivate(token)


async def _fetch(
    body: str,
    *,
    title: str = "A page",
    heading: str = "",
    code: str | None = None,
    path: str = "a",
) -> ToolResult:
    """Fetch one page whose site answered ``code``."""
    top = f"<h1>{heading}</h1>" if heading else ""
    html = (
        f"<html><head><title>{title}</title></head>"
        f"<body><article>{top}<p>{body}</p></article></body></html>"
    )
    headers = {} if code is None else {"X-Response-Code": code}
    with respx.mock:
        respx.post(f"{BROWSERLESS}/content").respond(200, text=html, headers=headers)
        return await FetchWebpageTool(base_url=BROWSERLESS).run(
            {"url": f"https://p.test/{path}"}, CollectingStatusEmitter()
        )


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("400", BLOCKED),
        ("403", BLOCKED),
        ("503", BLOCKED),
        ("404", NOT_FOUND),
        ("410", NOT_FOUND),
    ],
)
async def test_short_page_with_an_error_status_is_refused(code: str, message: str) -> None:
    result = await _fetch(SHORT, code=code)
    assert (result.success, result.error, result.sources) == (False, message, [])
    # It took no source number: the next page read is the first.
    assert (await _fetch(SHORT, path="b")).sources[0].ref == 1


@pytest.mark.parametrize("code", ["403", "404"])
async def test_empty_page_with_an_error_status_is_refused(code: str) -> None:
    result = await _fetch("", title="", code=code)
    assert not result.success
    assert result.error == (NOT_FOUND if code == "404" else BLOCKED)


async def test_long_page_with_an_error_status_is_kept() -> None:
    result = await _fetch(LONG, code="403")
    assert result.success
    assert result.sources[0].ref == 1


@pytest.mark.parametrize("code", [None, "", "none", "200", "304", "399"])
async def test_other_or_unreadable_status_changes_nothing(code: str | None) -> None:
    result = await _fetch(SHORT, code=code)
    assert result.success
    assert len(result.sources) == 1


BLOCK_TITLES = [
    "Are you a robot?",
    "Making sure you're not a bot!",
    "Client Challenge",
    "Service Unavailable",
    "403 ERROR",
]


@pytest.mark.parametrize("name", BLOCK_TITLES)
@pytest.mark.parametrize("place", ["title", "heading"])
async def test_block_page_answering_200_is_refused_by_name(name: str, place: str) -> None:
    result = await _fetch(LONG, **{place: name})
    assert (result.success, result.error, result.sources) == (False, BLOCKED, [])


@pytest.mark.parametrize(
    "text",
    [
        "Performing security verification",
        "Please confirm you are a human by completing the captcha",
    ],
)
async def test_block_page_answering_200_is_refused_by_text(text: str) -> None:
    result = await _fetch(f"{text}. {SHORT}")
    assert (result.success, result.error, result.sources) == (False, BLOCKED, [])


@pytest.mark.parametrize(
    "title", ["Service Unavailable errors explained", "The client challenge of 2026"]
)
async def test_article_about_a_block_page_is_kept(title: str) -> None:
    assert (await _fetch(SHORT, title=title, heading=title)).success


# ---------------------------------------------------------------------------
# Odd source markers
# ---------------------------------------------------------------------------

LONGEST = "[S1" + " x" * 98 + "]"  # 200 characters


@pytest.mark.parametrize(
    ("text", "expected", "refs", "unknown"),
    [
        ("Claim [S1/S3-cited].", "Claim [2].", 1, 1),
        ("Claim [S1/S3].", "Claim [2][3].", 2, 0),
        ("Claim [S1b].", "Claim.", 0, 1),
        ("Claim [S1, computed with calculator].", "Claim [2].", 1, 1),
        ("Claim [S1-S3].", "Claim [3].", 1, 1),
        ("Claim [S8/S9].", "Claim.", 2, 1),
        ("Claim [S1, S9].", "Claim [2].", 2, 1),
        ("Claim [S1; S3], more [S3b].", "Claim [2][3], more.", 2, 1),
        ("Claim [S12].", "Claim.", 1, 1),
        (f"Claim {LONGEST}.", "Claim [2].", 1, 1),
        # Over 200 characters, over two lines, or another kind of bracket.
        (f"Claim {LONGEST[:-1]}x].",) * 2 + (0, 0),
        ("Claim [S1, cited\nS3].",) * 2 + (0, 0),
        # A clean list keeps working across a line break.
        ("Claim [S1,\nS3].", "Claim [2][3].", 2, 0),
        ("Claim [SEC] and [see S1].",) * 2 + (0, 0),
        # The text of a link is not a marker.
        ("The [S24 Ultra review](https://x.test/).",) * 2 + (0, 0),
    ],
)
def test_odd_source_markers(text: str, expected: str, refs: int, unknown: int) -> None:
    assert len(LONGEST) == 200
    earlier = _finding("Earlier.", (1, "zero"))
    finding = _finding(text, (1, "one"), (3, "three"))
    numbered = citations.build_numbered_sources([earlier, finding])
    assert citations.apply_source_numbers(text, finding, numbered) == expected
    assert citations.count_source_refs(finding) == (refs, unknown)


# ---------------------------------------------------------------------------
# Worker prompt and context reminder
# ---------------------------------------------------------------------------


def test_worker_prompt_says_unread_texts_are_not_gaps() -> None:
    assert (
        "Default to an empty list. Do not invent gaps. A book, article or page you could not "
        "open is not a gap. If a fact is missing because of it, name the fact.\n\n"
    ) in WORKER_SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("prompt", "window", "fires"),
    [(75_001, 100_000, True), (75_000, 100_000, False), (90_000, None, False)],
)
def test_reminder_fires_above_three_quarters_of_the_window(
    prompt: int, window: int | None, fires: bool
) -> None:
    got = _nudge_for(
        {"llm_calls": 3, "tool_calls": 0, "total_tokens": 0},
        TopologyLimits(max_llm_calls=50, max_tool_calls=50, max_total_tokens=3_000_000),
        last_prompt_tokens=prompt,
        context_tokens=window,
    )
    assert got == (_NUDGE_TEXT if fires else None)


class _PromptMeter:
    """Scripts worker calls that each report a prompt size."""

    def __init__(self, calls: list[tuple[AIMessage, int]]) -> None:
        self._calls = list(calls)
        self.sent: list[list[BaseMessage]] = []

    async def chat(
        self, role: str, messages: list[BaseMessage], **_kwargs: object
    ) -> tuple[AIMessage, TokenUsage]:
        self.sent.append(list(messages))
        reply, prompt = self._calls.pop(0)
        return reply, TokenUsage(prompt_tokens=prompt, total_tokens=prompt)


async def test_loop_reminds_a_worker_whose_context_fills_up() -> None:
    def call(i: int) -> AIMessage:
        spec = {"name": "calculator", "args": {"expression": "1+1"}, "id": f"c{i}"}
        return AIMessage(content="", tool_calls=[spec])

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    admission = _PromptMeter([(call(1), 700), (call(2), 800), (AIMessage(content="done"), 900)])
    worker = build_research_worker(
        registry,
        admission,  # type: ignore[arg-type]
        _research_config(worker_max_total_tokens=1_000_000),
        worker_context_tokens=1_000,
    )
    await run_worker(
        SUBTASK,
        "s1",
        worker=worker,
        admission=admission,  # type: ignore[arg-type]
        deadline=_dl(),
        correlation_id="c",
    )
    reminded = [_NUDGE_TEXT in str(messages[-1].content) for messages in admission.sent]
    assert reminded == [False, False, True]


async def test_startup_passes_the_smallest_worker_window(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def _record(
        *_args: object, worker_context_tokens: int | None = None, **_kwargs: object
    ) -> object:
        seen.append(worker_context_tokens)
        return object()

    monkeypatch.setattr("golem.api.dependencies.build_research_graph", _record)
    config = _config()
    base = config.backends["wrk"]
    config.backends["sup"] = config.backends["sup"].model_copy(update={"max_context_tokens": 10})
    config.backends["wrk"] = base.model_copy(update={"max_context_tokens": 131_072})
    config.backends["wrk2"] = base.model_copy(update={"max_context_tokens": 65_536})
    config.topologies["research"].role_backends["worker"] = ["wrk", "wrk2"]
    with respx.mock(assert_all_called=False) as mock:
        mock.route().respond(503)
        app = create_app(config)
        async with app.router.lifespan_context(app):
            pass
    assert seen == [65_536]


# ---------------------------------------------------------------------------
# Scholarly search
# ---------------------------------------------------------------------------

SCIENCE_DOWN = (
    "Scholarly search is unavailable for now. Do not retry it in this run. "
    'Use category "general" instead.'
)
SUSPENDED = {"results": [], "unresponsive_engines": [["arxiv", "Suspended: too many requests"]]}


async def _run_search(tool: WebSearchTool, category: str) -> ToolResult:
    return await tool.run({"query": "q", "category": category}, CollectingStatusEmitter())


@respx.mock
async def test_unresponsive_science_engines_name_the_way_out() -> None:
    respx.get(f"{SEARXNG}/search").respond(200, json=SUSPENDED)
    tool = WebSearchTool(base_url=SEARXNG)
    science = await _run_search(tool, "science")
    general = await _run_search(tool, "general")
    assert (science.success, science.error) == (False, SCIENCE_DOWN)
    assert general.error == (
        "search engines unresponsive; retry later or proceed with fetched sources"
    )


@respx.mock
async def test_science_searches_run_one_at_a_time_beside_three_general_ones() -> None:
    now: dict[str, int] = {"science": 0, "general": 0}
    peak = dict(now)
    # Opens once a science search and three general ones are in flight together.
    together = asyncio.Event()

    async def _answer(request: httpx.Request) -> httpx.Response:
        kind = "science" if "categories" in request.url.params else "general"
        now[kind] += 1
        peak[kind] = max(peak[kind], now[kind])
        if now == {"science": 1, "general": 3}:
            together.set()
        await asyncio.wait_for(together.wait(), timeout=5)
        await asyncio.sleep(0)
        now[kind] -= 1
        return httpx.Response(200, json={"results": [PLAIN]})

    respx.get(f"{SEARXNG}/search").mock(side_effect=_answer)
    tool = WebSearchTool(base_url=SEARXNG)
    # The science calls come first: waiting ones must not take general permits.
    kinds = ["science"] * 5 + ["general"] * 6
    results = await asyncio.gather(*[_run_search(tool, kind) for kind in kinds])
    assert all(result.success for result in results)
    assert peak == {"science": 1, "general": 3}


async def test_waiting_too_long_for_the_science_turn_names_its_own_limit() -> None:
    tool = WebSearchTool(base_url=SEARXNG)
    tool.acquire_timeout = 0.01
    await tool._science_gate.acquire()
    result = await _run_search(tool, "science")
    assert result.error is not None
    assert "at capacity (1 concurrent calls)" in result.error
