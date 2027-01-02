"""Tests for stage 1 of ``docs/spec-research-reports-chat-images.md``.

The report and worker prompt contracts, accepting a worker's valid draft, the
finalize trim, the budget reminder, source numbers on claims and the scholarly
search. Backends and services are faked; no network.
"""

import asyncio
import json
import logging
import re
from collections.abc import Iterator, Mapping
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import ValidationError

from golem import tracing
from golem.agent.prompts import FINALIZE_SYSTEM_PROMPT
from golem.agent.research import citations
from golem.agent.research.graph import _build_modelless_report, synthesize
from golem.agent.research.models import DraftState, Finding, FindingStatus, Source
from golem.agent.research.prompts import assess_messages, synthesize_messages
from golem.agent.research.worker import (
    _NUDGE_TEXT,
    WORKER_SYSTEM_PROMPT,
    _finalize,
    _nudge_for,
    _trim_transcript,
    build_research_worker,
    run_worker,
)
from golem.config import FinalizeSettings, TopologyLimits
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter
from golem.tools import provenance
from golem.tools.calculator import CalculatorTool
from golem.tools.fetch_webpage import FetchWebpageTool
from golem.tools.registry import ToolRegistry
from golem.tools.web_search import WebSearchArgs, WebSearchTool
from tests.tracing.support import MemoryTracing, attrs
from tests.unit.test_finalize_salvage import (
    LONG_CONTENT,
    SUBTASK,
    RecordingAdmission,
    _dl,
    _ok_message,
    _StubWorker,
)
from tests.unit.test_research_graph import _limits, _state
from tests.unit.test_research_worker import _research_config

BROWSERLESS = "http://browserless:3000"
SEARXNG = "http://searxng:8080"

# ---------------------------------------------------------------------------
# 4.1 Report prompt
# ---------------------------------------------------------------------------

_WRITING_RULES = """Write an in-depth report for a curious, intelligent reader who is new to this subject.

You are the editor, not a transcriber. The findings hold several times more than the reader wants. Decide which few ideas answer the question, build the report around them, and leave the rest out. Do not give each finding its own section. Say each thing once. Let the question decide the length: go deep where depth helps the reader understand, and stop when nothing important is missing. The reader should want to finish it in one sitting.

Begin with the heading "## Summary" and answer the question there in two or three sentences. When the question asks what to choose, name your choices. Next, under the heading "## In this report", list the sections in plain text, with one short line each on what the reader will learn there. Give every section a ## heading.

Explain causes and consequences, not only facts, in the order a newcomer needs them. Write mostly in short paragraphs, and start a new one with each new thought. A numbered list suits a series of separate reasons or steps. If the report needs terms a newcomer may not know, explain each one where it first appears and collect them in a short table near the end. If the findings hold similar items the reader would want to look up later, collect them in one short list or table named for what it holds.

Compare the findings before you write. Where two disagree, use the more recent or better sourced one, and mention the disagreement if it matters to the reader. Cite each claim once, with the source that supports it best.

End with what is still unknown about the subject itself. Leave out how the research was done, including pages or files that could not be read. One exception: if the question asks about a specific page, file or picture and it was not opened, say that in the Summary. The lines "Pictures opened" and "Pictures that could not be opened" under a finding are exact. Describe how a picture looks only if it is listed as opened or the user attached it. Write in the language of the question. In English, use American spelling, also where the findings do not.

Plan briefly, then write. Do not draft the report in your reasoning.

Write the report now."""  # noqa: E501 -- the exact wording


def _synthesis_system() -> str:
    return str(synthesize_messages("q", [], [], "")[0].content)


def test_writing_brief_comes_after_the_findings() -> None:
    system, human = (str(m.content) for m in synthesize_messages("q", [], [], ""))
    assert system.endswith("do not fill them from your own knowledge.")
    assert human.endswith(
        "Gaps to surface:\n\n(no gaps flagged)\n\nYour writing brief:\n\n" + _WRITING_RULES
    )
    assert "Aim for about" not in system + human


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Unknown [Gaps]. Also [gaps], [GAPS].", "Unknown. Also,."),
        ("[Gaps] first", " first"),
        (
            "A [3], a [link](https://x.test/), [Gaps](https://x.test/), [gap] and [the gaps].",
            "A [3], a [link](https://x.test/), [Gaps](https://x.test/), [gap] and [the gaps].",
        ),
        ("No marker.\n\n  Spaces  stay.", "No marker.\n\n  Spaces  stay."),
    ],
)
def test_gaps_markers_are_removed(text: str, expected: str) -> None:
    assert citations.strip_gaps_markers(text) == expected


class _ReportAdmission:
    """Answers the synthesis calls from a list."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.messages: list[list[BaseMessage]] = []

    async def chat(
        self, role: str, messages: list[BaseMessage], **kwargs: object
    ) -> tuple[AIMessage, TokenUsage]:
        self.messages.append(messages)
        message = AIMessage(
            content=self.replies.pop(0), response_metadata={"finish_reason": "stop"}
        )
        return message, TokenUsage()


async def test_gaps_markers_are_removed_from_the_report_and_from_a_repair() -> None:
    admission = _ReportAdmission(
        "One [1]. Unknown [Gaps]. Two [9].", "One [1]. Unknown [gaps]. Two."
    )
    finding = _finding("One [S1].", (1, "one"))
    update = await synthesize(
        _state(findings=[finding]),
        admission=admission,  # type: ignore[arg-type]  # structural stand-in
        limits=_limits(),
        emitter=CollectingStatusEmitter(),
    )
    # The repair call sees the cleaned report on top of the same messages.
    first, repair = admission.messages
    assert repair[: len(first)] == first
    assert repair[len(first)].content == "One [1]. Unknown. Two [9]."
    assert update["report"].startswith("One [1]. Unknown. Two.\n\n## Sources")


def test_report_prompt_explains_the_numbers_on_claims() -> None:
    assert (
        "so just cite inline as you write. The findings already carry [n] after the claims "
        "they support. Keep each number with its claim, and do not move a number to a claim "
        "that does not carry it.\n\n"
    ) in _synthesis_system()


def test_report_prompt_asks_for_unknowns_about_the_subject() -> None:
    system = _synthesis_system()
    assert (
        "State in the report what remains unknown about the subject, rather than papering over "
        "it. Do not list pages, outlets or official sites that were not read, unless your writing "
        "brief says otherwise."
    ) in system
    assert "what the reader still cannot know" not in system


# ---------------------------------------------------------------------------
# 4.2 Accept a valid draft
# ---------------------------------------------------------------------------


def _draft_worker(
    draft: str,
    *,
    finish_reason: str = "stop",
    sources: list[Source] | None = None,
) -> _StubWorker:
    """A worker whose loop ended on ``draft``."""
    return _StubWorker(
        {
            "messages": [
                SystemMessage(content="worker prompt"),
                HumanMessage(content="the subtask"),
                AIMessage(content=draft, response_metadata={"finish_reason": finish_reason}),
            ],
            "status_updates": [],
            "correlation_id": "c",
            "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 10},
            "sources": (
                [Source(url="https://example.test/a", title="A", ref=1)]
                if sources is None
                else sources
            ),
        }
    )


async def _run_draft(
    worker: _StubWorker, *, settings: FinalizeSettings | None = None
) -> tuple[Finding, RecordingAdmission]:
    admission = RecordingAdmission([_ok_message(), _ok_message()])
    finding = await run_worker(
        SUBTASK,
        "s1",
        worker=worker,
        admission=admission,  # type: ignore[arg-type]
        deadline=_dl(),
        correlation_id="c",
        finalize_settings=settings,
    )
    return finding, admission


DRAFT_TEXT = ("draft " * 80).strip()
DRAFT = json.dumps({"content": DRAFT_TEXT, "uncovered": []})


@pytest.mark.parametrize("draft", [DRAFT, f"```json\n{DRAFT}\n```"], ids=["strict", "fenced"])
async def test_valid_draft_is_accepted_without_a_finalize_call(
    draft: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        finding, admission = await _run_draft(_draft_worker(draft))
    assert admission.calls == []
    assert finding.content == DRAFT_TEXT
    assert finding.status is FindingStatus.OK
    assert [s.url for s in finding.sources] == ["https://example.test/a"]
    record = next(r for r in caplog.records if r.getMessage() == "draft accepted")
    assert record.__dict__["content_chars"] == len(DRAFT_TEXT)
    assert record.__dict__["parse_path"] == ("fenced" if draft.startswith("`") else "strict")


async def test_accepted_draft_with_gaps_is_partial() -> None:
    draft = json.dumps({"content": DRAFT_TEXT, "uncovered": ["sold prices"]})
    finding, admission = await _run_draft(_draft_worker(draft))
    assert admission.calls == []
    assert finding.status is FindingStatus.PARTIAL
    assert finding.uncovered == ["sold prices"]


@pytest.mark.parametrize(
    ("draft", "finish_reason"),
    [
        (DRAFT_TEXT, "stop"),
        (f"Here it is: {DRAFT} Done.", "stop"),
        (json.dumps({"content": "too short"}), "stop"),
        (json.dumps({"content": DRAFT_TEXT + " as follows:"}), "stop"),
        (DRAFT, "length"),
        ("", "stop"),
    ],
    ids=["prose", "brace", "short", "colon", "truncated", "absent"],
)
async def test_unusable_draft_still_runs_finalize(draft: str, finish_reason: str) -> None:
    finding, admission = await _run_draft(_draft_worker(draft, finish_reason=finish_reason))
    assert len(admission.calls) == 1
    assert finding.content == LONG_CONTENT


async def test_accept_valid_draft_false_restores_the_finalize_call() -> None:
    finding, admission = await _run_draft(
        _draft_worker(DRAFT), settings=FinalizeSettings(accept_valid_draft=False)
    )
    assert len(admission.calls) == 1
    assert finding.content == LONG_CONTENT


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime, shut down after the test."""
    memory = MemoryTracing()
    yield memory
    memory.close()


async def _worker_span(mem: MemoryTracing, worker: _StubWorker) -> Mapping[str, Any]:
    with mem.request():
        await _run_draft(worker)
    return attrs(mem.one("research.worker"))


@pytest.mark.parametrize(
    ("draft", "sources", "path", "skipped"),
    [
        (DRAFT, None, "draft_accepted", False),
        (DRAFT_TEXT, None, "ran", False),
        (DRAFT, [], "no_sources", True),
    ],
)
async def test_worker_span_records_the_finalize_path(
    mem: MemoryTracing, draft: str, sources: list[Source] | None, path: str, skipped: bool
) -> None:
    got = await _worker_span(mem, _draft_worker(draft, sources=sources))
    assert got["golem.worker.finalize.path"] == path
    assert got["golem.worker.finalize.skipped"] is skipped


# ---------------------------------------------------------------------------
# 4.3 Finalize evidence
# ---------------------------------------------------------------------------


def _turn(*results: str, text: str = "", name: str = "t") -> list[BaseMessage]:
    """An assistant turn with one tool call per result, then the results."""
    ids = [f"{name}{i}" for i in range(len(results))]
    calls = [{"name": "fetch_webpage", "args": {}, "id": call_id} for call_id in ids]
    return [
        AIMessage(content=text, tool_calls=calls),
        *[ToolMessage(content=r, tool_call_id=i) for r, i in zip(results, ids, strict=True)],
    ]


SEED = HumanMessage(content="subtask")


def _chars(messages: list[BaseMessage]) -> int:
    return sum(len(str(m.content)) for m in messages)


def _assert_paired(messages: list[BaseMessage]) -> None:
    """Every tool call kept has its result, and every result its call."""
    called = [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    answered = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]
    assert called == answered


def test_trim_seed_is_the_subtask_only() -> None:
    first = _turn("a" * 100, name="old")
    newest = _turn("b" * 20, name="new")
    trimmed = _trim_transcript([SEED, *first, *newest], char_budget=60)
    assert trimmed.messages == [SEED, *newest]
    assert (trimmed.messages_total, trimmed.messages_dropped) == (5, 2)
    assert (trimmed.chars_total, trimmed.chars_dropped) == (127, 100)


def test_trim_never_separates_a_call_from_its_results() -> None:
    old = _turn("a" * 30, "b" * 30, name="old")
    newest = _turn("c" * 30, name="new")
    # Room for the newest turn and one of the older turn's two results.
    trimmed = _trim_transcript([SEED, *old, *newest], char_budget=75)
    assert trimmed.messages == [SEED, *newest]
    _assert_paired(trimmed.messages)


def test_trim_drops_an_oversized_older_turn_whole_and_keeps_the_ones_around_it() -> None:
    small, huge, newest = (
        _turn("a" * 10, name="small"),
        _turn("h" * 500, name="huge"),
        _turn("n" * 10, name="new"),
    )
    trimmed = _trim_transcript([SEED, *small, *huge, *newest], char_budget=60)
    assert trimmed.messages == [SEED, *small, *newest]


def test_trim_under_budget_is_unchanged() -> None:
    transcript = [SEED, *_turn("a", "b"), AIMessage(content="draft")]
    trimmed = _trim_transcript(transcript, char_budget=1000)
    assert trimmed.messages == transcript
    assert (trimmed.messages_dropped, trimmed.chars_dropped) == (0, 0)


@pytest.mark.parametrize("budget", [1000, 40])
def test_trim_drops_an_unanswered_call_without_text(budget: int) -> None:
    answered = _turn("page", name="a")
    pending = AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "p"}])
    trimmed = _trim_transcript([SEED, *answered, pending], char_budget=budget)
    assert trimmed.messages == [SEED, *answered]
    assert trimmed.messages_dropped == 1


def test_trim_keeps_the_text_of_an_unanswered_call() -> None:
    pending = AIMessage(content="I know X.", tool_calls=[{"name": "t", "args": {}, "id": "p"}])
    trimmed = _trim_transcript([SEED, *_turn("page"), pending], char_budget=1000)
    last = trimmed.messages[-1]
    assert isinstance(last, AIMessage)
    assert last.content == "I know X."
    assert last.tool_calls == []
    assert trimmed.messages_dropped == 0


def test_trim_shortens_the_longest_results_of_an_oversized_newest_turn() -> None:
    old = _turn("o" * 50, name="old")
    newest = _turn("s" * 40, "l" * 5000, "m" * 3000, name="new")
    trimmed = _trim_transcript([SEED, *old, *newest], char_budget=1000)
    _assert_paired(trimmed.messages)
    results = [str(m.content) for m in trimmed.messages if isinstance(m, ToolMessage)]
    assert results[0] == "s" * 40  # the short result is untouched
    for result, letter in ((results[1], "l"), (results[2], "m")):
        assert result.startswith(letter * 100)
        assert "shortened to fit" in result
    assert 900 < _chars(trimmed.messages) <= 1000
    assert trimmed.chars_dropped == trimmed.chars_total - _chars(trimmed.messages)
    # The transcript handed in is not modified.
    assert len(str(newest[2].content)) == 5000


async def test_finalize_uses_the_configured_transcript_limit() -> None:
    transcript = [SEED, *_turn("a" * 900, name="old"), *_turn("b" * 900, name="new")]
    assert FinalizeSettings().transcript_max_chars == 48000
    for limit, sent in ((1200, 3), (5000, 5)):
        admission = RecordingAdmission([_ok_message()])
        await _finalize(
            transcript,
            admission=admission,  # type: ignore[arg-type]
            deadline=_dl(),
            settings=FinalizeSettings(transcript_max_chars=limit),
            draft_state=DraftState.ABSENT,
        )
        messages: Any = admission.calls[0]["messages"]
        assert len(messages) == 1 + sent


@pytest.mark.parametrize("value", [0, -1])
def test_transcript_limit_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        FinalizeSettings(transcript_max_chars=value)


def test_finalize_prompt_asks_for_one_paragraph_and_keeps_markers() -> None:
    assert (
        "content is prose: one continuous paragraph in a single JSON string, with no markdown "
        "headings, lists, tables, or line breaks. Keep every [S#] marker with the claim it "
        "follows. List genuinely"
    ) in FINALIZE_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 4.4 Budget reminder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "last_call", "fires"),
    [
        (139_999, 70_000, True),
        (140_000, 70_000, False),
        (11_999, 100, True),  # the floor still applies
        (12_000, 100, False),
        (12_000, 0, False),
    ],
)
def test_reminder_fires_at_twice_the_previous_call(left: int, last_call: int, fires: bool) -> None:
    limits = TopologyLimits(max_llm_calls=50, max_tool_calls=50, max_total_tokens=400_000)
    got = _nudge_for(
        {"llm_calls": 3, "tool_calls": 0, "total_tokens": 400_000 - left},
        limits,
        last_call_tokens=last_call,
    )
    assert got == (_NUDGE_TEXT if fires else None)


class _MeteredAdmission:
    """Scripts worker calls that each report a fixed total token count."""

    def __init__(self, replies: list[AIMessage], tokens: int) -> None:
        self._replies = list(replies)
        self._tokens = tokens
        self.sent: list[list[BaseMessage]] = []

    async def chat(
        self, role: str, messages: list[BaseMessage], **_kwargs: object
    ) -> tuple[AIMessage, TokenUsage]:
        self.sent.append(list(messages))
        return self._replies.pop(0), TokenUsage(total_tokens=self._tokens)


async def test_loop_reminds_when_two_more_calls_would_not_fit() -> None:
    def calls(i: int) -> AIMessage:
        call = {"name": "calculator", "args": {"expression": "1+1"}, "id": f"c{i}"}
        return AIMessage(content="", tool_calls=[call])

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    admission = _MeteredAdmission([calls(1), calls(2), AIMessage(content="done")], tokens=40_000)
    worker = build_research_worker(
        registry,
        admission,  # type: ignore[arg-type]
        _research_config(worker_max_total_tokens=150_000),
    )
    await run_worker(
        SUBTASK,
        "s1",
        worker=worker,
        admission=admission,  # type: ignore[arg-type]
        deadline=_dl(),
        correlation_id="c",
    )
    # 110,000 left before call 2; 70,000 left before call 3, under 2 x 40,000.
    reminded = [_NUDGE_TEXT in str(messages[-1].content) for messages in admission.sent]
    assert reminded == [False, False, True]


# ---------------------------------------------------------------------------
# 4.4 to 4.8 Worker prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "You have these tools:\n- web_search:",
        'Set category to "science" to find scholarly papers by topic, title or author. Take '
        "authors, year and journal from these results rather than from memory.\n- fetch_webpage:",
        "- calculator: evaluate an arithmetic expression. Use it for every sum, percentage, "
        "difference or unit conversion you report.\n",
        "\n\nEach page you read has a source number, such as S3. In your answer, put it in "
        "brackets after every claim that page supports, like [S3], or [S1][S3] for two pages. "
        "Use only numbers of pages you read. Do not write page addresses in the answer.\n\n",
        '\n\n{"content": "<your findings, with [S#] after each claim>", "uncovered": []}\n\n',
        "\n- uncovered: facts the subtask asked for that you tried to find and could not. Name "
        "the missing fact, not the page that failed to load, for example "
        '["sold prices, only asking prices were found"]. If you found the fact elsewhere, there '
        "is no gap. Default to an empty list. Do not invent gaps. A book, "
        "article or page you could not open is not a gap. If a fact is missing because of it, "
        "name the fact.\n\n",
        "for the same document: search for it, or move on.\n\n",
        "beats exhaustive coverage. When you have that, stop, even if a small gap remains. Do "
        "not pad",
        "You may get one reminder when it is nearly spent. Favor concluding over marginal",
        "If search is unavailable, say so in `uncovered` rather than guessing addresses.",
    ],
)
def test_worker_prompt_contract(text: str) -> None:
    assert text in WORKER_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "gone",
    ["You have two tools", "report it in `uncovered`", "List anything you did not cover"],
)
def test_worker_prompt_dropped_wording(gone: str) -> None:
    assert gone not in WORKER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 4.5 Source numbers, worker side
# ---------------------------------------------------------------------------

_BODY = "This page has a long and readable paragraph about one subject. " * 8


def _page(title: str | None, canonical: str | None = None) -> str:
    head = f"<title>{title}</title>" if title else ""
    if canonical:
        head += f'<link rel="canonical" href="{canonical}">'
    return f"<html><head>{head}</head><body><article><p>{_BODY}</p></article></body></html>"


@pytest.fixture
def numbering() -> Iterator[None]:
    """A provenance registry that numbers the pages read."""
    token = provenance.activate([f"https://p.test/{name}" for name in "abc"], number_sources=True)
    yield
    provenance.deactivate(token)


async def _fetch(url: str, **args: object) -> tuple[str, list[Source]]:
    result = await FetchWebpageTool(base_url=BROWSERLESS).run(
        {"url": url, **args}, CollectingStatusEmitter()
    )
    return result.data, result.sources


@respx.mock
async def test_fetch_puts_the_source_number_above_the_page(numbering: None) -> None:
    respx.post(f"{BROWSERLESS}/content").respond(200, text=_page("Page A"))
    text, sources = await _fetch("https://p.test/a", max_chars=500)
    header = "Source S1: Page A\nhttps://p.test/a\n\n"
    assert text.startswith(header + "This page has")
    # The header does not use up the page's own character allowance.
    assert text.removeprefix(header).split("\n\n[content truncated")[0] == _BODY[:500]
    assert sources[0].ref == 1


@respx.mock
async def test_fetch_without_a_title_says_untitled(
    numbering: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FetchWebpageTool, "_extract", staticmethod(lambda _h: (_BODY, None, None)))
    respx.post(f"{BROWSERLESS}/content").respond(200, text="x")
    text, _ = await _fetch("https://p.test/a")
    assert text.startswith("Source S1: untitled\nhttps://p.test/a\n\n")


@respx.mock
async def test_parallel_fetches_get_distinct_numbers_and_a_reread_keeps_its_own(
    numbering: None,
) -> None:
    respx.post(f"{BROWSERLESS}/content").respond(200, text=_page("P"))
    results = await asyncio.gather(*[_fetch(f"https://p.test/{name}") for name in "abc"])
    refs = [sources[0].ref for _, sources in results]
    assert sorted(ref or 0 for ref in refs) == [1, 2, 3]
    again, sources = await _fetch("https://p.test/b/")
    assert sources[0].ref == refs[1]
    assert again.startswith(f"Source S{refs[1]}: ")


@respx.mock
async def test_canonical_url_decides_the_number(numbering: None) -> None:
    respx.post(f"{BROWSERLESS}/content").respond(200, text=_page("P", "https://p.test/main"))
    first, a = await _fetch("https://p.test/a")
    second, b = await _fetch("https://p.test/b")
    assert (a[0].ref, b[0].ref) == (1, 1)
    assert first == second
    assert first.startswith("Source S1: P\nhttps://p.test/main\n\n")


@respx.mock
async def test_failed_and_refused_fetches_get_no_number(numbering: None) -> None:
    route = respx.post(f"{BROWSERLESS}/content")
    route.respond(500)
    failed, _ = await _fetch("https://p.test/a")
    await _fetch("https://invented.test/x")
    route.respond(200, text=_page("404"))
    await _fetch("https://p.test/b")
    route.respond(200, text=_page("P"))
    _, sources = await _fetch("https://p.test/c")
    assert not failed.startswith("Source S")
    assert sources[0].ref == 1


@respx.mock
async def test_quick_output_has_no_source_number() -> None:
    respx.post(f"{BROWSERLESS}/content").respond(200, text=_page("P"))
    token = provenance.activate(["https://p.test/a"])
    try:
        text, sources = await _fetch("https://p.test/a")
    finally:
        provenance.deactivate(token)
    assert text.startswith("This page has")
    assert sources[0].ref is None


@respx.mock
async def test_run_worker_numbers_its_sources(mem: MemoryTracing) -> None:
    respx.post(f"{BROWSERLESS}/content").respond(200, text=_page("P"))
    call = {"name": "fetch_webpage", "args": {"url": "https://p.test/a"}, "id": "c1"}
    content = f"A claim [S1]. Another [S1][S4]. {LONG_CONTENT}"
    admission = RecordingAdmission(
        [
            AIMessage(content="", tool_calls=[call]),
            AIMessage(content=json.dumps({"content": content, "uncovered": []})),
        ]
    )
    registry = ToolRegistry()
    registry.register(FetchWebpageTool(base_url=BROWSERLESS))
    with mem.request():
        finding = await run_worker(
            SUBTASK,
            "s1",
            worker=build_research_worker(
                registry,
                admission,  # type: ignore[arg-type]
                _research_config(),
            ),
            admission=admission,  # type: ignore[arg-type]
            deadline=_dl(),
            correlation_id="c",
            user_urls=["https://p.test/a"],
        )
    assert finding.sources[0].ref == 1
    assert finding.content == content  # as the worker wrote it
    got = attrs(mem.one("research.worker"))
    assert got["golem.finding.refs"] == 3
    assert got["golem.finding.refs_unknown"] == 1


# ---------------------------------------------------------------------------
# 4.5 Source numbers, supervisor side
# ---------------------------------------------------------------------------


def _finding(
    content: str, *refs: tuple[int | None, str], uncovered: list[str] | None = None
) -> Finding:
    return Finding(
        subtask_id="s",
        subtask="the subtask",
        content=content,
        sources=[Source(url=f"https://{name}.test/", ref=ref) for ref, name in refs],
        uncovered=uncovered or [],
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One [S1]. Two [S3].", "One [2]. Two [3]."),
        ("Both [S1][S3].", "Both [2][3]."),
        ("Both [S1, S3].", "Both [2][3]."),
        ("Both [S1; S3].", "Both [2][3]."),
        ("Both [S1,S3].", "Both [2][3]."),
        ("Unknown [S9]. Next.", "Unknown. Next."),
        ("Half known [S1, S9].", "Half known [2]."),
        ("From the page [4], claimed [S1].", "From the page, claimed [2]."),
        ("A [link](https://x.test/) and [1](https://x.test/).",) * 2,
        ("No markers, [SEC] and [S] stay.",) * 2,
    ],
)
def test_worker_numbers_become_report_numbers(text: str, expected: str) -> None:
    earlier = _finding("Earlier.", (1, "zero"))
    finding = _finding(text, (1, "one"), (3, "three"))
    numbered = citations.build_numbered_sources([earlier, finding])
    assert citations.apply_source_numbers(text, finding, numbered) == expected
    assert finding.content == text


def test_two_workers_with_their_own_s1_map_to_different_numbers() -> None:
    first = _finding("First claim [S1].", (1, "one"))
    second = _finding("Second claim [S1], shared [S2].", (1, "two"), (2, "one"))
    numbered = citations.build_numbered_sources([first, second])
    human = str(synthesize_messages("q", [first, second], numbered, "")[1].content)
    assert "First claim [1]." in human
    assert "Second claim [2], shared [1]." in human
    assert "[1] (untitled) - https://one.test/" in human
    assert "[2] (untitled) - https://two.test/" in human


def test_numbers_do_not_change_when_a_later_round_adds_findings() -> None:
    round_one = [
        _finding("One [S1].", (1, "one")),
        Finding(subtask_id="e", subtask="empty", content="", status=FindingStatus.EMPTY),
        _finding("Two [S1].", (1, "two")),
    ]
    round_two = [*round_one, _finding("Three [S2].", (1, "one"), (2, "three"))]
    before = citations.build_numbered_sources(round_one)
    after = citations.build_numbered_sources(round_two)
    assert after[: len(before)] == before
    digest = str(assess_messages("q", round_one, "", max_workers=3)[1].content)
    later = str(assess_messages("q", round_two, "", max_workers=3)[1].content)
    assert "One [1]." in digest and "Two [2]." in digest
    assert later.startswith(digest)
    assert "Three [3]." in later


def test_no_worker_number_reaches_the_supervisor_through_a_gap() -> None:
    finding = _finding("Claim [S1].", (1, "one"), uncovered=["prices, see [S1]", "dates [S7]"])
    numbered = citations.build_numbered_sources([finding])
    texts = [
        str(assess_messages("q", [finding], "", max_workers=3)[1].content),
        str(synthesize_messages("q", [finding], numbered, "")[1].content),
        _build_modelless_report([finding], numbered),
    ]
    for text in texts:
        assert "prices, see [1]; dates" in text
        assert not re.search(r"\[S\d", text)


def test_modelless_report_carries_the_report_numbers() -> None:
    first = _finding("First [S1].", (1, "one"))
    second = _finding("Second [S1]. Copied [7].", (1, "two"))
    report = _build_modelless_report(
        [first, second], citations.build_numbered_sources([first, second])
    )
    assert "First [1]." in report
    assert "Second [2]. Copied." in report
    assert "without inline citations" not in report
    assert "or inline citations" not in report


class _EmptyAdmission:
    """An admission stand-in whose every reply has no text."""

    async def chat(self, *_args: object, **_kwargs: object) -> tuple[AIMessage, TokenUsage]:
        return AIMessage(content=""), TokenUsage()


async def test_modelless_report_counts_the_sources_its_findings_cite(mem: MemoryTracing) -> None:
    finding = _finding("First [S1].", (1, "one"), (2, "uncited"))
    with mem.request(), tracing.span("research.synthesize", kind=tracing.CHAIN):
        result = await synthesize(
            _state(findings=[finding]),
            admission=_EmptyAdmission(),  # type: ignore[arg-type]
            limits=_limits(),
            emitter=CollectingStatusEmitter(),
        )
    assert result["report_outcome"] == "modelless"
    got = attrs(mem.one("research.synthesize"))
    assert (got["golem.citations.numbered"], got["golem.citations.cited"]) == (2, 1)


# ---------------------------------------------------------------------------
# 4.7 Calculator
# ---------------------------------------------------------------------------


def test_calculator_is_offered_to_workers_and_keeps_its_tag() -> None:
    assert CalculatorTool().metadata.tags == {"utility", "research"}


def test_calculator_is_in_both_tool_sets() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    # Workers bind the research-tagged tools, Quick binds every tool.
    for schemas in (registry.to_schemas(tags={"research"}), registry.to_schemas()):
        assert [schema.function["name"] for schema in schemas] == ["calculator"]


# ---------------------------------------------------------------------------
# 4.8 Scholarly search
# ---------------------------------------------------------------------------


async def _search(result: dict[str, object], **args: object) -> tuple[str, httpx.Request]:
    """Run one search answered with ``result``; return the text and the request sent."""
    with respx.mock:
        route = respx.get(f"{SEARXNG}/search").respond(200, json={"results": [result]})
        got = await WebSearchTool(base_url=SEARXNG).run(
            {"query": "lift", **args}, CollectingStatusEmitter()
        )
        return got.data, route.calls.last.request


PLAIN: dict[str, object] = {"title": "T", "url": "https://p.test/t", "content": "Snippet"}


@pytest.mark.parametrize("args", [{}, {"category": "general"}])
async def test_general_search_sends_the_same_request_as_before(args: dict[str, object]) -> None:
    text, request = await _search(PLAIN, **args)
    assert dict(request.url.params) == {"q": "lift", "format": "json"}
    assert text == "1. T\n   https://p.test/t\n   Snippet"


async def test_science_search_asks_for_the_science_category() -> None:
    _, request = await _search(PLAIN, category="science")
    assert dict(request.url.params) == {"q": "lift", "format": "json", "categories": "science"}


def test_search_category_is_described_and_limited() -> None:
    schema = WebSearchArgs.model_json_schema()["properties"]["category"]
    assert schema["description"] == (
        '"science" searches scholarly papers; use "general" for everything else.'
    )
    with pytest.raises(ValidationError):
        WebSearchArgs.model_validate({"query": "q", "category": "news"})


async def test_paper_details_are_shown_under_the_title() -> None:
    paper = {
        **PLAIN,
        "authors": ["A. One", "B. Two", "C. Three", "D. Four"],
        "publishedDate": "2003-11-01T00:00:00",
        "journal": "Physics Education",
        "doi": "10.1088/0031-9120/38/6/001",
        "html_url": "https://p.test/full",
        "pdf_url": "https://p.test/t.pdf",
    }
    token = provenance.activate([])
    try:
        text, _ = await _search(paper, category="science")
        origins = [
            provenance.classify(f"https://p.test/{name}") for name in ("t", "full", "t.pdf")
        ]
    finally:
        provenance.deactivate(token)
    assert text == (
        "1. T\n"
        "   A. One, B. Two, C. Three, et al. | 2003 | Physics Education | "
        "DOI 10.1088/0031-9120/38/6/001\n"
        "   https://p.test/t\n"
        "   Full text: https://p.test/full\n"
        "   Snippet"
    )
    assert origins == [provenance.SourceOrigin.SEARCHED] * 3


@pytest.mark.parametrize(
    ("fields", "line"),
    [
        ({"authors": ["A. One", "B. Two", "C. Three"]}, "   A. One, B. Two, C. Three\n"),
        ({"authors": [], "publishedDate": "2019-01-02", "journal": ""}, "   2019\n"),
        ({"publishedDate": None, "journal": "Nature", "doi": None}, "   Nature\n"),
        ({"authors": None, "publishedDate": "soon", "doi": "10.1/x"}, "   DOI 10.1/x\n"),
        ({"authors": [], "publishedDate": None, "journal": "", "doi": ""}, ""),
        ({"authors": "A. One", "html_url": "", "pdf_url": None}, "   A. One\n"),
        ({"html_url": "https://p.test/t", "pdf_url": "not a url"}, ""),
    ],
)
async def test_missing_paper_details_are_left_out(fields: dict[str, object], line: str) -> None:
    text, _ = await _search({**PLAIN, **fields}, category="science")
    assert text == f"1. T\n{line}   https://p.test/t\n   Snippet"
