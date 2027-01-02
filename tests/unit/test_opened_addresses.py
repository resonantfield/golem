"""Section 6.5 of the chat images spec: what code records as opened.

The records on a finding, the lines the supervisor sees, and the section and note
code adds to a report. Also the three prompt additions and the longer limit on an
earlier answer.
"""

import io
import json
from collections.abc import Iterator, Mapping
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from PIL import Image

from golem import tracing
from golem.agent.research import prompts
from golem.agent.research.graph import synthesize
from golem.agent.research.models import Finding, FindingStatus, Source
from golem.agent.research.worker import build_research_worker, run_worker, worker_system_prompt
from golem.api import app as app_module
from golem.tools import view_image
from golem.tools.fetch_webpage import FetchWebpageTool
from golem.tools.registry import ToolRegistry
from golem.tools.view_image import ViewImageTool
from tests.tracing.support import MemoryTracing, attrs
from tests.unit.test_report_quality import LONG_CONTENT, SUBTASK, RecordingAdmission, _dl
from tests.unit.test_research_graph import _emitter, _limits, _ScriptedAdmission, _state
from tests.unit.test_research_worker import _research_config

BROWSERLESS = "http://browserless:3000"
SECTION = "\n\n## Pictures Golem looked at\n"


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    memory = MemoryTracing(enabled=True)
    yield memory
    memory.runtime.shutdown()


def _tried(url: str, *, opened: bool = False, final: str | None = None) -> dict[str, Any]:
    return {"url": url, "opened": opened, "final_url": final}


def _finding(
    content: str = "A fact.", *, pages: tuple[Any, ...] = (), pictures: tuple[Any, ...] = ()
) -> Finding:
    return Finding(
        subtask_id="s",
        subtask="the subtask",
        content=content,
        sources=[Source(url="https://src.test/")] if content else [],
        status=FindingStatus.OK if content else FindingStatus.EMPTY,
        pages=pages,  # type: ignore[arg-type]  # validated from plain dicts
        pictures=pictures,  # type: ignore[arg-type]
    )


def _records(finding: Finding, field: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = finding.model_dump()[field]
    return records


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def test_records_survive_a_checkpoint() -> None:
    finding = _finding(
        pages=(_tried("https://a.test/", opened=True, final="https://a.test/b"),),
        pictures=(_tried("https://a.test/p.png"),),
    )
    serde = JsonPlusSerializer()
    restored = serde.loads_typed(serde.dumps_typed(finding))
    assert restored == finding
    assert restored.pages[0].final_url == "https://a.test/b"
    assert not restored.pictures[0].opened


def _picture() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (300, 200), "red").save(out, "PNG")
    return out.getvalue()


def _page(extra: str = "", canonical: str = "") -> str:
    head = f'<link rel="canonical" href="{canonical}">' if canonical else ""
    text = "A long and readable paragraph about one subject. " * 10
    return f"<html><head>{head}</head><body><article><p>{text}</p></article>{extra}</body></html>"


def _calls(*calls: tuple[str, str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {"url": url}, "id": f"c{n}{url}"}
            for n, (name, url) in enumerate(calls)
        ],
    )


async def _run_worker(mem: MemoryTracing, *turns: AIMessage) -> tuple[Finding, Mapping[str, Any]]:
    final = AIMessage(content=json.dumps({"content": LONG_CONTENT, "uncovered": []}))
    admission = RecordingAdmission([*turns, final])
    registry = ToolRegistry()
    registry.register(FetchWebpageTool(base_url=BROWSERLESS))
    registry.register(ViewImageTool())
    worker = build_research_worker(
        registry,
        admission,  # type: ignore[arg-type]  # structural stand-in
        _research_config(),
        worker_vision=True,
    )
    with mem.request():
        finding = await run_worker(
            SUBTASK,
            "s1",
            worker=worker,
            admission=admission,  # type: ignore[arg-type]
            deadline=_dl(),
            correlation_id="c",
            user_urls=[f"https://p.test/{name}" for name in ("a", "blank", "gone", "old.png")],
            view_image=True,
        )
    return finding, attrs(mem.one("research.worker"))


async def test_a_worker_records_what_it_tried(
    mem: MemoryTracing, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(view_image, "_resolve", resolve)
    # respx matches by host name, which the checked transport replaces by an address.
    monkeypatch.setattr(view_image, "_CheckedTransport", httpx.AsyncHTTPTransport)

    def content(request: httpx.Request) -> httpx.Response:
        url = json.loads(request.content)["url"]
        if url.endswith("/a"):
            page = _page('<div><img src="/late.png"></div>', "https://p.test/main")
            return httpx.Response(200, text=page)
        return httpx.Response(200, text="<html><body></body></html>")

    with respx.mock:
        respx.post(f"{BROWSERLESS}/content").mock(side_effect=content)
        respx.get("https://p.test/late.png").respond(200, content=_picture())
        respx.get("https://p.test/old.png").respond(
            302, headers={"location": "https://p.test/new.png"}
        )
        respx.get("https://p.test/new.png").respond(200, content=_picture())
        finding, span = await _run_worker(
            mem,
            _calls(("view_image", "https://p.test/late.png")),  # not listed anywhere yet
            _calls(("view_image", "https://p.test/invented.png")),
            _calls(
                ("fetch_webpage", "https://p.test/a"), ("fetch_webpage", "https://p.test/blank")
            ),
            _calls(("view_image", "https://p.test/late.png"), ("fetch_webpage", "not an address")),
            _calls(("view_image", "https://p.test/old.png")),
        )
    assert _records(finding, "pictures") == [
        _tried("https://p.test/late.png", opened=True, final="https://p.test/late.png"),
        _tried("https://p.test/invented.png"),
        _tried("https://p.test/old.png", opened=True, final="https://p.test/new.png"),
    ]
    assert _records(finding, "pages") == [
        _tried("https://p.test/a", opened=True, final="https://p.test/main"),
        _tried("https://p.test/blank"),
    ]
    assert span["golem.finding.pictures.opened"] == 2
    assert span["golem.finding.pictures.failed"] == 1


async def test_a_page_counts_as_tried_when_the_service_is_down(mem: MemoryTracing) -> None:
    with respx.mock:
        respx.post(f"{BROWSERLESS}/content").respond(500)
        respx.get(f"{BROWSERLESS}/active").respond(500)
        finding, _ = await _run_worker(
            mem,
            _calls(("fetch_webpage", "https://p.test/a")),
            _calls(("fetch_webpage", "https://p.test/gone")),  # stopped at the availability gate
        )
    assert finding.status is FindingStatus.EMPTY
    assert _records(finding, "pages") == [
        _tried("https://p.test/a"),
        _tried("https://p.test/gone"),
    ]


# ---------------------------------------------------------------------------
# What the supervisor and the interim report see
# ---------------------------------------------------------------------------

LINES = (
    "Pictures opened: https://a.test/1.png; https://a.test/2.png\n"
    "Pictures that could not be opened: https://a.test/3.png"
)
SEEN = (
    _tried("https://a.test/1.png", opened=True),
    _tried("https://a.test/3.png"),
    _tried("https://a.test/2.png", opened=True),
)


def _humans(finding: Finding) -> list[str]:
    calls = (
        prompts.assess_messages("q", [finding], "", max_workers=3),
        prompts.synthesize_messages("q", [finding], [], ""),
        prompts.interim_messages("q", [finding]),
    )
    return [str(messages[1].content) for messages in calls]


def test_picture_lines_stand_under_each_finding() -> None:
    for human in _humans(_finding(pictures=SEEN)):
        assert f"A fact.\n{LINES}" in human


def test_a_finding_without_pictures_reads_as_before() -> None:
    for human in _humans(_finding(pages=(_tried("https://a.test/"),))):
        assert "Pictures" not in human.split("Your writing brief")[0]


def test_only_the_line_with_entries_is_added() -> None:
    for human in _humans(_finding(pictures=SEEN[1:2])):
        body = human.split("Your writing brief")[0]
        assert "Pictures that could not be opened: https://a.test/3.png" in body
        assert "Pictures opened" not in body


def test_a_finding_without_content_has_its_lines_under_its_gap() -> None:
    empty = _finding("", pictures=SEEN[1:2])
    human = str(prompts.synthesize_messages("q", [empty], [], "")[1].content)
    assert (
        "Gaps to surface:\n\n- Subtask came back empty: the subtask\n"
        "  Pictures that could not be opened: https://a.test/3.png\n\n"
    ) in human


def test_a_line_names_at_most_ten_addresses() -> None:
    many = tuple(_tried(f"https://a.test/{n}.png", opened=True) for n in range(13))
    for human in _humans(_finding(pictures=many)):
        [line] = [part for part in human.splitlines() if part.startswith("Pictures opened: ")]
        assert line.endswith("https://a.test/9.png; and 3 more")
        assert line.count("https://") == 10


# ---------------------------------------------------------------------------
# What code adds to the report
# ---------------------------------------------------------------------------

REPLY = "The report [1]."
SOURCES = "\n\n## Sources\n[1] https://src.test/"


def _said(text: str, finish: str = "stop") -> AIMessage:
    return AIMessage(content=text, response_metadata={"finish_reason": finish})


async def _report(
    *findings: Finding,
    query: str = "q",
    replies: tuple[AIMessage, ...] = (_said(REPLY),),
    **state: object,
) -> str:
    update = await synthesize(
        _state(**{"findings": list(findings), "messages": [HumanMessage(content=query)], **state}),
        admission=_ScriptedAdmission(list(replies)),  # type: ignore[arg-type]
        limits=_limits(),
        emitter=_emitter(),
    )
    assert update["messages"][0].content == update["report"]
    return str(update["report"])


async def test_no_picture_and_no_named_page_adds_nothing() -> None:
    pages = (_tried("https://a.test/"),)
    assert await _report(_finding(pages=pages)) == REPLY + SOURCES


async def test_the_picture_section_merges_all_workers() -> None:
    first = _finding(pictures=SEEN)
    second = _finding(
        pictures=(
            _tried("https://a.test/3.png/", opened=True),
            _tried("https://a.test/1.png"),
            _tried("https://a.test/4.png"),
            _tried("https://a.test/5.png"),
        )
    )
    assert await _report(first, second) == (
        f"{REPLY}{SOURCES}{SECTION}"
        "- https://a.test/1.png\n- https://a.test/2.png\n- https://a.test/3.png/\n\n"
        "Could not be opened: https://a.test/4.png, https://a.test/5.png"
    )


async def test_the_picture_section_when_nothing_failed_or_nothing_opened() -> None:
    opened = await _report(_finding(pictures=SEEN[:1]))
    assert opened.endswith(f"{SECTION}- https://a.test/1.png")
    failed = await _report(_finding(pictures=SEEN[1:2]))
    assert failed.endswith(f"{SECTION}None.\n\nCould not be opened: https://a.test/3.png")


async def test_the_picture_lists_are_limited() -> None:
    pictures = [_tried(f"https://a.test/{n}.png", opened=n % 2 == 0) for n in range(24)]
    report = await _report(_finding(pictures=tuple(pictures)))
    opened, failed = report.split(SECTION)[1].split("\n\n")
    assert opened.splitlines()[9:] == ["- https://a.test/18.png", "- and 2 more"]
    assert failed.endswith("https://a.test/19.png, and 2 more")


async def test_the_section_comes_before_the_continuation_offer() -> None:
    report = await _report(
        _finding(pictures=SEEN[:1]), stopped_on_limit=True, stop_reason="the time ran out"
    )
    assert f"{SECTION}- https://a.test/1.png\n\n[golem:continue] " in report


def _note(addresses: str) -> str:
    return f"> **Note:** Golem could not open {addresses}, which you named in your question.\n\n"


@pytest.mark.parametrize(
    ("query", "pages", "noted"),
    [
        ("Open a.test/x now", (), "https://a.test/x"),
        ("Open https://a.test", (), "https://a.test"),
        ("Open a.test", (_tried("https://a.test/"),), "https://a.test"),
        ("Open a.test", (), None),
        ("Is Node.js good?", (_tried("https://b.test/", opened=True),), None),
        ("Open a.test/x", (_tried("https://a.test/x", opened=True),), None),
        # Only the scheme, the www. and the slash differ.
        ("Open http://www.a.test/x/", (_tried("https://a.test/x", opened=True),), None),
        ("Open a.test", (_tried("http://www.a.test/", opened=True),), None),
        # Another address led to it, or it led to another address.
        (
            "Open a.test/x",
            (_tried("https://b.test/", opened=True, final="https://a.test/x"),),
            None,
        ),
        (
            "Open a.test/x",
            (_tried("https://a.test/x", opened=True, final="https://b.test/"),),
            None,
        ),
        (
            "Compare a.test/x, a.test/x/ and https://b.test/y.",
            (_tried("https://a.test/x"),),
            "https://b.test/y, https://a.test/x",
        ),
    ],
)
async def test_the_note_on_pages_the_user_named(
    query: str, pages: tuple[Any, ...], noted: str | None
) -> None:
    report = await _report(_finding(pages=pages), query=query)
    assert report == (_note(noted) if noted else "") + REPLY + SOURCES


async def test_a_named_picture_that_was_opened_needs_no_note() -> None:
    picture = _tried("https://a.test/p.png", opened=True)
    assert not (await _report(_finding(pictures=(picture,)), query="a.test/p.png")).startswith(">")


async def test_an_address_in_golems_own_question_is_not_the_users() -> None:
    marker = '*Reply with your answer, or say "go ahead" to let me choose.*'
    messages = [
        HumanMessage(content="Look at a.test/x"),
        AIMessage(content=f"Or at b.test/y?\n\n{marker}"),
        HumanMessage(content="And at c.test/z"),
    ]
    report = await _report(_finding(), messages=messages)
    assert report.startswith(_note("https://a.test/x, https://c.test/z"))


@pytest.mark.parametrize("replies", [(_said(""), _said("")), (_said("A cut. Repor", "length"),)])
async def test_a_modelless_and_a_cut_report_carry_both(replies: tuple[AIMessage, ...]) -> None:
    report = await _report(_finding(pictures=SEEN[1:2]), query="a.test/x", replies=replies)
    assert report.startswith(_note("https://a.test/x"))
    assert f"{SOURCES}{SECTION}None.\n\nCould not be opened: https://a.test/3.png" in report


async def test_what_the_model_writes_does_not_change_what_code_adds() -> None:
    own = f"{_note('https://a.test/x')}Text [1].{SECTION}- https://fake.test/1.png"
    report = await _report(_finding(pictures=SEEN[:1]), query="a.test/x", replies=(_said(own),))
    assert report == (f"{_note('https://a.test/x')}{own}{SOURCES}{SECTION}- https://a.test/1.png")


async def test_the_citation_check_does_not_see_the_addresses() -> None:
    # One reply only: a repair call would find the script empty.
    pictures = (_tried("https://a.test/x[9].png", opened=True),)
    report = await _report(_finding(pictures=pictures), query="https://a.test/y")
    assert report.endswith("- https://a.test/x[9].png")


@pytest.mark.parametrize("modelless", [False, True])
async def test_the_span_counts_named_pages_that_were_not_opened(
    mem: MemoryTracing, modelless: bool
) -> None:
    replies = (_said(""), _said("")) if modelless else (_said(REPLY),)
    with mem.request(), tracing.span("research.synthesize", kind=tracing.CHAIN):
        await _report(_finding(), query="a.test/x and a.test/y", replies=replies)
    assert attrs(mem.one("research.synthesize"))["golem.report.named_unopened"] == 2


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_worker_prompt_asks_to_say_a_picture_was_not_opened() -> None:
    assert (
        "otherwise call them estimates. If you could not open the picture you were asked about, "
        "say so in the first sentence of your answer. Do not describe how it looks from data, "
        "code or other pages. You may describe an older version you did see, if you say how old "
        "it is.\n\nEach page you read"
    ) in worker_system_prompt(view_image=True)


def test_report_prompt_makes_an_exception_for_a_named_page() -> None:
    system, human = (str(m.content) for m in prompts.synthesize_messages("q", [], [], ""))
    assert (
        "including pages or files that could not be read. One exception: if the question asks "
        "about a specific page, file or picture and it was not opened, say that in the Summary. "
        'The lines "Pictures opened" and "Pictures that could not be opened" under a finding are '
        "exact. Describe how a picture looks only if it is listed as opened or the user attached "
        "it. Write in the language of the question."
    ) in human
    assert (
        "Do not list pages, outlets or official sites that were not read, unless your writing "
        "brief says otherwise. If no sources"
    ) in system


def test_interim_prompt_says_first_what_was_not_opened() -> None:
    system = str(prompts.interim_messages("q", [])[0].content)
    assert (
        "say so in one sentence. If the question asks about a specific page, file or picture that "
        "could not be opened, say that first. No headings"
    ) in system


# ---------------------------------------------------------------------------
# The limit on an earlier answer
# ---------------------------------------------------------------------------

LIMIT = 120_000
LINE = "x" * 99 + "\n"


def _answer(length: int, tail: str) -> str:
    """An answer of ``length`` characters that ends with ``tail``."""
    body = (LINE * (length // len(LINE) + 1))[: length - len(tail) - 1]
    return f"{body}\n{tail}"


LIST = "## Sources\n" + "\n".join(f"[{n}] https://s.test/{n}" for n in range(1, 56))


@pytest.mark.parametrize("tail", ["The end.", LIST])
def test_an_answer_up_to_the_limit_is_unchanged(tail: str) -> None:
    text = _answer(LIMIT, tail)
    assert len(text) == LIMIT
    assert app_module._limit_answer(text) == text


def test_a_longer_answer_keeps_its_source_list() -> None:
    text = _answer(LIMIT + 1, f"## Sources\n[1] not the last one\n{LINE}{LIST}")
    limited = app_module._limit_answer(text)
    body, _, sources = limited.rpartition("\n\n## Sources\n")
    assert f"## Sources\n{sources}" == LIST
    assert LIMIT - 200 < len(limited) <= LIMIT
    assert text.startswith(f"{body}\n")  # cut at a line break


def test_a_longer_answer_without_a_list_is_cut_at_the_end() -> None:
    text = _answer(LIMIT + 1, "See the ## Sources of the river")
    assert app_module._limit_answer(text) == text[: text.rfind("\n", 0, LIMIT + 1)]


def test_a_list_over_the_limit_is_cut_at_the_end() -> None:
    text = "Body.\n\n## Sources\n" + LINE * 1_300
    limited = app_module._limit_answer(text)
    assert limited == text[: text.rfind("\n", 0, LIMIT + 1)]
