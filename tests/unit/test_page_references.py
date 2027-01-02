"""Section 6.5 of the chat images spec: addresses on pages and in the user's words.

What a page links and shows, the addresses a user writes without a scheme, and
the list of pictures ``fetch_webpage`` puts below a page.
"""

import time
from collections.abc import Iterator

import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage

from golem import urls
from golem.agent.research.graph import research_user_urls
from golem.agent.research.models import Source
from golem.api.app import react_user_urls
from golem.status import CollectingStatusEmitter
from golem.tools import provenance
from golem.tools.fetch_webpage import FetchWebpageTool

BROWSERLESS = "http://browserless:3000"
PAGE = "https://p.test/dir/page"
LEAD = "Pictures on this page that are not in the text above:"
BODY = "This page has a long and readable paragraph about one subject. " * 8


def _image_urls(html: str, base: str = PAGE) -> list[tuple[str, ...]]:
    return [image.urls for image in urls.html_references(html, base).images]


# ---------------------------------------------------------------------------
# html_references
# ---------------------------------------------------------------------------


def test_links_are_resolved_in_page_order_without_duplicates() -> None:
    html = (
        '<a href="b.txt">b</a><a href="/a?x=1&amp;y=2">a</a><a href="b.txt#part">b again</a>'
        '<a href="https://other.test/">o</a><a href="mailto:x@p.test">m</a>'
        '<a href="javascript:void(0)">j</a><a href="#top">t</a><a href="">e</a><a>none</a>'
        '<a href="http://[broken">x</a>'
    )
    assert urls.html_references(html, PAGE).links == [
        "https://p.test/dir/b.txt",
        "https://p.test/a?x=1&y=2",
        "https://other.test/",
    ]


def test_an_address_is_written_the_way_the_tools_receive_it() -> None:
    assert _image_urls('<img src=" my chart.png ">') == [("https://p.test/dir/my%20chart.png",)]


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ('<base href="https://cdn.test/pics/">', "https://cdn.test/pics/a.png"),
        ('<base href="/pics/">', "https://p.test/pics/a.png"),
        ('<base target="_blank">', "https://p.test/dir/a.png"),
    ],
)
def test_base_href_is_respected(base: str, expected: str) -> None:
    html = f'<head>{base}</head><img src="a.png"><a href="a.png">a</a>'
    assert _image_urls(html) == [(expected,)]
    assert urls.html_references(html, PAGE).links == [expected]


def test_a_lazy_picture_is_known_by_its_real_address_first() -> None:
    html = (
        '<img src="data:image/gif;base64,R0lG" data-src="/real.png">'
        '<img src="/blank.gif" data-lazy-src="/lazy.png">'
    )
    assert _image_urls(html) == [
        ("https://p.test/real.png",),
        ("https://p.test/lazy.png", "https://p.test/blank.gif"),
    ]


@pytest.mark.parametrize(
    ("srcset", "largest"),
    [
        ("/s.png 320w, /l.png 1280w, /m.png 640w", "/l.png"),
        ("/s.png, /l.png 2x", "/l.png"),
        ("/s.png 1x,/l.png 1.5x", "/l.png"),
        ("/w_100,h_50/s.png 100w, /w_900,h_450/l.png 900w", "/w_900,h_450/l.png"),
        ("/only.png", "/only.png"),
    ],
)
def test_the_largest_srcset_entry_is_read(srcset: str, largest: str) -> None:
    assert _image_urls(f'<img srcset="{srcset}">') == [(f"https://p.test{largest}",)]


def test_a_picture_element_is_one_picture() -> None:
    html = (
        '<picture><source srcset="/a.webp 1x, /a2.webp 2x"><img src="/a.jpg" alt="A"></picture>'
        '<picture><source srcset="/alone.webp"></picture><img src="/b.jpg">'
    )
    assert _image_urls(html) == [
        ("https://p.test/a.jpg", "https://p.test/a2.webp"),
        ("https://p.test/alone.webp",),
        ("https://p.test/b.jpg",),
    ]


def test_odd_markup_does_not_raise() -> None:
    html = '<![if x]><img alt src><img src="/a.png"></nav></picture><a href="/b"><img src="/c'
    found = urls.html_references(html, PAGE)
    assert (found.links, found.images[0].urls) == (
        ["https://p.test/b"],
        ("https://p.test/a.png",),
    )


# ---------------------------------------------------------------------------
# extract_user_urls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Open keelingcurve.ucsd.edu, look at it.", ["https://keelingcurve.ucsd.edu"]),
        ("Look at keelingcurve.ucsd.edu.", ["https://keelingcurve.ucsd.edu"]),
        ("See (a.test/x_(y)) and a.test/p?q=1.", ["https://a.test/x_(y)", "https://a.test/p?q=1"]),
        ("On www.a.test:8080/x!", ["https://www.a.test:8080/x"]),
        ("Mail me@a.test or first.last@mail.a.test", []),
        ("https://a.test/go/b.test?u=c.test", ["https://a.test/go/b.test?u=c.test"]),
        ("ftp://files.test/x and ../lib/tool.py", []),
        ("b.test then https://a.test/", ["https://a.test/", "https://b.test"]),
        ("a.test and a.test", ["https://a.test"]),
        ("Version 3.13, e.g. 2.5mm, i.e. U.S. rules", []),
        ("Read report.pdf with Node.js", ["https://report.pdf", "https://Node.js"]),
        # Letters of any script.
        ("Open münchen.de", ["https://münchen.de"]),
        ("Look at MÜNCHEN.de/rathaus/büro?q=ä now", ["https://MÜNCHEN.de/rathaus/büro?q=ä"]),
        ("Look at www.münchen.de.", ["https://www.münchen.de"]),
        (
            "Is (münchen.de:8080/x) or „köln.de“ up?",
            ["https://münchen.de:8080/x", "https://köln.de"],
        ),
        ("info@münchen.de, müller@a.test", []),
        (
            "https://a.test/go/münchen.de and https://münchen.de/x",
            ["https://a.test/go/münchen.de", "https://münchen.de/x"],
        ),
        ("ftp://münchen.de/x and ../büro.de", []),
        ("mu\u0308nchen.de", ["https://mu\u0308nchen.de"]),
        ("Смотри www.пример.рф/путь.", ["https://www.пример.рф/путь"]),
        ("mail.example.рф", ["https://mail.example.рф"]),
        ("例子.中国 and 例子.com", ["https://例子.中国", "https://例子.com"]),
        ("उदाहरण.भारत", ["https://उदाहरण.भारत"]),
        # Written without spaces around it, as in Chinese text.
        ("请打开example.com/a 看看", ["https://example.com/a"]),
        ("请打开example.com看看", ["https://example.com"]),
        ("Ausgabe 3.5, z.B. ä.b und т.д.", []),
    ],
)
def test_user_addresses(text: str, expected: list[str]) -> None:
    assert urls.extract_user_urls(text) == expected


def test_only_the_users_own_words_are_read_for_bare_names() -> None:
    assert research_user_urls(
        "open a.test",
        None,
        previous_question="and b.test/x",
        previous_answer="The report names c.test and https://d.test/y.",
    ) == ["https://a.test", "https://b.test/x", "https://d.test/y"]
    assert research_user_urls("go on", "The report names c.test.") == []


def test_quick_reads_bare_names_too() -> None:
    messages = [HumanMessage(content="open a.test"), AIMessage(content="b.test?")]
    assert react_user_urls(messages) == ["https://a.test"]


@pytest.mark.parametrize("written", ["https://a.test", "https://a.test/"])
def test_a_site_address_matches_with_and_without_its_slash(written: str) -> None:
    # The tools always receive the form with the slash.
    token = provenance.activate([written])
    try:
        assert provenance.classify("https://a.test/") is provenance.SourceOrigin.USER
        assert provenance.classify("https://a.test") is provenance.SourceOrigin.USER
    finally:
        provenance.deactivate(token)


@pytest.mark.parametrize(
    "unit",
    ["a", "a.", "a-", "a@", "a.b/", "ä", "ä.", "ä-", "aä", "字", "字.", "a字", "3字", "\u0308"],
)
def test_a_long_paste_without_spaces_does_not_block_the_server(unit: str) -> None:
    text = unit * (60_000 // len(unit))
    started = time.perf_counter()
    urls.extract_user_urls(text)
    # Quadratic matching took over eight seconds here; linear takes milliseconds.
    assert time.perf_counter() - started < 1.0


# ---------------------------------------------------------------------------
# fetch_webpage: what a page licenses, and the picture list
# ---------------------------------------------------------------------------


@pytest.fixture
def run() -> Iterator[None]:
    """A worker's run that offers ``view_image``."""
    token = provenance.activate([PAGE], number_sources=True, view_image=True)
    yield
    provenance.deactivate(token)


async def _fetch(html: str, **args: object) -> tuple[str, list[Source]]:
    with respx.mock:
        respx.post(f"{BROWSERLESS}/content").respond(200, text=html)
        result = await FetchWebpageTool(base_url=BROWSERLESS).run(
            {"url": PAGE, **args}, CollectingStatusEmitter()
        )
    return result.data, result.sources


def _html(extra: str = "", body: str = BODY) -> str:
    return (
        f"<html><head><title>P</title></head><body><article><p>{body}</p></article>"
        f"{extra}</body></html>"
    )


async def test_a_listing_whose_links_the_text_loses(run: None) -> None:
    rows = "".join(
        f'<a href="co2_{n}.png">co2_{n}.png</a>   2026-12-{n:02}\n' for n in range(1, 31)
    )
    html = f"<html><body><h1>Index of /dir</h1><pre>{rows}</pre></body></html>"
    text, sources = await _fetch(html)
    assert sources, text
    assert "https://p.test/dir/co2_8.png" not in text
    assert provenance.classify("https://p.test/dir/co2_8.png") is provenance.SourceOrigin.DERIVED


async def test_pictures_the_text_loses_are_listed_below_it(run: None) -> None:
    tabs = (
        '<div role="tabpanel" hidden><img src="/two_years.png" alt=" Two\n years "></div>'
        '<div role="tabpanel" hidden><img src="/plots/full%20record.png"></div>'
    )
    text, _ = await _fetch(_html(tabs), max_chars=500)
    page, listed = text.split(f"\n\n{LEAD}\n")
    assert "[content truncated; showing 500 of" in page
    assert listed == (
        "- Two years: https://p.test/two_years.png\n"
        "- full record.png: https://p.test/plots/full%20record.png"
    )
    assert provenance.classify("https://p.test/two_years.png") is provenance.SourceOrigin.DERIVED


@pytest.mark.parametrize(
    "left_out",
    [
        '<nav><div><img src="/x.png"></div></nav>',
        '<header><img src="/x.png"></header>',
        '<footer><img src="/x.png"></footer>',
        '<div><img src="/x.svg?v=2"></div>',
        '<div><img src="data:image/png;base64,AAAA"></div>',
        '<div><img src="/x.png" width="99"></div>',
        '<div><img src="/x.png" height="32px" width="600"></div>',
    ],
)
async def test_unhelpful_pictures_are_not_listed(run: None, left_out: str) -> None:
    text, _ = await _fetch(_html(left_out))
    assert LEAD not in text
    text, _ = await _fetch(_html(left_out + '<div><img src="/y.png" width="100"></div>'))
    assert text.split(f"{LEAD}\n")[1] == "- y.png: https://p.test/y.png"


async def test_a_picture_already_in_the_text_is_not_listed(run: None) -> None:
    inside = f'<html><body><article><p>{BODY}</p><img src="/in.png" alt="In"></article></body>'
    text, _ = await _fetch(inside)
    assert "](https://p.test/in.png)" in text or "](/in.png)" in text, text
    assert LEAD not in text


async def test_the_list_is_short(run: None) -> None:
    many = "".join(f'<div><img src="/{n}.png" alt="{"a" * 150}"></div>' for n in range(30))
    text, _ = await _fetch(_html(many))
    lines = text.split(f"{LEAD}\n")[1].splitlines()
    assert len(lines) == 20
    assert lines[0] == f"- {'a' * 100}: https://p.test/0.png"
    # Every picture may be opened, listed or not.
    assert provenance.classify("https://p.test/29.png") is provenance.SourceOrigin.DERIVED


async def test_no_list_where_view_image_is_not_offered() -> None:
    token = provenance.activate([PAGE], number_sources=True)
    try:
        text, _ = await _fetch(_html('<div><img src="/x.png"></div>'))
        assert LEAD not in text
        assert provenance.classify("https://p.test/x.png") is provenance.SourceOrigin.DERIVED
    finally:
        provenance.deactivate(token)


@pytest.mark.parametrize("body", ["", "Performing security verification " + BODY])
async def test_a_refused_page_records_nothing(run: None, body: str) -> None:
    await _fetch(_html('<a href="/l">l</a><img src="/x.png">', body))
    for path in ("l", "x.png"):
        assert provenance.classify(f"https://p.test/{path}") is provenance.SourceOrigin.MODEL


async def test_pictures_come_before_links_under_the_limit(run: None) -> None:
    assert provenance.MAX_DERIVED_PER_PAGE == 2_000
    links = "".join(f'<a href="/l{n}">l</a>' for n in range(2_000))
    await _fetch(_html(f'{links}<img src="/x.png">'))
    assert provenance.classify("https://p.test/x.png") is provenance.SourceOrigin.DERIVED
    assert provenance.classify("https://p.test/l1998") is provenance.SourceOrigin.DERIVED
    assert provenance.classify("https://p.test/l1999") is provenance.SourceOrigin.MODEL
