"""Tests for the pure inline-citation machinery.

These cover the deterministic pieces synthesis leans on: the numbered set, the
used/referenced split, the integrity check, and the dangling-marker strip. The
graph wiring (the LLM call and the one repair retry) is exercised in
``test_research_graph.py``.
"""

import pytest

from golem.agent.research import citations
from golem.agent.research.citations import (
    NumberedSource,
    build_numbered_sources,
    cited_numbers,
    find_invalid_citations,
    render_sources_section,
    split_used_referenced,
    strip_invalid_citations,
)
from golem.agent.research.models import Finding, FindingStatus, Source


def _finding(*urls: str, titles: dict[str, str] | None = None) -> Finding:
    titles = titles or {}
    return Finding(
        subtask_id="s",
        subtask="o",
        content="c",
        sources=[Source(url=url, title=titles.get(url)) for url in urls],  # type: ignore[arg-type]
        status=FindingStatus.OK,
    )


# ---------------------------------------------------------------------------
# build_numbered_sources
# ---------------------------------------------------------------------------


def test_numbered_set_dedups_by_url_and_numbers_by_first_appearance() -> None:
    findings = [
        _finding("https://a.test/", "https://b.test/"),
        _finding("https://b.test/", "https://c.test/"),  # b repeats, c is new
    ]
    numbered = build_numbered_sources(findings)

    assert [(ns.number, str(ns.source.url)) for ns in numbered] == [
        (1, "https://a.test/"),
        (2, "https://b.test/"),
        (3, "https://c.test/"),
    ]


def test_numbered_set_first_occurrence_fixes_the_title() -> None:
    findings = [
        _finding("https://a.test/", titles={"https://a.test/": "First Title"}),
        _finding("https://a.test/", titles={"https://a.test/": "Later Title"}),
    ]
    numbered = build_numbered_sources(findings)

    assert len(numbered) == 1
    assert numbered[0].source.title == "First Title"  # first appearance wins


def test_numbered_set_empty_when_no_sources() -> None:
    assert build_numbered_sources([_finding()]) == []


# ---------------------------------------------------------------------------
# cited_numbers / find_invalid_citations
# ---------------------------------------------------------------------------


def test_cited_numbers_reads_markers() -> None:
    assert cited_numbers("a [1] b [3] c [1]") == {1, 3}


def test_cited_numbers_ignores_non_numeric_brackets() -> None:
    assert cited_numbers("see [note] and [golem:continue]") == set()


def test_find_invalid_citations_flags_out_of_range() -> None:
    assert find_invalid_citations("uses [1] and [4]", valid={1, 2, 3}) == {4}
    assert find_invalid_citations("uses [1] and [2]", valid={1, 2, 3}) == set()


# ---------------------------------------------------------------------------
# split_used_referenced
# ---------------------------------------------------------------------------


def test_split_used_referenced_from_report_text() -> None:
    numbered = [
        NumberedSource(number=1, source=Source(url="https://a.test/")),  # type: ignore[arg-type]
        NumberedSource(number=2, source=Source(url="https://b.test/")),  # type: ignore[arg-type]
        NumberedSource(number=3, source=Source(url="https://c.test/")),  # type: ignore[arg-type]
    ]
    used, referenced = split_used_referenced("body cites [1] and [3]", numbered)

    assert [ns.number for ns in used] == [1, 3]
    assert [ns.number for ns in referenced] == [2]


# ---------------------------------------------------------------------------
# strip_invalid_citations
# ---------------------------------------------------------------------------


def test_strip_invalid_citations_removes_dangling_keeps_valid() -> None:
    stripped = strip_invalid_citations("keep [1] drop [9] here", valid={1})
    assert stripped == "keep [1] drop here"  # the leading space of [9] is removed


def test_strip_invalid_citations_noop_when_all_valid() -> None:
    text = "all good [1] and [2]"
    assert strip_invalid_citations(text, valid={1, 2}) == text


# ---------------------------------------------------------------------------
# render_sources_section
# ---------------------------------------------------------------------------


def test_render_sources_section_lists_the_cited_set() -> None:
    cited = [
        NumberedSource(number=1, source=Source(url="https://a.test/", title="A")),  # type: ignore[arg-type]
        NumberedSource(number=3, source=Source(url="https://c.test/")),  # type: ignore[arg-type]
    ]
    section = render_sources_section(cited)

    assert section.startswith("## Sources")
    assert "[1] A - https://a.test/" in section
    assert "[3] https://c.test/" in section


def test_render_sources_section_empty_when_no_sources() -> None:
    assert render_sources_section([]) == ""


def test_render_sources_section_has_no_additional_consulted_group() -> None:
    """The junk drawer is gone: only what the report cited is listed.

    A gathered-but-uncited page backed no claim, and listing it under a heading
    of its own made an error page indistinguishable from a real reference.
    """
    cited = [NumberedSource(number=1, source=Source(url="https://a.test/"))]  # type: ignore[arg-type]
    section = render_sources_section(cited)

    assert "Additional sources consulted" not in section
    assert "Sources cited:" not in section  # no group headings remain at all


# Whether an uncited-but-non-empty numbered set falls back to listing everything
# is decided in ``synthesize``, not here; see test_research_graph.py. This module
# only pins the renderer contract: what it is handed is what it lists.


# ---------------------------------------------------------------------------
# Normalized dedup and content-less findings
# ---------------------------------------------------------------------------


def test_numbered_set_collapses_urls_differing_only_by_noise() -> None:
    """Trailing slash, host case, and tracking params are the same resource."""
    findings = [_finding("https://x.com/a/"), _finding("https://X.com/a?utm_source=y")]
    numbered = build_numbered_sources(findings)

    assert len(numbered) == 1
    # The displayed URL is the original, not the normalized form.
    assert str(numbered[0].source.url) == "https://x.com/a/"


def test_numbered_set_keeps_htm_and_html_separate() -> None:
    """Over-normalization guard: these are different resources, not variants.

    The seven-guess problem is fixed by rejecting 404s, not by merging paths.
    """
    findings = [_finding("https://x.com/a.htm"), _finding("https://x.com/a.html")]
    numbered = build_numbered_sources(findings)

    assert [str(ns.source.url) for ns in numbered] == [
        "https://x.com/a.htm",
        "https://x.com/a.html",
    ]


def test_finding_with_no_content_contributes_no_sources() -> None:
    """A finding that backs no claim contributes residue, not references."""
    contentful = _finding("https://kept.test/")
    empty = Finding(
        subtask_id="s",
        subtask="o",
        content="",
        sources=[Source(url="https://dropped.test/")],  # type: ignore[arg-type]
        status=FindingStatus.ERRORED,
    )
    numbered = build_numbered_sources([contentful, empty])

    assert [str(ns.source.url) for ns in numbered] == ["https://kept.test/"]


def test_contentful_finding_keeps_its_sources_whatever_its_status() -> None:
    """The filter is on content, not status: a PARTIAL finding with content keeps
    its sources. (EMPTY and ERRORED findings carry no content by invariant, so
    they are excluded by the content test, not by their label.)"""
    finding = Finding(
        subtask_id="s",
        subtask="o",
        content="a real answer",
        sources=[Source(url="https://kept.test/")],  # type: ignore[arg-type]
        status=FindingStatus.PARTIAL,
    )
    assert len(build_numbered_sources([finding])) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("In May [3], says the BBC [1][2].", "In May, says the BBC."),
        ("In May [[3]].", "In May."),
        ("See [1](https://a.test/) now.", "See [1](https://a.test/) now."),
        ("See [[1]](https://a.test/) now.", "See [[1]](https://a.test/) now."),
        ("A [3] and [1](https://a.test/) [2]", "A and [1](https://a.test/)"),
        ("As of [2026] (estimate).", "As of (estimate)."),
        ("[BBC](https://a.test/) [golem]", "[BBC](https://a.test/) [golem]"),
    ],
)
def test_strip_bare_citations_leaves_numbered_links_alone(text: str, expected: str) -> None:
    assert citations.strip_bare_citations(text) == expected
