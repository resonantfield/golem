"""Inline-citation machinery for the research synthesis step.

Synthesis grounds the report in a fixed, numbered source set: the deduped union
of every finding's sources, numbered by first appearance. That numbered set is
the only citable set; the model is instructed to cite inline as ``[n]`` drawn
only from it. The functions here are pure and deterministic, kept out of the
graph so they can be unit-tested in isolation:

- :func:`build_numbered_sources` builds the numbered set from the findings.
- :func:`cited_numbers` / :func:`find_invalid_citations` read the ``[n]`` markers
  back out of a report and check them against the set (the integrity guard).
- :func:`split_used_referenced` splits the set into the sources the report
  actually cited (used) and the rest it gathered but did not cite (referenced).
  Only the cited half is rendered (the whole set when nothing was cited); the
  rest is dropped.
- :func:`strip_invalid_citations` removes any dangling marker the model still
  emitted after the one allowed repair, so the report never ships a citation that
  points nowhere.
- :func:`strip_bare_citations` removes every marker from a text that has no
  numbered source list, leaving links whose text is a number alone.
- :func:`length_without_citations` measures a report's text without its markers, so
  a repaired report can be compared with the original.
- :func:`render_sources_section` renders the appended sources section.
"""

import re

from pydantic import BaseModel, ConfigDict

from golem.agent.research.models import Finding, Source
from golem.urls import normalize_url

# Matches an inline citation marker like ``[3]``. Only digit runs match, so the
# continuation marker and ordinary bracketed prose are never mistaken for a
# citation.
_CITATION_RE = re.compile(r"\[(\d+)\]")

# Strips a dangling marker together with one optional leading space, so removing
# an invalid ``[5]`` does not leave a double space behind.
_DANGLING_RE = re.compile(r" ?\[(\d+)\]")

# A numbered link, ``[1](`` or ``[[1]](`` (group 1, kept), or a bare marker with
# one optional leading space. The link alternative comes first so it wins.
_LINK_OR_MARKER_RE = re.compile(r"( ?\[(?:\d+|\[\d+\])\]\()| ?\[(?:\d+|\[\d+\])\]")


class NumberedSource(BaseModel):
    """A source paired with its stable citation number for the synthesis step.

    Args:
        number: The 1-based citation number assigned by first appearance.
        source: The deduped source this number refers to.
    """

    model_config = ConfigDict(frozen=True)

    number: int
    source: Source


def build_numbered_sources(findings: list[Finding]) -> list[NumberedSource]:
    """Build the numbered, deduped citable set from the findings' sources.

    Sources are deduped by normalized URL and numbered in order of first
    appearance across the findings (and, within a finding, in source order). The
    first occurrence fixes the number and the displayed title and URL; later
    occurrences are dropped. Comparison is normalized so a trailing slash or a
    tracking parameter cannot mint a second number for one page, while genuinely
    different paths (``/a.htm`` versus ``/a.html``) stay separate.

    Findings with no content are skipped: a finding that backs no claim cites
    nothing, so the pages it happened to read are residue rather than references.
    The test is on ``content``, not on ``status``: EMPTY and ERRORED findings
    carry no content by invariant, so they are excluded by the same test, and a
    contentful finding keeps its sources whatever its label.

    Args:
        findings: The findings accumulated across all research rounds.

    Returns:
        The numbered sources in first-appearance order, numbered from 1.
    """
    seen: dict[str, NumberedSource] = {}
    for finding in findings:
        if not finding.content:
            continue
        for source in finding.sources:
            key = normalize_url(str(source.url))
            if key not in seen:
                seen[key] = NumberedSource(number=len(seen) + 1, source=source)
    return list(seen.values())


def cited_numbers(report: str) -> set[int]:
    """Return the set of citation numbers that appear as ``[n]`` in the report."""
    return {int(match) for match in _CITATION_RE.findall(report)}


def find_invalid_citations(report: str, valid: set[int]) -> set[int]:
    """Return the cited numbers that do not resolve to a number in the set.

    Args:
        report: The synthesized report text.
        valid: The numbers present in the numbered source set.

    Returns:
        The cited numbers that are unresolved or out of range (empty when all
        citations resolve).
    """
    return cited_numbers(report) - valid


def split_used_referenced(
    report: str,
    numbered: list[NumberedSource],
) -> tuple[list[NumberedSource], list[NumberedSource]]:
    """Split the numbered set into used (cited) and referenced (not cited).

    The split is deterministic, read from which numbers actually appear in the
    report text, not from the model.

    Args:
        report: The final report text (after the integrity guard).
        numbered: The numbered source set.

    Returns:
        A ``(used, referenced)`` pair: ``used`` are the sources whose number is
        cited in the report, ``referenced`` are the gathered-but-uncited rest.
        Both preserve the numbered order.
    """
    used_nums = cited_numbers(report)
    used = [ns for ns in numbered if ns.number in used_nums]
    referenced = [ns for ns in numbered if ns.number not in used_nums]
    return used, referenced


def strip_invalid_citations(report: str, valid: set[int]) -> str:
    """Remove dangling ``[n]`` markers whose number is not in the set.

    Valid markers are left untouched. An invalid marker is removed together with
    one optional leading space so no double space remains. This is the last-resort
    cleanup after the single repair retry still left an unresolved citation.

    Args:
        report: The report text to clean.
        valid: The numbers present in the numbered source set.

    Returns:
        The report with every dangling citation marker removed.
    """

    def _replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return match.group(0) if number in valid else ""

    return _DANGLING_RE.sub(_replace, report)


def strip_bare_citations(text: str) -> str:
    """Remove every ``[n]`` marker, but leave numbered links alone.

    For a text with no numbered source list under it, where a bare marker points
    at nothing while ``[1](https://...)`` and ``[[1]](https://...)`` still work.

    Args:
        text: The text to clean.

    Returns:
        The text without bare markers, each removed together with one optional
        leading space.
    """
    return _LINK_OR_MARKER_RE.sub(lambda match: match.group(1) or "", text)


def length_without_citations(report: str) -> int:
    """Return the report's length without citation markers or outer whitespace.

    Args:
        report: The report text.

    Returns:
        The number of characters left once every ``[n]`` marker (each with one
        optional leading space) and the surrounding whitespace are removed.
    """
    return len(_DANGLING_RE.sub("", report).strip())


def _render_entry(numbered_source: NumberedSource) -> str:
    """Render one numbered source as ``[n] Title - url`` (title optional)."""
    title = numbered_source.source.title
    url = str(numbered_source.source.url)
    if title:
        return f"[{numbered_source.number}] {title} - {url}"
    return f"[{numbered_source.number}] {url}"


def render_sources_section(sources: list[NumberedSource]) -> str:
    """Render the appended sources section, or ``""`` when there is nothing to list.

    One flat list under ``## Sources``. The former "Additional sources consulted"
    group is gone: it collected every page any worker fetched whether or not it
    grounded a claim, which made an error page indistinguishable from a real
    reference. Synthesis passes the cited set, or the whole numbered set when no
    citation survived (the model cited none, or the integrity guard stripped the
    last marker); the modelless fallback, which emits no citation markers at all,
    passes everything it gathered.

    Args:
        sources: The numbered sources to list.

    Returns:
        The formatted markdown section, or an empty string when ``sources`` is
        empty.
    """
    if not sources:
        return ""
    entries = "\n".join(_render_entry(ns) for ns in sources)
    return f"## Sources\n{entries}"
