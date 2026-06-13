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
- :func:`strip_invalid_citations` removes any dangling marker the model still
  emitted after the one allowed repair, so the report never ships a citation that
  points nowhere.
- :func:`render_sources_section` renders the appended sources section.
"""

import re

from pydantic import BaseModel, ConfigDict

from golem.agent.research.models import Finding, Source

# Matches an inline citation marker like ``[3]``. Only digit runs match, so the
# continuation marker and ordinary bracketed prose are never mistaken for a
# citation.
_CITATION_RE = re.compile(r"\[(\d+)\]")

# Strips a dangling marker together with one optional leading space, so removing
# an invalid ``[5]`` does not leave a double space behind.
_DANGLING_RE = re.compile(r" ?\[(\d+)\]")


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
    """Build the numbered, deduped citable set from all findings' sources.

    Sources are deduped by URL and numbered in order of first appearance across
    the findings (and, within a finding, in source order). The first occurrence
    of a URL fixes both its number and its title; later occurrences are dropped.

    Args:
        findings: The findings accumulated across all research rounds.

    Returns:
        The numbered sources in first-appearance order, numbered from 1.
    """
    seen: dict[str, NumberedSource] = {}
    for finding in findings:
        for source in finding.sources:
            key = str(source.url)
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


def _render_entry(numbered_source: NumberedSource) -> str:
    """Render one numbered source as ``[n] Title - url`` (title optional)."""
    title = numbered_source.source.title
    url = str(numbered_source.source.url)
    if title:
        return f"[{numbered_source.number}] {title} - {url}"
    return f"[{numbered_source.number}] {url}"


def render_sources_section(
    used: list[NumberedSource],
    referenced: list[NumberedSource],
) -> str:
    """Render the appended sources section, or ``""`` when there are no sources.

    The cited sources are listed under "Sources cited" and the gathered-but-uncited
    sources under "Additional sources consulted". A group is omitted when empty.

    Args:
        used: The sources the report cited.
        referenced: The sources gathered but not cited in the body.

    Returns:
        The formatted markdown section, or an empty string when both groups are
        empty (no sources were gathered).
    """
    if not used and not referenced:
        return ""
    parts: list[str] = ["## Sources"]
    if used:
        parts.append("Sources cited:\n" + "\n".join(_render_entry(ns) for ns in used))
    if referenced:
        parts.append(
            "Additional sources consulted:\n" + "\n".join(_render_entry(ns) for ns in referenced)
        )
    return "\n\n".join(parts)
