"""Inline-citation machinery for the research synthesis step.

Synthesis grounds the report in a fixed, numbered source set: the deduped union
of every finding's sources, numbered by first appearance. That numbered set is
the only citable set; the model is instructed to cite inline as ``[n]`` drawn
only from it. The functions here are pure and deterministic, kept out of the
graph so they can be unit-tested in isolation:

- :func:`build_numbered_sources` builds the numbered set from the findings.
- :func:`cited_numbers` / :func:`find_invalid_citations` read the ``[n]`` markers
  back out of a report and check them against the set (the integrity guard).
- :func:`apply_source_numbers` turns the ``[S#]`` numbers a worker put on its
  claims into the numbers of that set; :func:`count_source_refs` counts them.
- :func:`split_used_referenced` splits the set into the sources the report
  actually cited (used) and the rest it gathered but did not cite (referenced).
  Only the cited half is rendered (the whole set when nothing was cited); the
  rest is dropped.
- :func:`strip_invalid_citations` removes any dangling marker the model still
  emitted after the one allowed repair, so the report never ships a citation that
  points nowhere.
- :func:`strip_bare_citations` removes every marker from a text that has no
  numbered source list, leaving links whose text is a number alone.
- :func:`strip_gaps_markers` removes ``[Gaps]``, the gaps list cited as if it were
  a source.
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

# The gaps list cited like a source, with one optional leading space. A link with
# that text is not a marker.
_GAPS_RE = re.compile(r" ?\[gaps\](?!\()", re.IGNORECASE)

# A worker's source marker with one optional leading space. Group 1 is a clean
# one, ``[S3]`` or a list such as ``[S1, S3]``. Group 2 is any other bracket of at
# most 200 characters on one line that starts like one, such as
# ``[S20/S8-cited]``; the text of a link is not a marker.
_SOURCE_REF_RE = re.compile(
    r" ?\[(?:(S\d+(?:\s*[,;]\s*S\d+)*)\]|(S\d[^\[\]\n]{0,196})\](?!\(https?://))"
)

# One source number inside a marker. ``S8-cited`` and ``S25b`` are not numbers.
_REF_RE = re.compile(r"(?<![^\W_])S(\d+)(?![^\W_]|-)")

# What may stand between the numbers of a marker without counting as dropped text.
_REF_SEPARATORS = re.compile(r"[\s,;/&]+")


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


def _marker_refs(match: re.Match[str]) -> tuple[list[int], bool]:
    """Read one worker marker.

    Args:
        match: A :data:`_SOURCE_REF_RE` match.

    Returns:
        The source numbers inside, ``[S1, S3]`` as ``[1, 3]``, and whether the
        marker holds any other text.
    """
    marker = match.group(1) or match.group(2)
    rest = _REF_SEPARATORS.sub("", _REF_RE.sub("", marker))
    return [int(number) for number in _REF_RE.findall(marker)], bool(rest)


def apply_source_numbers(text: str, finding: Finding, numbered: list[NumberedSource]) -> str:
    """Replace a worker's ``[S#]`` markers with the numbers of the citable set.

    Every worker numbers its own pages from 1, so a marker only means something
    together with its finding. Bare ``[n]`` markers are removed first: they were
    copied from page text and would look like real citations.

    Args:
        text: The finding's content or one of its other texts.
        finding: The finding the text belongs to, whose sources the markers
            refer to. It is not modified.
        numbered: The numbered source set.

    Returns:
        The text with ``[S1, S3]`` written as, for example, ``[4][7]``. A number
        the finding does not have is dropped, and so is any other text in the
        marker. A marker left empty by that is removed together with one leading
        space.
    """
    by_url = {normalize_url(str(ns.source.url)): ns.number for ns in numbered}
    by_ref = {
        source.ref: by_url.get(normalize_url(str(source.url)))
        for source in finding.sources
        if source.ref is not None
    }

    def _replace(match: re.Match[str]) -> str:
        numbers = [by_ref.get(ref) for ref in _marker_refs(match)[0]]
        cited = "".join(f"[{number}]" for number in numbers if number is not None)
        if not cited:
            return ""
        return f" {cited}" if match.group().startswith(" ") else cited

    return _SOURCE_REF_RE.sub(_replace, strip_bare_citations(text))


def count_source_refs(finding: Finding) -> tuple[int, int]:
    """Count the source numbers a worker put on its claims.

    Args:
        finding: The finding to read.

    Returns:
        A ``(total, unknown)`` pair: every number in the content's markers,
        repeats included, and the markers from which something was dropped, a
        number that matches none of its sources or any other text.
    """
    known = {source.ref for source in finding.sources}
    total = unknown = 0
    for match in _SOURCE_REF_RE.finditer(finding.content):
        refs, other_text = _marker_refs(match)
        total += len(refs)
        unknown += other_text or any(ref not in known for ref in refs)
    return total, unknown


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


def strip_gaps_markers(report: str) -> str:
    """Remove every ``[Gaps]`` marker, in any letter case.

    The model sometimes cites the gaps list of its prompt as if it were a source.

    Args:
        report: The report text to clean.

    Returns:
        The report without those markers, each removed together with one optional
        leading space.
    """
    return _GAPS_RE.sub("", report)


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
    last marker); the modelless fallback passes everything it gathered.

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
