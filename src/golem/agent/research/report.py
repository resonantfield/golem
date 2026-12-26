"""Checks on the synthesis reply: was a report written, and was it cut off?

A synthesis call's completion cap covers thinking plus the report, so a reply
can come back with no report text at all (thinking used the cap) or with a
report cut mid-sentence. :func:`classify_synthesis_reply` tells the three cases
apart and :func:`trim_truncated_report` tidies a cut report so it ends on a
complete sentence or list item. Both are pure functions; the synthesize node in
:mod:`golem.agent.research.graph` decides what to do with the result.
"""

import re
from enum import StrEnum
from typing import Literal

# How a research run's report came to be, recorded in ``ResearchState`` and on
# the run summary. ``modelless`` is the report compiled from the findings when
# synthesis produced nothing usable.
type ReportOutcome = Literal["complete", "truncated", "modelless"]

# Put above a truncated report, written by code so it is always present and
# never depends on the model noticing its own cutoff.
TRUNCATION_NOTICE = (
    "> **Note:** This report reached its length limit and ends early. "
    "Some findings are missing from it."
)


class SynthesisOutcome(StrEnum):
    """What a synthesis (or citation repair) reply turned out to be."""

    EMPTY = "empty"
    TRUNCATED = "truncated"
    COMPLETE = "complete"


def classify_synthesis_reply(text: str, finish_reason: str | None) -> SynthesisOutcome:
    """Classify a synthesis reply by its text and the backend's finish reason.

    Args:
        text: The reply's answer text, reasoning already removed.
        finish_reason: The backend's finish reason, or ``None`` when it sent
            none.

    Returns:
        ``EMPTY`` when there is no text after stripping, whatever the finish
        reason; ``TRUNCATED`` when there is text and the backend stopped at the
        token cap (``finish_reason == "length"``); ``COMPLETE`` otherwise.
    """
    if not text.strip():
        return SynthesisOutcome.EMPTY
    if finish_reason == "length":
        return SynthesisOutcome.TRUNCATED
    return SynthesisOutcome.COMPLETE


# A sentence end: terminal punctuation, then any closing quotes, brackets or
# emphasis marks directly after it, then any inline ``[n]`` citation markers,
# and then whitespace, the end of the text, or the opening bracket of a marker
# that was itself cut off.
_SENTENCE_END = re.compile(
    r"""[.!?]["'\u201d\u2019\u00bb)\]*_]*(?:[ \t]*\[\d+(?:\s*,\s*\d+)*\])*(?=\s|\Z|\[)"""
)

# A markdown list item line: a bullet or a number, then text.
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\S")

# The start of a line up to a numbered-list marker's digits, e.g. "  12" in
# "  12. item": the period after it is the marker, not a sentence end.
_LIST_NUMBER_PREFIX = re.compile(r"^[ \t]*\d+$")

_NON_SPACE = re.compile(r"\S")

_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}(?:\s|$)")

# Abbreviations whose period does not end a sentence. Deliberately short: a
# miss here only trims one sentence more than necessary.
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "vs", "st", "gen", "sen", "rep", "gov", "col", "lt", "no"}
)


def _word_before(text: str, end: int) -> str:
    """Return the run of letters and digits just before ``end``, or ``""``.

    One newline between the word and ``end`` is skipped.

    Args:
        text: The whole report text.
        end: The offset of the punctuation mark.

    Returns:
        The word, without scanning any text before it.
    """
    if end and text[end - 1] == "\n":
        end -= 1
    start = end
    while start and text[start - 1].isalnum():
        start -= 1
    return text[start:end]


def _is_sentence_end(text: str, match: re.Match[str]) -> bool:
    """Decide whether a punctuation match really ends a sentence.

    Every rule errs toward "no": rejecting a real sentence end only trims one
    sentence more, while accepting a false one leaves the report ending on a
    fragment such as "The U.S.".

    Args:
        text: The whole report text.
        match: A :data:`_SENTENCE_END` match in ``text``.

    Returns:
        Whether the match is a sentence end the report may be cut after.
    """
    following = _NON_SPACE.search(text, match.end())
    if following is not None and following.group().islower():
        # "approx. five" or "e.g. the": the sentence carries on.
        return False
    if text[match.start()] != ".":
        return True
    # Only the text next to the candidate is read: copying everything before it
    # would make the trim quadratic in the report length.
    start = match.start()
    line = text[text.rfind("\n", 0, start) + 1 : start]
    if _LIST_NUMBER_PREFIX.match(line):
        return False
    word = _word_before(text, start)
    if not word:
        return True
    if len(word) == 1 and word.isalpha():
        # An initial: "U.S.", "J. Smith", "e.g.".
        return False
    if word.lower() in _ABBREVIATIONS:
        return False
    # "3." at the very end of a cut text may be "3.5" cut mid-number.
    return not (word.isdigit() and match.end() == len(text) and match.end() - match.start() == 1)


def _last_complete_list_item_end(text: str) -> int | None:
    """Return the offset just past the last newline-terminated list item line.

    A list item needs no sentence punctuation to be complete; the newline after
    it shows the model finished the line.

    Args:
        text: The whole report text.

    Returns:
        The end offset of that line (excluding its newline), or ``None`` when
        the text has no complete list item line.
    """
    end: int | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.endswith("\n") and _LIST_ITEM.match(line):
            end = offset + len(line.rstrip("\r\n"))
        offset += len(line)
    return end


def trim_truncated_report(text: str) -> str:
    """Trim a cut-off report to its last complete sentence or list item.

    Closing quotes, brackets and ``[n]`` citation markers that follow the last
    sentence are kept. A heading left with nothing under it is dropped. Text
    with no sentence end and no complete list item is returned unchanged, since
    there is nothing safe to cut back to.

    Args:
        text: The report text of a reply that stopped at the token cap.

    Returns:
        The trimmed report, or ``text`` unchanged when no cut point exists.
    """
    cut: int | None = None
    for match in _SENTENCE_END.finditer(text):
        if _is_sentence_end(text, match):
            cut = match.end()
    list_end = _last_complete_list_item_end(text)
    if list_end is not None and (cut is None or list_end > cut):
        cut = list_end
    if cut is None:
        return text

    lines = text[:cut].rstrip().split("\n")
    while lines and (not lines[-1].strip() or _HEADING.match(lines[-1])):
        lines.pop()
    trimmed = "\n".join(lines).rstrip()
    # Only headings came before the cut: nothing is gained by cutting.
    return trimmed or text
