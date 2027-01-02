"""Tests for the synthesis reply classification and the truncated-report trim."""

import pytest

from golem.agent.research.report import (
    TRUNCATION_NOTICE,
    SynthesisOutcome,
    classify_synthesis_reply,
    trim_truncated_report,
)

# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "finish_reason", "expected"),
    [
        ("", "stop", SynthesisOutcome.EMPTY),
        ("", "length", SynthesisOutcome.EMPTY),
        ("", None, SynthesisOutcome.EMPTY),
        ("  \n\t ", "stop", SynthesisOutcome.EMPTY),
        ("  \n\t ", "length", SynthesisOutcome.EMPTY),
        ("A report.", "length", SynthesisOutcome.TRUNCATED),
        ("A report.", "stop", SynthesisOutcome.COMPLETE),
        ("A report.", None, SynthesisOutcome.COMPLETE),
        ("A report.", "tool_calls", SynthesisOutcome.COMPLETE),
    ],
)
def test_classify_synthesis_reply(
    text: str, finish_reason: str | None, expected: SynthesisOutcome
) -> None:
    assert classify_synthesis_reply(text, finish_reason) is expected


def test_truncation_notice_is_the_exact_spec_text() -> None:
    assert TRUNCATION_NOTICE == (
        "> **Note:** This report reached its length limit and ends early. "
        "Some findings are missing from it."
    )


# ---------------------------------------------------------------------------
# Trim
# ---------------------------------------------------------------------------


def test_trim_cuts_to_the_last_complete_sentence() -> None:
    text = "First sentence. Second sentence. Third sen"
    assert trim_truncated_report(text) == "First sentence. Second sentence."


def test_trim_keeps_citation_markers_that_follow_the_sentence() -> None:
    text = "Claim one [1]. Claim two. [3][4] Claim thr"
    assert trim_truncated_report(text) == "Claim one [1]. Claim two. [3][4]"


def test_trim_drops_a_citation_marker_that_was_cut() -> None:
    assert trim_truncated_report("Claim one. Claim two. [3][") == "Claim one. Claim two. [3]"


def test_trim_keeps_a_closing_quote_and_bracket() -> None:
    assert trim_truncated_report('He said "it is done." Then the coal') == 'He said "it is done."'
    assert trim_truncated_report("It passed (by one vote.) Then the") == "It passed (by one vote.)"


def test_trim_drops_half_a_list_item_and_keeps_the_complete_ones() -> None:
    text = "Intro sentence.\n\n- Likud: 32 seats\n- Yesh Atid: 24 se"
    assert trim_truncated_report(text) == "Intro sentence.\n\n- Likud: 32 seats"


def test_trim_handles_a_numbered_list() -> None:
    text = "Done here.\n\n1. First item\n2. Second it"
    assert trim_truncated_report(text) == "Done here.\n\n1. First item"


def test_trim_drops_a_dangling_heading() -> None:
    text = "Body sentence.\n\n## What is uncertain?\n\nThe coal"
    assert trim_truncated_report(text) == "Body sentence."


def test_trim_drops_a_dangling_numbered_heading() -> None:
    assert trim_truncated_report("Body.\n\n## 2. Coalition\n\nThe") == "Body."


def test_trim_keeps_text_with_no_sentence_end_unchanged() -> None:
    assert trim_truncated_report("A report with no end") == "A report with no end"


def test_trim_does_not_cut_inside_a_decimal_or_an_initialism() -> None:
    text = "Growth was strong. The U.S. economy grew 3.5 percent while Isr"
    assert trim_truncated_report(text) == "Growth was strong."


def test_trim_does_not_treat_a_cut_decimal_as_a_sentence_end() -> None:
    # "3." at the very end may be "3.5" cut mid-number.
    assert trim_truncated_report("It ended. Growth reached 3.") == "It ended."


def test_trim_leaves_a_complete_text_alone() -> None:
    text = "One sentence. Another one."
    assert trim_truncated_report(text) == text
