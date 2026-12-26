"""Tests for the supervisor prompt builders: how findings render by status.

Pure functions over Finding lists; no model and no network.
"""

from langchain_core.messages import BaseMessage

from golem.agent.research.models import Finding, FindingStatus, Source
from golem.agent.research.prompts import assess_messages, synthesize_messages

QUERY = "the research query"


def _finding(subtask: str, status: FindingStatus, content: str = "") -> Finding:
    sources = [Source(url=f"https://ex.test/{subtask}")] if content else []
    return Finding(
        subtask_id=subtask, subtask=subtask, content=content, sources=sources, status=status
    )


def _text(message: BaseMessage) -> str:
    return str(message.content)


def _blocks(human: str) -> tuple[str, str]:
    """Split the synthesize human turn into its Findings and Gaps blocks."""
    _, rest = human.split("Findings:", 1)
    findings_block, rest = rest.split("Numbered sources", 1)
    _, gaps_block = rest.split("Gaps to surface:", 1)
    return findings_block, gaps_block


def test_assess_renders_contentless_findings_with_placeholder() -> None:
    findings = [
        _finding("alpha", FindingStatus.EMPTY),
        _finding("beta", FindingStatus.ERRORED),
    ]
    human = _text(assess_messages(QUERY, findings, "", max_workers=3)[-1])

    assert "Finding 1 [status: empty] for subtask: alpha" in human
    assert "Finding 2 [status: errored] for subtask: beta" in human
    assert human.count("(no content)") == 2


def test_synthesize_findings_block_excludes_contentless() -> None:
    findings = [
        _finding("alpha", FindingStatus.OK, content="alpha prose"),
        _finding("beta", FindingStatus.EMPTY),
        _finding("gamma", FindingStatus.ERRORED),
        _finding("delta", FindingStatus.PARTIAL, content="delta prose"),
    ]
    human = _text(synthesize_messages(QUERY, findings, [], "", target_words=1400)[-1])
    findings_block, gaps_block = _blocks(human)

    assert "Finding 1 [status: ok] for subtask: alpha" in findings_block
    assert "Finding 2 [status: partial] for subtask: delta" in findings_block
    assert "beta" not in findings_block
    assert "gamma" not in findings_block
    assert "Subtask came back empty: beta" in gaps_block
    assert "Subtask came back errored: gamma" in gaps_block


def test_synthesize_all_contentless_renders_none() -> None:
    findings = [
        _finding("alpha", FindingStatus.EMPTY),
        _finding("beta", FindingStatus.ERRORED),
    ]
    human = _text(synthesize_messages(QUERY, findings, [], "", target_words=1400)[-1])
    findings_block, gaps_block = _blocks(human)

    assert findings_block.strip() == "(none)"
    assert "alpha" in gaps_block
    assert "beta" in gaps_block


def test_synthesize_system_prompt_has_status_legend() -> None:
    system = _text(synthesize_messages(QUERY, [], [], "", target_words=1400)[0])

    assert "ok" in system and "partial" in system
    assert "Gaps to surface" in system
    assert "do not fill them from your own knowledge" in system


_WRITING_RULES = """Write for a reader who asked one question and has five minutes.
- At most 1,400 words in total.
- Open with a short answer: two or three sentences that answer the question and give your overall judgment of the situation.
- Then at most five sections, each at most 220 words, ordered by how much they matter to the question.
- Select. Leave out full lists of names, program details and figures that do not change the answer.
- Compare the findings before you write. Where two disagree, use the more recent or better sourced one, and mention the disagreement only if it matters to the reader.
- Close with what is uncertain: at most five gaps that matter to the reader. Never mention tools, failed page loads, error codes or how the research was done.
- Plan briefly, then write. Do not draft the report in your reasoning.

Write the report now."""  # noqa: E501 -- the exact wording the replays tested


def test_synthesize_system_prompt_ends_with_the_exact_writing_rules() -> None:
    system = _text(synthesize_messages(QUERY, [], [], "", target_words=1400)[0])

    assert system.endswith(_WRITING_RULES)
    # The rest of the prompt is unchanged up to the rules.
    assert "do not fill them from your own knowledge.\n\nWrite for a reader" in system


def test_synthesize_target_words_come_from_the_argument() -> None:
    system = _text(synthesize_messages(QUERY, [], [], "", target_words=900)[0])

    assert "- At most 900 words in total." in system
    assert "1,400" not in system


def test_synthesize_prompt_states_what_the_reader_cannot_know() -> None:
    system = _text(synthesize_messages(QUERY, [], [], "", target_words=1400)[0])

    assert (
        "State in the report what the reader still cannot know, rather than papering "
        "over it. Do not list pages, outlets or official sites that were not read. "
        "If no sources were gathered, say so"
    ) in system
    # The old wording asked for the reasons, which invited fetch-failure detail.
    assert "what could not be determined and why" not in system
    # The Gaps to surface input is unchanged.
    human = _text(synthesize_messages(QUERY, [], [], "", target_words=1400)[-1])
    assert "Gaps to surface" in human
