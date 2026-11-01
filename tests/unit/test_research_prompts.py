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
    human = _text(synthesize_messages(QUERY, findings, [], "")[-1])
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
    human = _text(synthesize_messages(QUERY, findings, [], "")[-1])
    findings_block, gaps_block = _blocks(human)

    assert findings_block.strip() == "(none)"
    assert "alpha" in gaps_block
    assert "beta" in gaps_block


def test_synthesize_system_prompt_has_status_legend() -> None:
    system = _text(synthesize_messages(QUERY, [], [], "")[0])

    assert "ok" in system and "partial" in system
    assert "Gaps to surface" in system
    assert "do not fill them from your own knowledge" in system
