"""Tests for the supervisor prompt builders: how findings render by status.

Pure functions over Finding lists; no model and no network.
"""

from langchain_core.messages import BaseMessage

from golem.agent.research.models import Finding, FindingStatus, Source
from golem.agent.research.prompts import (
    assess_messages,
    decompose_messages,
    synthesize_messages,
)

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


def test_decompose_prompt_tells_the_planner_what_a_worker_sees() -> None:
    system = _text(decompose_messages(QUERY, "", max_workers=5)[0])

    assert (
        "read pages, and knows nothing of the others. A worker sees only your background "
        "field and its own subtask. It never sees the user's query, your plan or another "
        "subtask. All subtasks run at the same time, so a subtask must never refer to "
        "another subtask, another worker or a result that does not exist yet. Scale effort"
    ) in system


def test_decompose_prompt_asks_for_background() -> None:
    system = _text(decompose_messages(QUERY, "", max_workers=5)[0])

    assert (
        "(omit if none).\n\n"
        "Also write background: two to four sentences that every worker receives with its "
        "subtask. Name the country, people, organizations and time period the query is "
        "about. State anything the query takes for granted as the user's claim, not as "
        "fact. Copy names exactly as the user wrote them: do not add first names, titles or "
        "other details from memory.\n\n"
        "Respond with ONE JSON object"
    ) in system


def test_decompose_plan_shape_has_background_after_plan() -> None:
    system = _text(decompose_messages(QUERY, "", max_workers=5)[0])

    assert (
        '{"kind": "plan", "plan": "<one or two sentences on your approach>", '
        '"background": "<two to four sentences for every worker>", "subtasks": ['
    ) in system


def test_assess_prompt_asks_for_background() -> None:
    system = _text(assess_messages(QUERY, [], "", max_workers=5)[0])

    assert (
        "Write background for the new workers as well: they see only it and their own subtask."
    ) in system
    assert (
        '{"kind": "continue", "plan": "<what this round targets>", '
        '"background": "<two to four sentences for every worker>", "subtasks": ['
    ) in system
