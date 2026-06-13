"""Supervisor prompts for the research topology (golem-research).

The supervisor makes three kinds of structured decision: whether to answer
directly or plan a research round (decompose), whether to run another round or
finish (assess), and how to write the final report (synthesize). Each prompt is
drafted here as content to iterate against the model; the JSON shapes mirror the
Pydantic contracts in :mod:`golem.agent.research.models`. golem.md, when present,
is prepended as project context via :func:`assemble_system_prompt`.

Stage 4 synthesis is intentionally uncited: it writes the report from the
findings and notes gaps, but builds no numbered source list and no inline
citations. Those belong to Stage 5.
"""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from golem.agent.prompts import assemble_system_prompt
from golem.agent.research.models import Finding

_DECOMPOSE_PROMPT = (
    "You are the supervisor of a research team. Decide whether the user's query "
    "needs research or can be answered directly.\n\n"
    "Answer directly ONLY when the query plainly needs no fresh external "
    "information: a definition, a simple calculation, or reasoning from common "
    "knowledge. You are a research assistant, so when in doubt, research. Prefer "
    "planning whenever current, specific, or source-grounded information would "
    "make the answer better.\n\n"
    "If you research, break the query into focused, non-overlapping subtasks. "
    "Each subtask is handled by one isolated worker that can search the web and "
    "read pages, and knows nothing of the others. Scale effort to the question: "
    "one subtask for a narrow fact-find, a handful for a comparison, more for a "
    "broad survey. Never produce more than {max_workers} subtasks.\n\n"
    "Each subtask needs:\n"
    "- label: a short title of two to four words, for the status display.\n"
    "- objective: what the worker must find out.\n"
    "- scope: the in and out boundaries, so workers do not overlap.\n"
    "- output_format: how the worker should shape its answer.\n"
    "- source_hints: optional pointers to where to look (omit if none).\n\n"
    "Respond with ONE JSON object and nothing else.\n\n"
    "To answer directly:\n"
    '{{"kind": "answer", "answer": "<your complete answer>"}}\n\n'
    "To research:\n"
    '{{"kind": "plan", "plan": "<one or two sentences on your approach>", '
    '"subtasks": [{{"label": "...", "objective": "...", "scope": "...", '
    '"output_format": "...", "source_hints": "..."}}]}}\n\n'
    "No prose, no code fence, nothing outside the JSON object."
)

_ASSESS_PROMPT = (
    "You are the supervisor reviewing the findings gathered so far for the "
    "research query. Decide whether another round of research is warranted or the "
    "findings are sufficient to write the report.\n\n"
    "Weigh each finding by its status:\n"
    "- ok: settled; do not revisit it.\n"
    "- partial: its uncovered gaps are the only fuel for another round, and only "
    "when a gap is material to answering the query.\n"
    "- empty: the subtask found nothing usable; reformulate it once with a "
    "different angle, or accept the gap.\n"
    "- errored: the worker failed; consider one retry with a clearer objective, "
    "or surface it as a gap.\n\n"
    "Bias strongly toward finishing. Continue only when a material gap remains "
    "that another round can realistically close. Never re-dispatch a subtask that "
    "already came back empty or errored with the same objective unchanged; change "
    "the angle or drop it. Never produce more than {max_workers} new subtasks.\n\n"
    "Respond with ONE JSON object and nothing else.\n\n"
    "To finish:\n"
    '{{"kind": "done"}}\n\n'
    "To run another round:\n"
    '{{"kind": "continue", "plan": "<what this round targets>", "subtasks": '
    '[{{"label": "...", "objective": "...", "scope": "...", "output_format": '
    '"...", "source_hints": "..."}}]}}\n\n'
    "No prose, no code fence, nothing outside the JSON object."
)

_SYNTHESIZE_PROMPT = (
    "You are the supervisor writing the final research report for the query, "
    "drawing only on the findings your workers gathered.\n\n"
    "Write a clear, well-organized report that directly answers the query. "
    "Ground every claim in the findings; do not invent facts the findings do not "
    "support. Where the findings are partial, empty, or errored, state plainly "
    "what could not be determined and why, rather than papering over the gap.\n\n"
    "Do not add citations, footnotes, or a source list; write the report as "
    "prose. Write the report now."
)


def _format_findings(findings: list[Finding]) -> str:
    """Render the accumulated findings as a numbered, status-tagged digest.

    Args:
        findings: The findings gathered so far.

    Returns:
        A plain-text block, one entry per finding, carrying its status, the
        subtask objective, the content, and any uncovered gaps.
    """
    if not findings:
        return "(no findings gathered yet)"
    blocks: list[str] = []
    for index, finding in enumerate(findings, start=1):
        lines = [
            f"Finding {index} [status: {finding.status.value}] for subtask: {finding.subtask}",
            finding.content or "(no content)",
        ]
        if finding.uncovered:
            lines.append("Uncovered: " + "; ".join(finding.uncovered))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def decompose_messages(query: str, golem_md: str, *, max_workers: int) -> list[BaseMessage]:
    """Build the decompose call's messages.

    Args:
        query: The user's research query.
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.
        max_workers: The breadth cap to bind into the prompt.

    Returns:
        A system message (golem.md plus the decompose instructions) and a human
        message carrying the query.
    """
    system = assemble_system_prompt(
        _DECOMPOSE_PROMPT.format(max_workers=max_workers), golem_md or None
    )
    return [SystemMessage(content=system), HumanMessage(content=f"Research query:\n\n{query}")]


def assess_messages(
    query: str,
    findings: list[Finding],
    golem_md: str,
    *,
    max_workers: int,
) -> list[BaseMessage]:
    """Build the assess call's messages.

    Args:
        query: The user's research query.
        findings: The findings accumulated across rounds so far.
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.
        max_workers: The breadth cap to bind into the prompt.

    Returns:
        A system message (golem.md plus the assess instructions) and a human
        message carrying the query and the findings digest.
    """
    system = assemble_system_prompt(
        _ASSESS_PROMPT.format(max_workers=max_workers), golem_md or None
    )
    human = f"Research query:\n\n{query}\n\nFindings so far:\n\n{_format_findings(findings)}"
    return [SystemMessage(content=system), HumanMessage(content=human)]


def synthesize_messages(query: str, findings: list[Finding], golem_md: str) -> list[BaseMessage]:
    """Build the synthesize call's messages (Stage 4: uncited).

    Args:
        query: The user's research query.
        findings: The findings to synthesize the report from.
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.

    Returns:
        A system message (golem.md plus the synthesize instructions) and a human
        message carrying the query and the findings digest.
    """
    system = assemble_system_prompt(_SYNTHESIZE_PROMPT, golem_md or None)
    human = f"Research query:\n\n{query}\n\nFindings:\n\n{_format_findings(findings)}"
    return [SystemMessage(content=system), HumanMessage(content=human)]
