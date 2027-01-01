"""Supervisor prompts for the research topology (golem-research).

The supervisor makes three kinds of structured decision: whether to answer
directly or plan a research round (decompose), whether to run another round or
finish (assess), and how to write the final report (synthesize). Each prompt is
drafted here as content to iterate against the model; the JSON shapes mirror the
Pydantic contracts in :mod:`golem.agent.research.models`. golem.md, when present,
is prepended as project context via :func:`assemble_system_prompt`, followed by
the run's date line.

Synthesis is cited: the prompt receives a numbered source set built from the
findings, whose claims already carry its numbers, and is instructed to cite
inline as ``[n]`` drawn only from it, surface
remaining gaps, and leave the source list to the system (which appends it
deterministically). The deduping, the used/referenced split, and the integrity
guard live in :mod:`golem.agent.research.citations`.
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from golem.agent.prompts import assemble_system_prompt
from golem.agent.research.attempts import picture_lines
from golem.agent.research.citations import (
    NumberedSource,
    apply_source_numbers,
    build_numbered_sources,
)
from golem.agent.research.models import CONTENTLESS_STATUSES, Finding, FindingStatus
from golem.agent.research.pictures import AttachedPicture, describe_names

# The worker-visibility sentences, the background paragraph and the background
# field are the wording the planner replays tested on 2026-12-24 (8 of 8 plans
# passed); change them only against new replays.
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
    "read pages, and knows nothing of the others. A worker sees only your "
    "background field and its own subtask. It never sees the user's query, your "
    "plan or another subtask. All subtasks run at the same time, so a subtask "
    "must never refer to another subtask, another worker or a result that does "
    "not exist yet. Scale effort to the question: "
    "one subtask for a narrow fact-find, a handful for a comparison, more for a "
    "broad survey. Never produce more than {max_workers} subtasks.\n\n"
    "Each subtask needs:\n"
    "- label: a short title of two to four words, for the status display.\n"
    "- objective: what the worker must find out.\n"
    "- scope: the in and out boundaries, so workers do not overlap.\n"
    "- output_format: how the worker should shape its answer.\n"
    "- source_hints: optional pointers to where to look (omit if none).\n\n"
    "Also write background: two to four sentences that every worker receives with "
    "its subtask. Name the country, people, organizations and time period the "
    "query is about. State anything the query takes for granted as the user's "
    "claim, not as fact. Copy names exactly as the user wrote them: do not add "
    "first names, titles or other details from memory.\n\n"
    "{clarify_rule}"
    "Respond with ONE JSON object and nothing else.\n\n"
    "To answer directly:\n"
    '{{"kind": "answer", "answer": "<your complete answer>"}}\n\n'
    "To research:\n"
    '{{"kind": "plan", "plan": "<one or two sentences on your approach>", '
    '"background": "<two to four sentences for every worker>", '
    '"subtasks": [{{"label": "...", "objective": "...", "scope": "...", '
    '"output_format": "...", "source_hints": "..."}}]}}\n\n'
    "{clarify_example}"
    "No prose, no code fence, nothing outside the JSON object."
)

# The two parts that let the planner ask the user a question. Both are left out
# when it may not, which leaves the prompt exactly as it was without them.
_CLARIFY_RULE = (
    "You may instead ask the user one question, but ONLY when the query cannot be "
    "planned well without the answer: different likely answers would send the "
    "research in different directions, and neither the query nor the conversation "
    "settles it. Typical cases are a missing budget, place or purpose for a "
    "purchase, or a name that could mean two different things. Do not ask about "
    "anything research can find out, about the length or format of the report, or "
    "to be polite. If a sensible assumption exists, plan with it and state it in "
    "background. When in doubt, research. Keep the question to one or two short "
    "sentences.\n\n"
)
_CLARIFY_EXAMPLE = 'To ask the user:\n{"kind": "clarify", "question": "<your question>"}\n\n'

# Appended to the decompose system prompt when the user has just answered a
# clarifying question.
_DECOMPOSE_CLARIFIED_NOTE = (
    "\n\nThe user has answered your question. Plan the research now. If the reply "
    "leaves the choice to you, make a sensible assumption and state it in "
    "background. If the reply asks something else entirely, follow the reply."
)

# Appended to the decompose system prompt on a continuation, when the prior run
# stopped at a limit and its report is carried forward as context.
_DECOMPOSE_CONTINUATION_NOTE = (
    "\n\nThis query continues an earlier research run that stopped at a limit "
    "before finishing. You are given the report it produced so far, including any "
    "gaps it noted. Plan the next round to close those gaps and address the user's "
    "new instruction. Build on what is already covered; do not replan from scratch "
    "and do not repeat subtasks the prior report already answered. If the prior "
    "report plus the new instruction together need no further research, you may "
    "answer directly."
)

# Appended to the decompose system prompt on a follow-up. The planner replay of
# 2026-12-26 tested this wording (12 of 12 runs passed); change it only against
# new replays.
_DECOMPOSE_FOLLOW_UP_NOTE = (
    "\n\nThis query comes after an earlier question in the same conversation. You "
    "are given that question and the answer it received. Use them to work out what "
    'the new query refers to, such as "these", "the second one" or "it".\n'
    "- If the new query is about something else, ignore the earlier exchange "
    "completely.\n"
    "- If the earlier answer already contains what the user asks for, answer "
    "directly from it. Say that this comes from the earlier research, and give "
    "source names and links instead of [n] numbers. If you are unsure, or the user "
    "wants something newer, plan research.\n"
    "- If you plan research, name what the query refers to in full, in background "
    "and in every subtask. Workers cannot see the earlier exchange. Take names "
    "exactly as the earlier exchange writes them.\n"
    "- The earlier answer may contain mistakes. Do not present its claims in "
    "background as checked facts."
)

# Appended to the decompose and assess system prompts when the supervisor is shown
# pictures the user attached and workers can open them.
_PICTURES_NOTE = (
    "\n\nThe user attached {n} picture(s), named {names}. Workers do not see them, but "
    "each worker can open one by its name. Write what matters for the research into "
    "background in words: what each picture shows, any names, model numbers or text you "
    "can read in it, and what you are unsure about. When a subtask needs a look at the "
    "picture itself, say so in the subtask and give its name."
)

# The same when workers have no tool to open them.
_CLOSED_PICTURES_NOTE = (
    "\n\nThe user attached {n} image(s). Workers cannot see them. Write what matters "
    "for the research into background and the subtasks in words: what the image shows, "
    "any names, model numbers or text you can read in it, and what you are unsure about."
)

# Appended to the synthesize system prompt when the supervisor is shown pictures.
_SYNTHESIZE_IMAGES_NOTE = (
    "\n\nThe user attached the image(s) shown with the query. Refer to them where that "
    "helps the answer."
)

# Follows the query when the supervisor backend cannot see the attached images.
_UNSEEN_IMAGES_NOTE = (
    "\n\nThe user attached {n} image(s) that you cannot see. Say so in your answer."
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
    "Write background for the new workers as well: they see only it and their own "
    "subtask.\n\n"
    "Respond with ONE JSON object and nothing else.\n\n"
    "To finish:\n"
    '{{"kind": "done"}}\n\n'
    "To run another round:\n"
    '{{"kind": "continue", "plan": "<what this round targets>", '
    '"background": "<two to four sentences for every worker>", "subtasks": '
    '[{{"label": "...", "objective": "...", "scope": "...", "output_format": '
    '"...", "source_hints": "..."}}]}}\n\n'
    "No prose, no code fence, nothing outside the JSON object."
)

_SYNTHESIZE_PROMPT = (
    "You are the supervisor writing the final research report for the query, "
    "drawing only on the findings your workers gathered.\n\n"
    "Write a clear, well-organized report that directly answers the query. "
    "Ground every claim in the findings; do not invent facts the findings do not "
    "support.\n\n"
    "Cite your sources inline. You are given a numbered list of sources below. "
    "When a claim rests on a source, cite it inline as [n], using that source's "
    "number from the list (for example [1] or [2]). Cite ONLY numbers that appear "
    "in the list, and use each number exactly as given. Do not invent citation "
    "numbers and do not cite a number that is not in the list. Do not write your "
    "own bibliography, footnotes, or source list at the end: the system appends "
    "the numbered source list for you, so just cite inline as you write. The "
    "findings already carry [n] after the claims they support. Keep each number "
    "with its claim, and do not move a number to a claim that does not carry "
    "it.\n\n"
    "Surface the gaps plainly. The gaps section below lists the angles your "
    "workers could not cover and the subtasks that came back empty or errored. "
    "State in the report what remains unknown about the subject, rather than "
    "papering over it. Do not list pages, outlets or official sites that were "
    "not read, unless your writing brief says otherwise. If no sources were "
    "gathered, say so and write the best report you can from the findings without "
    "inline citations.\n\n"
    "How to read the findings: every finding listed under Findings is usable. "
    "A finding marked ok is complete. A finding marked partial is usable but "
    "incomplete, and its Uncovered line names what is missing. The subtasks "
    "listed under Gaps to surface returned nothing usable; state those gaps "
    "plainly and do not fill them from your own knowledge."
)

# Ends the synthesize human message. The findings are tens of thousands of tokens,
# so instructions in front of them are far away when the model starts to write.
_WRITING_BRIEF = (
    "Write an in-depth report for a curious, intelligent reader who is new to this "
    "subject.\n\n"
    "You are the editor, not a transcriber. The findings hold several times more "
    "than the reader wants. Decide which few ideas answer the question, build the "
    "report around them, and leave the rest out. Do not give each finding its own "
    "section. Say each thing once. Let the question decide the length: go deep "
    "where depth helps the reader understand, and stop when nothing important is "
    "missing. The reader should want to finish it in one sitting.\n\n"
    'Begin with the heading "## Summary" and answer the question there in two or '
    "three sentences. When the question asks what to choose, name your choices. "
    'Next, under the heading "## In this report", list the sections in plain text, '
    "with one short line each on what the reader will learn there. Give every "
    "section a ## heading.\n\n"
    "Explain causes and consequences, not only facts, in the order a newcomer "
    "needs them. Write mostly in short paragraphs, and start a new one with each "
    "new thought. A numbered list suits a series of separate reasons or steps. If "
    "the report needs terms a newcomer may not know, explain each one where it "
    "first appears and collect them in a short table near the end. If the findings "
    "hold similar items the reader would want to look up later, collect them in one "
    "short list or table named for what it holds.\n\n"
    "Compare the findings before you write. Where two disagree, use the more recent "
    "or better sourced one, and mention the disagreement if it matters to the "
    "reader. Cite each claim once, with the source that supports it best.\n\n"
    "End with what is still unknown about the subject itself. Leave out how the "
    "research was done, including pages or files that could not be read. One "
    "exception: if the question asks about a specific page, file or picture and it "
    'was not opened, say that in the Summary. The lines "Pictures opened" and '
    '"Pictures that could not be opened" under a finding are exact. Describe how a '
    "picture looks only if it is listed as opened or the user attached it. Write in "
    "the language of the question. In English, use American spelling, also where "
    "the findings do not.\n\n"
    "Plan briefly, then write. Do not draft the report in your reasoning.\n\n"
    "Write the report now."
)

_INTERIM_PROMPT = (
    "Write a short interim report for a reader who is waiting for the full one. "
    'Address the reader as "you". Use only the findings below. Start with one short '
    "paragraph that gives the most likely answer so far. Then list up to five of the "
    "most useful facts as plain bullet points. If something important is still open, "
    "say so in one sentence. If the question asks about a specific page, file or "
    "picture that could not be opened, say that first. No headings, no bold labels, "
    "no source numbers. Write in the language of the question. In English, use American spelling."
)

# Fed back to the supervisor when the integrity guard finds citations that do not
# resolve to the numbered set. Caps at one repair (see synthesize).
_SYNTHESIZE_REPAIR_INSTRUCTION = (
    "Your report cited source numbers that are not in the numbered list. Invalid "
    "citations: {invalid}. Valid source numbers are: {valid}. Rewrite the full "
    "report so every inline [n] citation uses ONLY a valid number; remove or "
    "correct each invalid citation. Keep the content and structure otherwise the "
    "same, and still do not add your own source list."
)


def _format_findings(findings: list[Finding], numbered: list[NumberedSource]) -> str:
    """Render the accumulated findings as a numbered, status-tagged digest.

    Args:
        findings: The findings gathered so far.
        numbered: The numbered source set, whose numbers replace the workers'
            own ``[S#]`` markers.

    Returns:
        A plain-text block, one entry per finding, carrying its status, the
        subtask objective, the content (``(no content)`` for a contentless
        finding, which the :class:`Finding` invariant guarantees for EMPTY and
        ERRORED), any uncovered gaps, and the pictures the worker opened or could
        not open.
    """
    if not findings:
        return "(no findings gathered yet)"
    blocks: list[str] = []
    for index, finding in enumerate(findings, start=1):
        lines = [
            f"Finding {index} [status: {finding.status.value}] for subtask: {finding.subtask}",
            apply_source_numbers(finding.content, finding, numbered) or "(no content)",
        ]
        if finding.uncovered:
            gaps = "; ".join(finding.uncovered)
            lines.append("Uncovered: " + apply_source_numbers(gaps, finding, numbered))
        lines += picture_lines(finding)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _unseen_note(pictures: Sequence[AttachedPicture], vision: bool) -> str:
    """Return the sentence on pictures the supervisor cannot see, or ``""``."""
    return _UNSEEN_IMAGES_NOTE.format(n=len(pictures)) if pictures and not vision else ""


def _planner_note(pictures: Sequence[AttachedPicture], vision: bool, view_image: bool) -> str:
    """Return the paragraph on attached pictures for a step that writes subtasks.

    Args:
        pictures: The pictures shown with the query.
        vision: Whether the supervisor backend can see images.
        view_image: Whether workers are offered ``view_image``.

    Returns:
        The paragraph, or ``""`` when the step is shown no picture.
    """
    if not pictures or not vision:
        return ""
    if not view_image:
        return _CLOSED_PICTURES_NOTE.format(n=len(pictures))
    names = describe_names([picture.name for picture in pictures])
    return _PICTURES_NOTE.format(n=len(pictures), names=names)


def _human_message(text: str, pictures: Sequence[AttachedPicture], vision: bool) -> HumanMessage:
    """Return the human message: the text, then each picture after its name.

    Args:
        text: The message text.
        pictures: The pictures to show.
        vision: Whether the supervisor backend can see images.

    Returns:
        A message whose content is the plain string without pictures to show.
    """
    if not pictures or not vision:
        return HumanMessage(content=text)
    parts: list[str | dict[str, Any]] = [{"type": "text", "text": text}]
    for picture in pictures:
        parts += [{"type": "text", "text": picture.label}, picture.part]
    return HumanMessage(content=parts)


def _format_query(query: str, query_context: str | None) -> str:
    """Render the query block that opens the assess and synthesize messages.

    Args:
        query: The user's research query, as written.
        query_context: What the query refers to on a follow-up or with images
            attached, or ``None``.

    Returns:
        The query under its heading, followed by the context when there is one.
    """
    block = f"Research query:\n\n{query}"
    if query_context:
        block += (
            f"\n\nWhat the query refers to, according to the research lead:\n\n{query_context}"
        )
    return block


def decompose_messages(
    query: str,
    golem_md: str,
    *,
    max_workers: int,
    carry_forward: str | None = None,
    previous_question: str | None = None,
    previous_answer: str | None = None,
    date_line: str = "",
    may_clarify: bool = False,
    clarified: bool = False,
    pictures: Sequence[AttachedPicture] = (),
    vision: bool = False,
    view_image: bool = False,
) -> list[BaseMessage]:
    """Build the decompose call's messages.

    On a continuation (``carry_forward`` set), the system prompt gains a note
    directing the supervisor to plan from the prior report's stated gaps and the
    new instruction rather than replan from scratch, and the prior report is
    framed into the human turn ahead of the new query. On a follow-up
    (``previous_answer`` set) the same happens with a note on how to use the
    previous exchange, and with that exchange.

    Args:
        query: The user's research query (the new instruction on a continuation).
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.
        max_workers: The breadth cap to bind into the prompt.
        carry_forward: The prior run's report on a continuation, or ``None`` on a
            fresh run.
        previous_question: The question before this one on a follow-up, else
            ``None``.
        previous_answer: The answer it received, else ``None``. Never set
            together with ``carry_forward``.
        date_line: The run's date line, or ``""`` for none.
        may_clarify: Whether to offer the planner the clarifying question.
        clarified: Whether the query includes the user's answer to one.
        pictures: The attached pictures to show with the query.
        vision: Whether the supervisor backend can see images. If not, the
            pictures are left out and the message says how many there are.
        view_image: Whether workers can open an attached picture by its name.

    Returns:
        A system message (golem.md plus the decompose instructions) and a human
        message carrying the query, plus the prior report on a continuation or
        the previous exchange on a follow-up.
    """
    prompt = _DECOMPOSE_PROMPT.format(
        max_workers=max_workers,
        clarify_rule=_CLARIFY_RULE if may_clarify else "",
        clarify_example=_CLARIFY_EXAMPLE if may_clarify else "",
    )
    if carry_forward:
        prompt += _DECOMPOSE_CONTINUATION_NOTE
    elif previous_answer:
        prompt += _DECOMPOSE_FOLLOW_UP_NOTE
    if clarified:
        prompt += _DECOMPOSE_CLARIFIED_NOTE
    prompt += _planner_note(pictures, vision, view_image)
    system = assemble_system_prompt(prompt, golem_md or None, date_line)
    if carry_forward:
        human = (
            f"Prior research report (continue from its stated gaps):\n\n{carry_forward}"
            f"\n\nThe user now asks:\n\n{query}"
        )
    elif previous_answer:
        human = (
            f"Earlier question:\n\n{previous_question}"
            f"\n\nEarlier answer:\n\n{previous_answer}"
            f"\n\nThe user now asks:\n\n{query}"
        )
    else:
        human = f"Research query:\n\n{query}"
    human += _unseen_note(pictures, vision)
    return [SystemMessage(content=system), _human_message(human, pictures, vision)]


def assess_messages(
    query: str,
    findings: list[Finding],
    golem_md: str,
    *,
    max_workers: int,
    query_context: str | None = None,
    date_line: str = "",
    pictures: Sequence[AttachedPicture] = (),
    vision: bool = False,
    view_image: bool = False,
) -> list[BaseMessage]:
    """Build the assess call's messages.

    Args:
        query: The user's research query.
        findings: The findings accumulated across rounds so far.
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.
        max_workers: The breadth cap to bind into the prompt.
        query_context: On a follow-up, what the query refers to, else ``None``.
        date_line: The run's date line, or ``""`` for none.
        pictures: The attached pictures to show with the query.
        vision: Whether the supervisor backend can see images.
        view_image: Whether workers can open an attached picture by its name.

    Returns:
        A system message (golem.md plus the assess instructions) and a human
        message carrying the query and the findings digest.
    """
    prompt = _ASSESS_PROMPT.format(max_workers=max_workers)
    prompt += _planner_note(pictures, vision, view_image)
    system = assemble_system_prompt(prompt, golem_md or None, date_line)
    human = (
        f"{_format_query(query, query_context)}{_unseen_note(pictures, vision)}\n\n"
        f"Findings so far:\n\n"
        f"{_format_findings(findings, build_numbered_sources(findings))}"
    )
    return [SystemMessage(content=system), _human_message(human, pictures, vision)]


def interim_messages(
    query: str,
    findings: list[Finding],
    *,
    query_context: str | None = None,
    date_line: str = "",
) -> list[BaseMessage]:
    """Build the interim report call's messages.

    Args:
        query: The user's research query.
        findings: The first round's findings.
        query_context: On a follow-up, what the query refers to, else ``None``.
        date_line: The run's date line, or ``""`` for none.

    Returns:
        A system message (without golem.md) and a human message carrying the
        query and the findings, both as the assess call shows them.
    """
    human = (
        f"{_format_query(query, query_context)}\n\n"
        f"Findings so far:\n\n"
        f"{_format_findings(findings, build_numbered_sources(findings))}"
    )
    return [
        SystemMessage(content=assemble_system_prompt(_INTERIM_PROMPT, None, date_line)),
        HumanMessage(content=human),
    ]


def _format_numbered_sources(numbered: list[NumberedSource]) -> str:
    """Render the numbered source set as the citable list for the prompt.

    Args:
        numbered: The numbered, deduped sources, or an empty list.

    Returns:
        One line per source as ``[n] Title - url`` (title optional), or a notice
        that no sources were gathered.
    """
    if not numbered:
        return "(no sources were gathered; write the report without inline citations)"
    lines: list[str] = []
    for ns in numbered:
        title = ns.source.title or "(untitled)"
        lines.append(f"[{ns.number}] {title} - {ns.source.url}")
    return "\n".join(lines)


def _format_gaps(findings: list[Finding], numbered: list[NumberedSource]) -> str:
    """Render the remaining gaps to surface in the report.

    Collects every finding's uncovered angles and the subtasks that came back
    empty or errored, so the synthesis prompt can state plainly what was not
    covered. Such a subtask is not among the findings, so its pictures are named
    here.

    Args:
        findings: The findings to read gaps from.
        numbered: The numbered source set, for any ``[S#]`` marker in a gap.

    Returns:
        A plain-text gaps digest, or a notice that no gaps were flagged.
    """
    lines: list[str] = []
    for finding in findings:
        if finding.status in (FindingStatus.EMPTY, FindingStatus.ERRORED):
            lines.append(f"- Subtask came back {finding.status.value}: {finding.subtask}")
            lines += [f"  {line}" for line in picture_lines(finding)]
        for angle in finding.uncovered:
            gap = apply_source_numbers(angle, finding, numbered)
            lines.append(f"- Uncovered for '{finding.subtask}': {gap}")
    if not lines:
        return "(no gaps flagged)"
    return "\n".join(lines)


def synthesize_messages(
    query: str,
    findings: list[Finding],
    numbered: list[NumberedSource],
    golem_md: str,
    *,
    query_context: str | None = None,
    date_line: str = "",
    pictures: Sequence[AttachedPicture] = (),
    vision: bool = False,
) -> list[BaseMessage]:
    """Build the synthesize call's messages with the numbered citable set.

    The ``Findings:`` block lists only the usable findings (status not in
    :data:`CONTENTLESS_STATUSES`); it reads ``(none)`` when every finding is
    contentless. EMPTY and ERRORED findings appear only under ``Gaps to
    surface:``, so one subtask is never both material and a gap.

    Args:
        query: The user's research query.
        findings: The findings to synthesize the report from.
        numbered: The numbered, deduped source set; the only citable set.
        golem_md: The per-run golem.md snapshot, or ``""`` when absent.
        query_context: On a follow-up, what the query refers to, else ``None``.
        date_line: The run's date line, or ``""`` for none.
        pictures: The attached pictures to show with the query.
        vision: Whether the supervisor backend can see images.

    Returns:
        A system message (golem.md plus the synthesize instructions) and a human
        message carrying the query, the usable findings digest, the numbered
        sources, the gaps to surface and, last, the writing brief.
    """
    prompt = _SYNTHESIZE_PROMPT + (_SYNTHESIZE_IMAGES_NOTE if pictures and vision else "")
    system = assemble_system_prompt(prompt, golem_md or None, date_line)
    usable = [finding for finding in findings if finding.status not in CONTENTLESS_STATUSES]
    findings_block = _format_findings(usable, numbered) if usable else "(none)"
    human = (
        f"{_format_query(query, query_context)}{_unseen_note(pictures, vision)}\n\n"
        f"Findings:\n\n{findings_block}\n\n"
        f"Numbered sources (cite only these, as [n]):\n\n{_format_numbered_sources(numbered)}\n\n"
        f"Gaps to surface:\n\n{_format_gaps(findings, numbered)}\n\n"
        f"Your writing brief:\n\n{_WRITING_BRIEF}"
    )
    return [SystemMessage(content=system), _human_message(human, pictures, vision)]


def synthesize_repair_messages(
    base_messages: list[BaseMessage],
    bad_report: str,
    invalid: set[int],
    valid: set[int],
) -> list[BaseMessage]:
    """Build the integrity-guard repair call's messages.

    Replays the original synthesis prompt, the model's invalid report, and a
    correction turn naming the invalid and valid citation numbers, so the single
    repair retry rewrites the report citing only resolvable numbers.

    Args:
        base_messages: The original synthesize call's messages.
        bad_report: The report whose citations did not all resolve.
        invalid: The cited numbers that did not resolve to the set.
        valid: The numbers present in the numbered source set.

    Returns:
        The repair call's message list.
    """
    instruction = _SYNTHESIZE_REPAIR_INSTRUCTION.format(
        invalid=sorted(invalid),
        valid=sorted(valid),
    )
    return [
        *base_messages,
        AIMessage(content=bad_report),
        HumanMessage(content=instruction),
    ]
