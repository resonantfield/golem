"""Graph state for the research topology (golem-research).

``ResearchState`` is the supervisor graph's state. It mirrors the M1
``AgentState`` reducer idioms: ``add_messages`` for the message log and
``operator.add`` for the lists that accumulate across rounds (findings and
status updates). The remaining fields are last-write-wins plain values.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from golem.agent.research.models import Finding, ResearchPlan
from golem.agent.research.report import ReportOutcome
from golem.agent.state import BudgetUsage
from golem.status import StatusEvent


class ResearchState(TypedDict):
    """State for the research supervisor graph.

    Args:
        messages: Conversation history; uses ``add_messages``. On a
            continuation only the new user turn is kept; the prior report rides
            ``carry_forward``, not this list.
        findings: Findings accumulated across all rounds. Uses ``operator.add``.
        plan: The current round's plan, last-write-wins; ``None`` before
            decompose or for a direct answer.
        direct: True when decompose chose to answer directly or degraded to a
            fallback answer, so routing must go to finalize_direct. An explicit
            routing signal alongside ``plan``: ``route_after_decompose`` routes to
            the answer even if a non-None ``plan`` is present, making the
            degrade-then-research fall-through structurally unrepresentable.
        round: Number of rounds completed so far.
        deadline: ``loop.time() + max_wall_clock_seconds``; bounds slot waits,
            new worker turns, and new rounds. Synthesis is exempt, so a run can
            end after the deadline has passed.
        budget_usage: The supervisor's own running budget tally.
        stopped_on_limit: True when a hard stop routed the run to synthesis: the
            round cap, the wall-clock deadline, too little wall clock left to
            dispatch another round, the supervisor budget, or a contained assess
            failure. Drives the synthesis continuation offer. A model-chosen
            finish, or an assess reply still unparseable after its repair,
            leaves it False.
        stop_reason: A short human phrase naming why the run stopped, set
            wherever ``stopped_on_limit`` is; the synthesis continuation footer
            interpolates it. The modelless report does not read it: it always
            names the report model's failure, matching its preamble.
            ``None`` when the run finished without a limit stop.
        report: The final answer text: the synthesized report, or on the direct
            path decompose's answer or fallback message (returned by
            finalize_direct). ``None`` until decompose or synthesize sets it. A
            later continuation reads the report back from the resent chat
            history, not from this field.
        report_outcome: How the report came to be: ``"complete"`` (the model
            wrote it), ``"truncated"`` (the model's report was cut at its token
            cap, trimmed and marked with a notice) or ``"modelless"`` (compiled
            from the findings because synthesis produced nothing usable).
            ``None`` until synthesize runs, and on the direct path. Independent
            of ``stopped_on_limit``, which is about the research phase.
        carry_forward: On a continuation, the prior run's report (its offer
            stripped) carried forward as decompose context; ``None`` on a fresh
            run. Only the report is carried, never the raw findings, so context
            stays bounded across continuations.
        previous_question: On a follow-up, the user's question before this one,
            limited in length; ``None`` on a first question and on a
            continuation. Set together with ``previous_answer``. Decompose
            reads both, and their links count as the user's for the workers.
        previous_answer: On a follow-up, the answer that question received,
            without its status lines and limited in length; else ``None``.
        interim_requested: Whether to send an interim report after the first
            round. Set for a streaming request when ``limits.interim_report`` is
            on. The interim report itself is only streamed, never kept in state.
        query_context: On a follow-up that led to research, the first plan's
            ``background``, which tells assess and synthesize what the query
            refers to; else ``None``. Separate from ``plan``, which assess
            clears before synthesis.
        earlier_pictures: The names of the previous question's pictures that the
            first plan uses. Only these, and the pictures of the query, go to the
            later steps and the workers. Names only: the pictures are read from
            ``messages``.
        correlation_id: Request-scoped identifier for log correlation.
        golem_md: The per-run golem.md snapshot, resolved once at run setup and
            read by every supervisor node and worker so the whole run sees one
            consistent project context. Empty string when no file is present.
        date_line: The line stating today's date, computed once at run setup and
            read by every supervisor node and worker, so a run that crosses
            midnight still sees one date.
        status_updates: Status events emitted during the run. Uses
            ``operator.add`` so each node's updates are concatenated.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    findings: Annotated[list[Finding], operator.add]
    plan: ResearchPlan | None
    direct: bool
    round: int
    deadline: float
    budget_usage: BudgetUsage
    stopped_on_limit: bool
    stop_reason: str | None
    report: str | None
    report_outcome: ReportOutcome | None
    carry_forward: str | None
    previous_question: str | None
    previous_answer: str | None
    interim_requested: bool
    query_context: str | None
    earlier_pictures: list[str]
    correlation_id: str
    golem_md: str
    date_line: str
    status_updates: Annotated[list[StatusEvent], operator.add]
