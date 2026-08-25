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
from golem.agent.state import BudgetUsage
from golem.status import StatusEvent


class ResearchState(TypedDict):
    """State for the research supervisor graph.

    Args:
        messages: Conversation history. The query, plus the prior report
            prepended as context on a continuation. Uses ``add_messages``.
        findings: Findings accumulated across all rounds. Uses ``operator.add``.
        plan: The current round's plan, last-write-wins; ``None`` before
            decompose or for a direct answer.
        direct: True when decompose chose to answer directly or degraded to a
            fallback answer, so routing must go to finalize_direct. An explicit
            routing signal alongside ``plan``: ``route_after_decompose`` routes to
            the answer even if a non-None ``plan`` is present, making the
            degrade-then-research fall-through structurally unrepresentable.
        round: Number of rounds completed so far.
        deadline: ``loop.time() + max_wall_clock_seconds``, the master stop.
        budget_usage: The supervisor's own running budget tally.
        stopped_on_limit: True when a hard limit (the round cap, the wall-clock
            deadline, or the supervisor budget) forced the stop; drives the
            synthesis continuation offer. A model-chosen finish leaves it False.
        stop_reason: A short human phrase naming why the run stopped, set wherever
            ``stopped_on_limit`` is; the continuation footer and the modelless
            preamble draw from this one source so they never disagree. ``None``
            when the run finished on the model's own decision.
        report: The synthesized report, also the continuation carry-forward;
            ``None`` until synthesize runs.
        carry_forward: On a continuation, the prior run's report (its offer
            stripped) carried forward as decompose context; ``None`` on a fresh
            run. Only the report is carried, never the raw findings, so context
            stays bounded across continuations.
        correlation_id: Request-scoped identifier for log correlation.
        golem_md: The per-run golem.md snapshot, resolved once at run setup and
            read by every supervisor node and worker so the whole run sees one
            consistent project context. Empty string when no file is present.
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
    carry_forward: str | None
    correlation_id: str
    golem_md: str
    status_updates: Annotated[list[StatusEvent], operator.add]
