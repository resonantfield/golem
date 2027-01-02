"""Research topology (golem-research) package.

Re-exports the data contracts from :mod:`golem.agent.research.models`. The
graph state ``ResearchState`` is intentionally not re-exported here: importing
it would pull in :mod:`golem.agent.state`, which itself imports ``Source`` from
this package, creating a circular import at module load. Import ``ResearchState``
directly from :mod:`golem.agent.research.state` where it is needed.
"""

from golem.agent.research.models import (
    AssessDecision,
    ClarifiableDecision,
    ClarifyingQuestion,
    ContinueResearch,
    DirectAnswer,
    Finding,
    FindingStatus,
    FinishResearch,
    ResearchDecision,
    ResearchPlan,
    Source,
    SubtaskSpec,
    WorkerResult,
)

__all__ = [
    "AssessDecision",
    "ClarifiableDecision",
    "ClarifyingQuestion",
    "ContinueResearch",
    "DirectAnswer",
    "Finding",
    "FindingStatus",
    "FinishResearch",
    "ResearchDecision",
    "ResearchPlan",
    "Source",
    "SubtaskSpec",
    "WorkerResult",
]
