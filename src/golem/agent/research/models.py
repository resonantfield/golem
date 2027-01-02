"""Data contracts for the research topology (golem-research).

These Pydantic v2 models define the boundaries the research graph passes data
across: the supervisor's decompose and assess decisions, the worker's structured
result, and the accumulated findings with their cited sources. IDs are
graph-assigned (UUID7) at dispatch time and are never produced by these models.
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)

from golem.tools.provenance import SourceOrigin

# Reused to validate url inputs as HTTP(S) without constructing a per-call adapter.
_HTTP_URL_ADAPTER: TypeAdapter[HttpUrl] = TypeAdapter(HttpUrl)


class Source(BaseModel):
    """A web page a worker fetched and may cite.

    A source is a page actually read (via ``fetch_webpage``), not a search hit.
    This is the citable set that feeds the synthesis used/referenced split.

    Args:
        url: The fetched page URL, validated as HTTP(S) and stored as a string.
        title: The page title, if one was extracted.
        origin: How the URL was obtained. Defaults to ``UNKNOWN`` so existing
            construction sites and any checkpointed state written before the
            field existed keep working.
        ref: The page's source number within the worker that read it (the ``3``
            in ``[S3]``), or ``None`` when that run does not number its pages.
    """

    model_config = ConfigDict(frozen=True)

    url: str
    title: str | None = None
    origin: SourceOrigin = SourceOrigin.UNKNOWN
    ref: int | None = None

    @field_validator("url", mode="before")
    @classmethod
    def _validate_http_url(cls, value: str | HttpUrl) -> str:
        """Validate url as an HTTP(S) URL and store it as a plain string.

        The input (a ``str`` or an ``HttpUrl``) is validated through Pydantic's
        ``HttpUrl`` so malformed or non-HTTP(S) URLs raise ``ValidationError``
        exactly as a bare ``HttpUrl`` field would, then the value is stored as
        ``str``.

        It is stored as a string rather than an ``HttpUrl`` because ``Source``
        rides in the graph checkpoint: langgraph's ``JsonPlusSerializer``
        encodes Pydantic models via ``model_dump()`` in python mode, and a
        nested ``pydantic_core.Url`` matches no msgpack encoder branch, so the
        checkpoint write raises ``TypeError`` and the finished report is lost.
        Keeping the leaf msgpack-native (a ``str``) avoids that without a pickle
        fallback.
        """
        return str(_HTTP_URL_ADAPTER.validate_python(value))


class AttemptedAddress(BaseModel):
    """A page or picture a worker tried to open, recorded by code.

    Args:
        url: The address as first requested.
        opened: Whether it was opened at least once.
        final_url: The address that was read in the end, after a redirect or
            under the page's canonical address; ``None`` when none was.
    """

    model_config = ConfigDict(frozen=True)

    url: str
    opened: bool = False
    final_url: str | None = None


class DraftState(StrEnum):
    """What the worker loop left as its draft, derived from the transcript.

    Selects the finalize prompt's draft guidance (see
    :data:`golem.agent.prompts.FINALIZE_DRAFT_GUIDANCE`) and decides whether a
    loop end counts as natural. Defined here rather than in the worker module
    because the prompt module must import it without a cycle.

    Attributes:
        COMPLETE: The last assistant turn has text, no tool calls, and did not
            stop on ``length``: a draft to restructure.
        TRUNCATED: The last assistant turn has text and no tool calls but
            stopped on ``length``: a draft cut by the per-turn token cap.
        ABSENT: No assistant turn, or the last one has tool calls or empty text:
            nothing to treat as a draft.
    """

    COMPLETE = "complete"
    TRUNCATED = "truncated"
    ABSENT = "absent"


class FindingStatus(StrEnum):
    """How completely a worker covered its subtask.

    Attributes:
        OK: The subtask was answered from pages read or pictures opened, with no
            material gaps.
        PARTIAL: Answered in the same way, but cut short or with uncovered angles.
        EMPTY: No usable content was produced; carries no content.
        ERRORED: The worker failed; carries no content.
    """

    OK = "ok"
    PARTIAL = "partial"
    EMPTY = "empty"
    ERRORED = "errored"


CONTENTLESS_STATUSES: Final[frozenset[FindingStatus]] = frozenset(
    {FindingStatus.EMPTY, FindingStatus.ERRORED}
)
"""The statuses whose findings carry no content.

A finding in one of these statuses answers nothing: it is a gap for the
supervisor to retry or accept, never material for the report. The
:class:`Finding` validator enforces it, and the synthesize prompt lists such
findings only under its gaps section.
"""


class Finding(BaseModel):
    """One worker's result for one subtask, accumulated across rounds.

    Invariant: a finding whose status is in :data:`CONTENTLESS_STATUSES` (EMPTY
    or ERRORED) carries no content beyond whitespace. The validator rejects a
    violation at construction so unsourced text can never ride a gap label into
    the supervisor's prompts. ``uncovered`` is not constrained.

    Args:
        subtask_id: Graph-assigned UUID7 tying this finding back to its subtask.
        subtask: The objective the worker was given.
        content: The worker's answer, with its own ``[S#]`` source numbers as it
            wrote them; empty for EMPTY and ERRORED.
        sources: The pages the worker fetched and may be cited from.
        status: How completely the subtask was covered.
        uncovered: Angles the worker could not close, fuel for a next round.
        pages: The pages the worker tried to read, in order of the first attempt.
        pictures: The pictures it tried to look at, likewise.
    """

    model_config = ConfigDict(frozen=True)

    subtask_id: str
    subtask: str
    content: str
    sources: list[Source] = Field(default_factory=list)
    status: FindingStatus = FindingStatus.OK
    uncovered: list[str] = Field(default_factory=list)
    pages: list[AttemptedAddress] = Field(default_factory=list)
    pictures: list[AttemptedAddress] = Field(default_factory=list)

    @model_validator(mode="after")
    def _contentless_statuses_carry_no_content(self) -> Self:
        """Reject EMPTY or ERRORED findings that carry non-whitespace content.

        The message names the status and the content length only; the content
        itself is unsourced by definition and may be large, so it is never
        echoed into the error (or the log that records it).

        Returns:
            The validated finding, unchanged.

        Raises:
            ValueError: If the status is contentless and ``content`` holds
                anything but whitespace. Pydantic surfaces it as a
                ``ValidationError``.
        """
        if self.status in CONTENTLESS_STATUSES and self.content.strip():
            raise ValueError(
                f"{self.status.value} finding must not carry content ({len(self.content)} chars)"
            )
        return self


class WorkerResult(BaseModel):
    """The worker's structured final output, parsed at the worker boundary.

    Args:
        content: The worker's summarized answer to its subtask. The emitted JSON
            schema carries ``minLength: 1`` so a schema-constrained finalize
            cannot generate ``content=""`` on a backend that honors the
            constraint. It is a schema-only constraint (``json_schema_extra``):
            Python validation stays permissive so the worker's tolerant parser can
            still represent a genuinely empty finding without raising.
        uncovered: Genuine gaps the worker could not reach.
    """

    content: str = Field(json_schema_extra={"minLength": 1})
    uncovered: list[str] = Field(default_factory=list)


class SubtaskSpec(BaseModel):
    """A single research subtask the supervisor dispatches to a worker.

    Args:
        label: Short title; drives the ``[Researcher:<label>]`` status line.
        objective: What the worker should find out.
        scope: In/out boundaries, so workers do not overlap.
        output_format: How the worker should shape its answer.
        source_hints: Optional pointers to where to look. The supervisor is
            asked for a string but sometimes writes a list of strings; a list
            is joined with ``"; "`` and an empty list becomes ``None``, so that
            shape does not cost a repair call.
    """

    label: str
    objective: str
    scope: str
    output_format: str
    source_hints: str | None = None

    @field_validator("source_hints", mode="before")
    @classmethod
    def _join_source_hints_list(cls, value: object) -> object:
        """Join a list of string hints into one string.

        Args:
            value: The raw ``source_hints`` value.

        Returns:
            The joined string for a list of strings, ``None`` for an empty
            list, and any other value unchanged so normal validation still
            rejects it.
        """
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return "; ".join(value) or None
        return value


def _null_to_blank(value: object) -> object:
    """Return ``""`` for ``None`` and any other value unchanged."""
    return "" if value is None else value


# The planner sometimes writes ``"background": null`` for "none"; reading it as
# blank saves a repair call.
type _Background = Annotated[str, BeforeValidator(_null_to_blank)]


class DirectAnswer(BaseModel):
    """Decompose decision: answer directly without dispatching workers.

    Args:
        kind: Discriminator literal, always ``"answer"``.
        answer: The supervisor's direct answer to the query.
    """

    kind: Literal["answer"] = "answer"
    answer: str


class ClarifyingQuestion(BaseModel):
    """Decompose decision: ask the user one question before planning.

    Args:
        kind: Discriminator literal, always ``"clarify"``.
        question: The question, not blank.
    """

    kind: Literal["clarify"] = "clarify"
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ResearchPlan(BaseModel):
    """Decompose decision: research the query via a set of subtasks.

    The ``subtasks`` length cap against ``limits.max_workers`` is config-driven
    and enforced at parse time in the decompose node, not in this model.

    Args:
        kind: Discriminator literal, always ``"plan"``.
        plan: The supervisor's narrative plan for the round.
        background: A short context note every worker receives ahead of its
            subtask, since a worker never sees the user's query. Optional, and
            ``null`` reads as blank, so a plan without one costs no repair call.
        subtasks: The subtasks to dispatch this round.
    """

    kind: Literal["plan"] = "plan"
    plan: str
    background: _Background = ""
    subtasks: list[SubtaskSpec]


type ResearchDecision = Annotated[DirectAnswer | ResearchPlan, Field(discriminator="kind")]
"""The supervisor's decompose decision: answer directly or plan a research round."""

type ClarifiableDecision = Annotated[
    DirectAnswer | ResearchPlan | ClarifyingQuestion, Field(discriminator="kind")
]
"""The decompose decision when the supervisor may also ask the user a question."""


class ContinueResearch(BaseModel):
    """Assess decision: run another round with new subtasks.

    The ``subtasks`` length cap against ``limits.max_workers`` is config-driven
    and enforced at parse time in the assess node, not in this model.

    Args:
        kind: Discriminator literal, always ``"continue"``.
        plan: The supervisor's narrative plan for the next round.
        background: The context note for the new workers. When it is missing,
            blank or ``null``, the assess node reuses the previous plan's.
        subtasks: The subtasks to dispatch next round.
    """

    kind: Literal["continue"] = "continue"
    plan: str
    background: _Background = ""
    subtasks: list[SubtaskSpec]


class FinishResearch(BaseModel):
    """Assess decision: stop iterating and synthesize the report.

    Args:
        kind: Discriminator literal, always ``"done"``.
    """

    kind: Literal["done"] = "done"


type AssessDecision = Annotated[ContinueResearch | FinishResearch, Field(discriminator="kind")]
"""The supervisor's per-round assess decision: continue researching or finish."""
