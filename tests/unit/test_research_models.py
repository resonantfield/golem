"""Unit tests for golem.agent.research.models."""

import pytest
from pydantic import TypeAdapter, ValidationError

from golem.agent.research.models import (
    AssessDecision,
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
from golem.tools.provenance import SourceOrigin

_RESEARCH_DECISION = TypeAdapter(ResearchDecision)
_ASSESS_DECISION = TypeAdapter(AssessDecision)


def _subtask() -> SubtaskSpec:
    return SubtaskSpec(
        label="t",
        objective="find x",
        scope="only x",
        output_format="prose",
    )


class TestResearchDecisionUnion:
    """The decompose decision routes on ``kind``."""

    def test_answer_routes_to_direct_answer(self) -> None:
        decision = _RESEARCH_DECISION.validate_python({"kind": "answer", "answer": "42"})
        assert isinstance(decision, DirectAnswer)
        assert decision.answer == "42"

    def test_plan_routes_to_research_plan(self) -> None:
        decision = _RESEARCH_DECISION.validate_python(
            {
                "kind": "plan",
                "plan": "split the work",
                "subtasks": [_subtask().model_dump()],
            }
        )
        assert isinstance(decision, ResearchPlan)
        assert len(decision.subtasks) == 1

    def test_unknown_kind_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _RESEARCH_DECISION.validate_python({"kind": "nope"})


class TestAssessDecisionUnion:
    """The assess decision routes on ``kind``."""

    def test_continue_routes_to_continue_research(self) -> None:
        decision = _ASSESS_DECISION.validate_python(
            {
                "kind": "continue",
                "plan": "more digging",
                "subtasks": [_subtask().model_dump()],
            }
        )
        assert isinstance(decision, ContinueResearch)

    def test_done_routes_to_finish_research(self) -> None:
        decision = _ASSESS_DECISION.validate_python({"kind": "done"})
        assert isinstance(decision, FinishResearch)


class TestFrozenModels:
    """Frozen models reject mutation."""

    def test_source_is_frozen(self) -> None:
        source = Source(url="https://example.com/page")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            source.title = "changed"

    def test_finding_is_frozen(self) -> None:
        finding = Finding(subtask_id="id1", subtask="find x", content="x is 1")
        with pytest.raises(ValidationError):
            finding.content = "tampered"


class TestConstructionAndRoundTrip:
    """Core models construct with defaults and round-trip through model_dump."""

    def test_worker_result_defaults_and_round_trip(self) -> None:
        result = WorkerResult(content="done")
        assert result.uncovered == []
        assert WorkerResult.model_validate(result.model_dump()) == result

    def test_worker_result_schema_constrains_content_min_length(self) -> None:
        """WorkerResult schema: the emitted JSON schema carries minLength:1 so a schema-constrained
        finalize cannot generate empty content."""
        schema = WorkerResult.model_json_schema()
        assert schema["properties"]["content"]["minLength"] == 1

    def test_worker_result_python_validation_stays_permissive(self) -> None:
        """WorkerResult schema: the constraint is schema-only; Python validation
        still accepts empty content so the tolerant parser can represent an empty
        finding."""
        assert WorkerResult(content="").content == ""
        assert WorkerResult.model_validate({"content": ""}).content == ""

    def test_source_origin_defaults_to_unknown(self) -> None:
        """The default keeps existing construction sites and old checkpoints working."""
        source = Source(url="https://example.com/page")  # type: ignore[arg-type]
        assert source.origin is SourceOrigin.UNKNOWN
        assert Source.model_validate(source.model_dump()) == source

    def test_finding_defaults_and_round_trip(self) -> None:
        finding = Finding(
            subtask_id="id1",
            subtask="find x",
            content="x is 1",
            sources=[Source(url="https://example.com/page")],  # type: ignore[list-item]
        )
        assert finding.status is FindingStatus.OK
        assert finding.uncovered == []
        assert Finding.model_validate(finding.model_dump()) == finding

    def test_subtask_spec_round_trip(self) -> None:
        spec = _subtask()
        assert spec.source_hints is None
        assert SubtaskSpec.model_validate(spec.model_dump()) == spec

    def test_research_plan_round_trip(self) -> None:
        plan = ResearchPlan(plan="p", subtasks=[_subtask()])
        assert plan.kind == "plan"
        assert ResearchPlan.model_validate(plan.model_dump()) == plan

    def test_continue_research_round_trip(self) -> None:
        cont = ContinueResearch(plan="p", subtasks=[_subtask()])
        assert cont.kind == "continue"
        assert ContinueResearch.model_validate(cont.model_dump()) == cont


class TestFindingInvariant:
    """EMPTY and ERRORED findings carry no content (decision A)."""

    @pytest.mark.parametrize("status", [FindingStatus.EMPTY, FindingStatus.ERRORED])
    def test_contentless_status_with_content_raises(self, status: FindingStatus) -> None:
        with pytest.raises(ValidationError):
            Finding(subtask_id="id1", subtask="find x", content="text from memory", status=status)

    @pytest.mark.parametrize("status", [FindingStatus.EMPTY, FindingStatus.ERRORED])
    @pytest.mark.parametrize("content", ["", "  \n"])
    def test_contentless_status_accepts_empty_and_whitespace(
        self, status: FindingStatus, content: str
    ) -> None:
        finding = Finding(subtask_id="id1", subtask="find x", content=content, status=status)
        assert finding.status is status
        assert finding.content == content

    @pytest.mark.parametrize("status", [FindingStatus.OK, FindingStatus.PARTIAL])
    def test_contentful_statuses_accept_content(self, status: FindingStatus) -> None:
        finding = Finding(subtask_id="id1", subtask="find x", content="x is 1", status=status)
        assert finding.content == "x is 1"

    def test_validator_message_omits_content(self) -> None:
        secret = "an unsourced paragraph that must never be echoed into a log"
        with pytest.raises(ValidationError) as excinfo:
            Finding(subtask_id="id1", subtask="find x", content=secret, status=FindingStatus.EMPTY)
        messages = [err["msg"] for err in excinfo.value.errors(include_input=False)]
        assert len(messages) == 1
        assert "empty finding must not carry content" in messages[0]
        assert f"({len(secret)} chars)" in messages[0]
        assert secret not in messages[0]


# ---------------------------------------------------------------------------
# SubtaskSpec.source_hints accepts a list of strings
# ---------------------------------------------------------------------------


def _spec_with(**extra: object) -> SubtaskSpec:
    return SubtaskSpec.model_validate(
        {"label": "t", "objective": "o", "scope": "s", "output_format": "f", **extra}
    )


def test_source_hints_string_is_kept() -> None:
    assert _spec_with(source_hints="official sites").source_hints == "official sites"


def test_source_hints_list_is_joined() -> None:
    spec = _spec_with(source_hints=["knesset.gov.il", "Times of Israel"])
    assert spec.source_hints == "knesset.gov.il; Times of Israel"


def test_source_hints_empty_list_becomes_none() -> None:
    assert _spec_with(source_hints=[]).source_hints is None


def test_source_hints_missing_is_none() -> None:
    assert _spec_with().source_hints is None


@pytest.mark.parametrize("bad", [5, {"a": "b"}, ["ok", 3], [["nested"]]])
def test_source_hints_other_types_still_fail(bad: object) -> None:
    with pytest.raises(ValidationError):
        _spec_with(source_hints=bad)


def test_plan_with_list_source_hints_validates_without_a_repair() -> None:
    raw = (
        '{"kind": "plan", "plan": "p", "subtasks": [{"label": "t", "objective": "o", '
        '"scope": "s", "output_format": "f", "source_hints": ["a", "b"]}]}'
    )
    decision = _RESEARCH_DECISION.validate_json(raw)
    assert isinstance(decision, ResearchPlan)
    assert decision.subtasks[0].source_hints == "a; b"


def test_plan_and_continue_background_is_optional() -> None:
    plan = _RESEARCH_DECISION.validate_python({"kind": "plan", "plan": "p", "subtasks": []})
    more = _ASSESS_DECISION.validate_python(
        {"kind": "continue", "plan": "p", "background": "ctx", "subtasks": []}
    )
    assert plan.background == ""
    assert more.background == "ctx"
