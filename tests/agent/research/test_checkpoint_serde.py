"""Checkpoint-serde regression tests for the research data contracts.

These tests exercise the exact seam that failed in production: langgraph's
``JsonPlusSerializer`` serializing research state that carries ``Source`` /
``Finding`` objects. The serializer is used by ``MemorySaver``, so a value that
cannot round-trip here is the value that crashes the Pregel loop at checkpoint
time and destroys the finished report.

``test_sourced_finding_roundtrips`` is the regression for the v0.2.1 bug: a
``Finding`` with a real source must survive ``dumps_typed`` -> ``loads_typed``.
The others guard the full research-state shape and the quick-topology
``list[Source]`` shape, and pin the ``Source.url`` validation contract.

The default ``JsonPlusSerializer()`` is used deliberately (``pickle_fallback``
off), matching the bare ``MemorySaver`` the graphs compile with, so the msgpack
path is what is under test rather than a pickle escape hatch.
"""

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import HttpUrl, TypeAdapter, ValidationError

from golem.agent.research.models import (
    Finding,
    FindingStatus,
    ResearchPlan,
    Source,
    SubtaskSpec,
)
from golem.tools.provenance import SourceOrigin


def test_sourced_finding_roundtrips() -> None:
    """A Finding carrying a fetched Source survives a checkpoint round-trip.

    This is the regression test for the production crash: on the pre-fix code
    (``Source.url`` typed ``HttpUrl``) ``dumps_typed`` raises
    ``TypeError: Type is not msgpack serializable: Finding``.
    """
    serde = JsonPlusSerializer()
    finding = Finding(
        subtask_id="subtask-1",
        subtask="Investigate the topic",
        content="A summarized answer.",
        sources=[Source(url="https://example.test/article", title="Article")],
        status=FindingStatus.OK,
        uncovered=["a remaining angle"],
    )

    restored = serde.loads_typed(serde.dumps_typed(finding))

    assert restored == finding


def test_full_research_state_shape_roundtrips() -> None:
    """A dict shaped like ResearchState round-trips through the serde seam.

    Mixes a sourced, a sourceless, and an errored finding alongside a plan, a
    report string, and a round counter. This is the CI guard: any future
    non-msgpack-native type added to research state fails here, not in
    production.
    """
    serde = JsonPlusSerializer()
    state = {
        "findings": [
            Finding(
                subtask_id="1",
                subtask="sourced",
                content="answer with a source",
                sources=[Source(url="https://a.test/1", title="A")],
                status=FindingStatus.OK,
            ),
            Finding(
                subtask_id="2",
                subtask="sourceless",
                content="answer without a source",
                sources=[],
                status=FindingStatus.EMPTY,
            ),
            Finding(
                subtask_id="3",
                subtask="errored",
                content="",
                sources=[],
                status=FindingStatus.ERRORED,
            ),
        ],
        "plan": ResearchPlan(
            plan="the plan",
            subtasks=[
                SubtaskSpec(
                    label="L",
                    objective="objective",
                    scope="scope",
                    output_format="prose",
                )
            ],
        ),
        "report": "The report body with a citation [1].",
        "round": 2,
    }

    restored = serde.loads_typed(serde.dumps_typed(state))

    assert restored == state


def test_agentstate_sources_roundtrip() -> None:
    """A bare list[Source] round-trips (the quick-topology AgentState shape)."""
    serde = JsonPlusSerializer()
    sources = [
        Source(url="https://a.test/1", title="A"),
        Source(url="https://b.test/2"),
    ]

    restored = serde.loads_typed(serde.dumps_typed(sources))

    assert restored == sources


def test_sourced_finding_with_origin_roundtrips(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``Source.origin`` survives a checkpoint round-trip with its enum identity.

    ``StrEnum`` members are ``str`` instances and the value rides the msgpack path
    cleanly. langgraph does log "Deserializing unregistered type" for
    ``SourceOrigin``, but that warning is not specific to this field: it fires for
    every non-builtin in research state, including the ``FindingStatus`` enum that
    has shipped on this same model since M2, and ``Finding`` itself. So the test
    asserts parity rather than silence: ``origin`` must be no worse than the
    ``status`` enum beside it. Typing the field as a ``Literal`` (the spec's 5.5
    fallback) would silence one of those three warnings and leave the checkpoint
    just as blocked if langgraph ever enforces the allowlist, at the cost of
    diverging the field's type from the enum used everywhere else.

    langgraph warns once per type process-wide, so the dedup set is reset first;
    otherwise an earlier test could mask the comparison.
    """
    import logging

    from langgraph.checkpoint.serde import jsonplus

    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())
    serde = JsonPlusSerializer()
    finding = Finding(
        subtask_id="subtask-1",
        subtask="Investigate the topic",
        content="A summarized answer.",
        sources=[
            Source(
                url="https://example.test/article",
                title="Article",
                origin=SourceOrigin.SEARCHED,
            )
        ],
        status=FindingStatus.OK,
    )

    with caplog.at_level(logging.WARNING, logger=jsonplus.logger.name):
        restored = serde.loads_typed(serde.dumps_typed(finding))

    assert restored == finding
    assert restored.sources[0].origin is SourceOrigin.SEARCHED

    unregistered = " ".join(
        record.getMessage()
        for record in caplog.records
        if "Deserializing unregistered type" in record.getMessage()
    )
    # Parity: the new enum warns exactly when the pre-existing one does.
    assert ("SourceOrigin" in unregistered) == ("FindingStatus" in unregistered), unregistered


def test_source_url_validation_rejects_invalid() -> None:
    """Non-URL and non-HTTP(S) inputs still raise ValidationError."""
    with pytest.raises(ValidationError):
        Source(url="not a url")
    with pytest.raises(ValidationError):
        Source(url="ftp://example.test/file")


def test_source_url_accepts_str_and_httpurl() -> None:
    """str and HttpUrl inputs produce the same stored str; Source stays frozen."""
    http_url = TypeAdapter(HttpUrl).validate_python("https://example.test/article")
    from_str = Source(url="https://example.test/article")
    from_httpurl = Source(url=http_url)

    assert isinstance(from_str.url, str)
    assert from_str.url == from_httpurl.url
    # Frozen and hashable: equal sources collapse in a set.
    assert len({from_str, from_httpurl}) == 1

    with pytest.raises(ValidationError):
        from_str.url = "https://other.test/"
