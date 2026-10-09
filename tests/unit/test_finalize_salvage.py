"""Tests for the finalize outcome classification and the thinking-off salvage retry.

Red-first for the finalize-salvage PR: a typed
outcome classification over the tolerant parse, one salvage retry with thinking
off when attempt 1 demonstrably failed, and the logging that evidences a run.
The admission layer is faked; scripted responses shape each attempt's outcome.
"""

import asyncio
import json
import logging

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from golem.agent.prompts import FINALIZE_SYSTEM_PROMPT
from golem.agent.research.models import FindingStatus, Source, SubtaskSpec, WorkerResult
from golem.agent.research.worker import (
    FinalizeOutcome,
    _finalize_system_prompt,
    _parse_worker_result_with_path,
    build_research_worker,
    classify_finalize,
    run_worker,
)
from golem.agent.state import AgentState
from golem.config import (
    FinalizeSettings,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
)
from golem.llm.models import TokenUsage
from golem.tools.registry import ToolRegistry

SOURCE_URL = "https://example.test/article"
SUBTASK = SubtaskSpec(
    label="markets",
    objective="Find the signal",
    scope="Only the signal",
    output_format="Prose",
)

# A finding body comfortably above the 400-char floor, as strict JSON.
LONG_CONTENT = ("finding " * 80).strip()  # 639 chars, no stub tail
OK_BODY = json.dumps({"content": LONG_CONTENT, "uncovered": []})
STUB_SHORT_BODY = json.dumps({"content": "short stub:", "uncovered": []})
STUB_LONGER_BODY = json.dumps({"content": "a somewhat longer stub body:", "uncovered": ["gap2"]})


def _dl(seconds: float = 10.0) -> float:
    return asyncio.get_running_loop().time() + seconds


def _ok_message() -> AIMessage:
    return AIMessage(
        content=OK_BODY,
        response_metadata={"finish_reason": "stop", "backend": "w", "thinking_off_sent": False},
    )


def _reasoning_only_message() -> AIMessage:
    return AIMessage(
        content="",
        additional_kwargs={"reasoning_content": "six lines of deliberation, repeated"},
        response_metadata={"finish_reason": "length", "backend": "w", "thinking_off_sent": False},
    )


def _stub_message(body: str = STUB_SHORT_BODY) -> AIMessage:
    return AIMessage(
        content=body,
        response_metadata={"finish_reason": "stop", "backend": "w", "thinking_off_sent": False},
    )


class RecordingAdmission:
    """Scripts admission.chat and records every call's keyword arguments."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    async def chat(
        self,
        role: str,
        messages: list[BaseMessage],
        *,
        tools: object = None,
        deadline: float,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls.append(
            {
                "role": role,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "top_k": top_k,
                "presence_penalty": presence_penalty,
                "thinking": thinking,
            }
        )
        return self._responses.pop(0), TokenUsage(completion_tokens=7, total_tokens=7)


class _StubWorker:
    """A compiled-graph stand-in whose ainvoke returns a fixed final state."""

    def __init__(self, final_state: AgentState) -> None:
        self._final_state = final_state

    async def ainvoke(self, state: AgentState, config: object = None) -> AgentState:
        return self._final_state


def _natural_end_state(*, sources: list[Source] | None = None) -> AgentState:
    return {
        "messages": [
            SystemMessage(content="worker system prompt"),
            HumanMessage(content="the subtask"),
            AIMessage(content="draft write-up of the finding"),
        ],
        "status_updates": [],
        "correlation_id": "c",
        "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 10},
        "sources": [Source(url=SOURCE_URL, title="Article")] if sources is None else sources,
    }


async def _run(
    admission: RecordingAdmission,
    *,
    settings: FinalizeSettings | None = None,
    sources: list[Source] | None = None,
) -> object:
    return await run_worker(
        SUBTASK,
        "s1",
        worker=_StubWorker(_natural_end_state(sources=sources)),
        admission=admission,
        deadline=_dl(),
        correlation_id="c",
        finalize_settings=settings,
    )


# ---------------------------------------------------------------------------
# Outcome classification (table-driven, pure)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "reasoning", "finish_reason", "expected"),
    [
        # A real paragraph, finish stop -> OK.
        ("p" * 1400, None, "stop", FinalizeOutcome.OK),
        # No content, the model spent the budget thinking -> REASONING_ONLY.
        ("", "deliberation", "length", FinalizeOutcome.REASONING_ONLY),
        # No content and no reasoning at a length stop is still REASONING_ONLY.
        ("", None, "length", FinalizeOutcome.REASONING_ONLY),
        # A truncated finding: 247 chars ending in a colon -> STUB.
        ("x" * 246 + ":", None, "stop", FinalizeOutcome.STUB),
        # The floor is exact: 399 chars is a STUB, 400 is OK.
        ("y" * 399, None, "stop", FinalizeOutcome.STUB),
        ("y" * 400, None, "stop", FinalizeOutcome.OK),
        # A bullet opener tail is a STUB whatever the length.
        ("z" * 500 + " - ", None, "stop", FinalizeOutcome.STUB),
        # Ordinary prose ending in a year or figure is NOT a stub: the tail
        # pattern must not match digits plus a period.
        ("z" * 500 + " in 2025.", None, "stop", FinalizeOutcome.OK),
        ("z" * 500 + " at 4,500.", None, "stop", FinalizeOutcome.OK),
    ],
)
def test_classify_finalize_table(
    content: str, reasoning: str | None, finish_reason: str | None, expected: FinalizeOutcome
) -> None:
    result = WorkerResult(content=content, uncovered=[])
    got = classify_finalize(result, reasoning=reasoning, finish_reason=finish_reason, floor=400)
    assert got is expected


def test_parse_path_reported_per_stage() -> None:
    """The tolerant parser reports which stage produced the result."""
    strict = _parse_worker_result_with_path('{"content": "a", "uncovered": []}')
    assert strict[1] == "strict"
    fenced = _parse_worker_result_with_path('```json\n{"content": "a", "uncovered": []}\n```')
    assert fenced[1] == "fenced"
    brace = _parse_worker_result_with_path('noise {"content": "a", "uncovered": []} noise')
    assert brace[1] == "brace"
    prose = _parse_worker_result_with_path("just plain prose, no json")
    assert prose[1] == "prose"


# ---------------------------------------------------------------------------
# Salvage flow
# ---------------------------------------------------------------------------


async def test_attempt_one_ok_is_one_call_with_thinking_default() -> None:
    admission = RecordingAdmission([_ok_message()])
    finding = await _run(admission)
    assert len(admission.calls) == 1
    assert admission.calls[0]["thinking"] is True
    assert finding.status is FindingStatus.OK  # type: ignore[attr-defined]
    assert finding.content == LONG_CONTENT  # type: ignore[attr-defined]


async def test_finalize_call_carries_settings_sampling() -> None:
    settings = FinalizeSettings()
    admission = RecordingAdmission([_ok_message()])
    await _run(admission, settings=settings)
    call = admission.calls[0]
    assert call["temperature"] == settings.temperature
    assert call["max_tokens"] == settings.max_tokens
    assert call["top_p"] == settings.top_p
    assert call["top_k"] == settings.top_k
    assert call["presence_penalty"] == settings.presence_penalty


async def test_reasoning_only_then_ok_salvages_with_thinking_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    admission = RecordingAdmission([_reasoning_only_message(), _ok_message()])
    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        finding = await _run(admission)

    assert len(admission.calls) == 2
    assert admission.calls[0]["thinking"] is True
    assert admission.calls[1]["thinking"] is False
    # Identical messages and schema on the retry.
    assert [type(m) for m in admission.calls[0]["messages"]] == [
        type(m) for m in admission.calls[1]["messages"]
    ]
    assert finding.status is FindingStatus.OK  # type: ignore[attr-defined]
    salvage = next(r for r in caplog.records if r.getMessage() == "finalize salvage")
    assert salvage.__dict__["from_outcome"] == "reasoning_only"
    assert salvage.__dict__["to_outcome"] == "ok"
    assert salvage.__dict__["status"] == "ok"


async def test_stub_then_stub_is_partial_with_the_longer_content() -> None:
    admission = RecordingAdmission(
        [_stub_message(STUB_SHORT_BODY), _stub_message(STUB_LONGER_BODY)]
    )
    finding = await _run(admission)
    assert len(admission.calls) == 2
    assert finding.status is FindingStatus.PARTIAL  # type: ignore[attr-defined]
    assert finding.content == "a somewhat longer stub body:"  # type: ignore[attr-defined]
    # uncovered rides with whichever attempt produced the accepted content.
    assert finding.uncovered == ["gap2"]  # type: ignore[attr-defined]


async def test_reasoning_only_twice_is_empty() -> None:
    admission = RecordingAdmission([_reasoning_only_message(), _reasoning_only_message()])
    finding = await _run(admission)
    assert len(admission.calls) == 2
    assert finding.status is FindingStatus.EMPTY  # type: ignore[attr-defined]
    assert finding.content == ""  # type: ignore[attr-defined]


async def test_second_reasoning_only_falls_back_to_attempt_one_stub_content() -> None:
    # Attempt 1 produced stub content, attempt 2 nothing: the stub is kept, PARTIAL.
    admission = RecordingAdmission([_stub_message(STUB_SHORT_BODY), _reasoning_only_message()])
    finding = await _run(admission)
    assert finding.status is FindingStatus.PARTIAL  # type: ignore[attr-defined]
    assert finding.content == "short stub:"  # type: ignore[attr-defined]


async def test_salvage_retry_off_maps_stub_to_partial_after_one_call() -> None:
    admission = RecordingAdmission([_stub_message()])
    finding = await _run(admission, settings=FinalizeSettings(salvage_retry=False))
    assert len(admission.calls) == 1
    assert finding.status is FindingStatus.PARTIAL  # type: ignore[attr-defined]


async def test_salvage_retry_off_maps_reasoning_only_to_empty() -> None:
    admission = RecordingAdmission([_reasoning_only_message()])
    finding = await _run(admission, settings=FinalizeSettings(salvage_retry=False))
    assert len(admission.calls) == 1
    assert finding.status is FindingStatus.EMPTY  # type: ignore[attr-defined]


async def test_stub_with_no_sources_stays_empty() -> None:
    # The salvage PARTIAL mapping is a ceiling, not a floor: the M2 rule that a
    # finding with no sources is EMPTY still applies.
    admission = RecordingAdmission([_stub_message(), _stub_message()])
    finding = await _run(admission, sources=[])
    assert finding.status is FindingStatus.EMPTY  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Logging: the per-attempt evidence mechanism
# ---------------------------------------------------------------------------


async def test_finalize_attempt_event_carries_the_specified_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    admission = RecordingAdmission([_reasoning_only_message(), _ok_message()])
    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        await _run(admission)

    attempts = [r for r in caplog.records if r.getMessage() == "finalize attempt"]
    assert [r.__dict__["attempt"] for r in attempts] == [1, 2]
    first, second = attempts
    assert first.__dict__["outcome"] == "reasoning_only"
    assert first.__dict__["finish_reason"] == "length"
    assert first.__dict__["reasoning_chars"] > 0
    assert first.__dict__["content_chars"] == 0
    assert first.__dict__["completion_tokens"] == 7
    assert first.__dict__["backend"] == "w"
    assert first.__dict__["thinking_off_sent"] is False
    assert first.__dict__["parse_path"] == "prose"
    assert second.__dict__["outcome"] == "ok"
    assert second.__dict__["content_chars"] == len(LONG_CONTENT)
    assert second.__dict__["parse_path"] == "strict"


async def test_salvage_event_only_when_attempt_two_ran(
    caplog: pytest.LogCaptureFixture,
) -> None:
    admission = RecordingAdmission([_ok_message()])
    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        await _run(admission)
    assert not [r for r in caplog.records if r.getMessage() == "finalize salvage"]


async def test_worker_stopping_carries_terminal_finish_reason_and_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The loop-end event reports the last loop turn's finish_reason and
    completion tokens, so a run log can verify the 8K loop cap is not being hit."""
    config = TopologyConfig(
        display_name="Research",
        builder="research",
        stream_thinking=False,
        role_backends={"supervisor": "sup", "worker": ["w"]},
        limits=ResearchLimits(
            supervisor=ResearchRoleBudget(
                max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
            ),
            worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
            max_workers=9,
            max_rounds=4,
            max_wall_clock_seconds=600,
            max_call_retries=2,
        ),
    )
    loop_turn = AIMessage(
        content='{"content": "done", "uncovered": []}',
        response_metadata={"finish_reason": "stop"},
    )
    admission = RecordingAdmission([loop_turn, _ok_message()])
    worker = build_research_worker(ToolRegistry(), admission, config)

    with caplog.at_level(logging.INFO, logger="golem.agent.research.worker"):
        await run_worker(
            SUBTASK, "s1", worker=worker, admission=admission, deadline=_dl(), correlation_id="c"
        )

    stop = next(r for r in caplog.records if r.getMessage() == "worker stopping")
    assert stop.__dict__["terminal_finish_reason"] == "stop"
    assert stop.__dict__["terminal_completion_tokens"] == 7


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_finalize_prompt_contains_schema_and_draft_sentence() -> None:
    schema = WorkerResult.model_json_schema()
    prompt = _finalize_system_prompt(schema)
    assert json.dumps(schema) in prompt
    assert "Your final message in the transcript is your draft." in prompt
    # The constant itself carries the exact sentence and the schema slot.
    assert "Your final message in the transcript is your draft." in FINALIZE_SYSTEM_PROMPT
    assert "{schema}" in FINALIZE_SYSTEM_PROMPT


def test_worker_result_schema_keeps_min_length_on_content() -> None:
    schema = WorkerResult.model_json_schema()
    assert schema["properties"]["content"]["minLength"] == 1
