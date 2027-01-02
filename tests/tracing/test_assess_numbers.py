"""The ``research.assess`` span records the wall clock behind its time guards."""

import asyncio
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from golem import tracing
from golem.agent.research.graph import _DISPATCH_FLOOR_SECONDS, assess
from golem.config import ResearchLimits, ResearchRoleBudget
from golem.status import CollectingStatusEmitter
from tests.tracing.support import MemoryTracing, attrs

LIMITS = ResearchLimits(
    supervisor=ResearchRoleBudget(max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000),
    worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
    max_workers=3,
    max_rounds=4,
    max_wall_clock_seconds=600,
    max_call_retries=2,
)


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime, shut down after the test."""
    memory = MemoryTracing()
    yield memory
    memory.close()


class _NoAdmission:
    """An admission router a guarded assess must never reach."""

    async def chat(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("a guard should have stopped assess before any model call")


async def _guarded_assess(
    mem: MemoryTracing, *, seconds_left: float, round_no: int = 1
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """Run ``assess`` under a ``research.assess`` span with a chosen deadline."""
    state: dict[str, Any] = {
        "round": round_no,
        "deadline": asyncio.get_running_loop().time() + seconds_left,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "messages": [],
        "findings": [],
        "golem_md": "",
        "date_line": "",
    }
    with mem.request(), tracing.span("research.assess", kind=tracing.CHAIN):
        update = await assess(
            state,  # type: ignore[arg-type]
            admission=_NoAdmission(),  # type: ignore[arg-type]
            limits=LIMITS,
            emitter=CollectingStatusEmitter(),
        )
    return attrs(mem.one("research.assess")), update


class TestAssessGuardNumbers:
    """Both numbers are present whichever guard fires."""

    async def test_deadline_guard_records_a_negative_remainder(self, mem: MemoryTracing) -> None:
        got, update = await _guarded_assess(mem, seconds_left=-30.0)
        assert update["stopped_on_limit"] is True
        assert got["golem.assess.guard"] == "deadline"
        assert isinstance(got["golem.assess.seconds_remaining"], float)
        assert -31.0 < got["golem.assess.seconds_remaining"] <= -30.0
        assert got["golem.assess.dispatch_floor_seconds"] == _DISPATCH_FLOOR_SECONDS

    async def test_dispatch_floor_guard_records_the_remainder(self, mem: MemoryTracing) -> None:
        got, update = await _guarded_assess(mem, seconds_left=45.0)
        assert update["stopped_on_limit"] is True
        assert got["golem.assess.guard"] == "dispatch_floor"
        assert 44.0 < got["golem.assess.seconds_remaining"] <= 45.0
        assert got["golem.assess.dispatch_floor_seconds"] == _DISPATCH_FLOOR_SECONDS

    async def test_round_cap_guard_records_the_numbers_too(self, mem: MemoryTracing) -> None:
        got, _ = await _guarded_assess(mem, seconds_left=500.0, round_no=4)
        assert got["golem.assess.guard"] == "round_cap"
        assert 499.0 < got["golem.assess.seconds_remaining"] <= 500.0
        assert got["golem.assess.dispatch_floor_seconds"] == _DISPATCH_FLOOR_SECONDS

    async def test_untraced_assess_decides_the_same(self, mem: MemoryTracing) -> None:
        _, traced = await _guarded_assess(mem, seconds_left=45.0)
        assert tracing.is_active() is False
        state: dict[str, Any] = {
            "round": 1,
            "deadline": asyncio.get_running_loop().time() + 45.0,
            "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        }
        untraced = await assess(
            state,  # type: ignore[arg-type]
            admission=_NoAdmission(),  # type: ignore[arg-type]
            limits=LIMITS,
            emitter=CollectingStatusEmitter(),
        )
        assert untraced == traced
