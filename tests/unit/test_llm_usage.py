"""Tests for golem.llm.usage: the request-scoped token usage tally."""

import asyncio

from golem.llm import usage as usage_module
from golem.llm.models import TokenUsage
from golem.llm.usage import activate_usage_tally, deactivate_usage_tally, record_usage


def test_record_usage_is_a_noop_without_an_active_tally() -> None:
    # A call made outside any request (a test, a background caller) has no tally
    # to land in. There must be no process-wide default tally silently absorbing
    # such calls, so the context variable itself must hold nothing.
    assert usage_module._TALLY.get() is None  # noqa: SLF001 -- assert no default tally
    record_usage(TokenUsage(prompt_tokens=5, completion_tokens=1, total_tokens=6))
    assert usage_module._TALLY.get() is None  # noqa: SLF001


def test_tally_sums_calls_and_derives_total_from_the_split() -> None:
    tally, token = activate_usage_tally()
    try:
        record_usage(TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120))
        # A backend total that disagrees with its own split is not trusted: the
        # reported total is always prompt + completion.
        record_usage(TokenUsage(prompt_tokens=50, completion_tokens=5, total_tokens=999))
    finally:
        deactivate_usage_tally(token)

    snapshot = tally.snapshot()
    assert (snapshot.prompt_tokens, snapshot.completion_tokens) == (150, 25)
    assert snapshot.total_tokens == 175
    assert tally.llm_calls == 2


def test_tally_counts_calls_that_reported_no_usage() -> None:
    # The client maps a missing usage object to zeros, so an all-zero record is a
    # backend that reported nothing, not a free call. It is counted, not hidden.
    tally, token = activate_usage_tally()
    try:
        record_usage(TokenUsage())
        record_usage(TokenUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12))
    finally:
        deactivate_usage_tally(token)

    assert tally.llm_calls == 2
    assert tally.calls_without_usage == 1
    assert tally.snapshot().total_tokens == 12


async def test_tally_is_shared_by_tasks_gathered_inside_the_request() -> None:
    # Research workers run as gathered tasks, each with a copied context. The
    # copy holds the same tally object, so every worker's calls land in it.
    tally, token = activate_usage_tally()

    async def worker() -> None:
        await asyncio.sleep(0)
        record_usage(TokenUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11))

    try:
        await asyncio.gather(worker(), worker(), worker())
    finally:
        deactivate_usage_tally(token)

    assert tally.llm_calls == 3
    assert tally.snapshot().total_tokens == 33


async def test_concurrent_requests_get_isolated_tallies() -> None:
    async def request(prompt_tokens: int) -> int:
        tally, token = activate_usage_tally()
        try:
            await asyncio.sleep(0)
            record_usage(TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=0))
            await asyncio.sleep(0)
        finally:
            deactivate_usage_tally(token)
        return tally.snapshot().prompt_tokens

    assert await asyncio.gather(request(7), request(40)) == [7, 40]


def test_deactivate_stops_recording_into_the_tally() -> None:
    tally, token = activate_usage_tally()
    deactivate_usage_tally(token)

    record_usage(TokenUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11))

    assert tally.llm_calls == 0
    assert usage_module._TALLY.get() is None  # noqa: SLF001 -- the prior (empty) state
