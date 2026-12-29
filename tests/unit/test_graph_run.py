"""Tests for ``GraphRun``: the thread is deleted only when nothing can write to it."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver

from golem.api.graph_run import GraphRun

THREAD = "thread"
CONFIG = {"configurable": {"thread_id": THREAD, "checkpoint_ns": "", "checkpoint_id": "1"}}


class _LateWriter:
    """A graph that, when it ends, leaves a chain of two background writes."""

    def __init__(self) -> None:
        self.checkpointer = MemorySaver()
        self.started = asyncio.Event()
        self.writes = 0
        self._tasks: list[asyncio.Task[None]] = []

    async def _write(self, *, again: bool) -> None:
        await asyncio.sleep(0.02)
        await self.checkpointer.aput_writes(CONFIG, [("c", "v")], "task")  # type: ignore[arg-type]
        self.writes += 1
        if again:
            self._tasks.append(asyncio.create_task(self._write(again=False)))

    async def ainvoke(self, state: object, config: object) -> dict[str, Any]:
        try:
            self.started.set()
            await asyncio.sleep(0 if state else 30)
            return {"messages": []}
        finally:
            self._tasks.append(asyncio.create_task(self._write(again=True)))

    async def astream(
        self, state: object, config: object, stream_mode: str
    ) -> AsyncIterator[object]:
        yield "event"
        await self.ainvoke(state, config)


@pytest.mark.parametrize("finishes", [True, False], ids=["finished", "cancelled"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "blocking"])
async def test_the_delete_waits_for_every_task_the_run_left(stream: bool, finishes: bool) -> None:
    graph = _LateWriter()
    run = GraphRun(graph, CONFIG, thread_id=THREAD, correlation_id="cid")
    state: dict[str, Any] = {"go": True} if finishes else {}

    async def request() -> None:
        try:
            if stream:
                assert [event async for event in run.events(state)] == ["event"]
            else:
                await run.invoke(state)
        finally:
            run.close()

    task = asyncio.create_task(request())
    await graph.started.wait()
    if not finishes:
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert graph.writes == 0  # close() does not hold the request up
    await asyncio.sleep(0.15)
    assert graph.writes == 2
    assert not graph.checkpointer.writes


async def test_closing_a_run_that_never_started_does_nothing() -> None:
    graph = _LateWriter()
    before = asyncio.all_tasks()
    GraphRun(graph, CONFIG, thread_id=THREAD, correlation_id="cid").close()
    assert asyncio.all_tasks() == before
