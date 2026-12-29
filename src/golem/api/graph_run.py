"""One graph run and the end of its checkpointer thread.

A request's checkpoints are of no use once its reply is made: the next request
runs under a new thread id. So the thread is deleted when the request is over.
That is only safe when the graph can no longer write to it, and a request that is
cancelled ends before its graph does: LangGraph saves the state of the nodes it
stops from background tasks of its own.

The graph therefore runs in a task of its own. A cancelled request does not reach
into it (a response's cancel scope cancels again and again, which would cut
LangGraph's own shutdown short). Instead :meth:`GraphRun.close` cancels it once,
waits for every task the run started, and only then deletes the thread.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from contextlib import aclosing
from contextvars import ContextVar, copy_context
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

logger = logging.getLogger(__name__)

# The run a task belongs to. Every task started within a run inherits it.
_RUN: ContextVar["GraphRun | None"] = ContextVar("golem_graph_run", default=None)

# The event loop holds only weak references to its tasks.
_deletes: set[asyncio.Task[None]] = set()


class GraphRun:
    """Runs a compiled graph once and deletes its checkpointer thread afterwards.

    Call :meth:`invoke` or :meth:`events` once, read the final state if needed, and
    call :meth:`close` in a ``finally``.

    Args:
        graph: The compiled LangGraph graph.
        config: The run's LangGraph config.
        thread_id: The checkpointer thread named in ``config``.
        correlation_id: The request's correlation id, for the log.
    """

    def __init__(
        self,
        graph: Any,  # noqa: ANN401 -- compiled LangGraph type is not exported from the public API
        config: dict[str, Any],
        *,
        thread_id: str,
        correlation_id: str,
    ) -> None:
        self._graph = graph
        self._config = config
        self._thread_id = thread_id
        self._correlation_id = correlation_id
        self._task: asyncio.Task[Any] | None = None

    def _start(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Start the graph in its own task, in a context that names this run."""
        context = copy_context()
        context.run(_RUN.set, self)
        self._task = asyncio.create_task(work, context=context)
        return self._task

    async def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run the graph to its end.

        Args:
            state: The initial state.

        Returns:
            The final state. Whatever the graph raises is raised here.
        """
        result: dict[str, Any] = await asyncio.shield(
            self._start(self._graph.ainvoke(state, config=self._config))
        )
        return result

    async def events(self, state: dict[str, Any]) -> AsyncIterator[Any]:
        """Run the graph and yield what its nodes write to the custom stream.

        Args:
            state: The initial state.

        Yields:
            The events, in order. Whatever the graph raises is raised here, after
            the events that came before it.
        """
        # One place only, so a client that reads slowly still slows the graph down.
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
        task = self._start(self._feed(queue, state))
        while True:
            try:
                event = await queue.get()
            except asyncio.QueueShutDown:
                break
            yield event
        await asyncio.shield(task)

    async def _feed(self, queue: asyncio.Queue[Any], state: dict[str, Any]) -> None:
        """Move the graph's events into ``queue`` and shut it down at the end."""
        try:
            # Closed here and not by the garbage collector, so that LangGraph has
            # finished its shutdown when this task ends.
            async with aclosing(
                self._graph.astream(state, self._config, stream_mode="custom")
            ) as events:
                async for event in events:
                    await queue.put(event)
        finally:
            queue.shutdown()

    def close(self) -> None:
        """Stop the run if it is still going and delete its thread, in the background.

        Returns at once, so neither a slow nor a failed delete touches the reply,
        and a request that is being cancelled can still call it.
        """
        if self._task is None:
            return
        delete = asyncio.create_task(self._delete_thread(self._task))
        _deletes.add(delete)
        delete.add_done_callback(self._deleted)

    async def _delete_thread(self, task: asyncio.Task[Any]) -> None:
        """Wait until nothing of the run is left, then delete its thread."""
        if not task.done():
            task.cancel()
        await asyncio.wait({task})
        if not task.cancelled():
            # The request read the outcome itself, unless it was cancelled first.
            # Asking for it keeps asyncio from reporting it as never retrieved.
            task.exception()
        # LangGraph does not wait for the writes it makes for cancelled nodes.
        while left := [t for t in asyncio.all_tasks() if t.get_context().get(_RUN) is self]:
            await asyncio.wait(left)
        checkpointer = getattr(self._graph, "checkpointer", None)
        if isinstance(checkpointer, BaseCheckpointSaver):
            await checkpointer.adelete_thread(self._thread_id)

    def _deleted(self, delete: asyncio.Task[None]) -> None:
        """Log a delete that failed."""
        _deletes.discard(delete)
        if delete.cancelled():  # the server is shutting down
            return
        error = delete.exception()
        if error is not None:
            logger.error(
                "checkpoint delete failed",
                exc_info=error,
                extra={"thread_id": self._thread_id, "correlation_id": self._correlation_id},
            )
