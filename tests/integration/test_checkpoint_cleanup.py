"""Every request's checkpointer thread is deleted once the request is over.

Requests go through the app with the model servers mocked. The checkpointer's
writes are slowed down, so a delete that does not wait for the graph's last write
leaves something behind.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import respx
from langgraph.checkpoint.memory import MemorySaver

from golem.agent.research import graph as research_graph
from golem.exceptions import LLMClientError
from tests.integration.test_research_chat import (
    DONE,
    EARLY,
    _Backends,
    _chunks,
    _content,
    _plan,
    _user,
)
from tests.tracing.test_trace_tree import (
    CHAT,
    SUP_URL,
    WRK_URL,
    _App,
    _config,
    _open_app,
    _reply,
)

TOPOLOGIES = ["quick", "research"]
STREAM = pytest.mark.parametrize("stream", [True, False], ids=["stream", "blocking"])
Message = dict[str, Any]


class _Saver:
    """A graph's own checkpointer, with slow writes and a log of what it did."""

    def __init__(self, saver: MemorySaver, monkeypatch: pytest.MonkeyPatch) -> None:
        self.saver = saver
        self.log: list[tuple[str, str]] = []
        for name in ("aput", "aput_writes", "aget_tuple", "adelete_thread"):
            monkeypatch.setattr(saver, name, self._logged(name, getattr(saver, name)))

    def _logged(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        async def call(first: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if name in ("aput", "aput_writes"):
                await asyncio.sleep(0.01)
            thread = first if isinstance(first, str) else first["configurable"]["thread_id"]
            self.log.append((name, thread))
            return await method(first, *args, **kwargs)

        return call

    def kept(self) -> set[str]:
        """The threads the checkpointer still holds anything for."""
        rows = [*self.saver.writes, *self.saver.blobs]
        return {*self.saver.storage, *(row[0] for row in rows)}

    async def assert_deleted(self) -> None:
        """The run wrote, and its delete came once, after its last read and write."""
        async with asyncio.timeout(3):
            while not any(name == "adelete_thread" for name, _ in self.log):
                await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)  # room for a write that comes too late
        assert any(name == "aput" for name, _ in self.log)
        assert [name for name, _ in self.log].count("adelete_thread") == 1
        assert self.log[-1][0] == "adelete_thread"
        assert len({thread for _, thread in self.log}) == 1
        assert self.kept() == set()


@asynccontextmanager
async def _app(
    topology: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[_App, _Saver]]:
    async with _open_app(_config()) as app:
        yield app, _Saver(_asgi(app).state.graphs[topology].checkpointer, monkeypatch)


def _asgi(app: _App) -> Any:  # noqa: ANN401
    transport = app.client._transport
    assert isinstance(transport, httpx.ASGITransport)
    return transport.app


async def _ask(app: _App, topology: str, *, stream: bool) -> httpx.Response:
    if topology == "research":
        backends = _Backends([_plan("alpha"), DONE, "The report [1]."], ("alpha",), _reply(EARLY))
        return await backends.ask(app, [_user("Which one?")], stream=stream)
    with respx.mock as mock:
        mock.post(WRK_URL).mock(return_value=_reply("42"))
        body = {"model": topology, "stream": stream, "messages": [_user("Which one?")]}
        return await app.client.post(CHAT, json=body)


def _answer(response: httpx.Response, *, stream: bool) -> str:
    if stream:
        return _content(_chunks(response))
    return str(response.json()["choices"][0]["message"]["content"])


# ---------------------------------------------------------------------------
# Success, failure, timeout
# ---------------------------------------------------------------------------


@STREAM
@pytest.mark.parametrize("topology", TOPOLOGIES)
async def test_deleted_after_an_answer(
    topology: str, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _app(topology, monkeypatch) as (app, saver):
        response = await _ask(app, topology, stream=stream)
        expected = "42" if topology == "quick" else "The report [1]."
        assert expected in _answer(response, stream=stream)
        await saver.assert_deleted()


@STREAM
@pytest.mark.parametrize(
    ("outcome", "status"),
    [(httpx.Response(500, text="no"), 502), (httpx.ReadTimeout("slow"), 504)],
    ids=["failure", "timeout"],
)
async def test_deleted_after_a_failed_quick_run(
    outcome: httpx.Response | Exception,
    status: int,
    stream: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _app("quick", monkeypatch) as (app, saver):
        with respx.mock as mock:
            mock.post(WRK_URL).mock(side_effect=[outcome])
            body = {"model": "quick", "stream": stream, "messages": [_user("hi")]}
            response = await app.client.post(CHAT, json=body)
        assert response.status_code == (200 if stream else status)
        await saver.assert_deleted()


@STREAM
async def test_deleted_after_a_failed_research_run(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise LLMClientError("no", backend_name="sup", status_code=500)

    monkeypatch.setattr(research_graph, "synthesize", fail)
    async with _app("research", monkeypatch) as (app, saver):
        response = await _ask(app, "research", stream=stream)
        assert response.status_code == (200 if stream else 502)
        await saver.assert_deleted()


# ---------------------------------------------------------------------------
# The client goes away
# ---------------------------------------------------------------------------


class _Leaver:
    """An ASGI client that disconnects from a streamed request."""

    def __init__(self, topology: str) -> None:
        self.leave = asyncio.Event()
        self.chunks: list[str] = []
        self._topology = topology
        self._sent = False

    async def receive(self) -> dict[str, Any]:
        if not self._sent:
            self._sent = True
            body = {"model": self._topology, "stream": True, "messages": [_user("Which one?")]}
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await self.leave.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: dict[str, Any]) -> None:
        self.chunks.append(bytes(message.get("body", b"")).decode())

    async def request(self, app: _App) -> None:
        """Run the request the way uvicorn does, until the app returns."""
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "path": CHAT,
            "raw_path": CHAT.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1),
            "server": ("test", 80),
            "scheme": "http",
        }
        async with asyncio.timeout(3):
            await _asgi(app)(scope, self.receive, self.send)


class _StuckReader(_Leaver):
    """A client that stops reading at the first body chunk and then leaves."""

    async def send(self, message: dict[str, Any]) -> None:
        await super().send(message)
        if message.get("body"):
            self.leave.set()
            await asyncio.sleep(30)


@pytest.mark.parametrize("topology", TOPOLOGIES)
async def test_deleted_when_the_client_leaves_during_a_model_call(
    topology: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _Leaver(topology)
    cancelled = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        client.leave.set()
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()
        raise AssertionError("not reached")

    async with _app(topology, monkeypatch) as (app, saver):
        with respx.mock(assert_all_called=False) as mock:
            # Quick hangs in its own call; research in a worker's, one graph deeper.
            mock.post(SUP_URL).mock(side_effect=_Backends([_plan("alpha")])._on_supervisor)
            mock.post(WRK_URL).mock(side_effect=hang)
            await client.request(app)
            await saver.assert_deleted()
        assert cancelled.is_set()  # the run was stopped, not left to finish


async def test_deleted_when_the_client_leaves_without_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _app("quick", monkeypatch) as (app, saver):
        with respx.mock(assert_all_called=False) as mock:
            mock.post(WRK_URL).mock(return_value=_reply("42"))
            await _StuckReader("quick").request(app)
            await saver.assert_deleted()


@pytest.mark.parametrize("topology", TOPOLOGIES)
async def test_deleted_when_a_blocking_request_is_cancelled(
    topology: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        raise AssertionError("not reached")

    async with _app(topology, monkeypatch) as (app, saver):
        with respx.mock(assert_all_called=False) as mock:
            mock.post(SUP_URL).mock(side_effect=_Backends([_plan("alpha")])._on_supervisor)
            mock.post(WRK_URL).mock(side_effect=hang)
            body = {"model": topology, "stream": False, "messages": [_user("hi")]}
            request = asyncio.create_task(app.client.post(CHAT, json=body))
            await started.wait()
            # Several times in a row, as a cancel scope does.
            for _ in range(5):
                request.cancel()
                await asyncio.sleep(0)
            with pytest.raises(asyncio.CancelledError):
                await request
            await saver.assert_deleted()


# ---------------------------------------------------------------------------
# A failed delete
# ---------------------------------------------------------------------------


@STREAM
async def test_a_failed_delete_is_logged_and_the_reply_is_unchanged(
    stream: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail(thread_id: str) -> None:
        raise RuntimeError("store is broken")

    async with _app("quick", monkeypatch) as (app, saver):
        monkeypatch.setattr(saver.saver, "adelete_thread", fail)
        with caplog.at_level(logging.ERROR):
            response = await _ask(app, "quick", stream=stream)
            await asyncio.sleep(0.1)
        assert response.status_code == 200
        assert _answer(response, stream=stream) == "42"
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert record.getMessage() == "checkpoint delete failed"
    assert record.__dict__["thread_id"] in saver.kept()
    assert record.exc_info is not None
