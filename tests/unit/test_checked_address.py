"""Section 7 of the zoom spec: a picture comes from the address that was checked.

Real connections to servers on loopback addresses: 127.0.0.2 and 127.0.0.3 stand in for
public addresses and 127.0.0.1 for a private one.
"""

import asyncio
import shutil
import socket
import ssl
import subprocess
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from golem.status import CollectingStatusEmitter
from golem.tools import provenance, view_image
from golem.tools.base import ToolResult
from golem.tools.view_image import ViewImageTool
from tests.unit.test_view_image import _encode, _picture

PUBLIC, OTHER, PRIVATE = "127.0.0.2", "127.0.0.3", "127.0.0.1"


class _Site:
    """A server on one loopback address that records what it is asked."""

    def __init__(self, address: str) -> None:
        self.address = address
        self.port = 0
        self.connections = 0
        self.hosts: list[str] = []
        self.answers: dict[str, bytes] = {}

    async def answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        path = head.split(" ", 2)[1]
        fields = dict(line.split(": ", 1) for line in head.split("\r\n")[1:] if line)
        self.hosts.append({name.lower(): value for name, value in fields.items()}["host"])
        writer.write(self.answers.get(path, b"HTTP/1.1 404 Not Found\r\n\r\n"))
        await writer.drain()
        writer.close()


def _ok() -> bytes:
    body = _encode(_picture())
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%b" % (len(body), body)


def _moved(location: str) -> bytes:
    return f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n".encode()


@asynccontextmanager
async def _serve(*addresses: str, tls: ssl.SSLContext | None = None) -> AsyncIterator[list[_Site]]:
    """Run one site on each address, all on the same port."""
    sites = [_Site(address) for address in addresses]
    servers: list[asyncio.Server] = []
    port = 0
    try:
        for site in sites:
            server = await asyncio.start_server(site.answer, site.address, port, ssl=tls)
            servers.append(server)
            site.port = port = server.sockets[0].getsockname()[1]
        yield sites
    finally:
        for server in servers:
            server.close()


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    yield
    provenance._REGISTRY.set(None)


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[list[str]]]:
    """The answers to each look-up of a name; the last one is repeated."""
    answers: dict[str, list[list[str]]] = {}
    real = socket.getaddrinfo

    def getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        name = host.decode() if isinstance(host, bytes) else host
        if name not in answers:
            assert name.replace(".", "").isdigit(), f"unexpected look-up of {name}"
            return real(host, port, *args, **kwargs)
        left = answers[name]
        found = left.pop(0) if len(left) > 1 else left[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, int(port))) for a in found]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(view_image, "_is_public", lambda a: a in (PUBLIC, OTHER))
    return answers


async def _look(url: str) -> ToolResult:
    provenance.activate([url])
    return await ViewImageTool().run({"url": url}, CollectingStatusEmitter())


async def test_a_name_that_changes_its_address_never_leads_inside(
    lookups: dict[str, list[list[str]]],
) -> None:
    lookups["pics.test"] = [[PUBLIC], [PRIVATE]]
    async with _serve(PUBLIC, PRIVATE) as (public, private):
        public.answers["/a.png"] = private.answers["/a.png"] = _ok()
        result = await _look(f"http://pics.test:{public.port}/a.png")
    assert private.connections == 0
    assert result.success, result.error
    assert public.hosts == [f"pics.test:{public.port}"]


async def test_the_same_holds_for_every_redirect(lookups: dict[str, list[list[str]]]) -> None:
    lookups["pics.test"] = [[PUBLIC]]
    lookups["cdn.test"] = [[PUBLIC], [PUBLIC], [PRIVATE]]
    async with _serve(PUBLIC, PRIVATE) as (public, private):
        public.answers["/a.png"] = _moved(f"http://cdn.test:{public.port}/b.png")
        public.answers["/b.png"] = _moved("/c.png")  # relative to the name, not the address
        public.answers["/c.png"] = private.answers["/c.png"] = _ok()
        result = await _look(f"http://pics.test:{public.port}/a.png")
    assert private.connections == 0
    assert result.success, result.error
    assert public.hosts == [f"{name}.test:{public.port}" for name in ("pics", "cdn", "cdn")]
    [picture] = provenance.attempted("picture")
    assert picture.final_url == f"http://cdn.test:{public.port}/c.png"


async def test_the_next_checked_address_is_tried(lookups: dict[str, list[list[str]]]) -> None:
    lookups["pics.test"] = [[OTHER, PUBLIC], [PRIVATE]]
    async with _serve(PUBLIC) as (public,):  # nothing listens on the first address
        public.answers["/a.png"] = _ok()
        assert (await _look(f"http://pics.test:{public.port}/a.png")).success
    assert public.connections == 1


async def test_when_no_address_answers_the_failure_is_clear(
    lookups: dict[str, list[list[str]]],
) -> None:
    lookups["pics.test"] = [[PUBLIC, OTHER]]
    async with _serve(PRIVATE) as (private,):  # only to have a port that is free elsewhere
        result = await _look(f"http://pics.test:{private.port}/a.png")
    assert result.error == "The image could not be downloaded (ConnectError)."
    assert private.connections == 0


@pytest.fixture
def certificate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ssl.SSLContext:
    """A server certificate for pics.test and cdn.test that the download trusts."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("needs the openssl command to make a certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(  # noqa: S603  # fixed arguments
        [
            *(openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256"),
            *("-nodes", "-days", "2", "-subj", "/CN=pics.test"),
            *("-addext", "subjectAltName=DNS:pics.test,DNS:cdn.test"),
            *("-keyout", str(key), "-out", str(cert)),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr("certifi.where", lambda: str(cert))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


async def test_the_certificate_is_checked_against_the_name(
    lookups: dict[str, list[list[str]]], certificate: ssl.SSLContext
) -> None:
    asked: list[str | None] = []
    certificate.sni_callback = lambda _socket, name, _context: asked.append(name)
    for name in ("pics.test", "cdn.test", "evil.test"):
        lookups[name] = [[PUBLIC], [PRIVATE]]
    async with _serve(PUBLIC, tls=certificate) as (public,):
        public.answers["/a.png"] = _moved(f"https://cdn.test:{public.port}/b.png")
        public.answers["/b.png"] = _ok()
        good = await _look(f"https://pics.test:{public.port}/a.png")
        bad = await _look(f"https://evil.test:{public.port}/b.png")
    assert good.success, good.error
    # A new connection for each name: an open one was checked for another.
    assert asked == ["pics.test", "cdn.test", "evil.test"]
    assert bad.error == "The image could not be downloaded (ConnectError)."
