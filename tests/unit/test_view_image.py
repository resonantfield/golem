"""Tests for the ``view_image`` tool (section 6.2 of the chat images spec).

Pictures are made with Pillow, HTTP is mocked with respx and names are resolved
from a table, so nothing touches the network.
"""

import asyncio
import base64
import io
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx
from PIL import Image

from golem.status import CollectingStatusEmitter
from golem.tools import provenance, view_image
from golem.tools.base import ToolResult
from golem.tools.fetch_webpage import PROVENANCE_REJECTION, PROVENANCE_REPEAT_REJECTION
from golem.tools.view_image import ViewImageTool

URL = "https://pics.test/chart.png"
PUBLIC = "93.184.216.34"
ADDRESSES = {
    "pics.test": [PUBLIC],
    "cdn.test": [PUBLIC, "2606:2800:220:1::1"],
    "inside.test": ["10.0.0.5"],
    "mixed.test": [PUBLIC, "192.168.1.2"],
}
SMALL = "This is an icon or tracking image."


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        if host not in ADDRESSES:
            raise OSError("no such host")
        return ADDRESSES[host]

    monkeypatch.setattr(view_image, "_resolve", resolve)
    # respx matches by host name, which the checked transport replaces by an address.
    monkeypatch.setattr(view_image, "_CheckedTransport", httpx.AsyncHTTPTransport)


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    """A run in which every test host's pictures were listed on a page."""
    token = provenance.activate([])
    provenance.record_derived(
        [URL, *(f"https://{host}/a.png" for host in ADDRESSES), "https://unknown.test/a.png"]
    )
    yield
    provenance.deactivate(token)


def _encode(image: Image.Image, fmt: str = "PNG", **options: Any) -> bytes:  # noqa: ANN401
    out = io.BytesIO()
    image.save(out, fmt, **options)
    return out.getvalue()


def _picture(width: int = 300, height: int = 200, color: str = "red") -> Image.Image:
    return Image.new("RGB", (width, height), color)


async def _view(url: str = URL) -> ToolResult:
    return await ViewImageTool().run({"url": url}, CollectingStatusEmitter())


async def _view_bytes(data: bytes, content_type: str = "image/png") -> ToolResult:
    with respx.mock:
        respx.get(URL).respond(200, content=data, headers={"content-type": content_type})
        return await _view()


def _sent(result: ToolResult) -> Image.Image:
    """Decode the one picture a successful result carries."""
    assert result.success, result.error
    [image] = result.images
    prefix, data = image.data_uri.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    decoded = Image.open(io.BytesIO(base64.b64decode(data)))
    assert decoded.format == "JPEG"
    assert decoded.size == (image.width, image.height)
    return decoded


# ---------------------------------------------------------------------------
# Success
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF"])
async def test_a_picture_is_returned_as_jpeg(fmt: str) -> None:
    result = await _view_bytes(_encode(_picture(), fmt))
    assert _sent(result).size == (300, 200)
    assert result.data == f"Image shown below: {URL} (300 x 200)"
    assert result.images[0].url == URL
    assert result.sources == []
    assert "base64" not in repr(result)


async def test_a_large_picture_is_shrunk_to_1536_on_the_longer_side() -> None:
    result = await _view_bytes(_encode(_picture(1000, 3072), "JPEG"))
    assert _sent(result).size == (500, 1536)
    assert result.data.endswith("(500 x 1536)")


async def test_the_content_decides_and_not_the_extension() -> None:
    assert _sent(await _view_bytes(_encode(_picture(), "JPEG"), "text/html")).size == (300, 200)


async def test_only_the_first_frame_is_used() -> None:
    frames = [_picture(color="red"), _picture(color="blue")]
    data = _encode(frames[0], "GIF", save_all=True, append_images=frames[1:])
    red, _green, blue = _sent(await _view_bytes(data)).getpixel((5, 5))  # type: ignore[misc]
    assert red > 200 and blue < 50


async def test_transparent_areas_become_white() -> None:
    clear = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    for picture in (clear, clear.convert("LA"), clear.convert("PA").convert("P")):
        data = _encode(picture, "PNG", **({"transparency": 0} if picture.mode == "P" else {}))
        pixel = _sent(await _view_bytes(data)).getpixel((5, 5))
        assert min(pixel) > 250  # type: ignore[type-var, arg-type]


async def test_a_16_bit_picture_keeps_its_brightness() -> None:
    gray = Image.new("I;16", (200, 200), 0x8000)
    pixel = _sent(await _view_bytes(_encode(gray))).getpixel((5, 5))
    assert abs(pixel[0] - 128) < 4  # type: ignore[index, operator]


async def test_rotation_is_applied_and_metadata_removed() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate by 90 degrees
    exif[0x010E] = "secret place"
    data = _encode(_picture(300, 200), "JPEG", exif=exif, comment=b"secret note")
    result = await _view_bytes(data)
    sent = _sent(result)
    assert sent.size == (200, 300)
    assert not sent.getexif()
    assert "comment" not in sent.info
    raw = base64.b64decode(result.images[0].data_uri.split(",")[1])
    assert b"secret" not in raw


async def test_a_phone_jpeg_with_a_second_picture_inside_opens() -> None:
    data = _encode(_picture(), "MPO", save_all=True, append_images=[_picture(color="blue")])
    assert _sent(await _view_bytes(data)).size == (300, 200)


# ---------------------------------------------------------------------------
# Refusals: the picture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(99, 400), (400, 99), (1, 1)])
async def test_an_icon_is_refused(size: tuple[int, int]) -> None:
    result = await _view_bytes(_encode(_picture(*size)))
    assert (result.success, result.error, result.images) == (False, SMALL, [])


async def test_many_pixels_in_a_small_file_are_refused_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1-bit pictures: the files are a few KB. The second trips Pillow's own check.
    files = [_encode(Image.new("1", size)) for size in ((8000, 8000), (20000, 10000))]
    assert max(map(len, files)) < 100_000

    def load(self: Image.Image) -> None:
        raise AssertionError("decoded")

    monkeypatch.setattr("PIL.ImageFile.ImageFile.load", load)
    for data in files:
        result = await _view_bytes(data)
        assert not result.success
        assert "too large" in str(result.error)


@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        (b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', "image/svg+xml"),
        (b"<!doctype html><title>Not found</title>", "image/png"),
        (_encode(_picture(), "BMP"), "image/bmp"),
        (_encode(_picture(), "TIFF"), "image/png"),
        (b"", "image/png"),
    ],
    ids=["svg", "html_named_png", "bmp", "tiff_named_png", "empty"],
)
async def test_anything_but_the_four_formats_is_refused(data: bytes, content_type: str) -> None:
    result = await _view_bytes(data, content_type)
    assert not result.success
    assert "JPEG, PNG, WebP or GIF" in str(result.error)
    assert "Tool execution failed" not in str(result.error)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF"])
async def test_a_damaged_file_is_refused(fmt: str) -> None:
    noise = Image.effect_noise((300, 200), 80).convert("RGB")
    data = _encode(noise, fmt)
    result = await _view_bytes(data[: len(data) // 2])
    assert not result.success
    assert "damaged" in str(result.error) or "JPEG, PNG" in str(result.error)


# ---------------------------------------------------------------------------
# Refusals: the address
# ---------------------------------------------------------------------------


async def test_an_invented_address_is_refused_like_a_page() -> None:
    invented = "https://pics.test/guess.png"
    with respx.mock:  # any request would fail the test
        first, second = await _view(invented), await _view(invented)
    assert first.error == PROVENANCE_REJECTION
    assert second.error == PROVENANCE_REPEAT_REJECTION


@pytest.mark.parametrize("host", ["inside.test", "mixed.test"])
async def test_a_host_with_a_private_address_is_refused(host: str) -> None:
    with respx.mock:
        result = await _view(f"https://{host}/a.png")
    assert not result.success
    assert "not a public address" in str(result.error)


async def test_a_host_that_does_not_resolve_is_refused() -> None:
    with respx.mock:
        result = await _view("https://unknown.test/a.png")
    assert not result.success
    assert "could not be found" in str(result.error)


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1/a.png", "http://[::1]/a.png", "http://169.254.169.254/a.png"]
)
async def test_literal_private_addresses_are_refused(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()  # the real resolver; a literal address needs no lookup
    provenance.record_derived([url])
    with respx.mock:
        result = await _view(url)
    assert "not a public address" in str(result.error)


# Multicast, and IPv4 addresses inside the NAT64 prefix 64:ff9b::/96.
REFUSED = {
    "multicast": "224.0.0.1",
    "global multicast": "233.252.0.1",
    "IPv6 multicast": "ff0e::1",
    "NAT64 private": "64:ff9b::10.0.0.5",
    "NAT64 loopback": "64:ff9b::127.0.0.1",
    "NAT64 link-local": "64:ff9b::169.254.169.254",
    "NAT64 multicast": "64:ff9b::224.0.0.1",
}


@pytest.mark.parametrize("address", REFUSED.values(), ids=REFUSED.keys())
@pytest.mark.parametrize("redirected", [False, True], ids=["direct", "redirect"])
async def test_multicast_and_translated_private_addresses_are_refused(
    address: str, redirected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ADDRESSES, "cdn.test", [PUBLIC, address])
    target = "https://cdn.test/a.png"
    with respx.mock:  # a request to the target would fail the test
        if redirected:
            respx.get(URL).respond(302, headers={"location": target})
        result = await _view(URL if redirected else target)
    assert not result.success
    assert "not a public address" in str(result.error)


@respx.mock
async def test_a_translated_public_address_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ADDRESSES, "pics.test", [f"64:ff9b::{PUBLIC}"])
    respx.get(URL).respond(200, content=_encode(_picture()))
    assert (await _view()).success


@pytest.mark.parametrize("url", ["ftp://pics.test/a.png", "file:///etc/passwd", "chart.png"])
async def test_only_http_addresses_are_accepted(url: str) -> None:
    with respx.mock:
        result = await _view(url)
    assert not result.success
    assert "Invalid arguments" in str(result.error)


# ---------------------------------------------------------------------------
# Redirects
# ---------------------------------------------------------------------------


@respx.mock
async def test_a_redirect_to_a_public_address_is_followed() -> None:
    respx.get(URL).respond(302, headers={"location": "/moved.png"})
    respx.get("https://pics.test/moved.png").respond(
        301, headers={"location": "https://cdn.test/b.png"}
    )
    respx.get("https://cdn.test/b.png").respond(200, content=_encode(_picture()))
    result = await _view()
    assert result.images[0].url == URL
    assert result.data.startswith(f"Image shown below: {URL} ")


@pytest.mark.parametrize(
    ("location", "error"),
    [
        ("http://inside.test/a.png", "not a public address"),
        ("file:///etc/passwd", "http or https"),
        ("ftp://pics.test/a.png", "http or https"),
    ],
)
async def test_every_redirect_is_checked(location: str, error: str) -> None:
    with respx.mock:  # a request to the target would fail the test
        respx.get(URL).respond(302, headers={"location": location})
        result = await _view()
    assert not result.success
    assert error in str(result.error)


@pytest.mark.parametrize(("hops", "success"), [(5, True), (6, False)])
@respx.mock
async def test_at_most_five_redirects(hops: int, success: bool) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        step = int(request.url.params.get("n", 0))
        if step == hops:
            return httpx.Response(200, content=_encode(_picture()))
        return httpx.Response(302, headers={"location": f"{URL}?n={step + 1}"})

    respx.get(url__startswith=URL).mock(side_effect=answer)
    result = await _view()
    assert result.success is success
    assert success or "redirects" in str(result.error)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


@respx.mock
async def test_an_oversized_download_without_a_length_is_stopped() -> None:
    sent = 0

    async def endless() -> AsyncIterator[bytes]:
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b"x" * 1_000_000

    respx.get(URL).mock(return_value=httpx.Response(200, content=endless()))
    result = await _view()
    assert not result.success
    assert "10 MB" in str(result.error)
    assert sent <= 12


@respx.mock
async def test_a_declared_oversized_download_is_not_started() -> None:
    async def never() -> AsyncIterator[bytes]:
        raise AssertionError("downloaded")
        yield b""

    headers = {"content-length": "10000001"}
    respx.get(URL).mock(return_value=httpx.Response(200, headers=headers, content=never()))
    assert "10 MB" in str((await _view()).error)


@respx.mock
async def test_the_whole_download_has_one_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def drip() -> AsyncIterator[bytes]:
        while True:
            await asyncio.sleep(0.01)
            yield b"x"

    monkeypatch.setattr(view_image, "TOTAL_TIMEOUT", 0.1)
    respx.get(URL).mock(return_value=httpx.Response(200, content=drip()))
    assert "too long" in str((await _view()).error)


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (httpx.Response(404), "HTTP 404"),
        (httpx.Response(503), "HTTP 503"),
        (httpx.ConnectError("refused"), "could not be downloaded"),
        (httpx.ReadTimeout("slow"), "too long"),
    ],
)
@respx.mock
async def test_network_errors_are_clear_failures(
    answer: httpx.Response | Exception, error: str
) -> None:
    respx.get(URL).mock(side_effect=[answer])
    result = await _view()
    assert not result.success
    assert error in str(result.error)
    assert "Tool execution failed" not in str(result.error)


async def test_no_image_data_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="golem")
    result = await _view_bytes(_encode(_picture()))
    data = result.images[0].data_uri.split(",")[1][:40]
    assert data not in " ".join(str(record.__dict__) for record in caplog.records)
