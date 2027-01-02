"""Section 4 of the zoom spec: one region of a picture, and keeping the download."""

import asyncio
import base64
import gc
import io
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from PIL import Image, ImageChops, ImageDraw

from golem.status import CollectingStatusEmitter
from golem.tools import provenance, view_image
from golem.tools.base import ToolResult
from golem.tools.fetch_webpage import PROVENANCE_REJECTION
from golem.tools.view_image import ViewImageArgs, ViewImageTool
from tests.unit.test_view_image import URL, _encode, _picture, _sent, names

__all__ = ["names"]  # the fixture that resolves the test hosts

ATTACHED = "attachment:1"
BAD_REGION = (
    "Give left, top, right and bottom together, each from 0 to 100, with left smaller than right "
    "and top smaller than bottom."
)
WHOLE = {"left": 0, "top": 0, "right": 100, "bottom": 100}


def _region(left: object, top: object, right: object, bottom: object) -> dict[str, object]:
    return {"left": left, "top": top, "right": right, "bottom": bottom}


@pytest.fixture(autouse=True)
def run() -> Iterator[None]:
    """A run that may open eight pictures of one host."""
    token = provenance.activate([URL, *(f"https://pics.test/{n}.png" for n in range(8))])
    yield
    provenance.deactivate(token)


async def _look(url: str = URL, **region: object) -> ToolResult:
    return await ViewImageTool().run({"url": url, **region}, CollectingStatusEmitter())


async def _attached(image: Image.Image | bytes, **region: object) -> ToolResult:
    """Look at a region of an attached picture."""
    data = image if isinstance(image, bytes) else _encode(image)
    address = f"data:image/png;base64,{base64.b64encode(data).decode()}"
    token = provenance.activate([], attachments={ATTACHED: address})
    try:
        return await _look(ATTACHED, **region)
    finally:
        provenance.deactivate(token)


async def _web(image: Image.Image, **region: object) -> ToolResult:
    with respx.mock:
        respx.get(URL).respond(200, content=_encode(image))
        return await _look(**region)


def _color(image: Image.Image, x: float = 0.5, y: float = 0.5) -> str:
    """Name the color at a place given as a share of the width and height."""
    pixel: Any = image.getpixel((int(image.width * x), int(image.height * y)))
    return "".join(name for name, value in zip("rgb", pixel, strict=True) if value > 128)


def _quarters() -> Image.Image:
    """Red, green, blue and white, from the top left to the bottom right."""
    image = Image.new("RGB", (2000, 1600), "red")
    draw = ImageDraw.Draw(image)
    draw.rectangle((1000, 0, 1999, 799), fill="#00ff00")
    draw.rectangle((0, 800, 999, 1599), fill="blue")
    draw.rectangle((1000, 800, 1999, 1599), fill="white")
    return image


# ---------------------------------------------------------------------------
# 4.2 Arguments and texts
# ---------------------------------------------------------------------------


def test_the_texts_for_the_model() -> None:
    assert ViewImageTool().metadata.description == (
        "Look at one image listed on a page you read, such as a chart, diagram, label or photo. "
        "The image is shown to you after the tool results. Accepts JPEG, PNG, WebP and GIF. To "
        "see small details, give a region. It is cut from the original picture at full detail "
        "and enlarged."
    )
    schema = ViewImageArgs.model_json_schema()
    assert schema["required"] == ["url"]
    texts = {name: field["description"] for name, field in schema["properties"].items()}
    del texts["url"]
    assert texts == {
        "left": "Left edge of the region, from 0 to 100, measured from the left edge of the whole "
        "picture. 100 is its full width.",
        "top": "Top edge of the region, from 0 to 100, measured from the top edge of the whole "
        "picture. 100 is its full height.",
        "right": "Right edge of the region, from 0 to 100, measured from the left edge of the "
        "whole picture. 100 is its full width.",
        "bottom": "Bottom edge of the region, from 0 to 100, measured from the top edge of the "
        "whole picture. 100 is its full height.",
    }


@pytest.mark.parametrize(
    "region",
    [
        {"left": 10},
        {"left": 0, "top": 0, "right": 50},
        _region(0, 0, None, 50),
        _region(-1, 0, 50, 50),
        _region(0, 0, 50, 100.1),
        _region(0, 0, 500, 1000),
        _region(50, 0, 50, 50),
        _region(0, 50, 50, 50),
        _region(60, 0, 50, 50),
        _region("nan", 0, 50, 50),
        _region(0, 0, "inf", 50),
    ],
)
async def test_a_wrong_region_is_refused_and_not_recorded(region: dict[str, object]) -> None:
    with respx.mock:  # any request would fail the test
        result = await _look(**region)
    assert (result.success, result.error, result.images) == (False, BAD_REGION, [])
    assert provenance.attempted("picture") == []


async def test_numbers_as_text_are_read_and_null_is_not_given() -> None:
    as_text = await _web(_quarters(), **_region("0", " 50 ", "50.0", "100"))
    assert as_text.data == (await _web(_quarters(), **_region(0, 50, 50, 100))).data
    whole = await _web(_quarters(), **_region(None, None, None, None))
    assert whole == await _web(_quarters())
    assert whole.data == f"Image shown below: {URL} (1536 x 1229)"


# ---------------------------------------------------------------------------
# 4.3 Cutting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("region", "colors"),
    [
        (_region(0, 0, 50, 50), "r"),
        (_region(50, 0, 100, 50), "g"),
        (_region(0, 50, 50, 100), "b"),
        (_region(50, 50, 100, 100), "rgb"),
    ],
)
async def test_a_region_is_cut_where_the_edges_say(region: dict[str, object], colors: str) -> None:
    sent = _sent(await _attached(_quarters(), **region))
    assert sent.size == (1280, 1024)
    for x, y in ((0.02, 0.02), (0.98, 0.02), (0.02, 0.98), (0.98, 0.98)):
        assert _color(sent, x, y) == colors


async def test_the_result_names_the_region_and_how_much_larger_it_is() -> None:
    result = await _web(_picture(3072, 1000), **_region(12.5, 0, 62.50, 100))
    edges = "left 12.5, top 0, right 62.5, bottom 100"
    # Cut to 1536 pixels and shown as it is; the whole picture is shown at half its size.
    assert result.data == (
        f"Image shown below: {URL} (1536 x 1000). One region: {edges}. "
        "It is shown 2.0 times as large as in the whole picture."
    )
    [image] = result.images
    assert (image.url, image.region) == (URL, edges)


async def test_a_region_of_a_rotated_photo_follows_the_rotated_view() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned by 90 degrees clockwise: 1600 x 2000
    photo = _encode(_quarters(), "JPEG", exif=exif, quality=95)
    for region, colors in (
        (_region(0, 0, 50, 50), "b"),
        (_region(50, 0, 100, 50), "r"),
        (_region(0, 50, 50, 100), "rgb"),
        (_region(50, 50, 100, 100), "g"),
    ):
        sent = _sent(await _attached(photo, **region))
        assert sent.size == (1024, 1280)
        assert _color(sent) == colors


async def test_transparent_areas_of_a_region_are_white() -> None:
    clear = Image.new("RGBA", (800, 800), (0, 0, 0, 0))
    assert _color(_sent(await _attached(clear, **_region(0, 0, 50, 50)))) == "rgb"


@pytest.mark.parametrize(
    ("region", "size", "factor"),
    [
        # 10 x 10 pixels around (505, 505) grow to 64 x 64.
        (_region(50, 50, 51, 51), (256, 256), "4.0"),
        # In a corner the region grows only to the edges: (5, 5) plus and minus 32.
        (_region(0, 0, 1, 1), (148, 148), "4.0"),
        (_region(99, 99, 100, 100), (148, 148), "4.0"),
        # Only the short side grows.
        (_region(0, 50, 50, 51), (1280, 164), "2.6"),
    ],
)
async def test_a_small_region_grows(
    region: dict[str, object], size: tuple[int, int], factor: str
) -> None:
    result = await _attached(_picture(1000, 1000), **region)
    assert _sent(result).size == size
    assert f"It is shown {factor} times as large" in result.data


async def test_a_small_region_grows_around_its_center() -> None:
    image = _picture(1000, 1000, "white")
    image.paste("blue", (500, 500, 510, 510))
    sent = _sent(await _attached(image, **_region(50, 50, 51, 51)))
    assert _color(sent) == "b"
    assert {_color(sent, x, y) for x in (0.1, 0.9) for y in (0.1, 0.9)} == {"rgb"}


async def test_a_picture_smaller_than_the_smallest_region_is_shown_whole() -> None:
    assert _sent(await _attached(_picture(40, 30), **_region(0, 0, 10, 10))).size == (136, 120)
    assert _sent(await _attached(_picture(40, 30), **_region(40, 40, 60, 60))).size == (160, 120)


@pytest.mark.parametrize(
    ("side", "shown"), [(200, 800), (320, 1280), (1000, 1280), (1279, 1280), (1300, 1300)]
)
async def test_a_region_is_enlarged_at_most_four_times(side: int, shown: int) -> None:
    assert _sent(await _attached(_picture(side, side), **WHOLE)).size == (shown, shown)


async def test_a_large_region_is_shrunk_to_the_limit_of_its_kind() -> None:
    image = _picture(4000, 3000)
    region = _region(0, 0, 75, 100)  # 3000 x 3000
    web, attached = await _web(image, **region), await _attached(image, **region)
    assert _sent(web).size == (1536, 1536)
    assert _sent(attached).size == (2560, 2560)
    for result in (web, attached):
        assert "It is shown 1.3 times as large" in result.data


async def test_the_whole_picture_is_checked_first() -> None:
    small = await _web(_picture(99, 400), **WHOLE)
    assert small.error == "This is an icon or tracking image."
    token = provenance.activate([])
    try:
        assert (await _look(**WHOLE)).error == PROVENANCE_REJECTION
    finally:
        provenance.deactivate(token)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
async def test_a_region_shows_detail_the_whole_view_loses(fmt: str) -> None:
    """Lines one pixel wide turn into even gray when 3,000 x 4,000 is shrunk."""
    image = _picture(3000, 4000, "white")
    draw = ImageDraw.Draw(image)
    for x in range(1500, 2100, 2):
        draw.line((x, 2000, x, 2599), fill="black")
    photo = _encode(image, fmt, **({"quality": 95} if fmt == "JPEG" else {}))

    def contrast(shown: Image.Image, left: int, top: int) -> int:
        """Return the range of brightness in a square inside the lines."""
        gray = shown.convert("L").crop((left, top, left + 150, top + 150))
        values = gray.tobytes()
        return max(values) - min(values)

    with respx.mock:
        respx.get(URL).respond(200, content=photo)
        whole, region = await _look(), await _look(**_region(50, 50, 70, 65))
    assert contrast(_sent(whole), 600, 790) < 30
    assert contrast(_sent(await _attached(photo)), 1000, 1320) < 30
    assert contrast(_sent(region), 500, 500) > 150


async def test_without_a_region_the_picture_is_the_same_as_before() -> None:
    """The bytes equal what the steps without a region produce."""
    photo = _encode(Image.effect_noise((4000, 3000), 60).convert("RGB"), "JPEG")
    with Image.open(io.BytesIO(photo)) as image:
        image.draft("RGB", (1536, 1536))
        expected = Image.new("RGB", image.size, "white")
        expected.paste(image.convert("RGB"))
    expected.thumbnail((1536, 1536))
    out = io.BytesIO()
    expected.save(out, "JPEG", quality=85)
    with respx.mock:
        respx.get(URL).respond(200, content=photo)
        shown = _sent(await _look())
    with Image.open(io.BytesIO(out.getvalue())) as same:
        assert ImageChops.difference(shown, same).getbbox() is None


# ---------------------------------------------------------------------------
# 4.3 Records
# ---------------------------------------------------------------------------


async def test_three_regions_of_one_picture_are_one_record() -> None:
    with respx.mock:
        respx.get(URL).respond(200, content=_encode(_quarters()))
        for right in (30, 60, 90):
            assert (await _look(**_region(0, 0, right, 50))).success
        assert (await _look(left=5)).error == BAD_REGION
    [record] = provenance.attempted("picture")
    assert (record.url, record.opened) == (URL, True)


# ---------------------------------------------------------------------------
# 4.4 Keeping the download
# ---------------------------------------------------------------------------


@respx.mock
async def test_a_picture_is_downloaded_once() -> None:
    route = respx.get(URL).respond(200, content=_encode(_quarters()))
    assert (await _look(**_region(0, 0, 50, 50))).success
    assert (await _look(**_region(50, 0, 100, 50))).success
    assert (await _look()).success
    assert (await _look(f"{URL}#detail")).success  # another form of the same address
    assert route.call_count == 1


@respx.mock
async def test_two_regions_in_one_turn_share_the_download() -> None:
    route = respx.get(URL).respond(200, content=_encode(_quarters()))
    results = await asyncio.gather(*(_look(**_region(0, 0, r, 50)) for r in (20, 40, 60)))
    assert all(result.success for result in results)
    assert route.call_count == 1


@respx.mock
async def test_a_failed_download_is_not_kept() -> None:
    route = respx.get(URL)
    route.side_effect = [
        httpx.Response(503),
        httpx.Response(200, content=_encode(_picture())),
    ]
    assert not (await _look()).success
    assert (await _look()).success


@respx.mock
async def test_the_fifth_picture_drops_the_oldest() -> None:
    routes = [
        respx.get(f"https://pics.test/{n}.png").respond(200, content=_encode(_picture()))
        for n in range(5)
    ]
    for n in (0, 1, 2, 3, 0, 4, 1, 2, 3):
        assert (await _look(f"https://pics.test/{n}.png")).success
    assert [route.call_count for route in routes] == [1] * 5
    assert (await _look("https://pics.test/0.png")).success
    assert routes[0].call_count == 2


@respx.mock
async def test_a_kept_picture_must_still_be_allowed() -> None:
    """An attached address is opened by its name only, kept or not."""
    respx.get("https://cdn.test/a.png").respond(200, content=_encode(_picture()))
    token = provenance.activate([], attachments={ATTACHED: "https://cdn.test/a.png"})
    try:
        assert (await _look(ATTACHED)).success
        assert (await _look("https://cdn.test/a.png")).error == PROVENANCE_REJECTION
    finally:
        provenance.deactivate(token)


@respx.mock
async def test_two_workers_do_not_share() -> None:
    route = respx.get(URL).respond(200, content=_encode(_picture()))

    async def worker() -> None:
        token = provenance.activate([URL])
        try:
            assert (await _look()).success
            assert (await _look(**WHOLE)).success
        finally:
            provenance.deactivate(token)

    await asyncio.gather(worker(), worker())
    assert route.call_count == 2


async def test_nothing_is_left_after_a_stopped_run() -> None:
    """Also when a download ends only after the run was stopped."""
    marker = b"a picture that must not stay"
    data = _encode(_picture()) + marker
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(request: object) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, content=data + b"2")

    token = provenance.activate([URL, "https://pics.test/1.png"])
    registry = provenance._REGISTRY.get()
    assert registry is not None
    with respx.mock:
        respx.get(URL).respond(200, content=data)
        respx.get("https://pics.test/1.png").mock(side_effect=slow)
        assert (await _look()).success
        assert marker not in repr(registry).encode()
        late = asyncio.create_task(_look("https://pics.test/1.png"))
        await started.wait()
        provenance.deactivate(token)
        release.set()
        await late
    del late
    gc.collect()
    held = [value for value in vars(registry).values() if value]
    assert marker.decode() not in repr(held)


# ---------------------------------------------------------------------------
# 4.5 Two at a time
# ---------------------------------------------------------------------------


async def test_at_most_two_pictures_are_processed_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    guard, running, most, threads = threading.Lock(), 0, 0, set()
    real = view_image._prepare

    def slow(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401  # passes everything on
        nonlocal running, most
        with guard:
            running += 1
            most = max(most, running)
            threads.add(threading.current_thread().name)
        time.sleep(0.05)
        try:
            return real(*args, **kwargs)
        finally:
            with guard:
                running -= 1

    monkeypatch.setattr(view_image, "_prepare", slow)
    picture = _encode(_picture())
    results = await asyncio.gather(*(_attached(picture, **WHOLE) for _ in range(6)))
    assert all(result.success for result in results)
    assert most == 2
    assert len(threads) == 2


async def test_no_data_of_a_region_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    noise = Image.effect_noise((600, 400), 60).convert("RGB")
    result = await _web(noise, **_region(0, 0, 50, 50))
    text = " ".join(str(record.__dict__) for record in caplog.records)
    text += repr(result) + repr(provenance._REGISTRY.get())
    for data in (result.images[0].data_uri.split(",")[1], str(_encode(noise))[2:]):
        assert data[40:100] not in text
