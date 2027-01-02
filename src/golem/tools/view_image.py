"""Tool: look at one picture from a web page or one the user attached.

A picture from the web is downloaded directly rather than through Browserless, so this tool
itself decides which addresses may be contacted: only public ones, checked again on every
redirect, and the connection goes to an address that was checked. The picture is then
decoded and written again as a plain JPEG, so what reaches the model is a picture of a
known type and size without metadata. An attached picture is opened by its name and goes
through the same steps.

A call can ask for one region, which is cut from the original at full detail. The
run keeps its newest downloads, so looking closer makes no second request.
"""

import asyncio
import base64
import io
import ipaddress
import logging
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Annotated, NamedTuple, Self
from urllib.parse import unquote_to_bytes

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, HttpUrl, ValidatorFunctionWrapHandler, WrapValidator

from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolError, ToolImage, ToolMetadata, ToolResult
from golem.tools.fetch_webpage import PROVENANCE_REJECTION, PROVENANCE_REPEAT_REJECTION
from golem.tools.provenance import (
    SourceOrigin,
    attachment,
    classify,
    download_once,
    is_attachment,
    record_attempt,
    record_opened,
    record_rejected,
    was_rejected,
)

logger = logging.getLogger(__name__)

VIEW_IMAGE_TOOL = "view_image"

TOTAL_TIMEOUT: float = 20.0  # seconds for name lookups, redirects and download together
# For each address of a host, so that one that never answers leaves time for the next.
CONNECT_TIMEOUT: float = 5.0
MAX_REDIRECTS: int = 5
MAX_DOWNLOAD_BYTES: int = 10_000_000
MAX_PIXELS: int = 50_000_000
MIN_SIDE: int = 100
MAX_SIDE: int = 1536
# An attached photo may stay larger, so that small text in it can be read.
MAX_ATTACHED_SIDE: int = 2560
# A region is no smaller than this, and a small one is enlarged for the model.
MIN_REGION_SIDE: int = 64
ENLARGED_SIDE: int = 1280
MAX_ENLARGEMENT: int = 4
_JPEG_QUALITY: int = 85
_FIRST_ERROR_STATUS: int = 400
# A NAT64 gateway sends these on to the IPv4 address in the last 32 bits.
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")

# Preparing a picture at the pixel limit takes several hundred MB, so only two are
# worked on at a time, for all workers and Quick together.
_PICTURE_THREADS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="picture")

# The Pillow decoders that may run. Everything else, SVG included, is refused.
_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "GIF")

# ``identity`` because the size limit counts the bytes received: a compressed
# body could unpack to far more. Several image hosts refuse the default httpx
# user agent.
_HEADERS = {
    "Accept": "image/webp,image/png,image/jpeg,image/gif;q=0.9,*/*;q=0.1",
    "Accept-Encoding": "identity",
    "User-Agent": "Mozilla/5.0 (compatible; Golem)",
}

_TOO_LARGE = "The image is too large to open. Use another image or go on without it."
_DAMAGED = "The image file is damaged. Do not retry it."
_NOT_AN_IMAGE = (
    "This is not a JPEG, PNG, WebP or GIF image, so it cannot be shown. SVG images are "
    "not supported. Do not retry it."
)
_UNKNOWN_ATTACHMENT = "There is no attached picture with that name."
_BAD_REGION = (
    "Give left, top, right and bottom together, each from 0 to 100, with left smaller than "
    "right and top smaller than bottom."
)


def _web_address_or_name(value: object, handler: ValidatorFunctionWrapHandler) -> object:
    """Let the name of an attached picture pass and check the rest as a web address."""
    if isinstance(value, str) and is_attachment(name := value.strip().lower()):
        return name
    return handler(value)


class ViewImageArgs(BaseModel):
    """Arguments for the ``view_image`` tool.

    Args:
        url: The address of the picture, as listed on a page that was read, or
            the name of a picture the user attached.
        left: Left edge of the region to show, in percent of the width.
        top: Top edge, in percent of the height.
        right: Right edge, in percent of the width.
        bottom: Bottom edge, in percent of the height.
    """

    # A wrap validator rather than ``HttpUrl | str``: the schema the model reads
    # stays a single string, and a bad address still gets its own error.
    url: Annotated[HttpUrl, WrapValidator(_web_address_or_name)] = Field(
        description=(
            "The full URL of one image, exactly as it is listed on a page you read, or the "
            "name of a picture the user attached, such as attachment:1."
        )
    )
    # The range is checked in execute: a model that uses another scale needs one
    # clear sentence, not a validation error for each edge.
    left: float | None = Field(
        default=None,
        description=(
            "Left edge of the region, from 0 to 100, measured from the left edge of the whole "
            "picture. 100 is its full width."
        ),
    )
    top: float | None = Field(
        default=None,
        description=(
            "Top edge of the region, from 0 to 100, measured from the top edge of the whole "
            "picture. 100 is its full height."
        ),
    )
    right: float | None = Field(
        default=None,
        description=(
            "Right edge of the region, from 0 to 100, measured from the left edge of the whole "
            "picture. 100 is its full width."
        ),
    )
    bottom: float | None = Field(
        default=None,
        description=(
            "Bottom edge of the region, from 0 to 100, measured from the top edge of the whole "
            "picture. 100 is its full height."
        ),
    )


def _span(start: float, end: float, length: int) -> tuple[int, int]:
    """Return one side of a region in pixels, grown if it is too short.

    Args:
        start: Where it starts, in percent of ``length``.
        end: Where it ends, in percent of ``length``.
        length: The picture's width or height in pixels.

    Returns:
        The first pixel and the one after the last. A side under
        :data:`MIN_REGION_SIDE` grows around its center, at most to the edges.
    """
    first, last = round(start / 100 * length), round(end / 100 * length)
    if last - first < MIN_REGION_SIDE:
        first = (first + last - MIN_REGION_SIDE) // 2
        last = first + MIN_REGION_SIDE
    return max(first, 0), min(last, length)


class _Region(NamedTuple):
    """The part of a picture to show, its edges in percent of the whole picture."""

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_args(cls, args: ViewImageArgs) -> Self | None:
        """Return the region a call asks for.

        Args:
            args: The call's arguments.

        Returns:
            The region, or ``None`` when no edge is given.

        Raises:
            ToolError: If the edges do not make a region. They are never corrected,
                since a model that uses another scale would see the wrong part.
        """
        left, top, right, bottom = args.left, args.top, args.right, args.bottom
        if left is None and top is None and right is None and bottom is None:
            return None
        if left is None or top is None or right is None or bottom is None:
            raise ToolError(_BAD_REGION)
        # Written so that "not a number" fails as well.
        if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
            raise ToolError(_BAD_REGION)
        return cls(left, top, right, bottom)

    def box(self, size: tuple[int, int]) -> tuple[int, int, int, int]:
        """Return the region in pixels of a picture of ``size``."""
        first_x, last_x = _span(self.left, self.right, size[0])
        first_y, last_y = _span(self.top, self.bottom, size[1])
        return first_x, first_y, last_x, last_y

    def __str__(self) -> str:
        """Name the edges the way the model reads them."""
        return (
            f"left {self.left:g}, top {self.top:g}, right {self.right:g}, bottom {self.bottom:g}"
        )


async def _resolve(host: str, port: int) -> list[str]:
    """Return every IP address ``host`` resolves to.

    Args:
        host: The host name or a literal address.
        port: The port the connection will use.

    Returns:
        The addresses as strings.

    Raises:
        OSError: If the name cannot be resolved.
    """
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(address[0]) for *_, address in found]


def _is_public(address: str) -> bool:
    """Return whether an address is one a public web server can have.

    Args:
        address: A literal IPv4 or IPv6 address.

    Returns:
        Whether it is globally reachable and not multicast. An address in the
        NAT64 prefix is judged by the IPv4 address it stands for.
    """
    ip = ipaddress.ip_address(address)
    if ip in _NAT64:
        ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


async def _check_address(url: httpx.URL) -> list[str]:
    """Refuse a URL that is not http(s) or whose host is not public.

    Args:
        url: The URL about to be requested.

    Returns:
        The addresses of the host, all of them public.

    Raises:
        ToolError: If the scheme, the host or one of its addresses is refused.
    """
    if url.scheme not in ("http", "https") or not url.host:
        raise ToolError("Only http or https image addresses can be opened.")
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        # raw_host is the name as the connection will use it, already IDNA-encoded.
        addresses = await _resolve(url.raw_host.decode("ascii"), port)
    except (OSError, UnicodeError) as exc:
        raise ToolError("The host of this image could not be found. Do not retry it.") from exc
    if not addresses or not all(map(_is_public, addresses)):
        logger.warning("view_image: refused a host that is not public", extra={"host": url.host})
        raise ToolError("The host of this image is not a public address. Do not retry it.")
    return addresses


class _CheckedTransport(httpx.AsyncHTTPTransport):
    """Connects to the addresses that were checked, without looking the name up again.

    A name that gets a private address after the check would otherwise lead the
    download into the home network. The request carries the addresses in its
    ``checked_addresses`` extension; one without them fails with a ``KeyError``.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Send ``request`` to the first checked address that accepts a connection.

        Args:
            request: The request, its URL with the host name.

        Returns:
            The response.

        Raises:
            httpx.ConnectError: If no address accepts a connection, or the
                certificate is not valid for the host name.
            httpx.ConnectTimeout: If the last address does not answer in time.
        """
        addresses: list[str] = request.extensions["checked_addresses"]
        # The Host header is already set, from the name. The certificate is checked
        # against the name as well.
        extensions = {**request.extensions, "sni_hostname": request.url.raw_host.decode("ascii")}
        for left, address in enumerate(addresses, start=1 - len(addresses)):
            try:
                return await super().handle_async_request(
                    httpx.Request(
                        request.method,
                        request.url.copy_with(host=address),
                        headers=request.headers,
                        stream=request.stream,
                        extensions=extensions,
                    )
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if left == 0:
                    raise
        raise httpx.ConnectError("no address to connect to", request=request)


async def _read_body(response: httpx.Response) -> bytes:
    """Read a response up to the size limit.

    Args:
        response: The open streamed response.

    Returns:
        The body.

    Raises:
        ToolError: If the body is, or says it is, larger than the limit.
    """
    too_big = ToolError("The image file is larger than 10 MB. Do not retry it.")
    declared = response.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > MAX_DOWNLOAD_BYTES:
        raise too_big
    body = bytearray()
    async for chunk in response.aiter_raw():
        body += chunk
        if len(body) > MAX_DOWNLOAD_BYTES:
            raise too_big
    return bytes(body)


async def _follow(client: httpx.AsyncClient, url: httpx.URL) -> tuple[bytes, str]:
    """Request ``url``, following redirects by hand so each target is checked.

    Args:
        client: A client that does not follow redirects itself.
        url: The address to start from.

    Returns:
        The body of the first response that is not a redirect, and its address.

    Raises:
        ToolError: If an address is refused, the site answers with an error, there
            are too many redirects or the body is too large.
    """
    for _ in range(MAX_REDIRECTS + 1):
        checked = {"checked_addresses": await _check_address(url)}
        async with client.stream("GET", url, extensions=checked) as response:
            if response.next_request is not None:
                url = response.next_request.url
                continue
            if response.status_code >= _FIRST_ERROR_STATUS:
                raise ToolError(
                    f"The image could not be downloaded (HTTP {response.status_code}). "
                    "Do not retry it."
                )
            return await _read_body(response), str(url)
    raise ToolError("The image address has too many redirects. Do not retry it.")


async def _download(url: str) -> tuple[bytes, str]:
    """Download a picture within the time and size limits.

    Args:
        url: The address of the picture.

    Returns:
        The file's bytes and the address they came from after any redirects.

    Raises:
        ToolError: If anything on the way is refused or fails.
    """
    try:
        # trust_env is off: behind a proxy, the address checked here would not be
        # the one the connection goes to. No connection is used twice: two names can
        # share an address, and an open one was checked for the first name only.
        transport = _CheckedTransport(
            trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)
        )
        async with (
            asyncio.timeout(TOTAL_TIMEOUT),
            httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(TOTAL_TIMEOUT, connect=CONNECT_TIMEOUT),
                follow_redirects=False,
                trust_env=False,
                headers=_HEADERS,
            ) as client,
        ):
            return await _follow(client, httpx.URL(url))
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ToolError("Downloading the image took too long.") from exc
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        raise ToolError(f"The image could not be downloaded ({type(exc).__name__}).") from exc


def _flatten(image: Image.Image) -> Image.Image:
    """Return ``image`` as RGB on a white background, on a canvas without metadata."""
    canvas = Image.new("RGB", image.size, "white")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas
    if image.mode == "I;16":
        # A plain conversion clips 16-bit gray to 8 bits, which turns it white.
        image = image.point(lambda value: value * (1 / 256)).convert("L")
    canvas.paste(image.convert("RGB"))
    return canvas


async def _load_attachment(address: str) -> bytes:
    """Return the file of a picture the user attached.

    Args:
        address: The ``data:`` or web address the client sent. A web address
            goes through the same checks as any other picture's.

    Returns:
        The file's bytes.

    Raises:
        ToolError: If the data cannot be decoded or the download is refused or
            fails.
    """
    if address[:5].lower() != "data:":
        data, _final_url = await download_once(address, _download)
        return data
    header, _, body = address.partition(",")
    if not header.lower().endswith(";base64"):
        return unquote_to_bytes(body)
    try:
        return base64.b64decode(body)
    except ValueError:
        # Without the cause: nothing about the picture's data may be shown.
        raise ToolError(_DAMAGED) from None


class _Prepared(NamedTuple):
    """A picture ready to be sent.

    Args:
        jpeg: The file.
        width: Its width in pixels.
        height: Its height in pixels.
        zoom: How many times as large things are as in the whole picture.
    """

    jpeg: bytes
    width: int
    height: int
    zoom: float


def _cut(picture: Image.Image, region: _Region, max_side: int) -> tuple[Image.Image, float]:
    """Cut one region out of a picture and bring it to a size that is easy to read.

    Args:
        picture: The whole picture at its original size.
        region: The part to show.
        max_side: The longer side the result may have at most, in pixels.

    Returns:
        The region, and how many times as large things are in it as in the whole
        picture when that is shown with ``max_side``.
    """
    whole_scale = min(1.0, max_side / max(picture.size))
    part = picture.crop(region.box(picture.size))
    longer = max(part.size)
    scale = 1.0
    if longer < ENLARGED_SIDE:
        scale = min(ENLARGED_SIDE / longer, MAX_ENLARGEMENT)
    elif longer > max_side:
        scale = max_side / longer
    if scale != 1.0:
        width, height = (max(1, round(side * scale)) for side in part.size)
        part = part.resize((width, height), Image.Resampling.LANCZOS)
    return part, scale / whole_scale


def _prepare(
    data: bytes,
    *,
    region: _Region | None = None,
    max_side: int = MAX_SIDE,
    min_side: int = MIN_SIDE,
) -> _Prepared:
    """Decode a picture file and write it, or one region of it, again as a small JPEG.

    Blocking, so call it in a thread. The sizes are checked on the file's header,
    before any pixel is decoded, and always on the whole picture.

    Args:
        data: The file.
        region: The part to show, or ``None`` for the whole picture.
        max_side: The longer side of the written picture at most, in pixels.
        min_side: The shorter side the file must have at least.

    Returns:
        The JPEG, its size and how much larger it shows things.

    Raises:
        ToolError: If the file is not one of the accepted formats, is damaged, or
            is too large or too small.
    """
    try:
        image = Image.open(io.BytesIO(data), formats=_FORMATS)
    except Image.DecompressionBombError as exc:
        raise ToolError(_TOO_LARGE) from exc
    except UnidentifiedImageError as exc:
        raise ToolError(_NOT_AN_IMAGE) from exc
    except (OSError, SyntaxError, ValueError, EOFError, struct.error) as exc:
        # What the decoders raise for a broken header.
        raise ToolError(_DAMAGED) from exc
    with image:
        if image.width * image.height > MAX_PIXELS:
            raise ToolError(_TOO_LARGE)
        if min(image.size) < min_side:
            raise ToolError("This is an icon or tracking image.")
        try:
            if region is None:
                # Decodes a large JPEG at a reduced size, never below the size asked
                # for, which saves hundreds of MB on a photo. No effect on the rest.
                # A region needs the full detail.
                image.draft("RGB", (max_side, max_side))
            picture = _flatten(ImageOps.exif_transpose(image))
        except (OSError, SyntaxError, ValueError, EOFError, struct.error) as exc:
            raise ToolError(_DAMAGED) from exc
    zoom = 1.0
    if region is None:
        picture.thumbnail((max_side, max_side))
    else:
        picture, zoom = _cut(picture, region, max_side)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=_JPEG_QUALITY)
    return _Prepared(out.getvalue(), picture.width, picture.height, zoom)


class ViewImageTool(BaseTool[ViewImageArgs]):
    """Open one picture and hand it to the model.

    Only addresses that came from the user, a search or a page already read are
    opened, by the same rule and with the same messages as ``fetch_webpage``. The
    host must resolve to public addresses only, and so must every redirect target.
    The download connects to one of the addresses that were checked.

    A picture the user attached is opened by its name, in a run that was given
    some (see :func:`golem.tools.provenance.activate`).

    With ``left``, ``top``, ``right`` and ``bottom`` only that region is shown, cut
    from the original at full detail and enlarged if it is small.

    Needs no configuration and has no health check: there is no service behind it.
    """

    @property
    def metadata(self) -> ToolMetadata:
        """Return tool metadata.

        Returns:
            A :class:`~golem.tools.base.ToolMetadata` with ``name="view_image"``.
        """
        return ToolMetadata(
            name=VIEW_IMAGE_TOOL,
            description=(
                "Look at one image listed on a page you read, such as a chart, diagram, "
                "label or photo. The image is shown to you after the tool results. Accepts "
                "JPEG, PNG, WebP and GIF. To see small details, give a region. It is cut from "
                "the original picture at full detail and enlarged."
            ),
            args_schema=ViewImageArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: ViewImageArgs, emitter: StatusEmitter) -> ToolResult:
        """Fetch the picture and return it, or a failure the model can act on.

        Args:
            args: Validated arguments. A region that is not one is refused here.
            emitter: Unused; ``execute_tools`` reports the call and its result.

        Returns:
            A result with one image, or a failed result.
        """
        url = str(args.url)
        attached = attachment(url)
        if attached is None and is_attachment(url):
            # Not recorded as tried: there is no such picture.
            return ToolResult(success=False, data="", error=_UNKNOWN_ATTACHMENT)
        try:
            region = _Region.from_args(args)
        except ToolError as exc:
            # Before the attempt is recorded: the picture itself did not fail.
            return ToolResult(success=False, data="", error=exc.message)
        record_attempt("picture", url)
        try:
            if attached is None:
                self._check_provenance(url)
                data, final_url = await download_once(url, _download)
                prepare = partial(_prepare, data, region=region)
            else:
                data, final_url = await _load_attachment(attached), url
                prepare = partial(
                    _prepare, data, region=region, max_side=MAX_ATTACHED_SIDE, min_side=0
                )
            loop = asyncio.get_running_loop()
            shown = await loop.run_in_executor(_PICTURE_THREADS, prepare)
        except ToolError as exc:
            # Returned rather than raised: the tool node recognizes a free first
            # refusal by its exact text.
            return ToolResult(success=False, data="", error=exc.message)
        record_opened("picture", url, final_url)
        edges = None if region is None else str(region)
        logger.debug(
            "view_image: image ready",
            extra={
                "url": url,
                "region": edges,
                "bytes_in": len(data),
                "width": shown.width,
                "height": shown.height,
            },
        )
        text = f"Image shown below: {url} ({shown.width} x {shown.height})"
        if edges is not None:
            text += (
                f". One region: {edges}. It is shown {shown.zoom:.1f} times as large as in the "
                "whole picture."
            )
        data_uri = f"data:image/jpeg;base64,{base64.b64encode(shown.jpeg).decode('ascii')}"
        image = ToolImage(
            url=url, data_uri=data_uri, width=shown.width, height=shown.height, region=edges
        )
        return ToolResult(success=True, data=text, images=[image])

    @staticmethod
    def _check_provenance(url: str) -> None:
        """Refuse an address the model invented, remembering the refusal.

        Args:
            url: The requested address.

        Raises:
            ToolError: If the address came from nowhere the run has seen.
        """
        origin = classify(url)
        if origin is SourceOrigin.MODEL:
            if was_rejected(url):
                raise ToolError(PROVENANCE_REPEAT_REJECTION)
            record_rejected(url)
            logger.warning("view_image: rejected a model-originated URL", extra={"url": url})
            raise ToolError(PROVENANCE_REJECTION)
        if origin is SourceOrigin.UNKNOWN:
            # Fails open like fetch_webpage: both topologies activate a registry.
            logger.warning("view_image: no provenance registry active", extra={"url": url})
