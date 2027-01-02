"""Shared URL normalization and extraction helpers.

Normalization exists so two spellings of the same resource compare equal: for
citation dedup, and for provenance membership tests. It is deliberately
conservative. Extraction pulls URLs out of user text and out of the markdown a
fetched page rendered to, which is how a URL earns a provenance other than
``model``. It also reads the raw HTML of a page, because the markdown drops many
of the links and pictures that stand on it.
"""

import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import parse_qsl, quote, urldefrag, urlencode, urljoin, urlsplit, urlunsplit

from pydantic import HttpUrl, TypeAdapter, ValidationError

_HTTP_URL: TypeAdapter[HttpUrl] = TypeAdapter(HttpUrl)

# Analytics parameters that identify a referral, never a resource. ``ref`` is
# deliberately absent: it is meaningful on some sites (e.g. it selects content).
_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "igshid",
    }
)

_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}

# A bare absolute URL. Whitespace, quotes, angle brackets, and square brackets
# terminate it; parentheses do not, because they occur inside real paths (e.g.
# a Wikipedia "..._(disambiguation)" article). Unbalanced trailing parens are
# trimmed afterwards, which is what closes a markdown "](url)" target.
_URL_RE = re.compile(r"""https?://[^\s<>"'`\[\]]+""", re.IGNORECASE)

# A markdown link target, which may be relative. Tolerates an angle-bracketed
# target and an optional quoted title.
_MARKDOWN_LINK_RE = re.compile(r"""\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+["'][^"']*["'])?\s*\)""")

# A host name written without a scheme, with an optional port, path and query, in letters
# of any script. Latin letters (_L) and the letters of other scripts (_N) are kept apart,
# because Chinese, for example, has no spaces around a name: in "see example.com now"
# written that way, the name ends where the script changes. A label is therefore in one
# of the two. Both contain combining marks, which are not letters to ``re``: many scripts
# write vowels with them.
_L = r"a-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0300-\u036f\u1e00-\u1eff"
_MARKS = "".join(
    char for char in map(chr, range(0x0370, 0x10000)) if unicodedata.category(char).startswith("M")
)
_N = rf"(?:[^\W\d_{_L}]|[{_MARKS}])"
# The lookbehinds keep a match from starting inside a word, a path or another address.
_BARE_HOST_RE = re.compile(
    rf"""(?<![0-9@./:\-])(?:(?<![{_L}_])(?=[{_L}0-9])|(?<![^\W\d_{_L}])(?<![{_MARKS}])(?={_N}))
    (?:(?:[{_L}0-9](?:[{_L}0-9-]{{0,61}}[{_L}0-9])?
        |(?:{_N}|[0-9])(?:(?:{_N}|[0-9-]){{0,61}}(?:{_N}|[0-9]))?)\.)+
    (?:[{_L}]{{2,63}}(?![{_L}0-9_@-])|{_N}{{2,63}}(?!{_N}|[0-9_@-]))
    (?::[0-9]{{1,5}})?
    (?:[/?][^\s<>"'`\[\]]*)?""",
    re.IGNORECASE | re.VERBOSE,
)
# The lookbehind lets a match start only at the start of a word. Without it a long
# text without spaces takes quadratic time.
_MAIL_RE = re.compile(r"""(?<![^\s<>"'(),;:])[^\s<>"'(),;:]+@[^\s<>"'(),;:]+""")

# Regions of a page whose pictures are logos and icons rather than content.
_CHROME_TAGS = frozenset({"nav", "header", "footer"})
_MIN_DECLARED_SIDE = 100
_PIXELS_RE = re.compile(r"\s*(\d{1,9})(?:\.\d+)?\s*(?:px)?\s*")
_SRCSET_SIZE_RE = re.compile(r"(\d{1,9}(?:\.\d+)?)[wx]")

# A percent code, or a run of letters that an address must write as percent codes.
_CODE_OR_LETTERS_RE = re.compile(r"%[0-9a-fA-F]{2}|[^\x00-\x7f]+")

# Punctuation that commonly abuts a URL in prose and is not part of it.
_TRAILING_PUNCTUATION = ".,;:!?"


def _encode_letters(text: str) -> str:
    """Write the letters outside ASCII as percent codes, and all codes in capitals."""

    def _encode(match: re.Match[str]) -> str:
        found = match.group()
        # "replace" covers half of a surrogate pair, which has no UTF-8 form.
        return found.upper() if found[0] == "%" else quote(found, errors="replace")

    return _CODE_OR_LETTERS_RE.sub(_encode, text)


def _ascii_host(host: str) -> str:
    """Return a host name in its ``xn--`` form, or as it is when it has none."""
    if host.isascii():
        return host
    try:
        # The conversion the tools' URL arguments go through, so both forms agree.
        return _HTTP_URL.validate_python(f"https://{host}/").host or host
    except ValidationError:
        return host


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` for comparison and dedup.

    Normalizes only what is safe: lowercases the scheme and host, drops a default
    port, removes the fragment and any userinfo, strips known tracking
    parameters, removes a trailing slash from a non-root path, and writes an
    empty path as ``/``, which is the same resource. Letters outside ASCII
    are written as percent codes in the path and query, and as an ``xn--`` name
    in the host, so a typed address equals its encoded form. Deliberately
    does NOT touch path case, file extensions, or query parameter order, because
    ``/a.htm`` and ``/a.html`` are different resources and merging them would be
    wrong.

    Total by construction: a string that cannot be parsed as an absolute URL is
    returned stripped, so callers (notably ``classify``) never have to guard.

    Args:
        url: The URL to canonicalize.

    Returns:
        The canonical form, for comparison only. Always display the original URL.
    """
    stripped = url.strip()
    try:
        parts = urlsplit(stripped)
        host = _ascii_host(parts.hostname or "")
        port = parts.port
    except ValueError:
        # Malformed authority (e.g. an unclosed IPv6 bracket). Nothing to
        # canonicalize; compare on the raw text rather than raising.
        return stripped
    if not parts.scheme or not host:
        return stripped

    scheme = parts.scheme.lower()
    netloc = host if port is None or _DEFAULT_PORTS.get(scheme) == port else f"{host}:{port}"

    path = _encode_letters(parts.path) or "/"
    while len(path) > 1 and path.endswith("/"):
        path = path[:-1]

    query = urlencode(
        [
            (key, value)
            # "surrogateescape" keeps codes that are not UTF-8 apart.
            for key, value in parse_qsl(
                _encode_letters(parts.query), keep_blank_values=True, errors="surrogateescape"
            )
            if key.lower() not in _TRACKING_PARAMS
        ],
        errors="surrogateescape",
    )
    return urlunsplit((scheme, netloc, path, query, ""))


def comparison_key(url: str) -> str:
    """Return a looser form of ``url``, to match an address a person wrote.

    Args:
        url: The address.

    Returns:
        The normalized form without the scheme, a leading ``www.`` and a trailing
        slash.
    """
    _scheme, _, rest = normalize_url(url).partition("://")
    return rest.removeprefix("www.").rstrip("/")


def has_path(url: str) -> bool:
    """Return whether an absolute URL names more than a host."""
    parts = urlsplit(url)
    return parts.path not in ("", "/") or bool(parts.query)


def _trim(raw: str) -> str:
    """Strip trailing prose punctuation and unbalanced closing parentheses."""
    trimmed = raw.rstrip(_TRAILING_PUNCTUATION)
    while trimmed.endswith(")") and trimmed.count(")") > trimmed.count("("):
        trimmed = trimmed[:-1].rstrip(_TRAILING_PUNCTUATION)
    return trimmed


def extract_urls(text: str) -> list[str]:
    """Return absolute http(s) URLs appearing in ``text``.

    Handles bare URLs, markdown links, and angle-bracketed URLs, and strips
    trailing punctuation that commonly abuts a URL in prose.

    Args:
        text: Arbitrary text, typically a user message or a report body.

    Returns:
        The URLs in first-appearance order, deduplicated by exact string.
    """
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.finditer(text):
        candidate = _trim(match.group(0))
        if candidate and candidate not in seen:
            seen.add(candidate)
            found.append(candidate)
    return found


def extract_user_urls(text: str) -> list[str]:
    """Return the addresses in a user's own words, also those without a scheme.

    For what the user wrote only. In a page or an earlier answer a bare name is
    far more often a product or a file than an address to open.

    Args:
        text: What the user wrote.

    Returns:
        What :func:`extract_urls` finds, then every host name written without a
        scheme, in letters of any script and with its path if it has one, as an
        ``https://`` address and otherwise as typed. Mail
        addresses and parts of full addresses are left out. A file name such as
        ``report.pdf`` can be among them, which only allows an address the user
        wrote.
    """
    rest = _MAIL_RE.sub(" ", _URL_RE.sub(" ", text))
    bare = (f"https://{_trim(match.group())}" for match in _BARE_HOST_RE.finditer(rest))
    return list(dict.fromkeys([*extract_urls(text), *bare]))


def extract_links(markdown: str, base_url: str) -> list[str]:
    """Return absolute http(s) URLs linked from ``markdown``.

    Markdown link targets are frequently relative: the Federal Reserve FEDS pages
    link their PDFs as ``/pubs/feds/1998/199820/199820pap.pdf``. Those are
    resolved against ``base_url``, without which following a legitimate link
    would misclassify as model-originated.

    Args:
        markdown: The extracted page content.
        base_url: The URL the page was fetched from, used to resolve relatives.

    Returns:
        Absolute http(s) URLs in first-appearance order, deduplicated.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        try:
            absolute = urljoin(base_url, candidate)
        except ValueError:
            return
        if not absolute.lower().startswith(("http://", "https://")):
            return
        if absolute not in seen:
            seen.add(absolute)
            found.append(absolute)

    for match in _MARKDOWN_LINK_RE.finditer(markdown):
        _add(_trim(match.group(1)))
    for url in extract_urls(markdown):
        _add(url)
    return found


@dataclass(frozen=True)
class PageImage:
    """One picture on a page.

    Args:
        urls: Its absolute addresses, the one to open first. Lazy loading and
            ``srcset`` give one picture several.
        alt: Its alt text as written, or ``""``.
        minor: Whether it is unlikely to be content: it stands in a navigation,
            header or footer region, is an SVG, or is declared to be small.
    """

    urls: tuple[str, ...]
    alt: str = ""
    minor: bool = False


@dataclass(frozen=True)
class PageReferences:
    """What a page's HTML links to and shows, in page order without duplicates.

    Args:
        links: The targets of its links, absolute and without fragments.
        images: Its pictures.
    """

    links: list[str] = field(default_factory=list)
    images: list[PageImage] = field(default_factory=list)


def _largest_in_srcset(srcset: str) -> str:
    """Return the address of the largest entry of a ``srcset``, or ``""``."""
    best, best_size = "", 0.0
    # Split on whitespace, not commas: an address may contain commas.
    tokens = deque(srcset.split())
    while tokens:
        url = tokens.popleft()
        size = 1.0
        if url.endswith(","):
            url = url.rstrip(",")
        elif tokens:
            descriptor, _, following = tokens.popleft().partition(",")
            if following:
                tokens.appendleft(following)
            match = _SRCSET_SIZE_RE.fullmatch(descriptor)
            size = float(match.group(1)) if match else 1.0
        if url and size > best_size:
            best, best_size = url, size
    return best


def _declared_small(attrs: dict[str, str]) -> bool:
    """Return whether an image tag declares a side under the minimum."""
    sides = (_PIXELS_RE.fullmatch(attrs.get(name, "")) for name in ("width", "height"))
    return any(side is not None and int(side.group(1)) < _MIN_DECLARED_SIDE for side in sides)


class _ReferenceParser(HTMLParser):
    """Collects the raw addresses of a page's links and pictures."""

    def __init__(self) -> None:
        super().__init__()
        self.base: str | None = None
        self.links: list[str] = []
        self.images: list[PageImage] = []
        self._chrome: dict[str, int] = dict.fromkeys(_CHROME_TAGS, 0)
        # The entries of an open <picture>, which belong to the <img> inside it.
        self._sources: list[str] | None = None

    def _add_image(self, urls: list[str], attrs: dict[str, str]) -> None:
        minor = any(self._chrome.values()) or _declared_small(attrs)
        self.images.append(PageImage(urls=tuple(urls), alt=attrs.get("alt", ""), minor=minor))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Read one opening tag."""
        values = {name: value or "" for name, value in attrs}
        if tag in self._chrome:
            self._chrome[tag] += 1
        elif tag == "base" and self.base is None:
            self.base = values.get("href")
        elif tag == "a":
            self.links.append(values.get("href", ""))
        elif tag == "picture":
            self._sources = []
        elif tag == "source" and self._sources is not None:
            self._sources.append(_largest_in_srcset(values.get("srcset", "")))
        elif tag == "img":
            # The lazy addresses first: next to one, src is a placeholder.
            own = [values.get(name, "") for name in ("data-src", "data-lazy-src", "src")]
            own.append(_largest_in_srcset(values.get("srcset", "")))
            self._add_image([*own, *(self._sources or [])], values)
            if self._sources is not None:
                self._sources = []

    def handle_endtag(self, tag: str) -> None:
        """Read one closing tag."""
        if self._chrome.get(tag):
            self._chrome[tag] -= 1
        elif tag == "picture":
            if self._sources:
                self._add_image(self._sources, {})
            self._sources = None


def _resolve(raw: str, base_url: str) -> str | None:
    """Return an address from a page as an absolute http(s) URL, or ``None``.

    Validated the way the tools validate their argument, so a space, say, is
    written as the tools will receive it.
    """
    stripped = raw.strip()
    # The data: test only avoids resolving a whole embedded picture.
    if not stripped or stripped.startswith("#") or stripped[:5].lower() == "data:":
        return None
    try:
        absolute = urldefrag(urljoin(base_url, stripped)).url
        return str(_HTTP_URL.validate_python(absolute))
    except (ValidationError, ValueError):
        return None


def html_references(html: str, base_url: str) -> PageReferences:
    """Return what the raw HTML of a page links to and shows.

    Reads ``a[href]``, ``img`` (``src``, ``data-src`` and ``data-lazy-src``) and
    the largest entry of each ``srcset``, including ``source`` in a ``picture``.
    A ``<base href>`` is respected.

    Args:
        html: The page's HTML.
        base_url: The URL the page was read from, used to resolve relatives.

    Returns:
        The http(s) links and pictures.
    """
    parser = _ReferenceParser()
    parser.feed(html)
    parser.close()
    base = _resolve(parser.base or "", base_url) or base_url
    links = dict.fromkeys(url for raw in parser.links if (url := _resolve(raw, base)))
    images: dict[str, PageImage] = {}
    for image in parser.images:
        urls = tuple(dict.fromkeys(url for raw in image.urls if (url := _resolve(raw, base))))
        if not urls:
            continue
        minor = image.minor or urlsplit(urls[0]).path.lower().endswith((".svg", ".svgz"))
        # A logo in the header may stand in the content as well.
        if urls[0] not in images or (images[urls[0]].minor and not minor):
            images[urls[0]] = PageImage(urls=urls, alt=image.alt, minor=minor)
    return PageReferences(links=list(links), images=list(images.values()))
