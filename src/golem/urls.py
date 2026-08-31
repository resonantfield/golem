"""Shared URL normalization and extraction helpers.

Normalization exists so two spellings of the same resource compare equal: for
citation dedup, and for provenance membership tests. It is deliberately
conservative. Extraction pulls URLs out of user text and out of the markdown a
fetched page rendered to, which is how a URL earns a provenance other than
``model``.
"""

import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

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

# Punctuation that commonly abuts a URL in prose and is not part of it.
_TRAILING_PUNCTUATION = ".,;:!?"


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` for comparison and dedup.

    Normalizes only what is safe: lowercases the scheme and host, drops a default
    port, removes the fragment and any userinfo, strips known tracking
    parameters, and removes a trailing slash from a non-root path. Deliberately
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
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        # Malformed authority (e.g. an unclosed IPv6 bracket). Nothing to
        # canonicalize; compare on the raw text rather than raising.
        return stripped
    if not parts.scheme or not host:
        return stripped

    scheme = parts.scheme.lower()
    netloc = host if port is None or _DEFAULT_PORTS.get(scheme) == port else f"{host}:{port}"

    path = parts.path
    while len(path) > 1 and path.endswith("/"):
        path = path[:-1]

    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() not in _TRACKING_PARAMS
        ]
    )
    return urlunsplit((scheme, netloc, path, query, ""))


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
