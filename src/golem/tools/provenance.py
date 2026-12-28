"""Per-run URL provenance: how did this URL reach the fetcher?

A worker that cannot search will fetch URLs it invented, and those fabrications
are indistinguishable from real reads once they become a ``Source``. This module
records where every URL came from so the fabrication rate is a number rather than
an inference.

It measures and enforces. ``classify`` labels each URL ``fetch_webpage`` is
asked to read, and ``fetch_webpage`` refuses one that classifies as ``MODEL``
before any network call; the ``rejected`` set lets a retry of an
already-refused URL get a sharper refusal. ``UNKNOWN`` (no registry active)
fails open: the fetch runs and a warning is logged.

The registry lives in a :class:`~contextvars.ContextVar` because
``asyncio.gather`` copies the context per task: each worker dispatched from a
research round gets an isolated registry with no explicit plumbing, while
mutations to the registry it holds stay visible throughout that task's subtree,
including nested tool calls.

A registry can also number the pages read in its run (``number_sources``), so a
research worker can say which page backs which claim. Quick leaves it off.
"""

import logging
from collections.abc import Iterable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum

from golem.urls import normalize_url

logger = logging.getLogger(__name__)

# Ceiling on how many links one fetched page may contribute, so a link-heavy
# page (a site index, a search results page) cannot grow the registry without
# bound over a long run.
MAX_DERIVED_PER_PAGE: int = 200


class SourceOrigin(StrEnum):
    """How the URL behind a :class:`~golem.agent.research.models.Source` was obtained.

    Attributes:
        SEARCHED: Appeared in a ``web_search`` result this run.
        DERIVED: Linked from a page fetched this run.
        USER: Appeared in the user's own message.
        MODEL: None of the above. This is the fabrication signal.
        UNKNOWN: No registry was active for this context.
    """

    SEARCHED = "searched"
    DERIVED = "derived"
    USER = "user"
    MODEL = "model"
    UNKNOWN = "unknown"


@dataclass
class UrlRegistry:
    """The URLs a single run has independently seen, stored normalized.

    Args:
        user: URLs from the user's own message(s).
        searched: URLs returned by ``web_search`` this run.
        derived: URLs linked from pages successfully fetched this run.
        rejected: URLs already refused this run, so a retry can be damped.
        number_sources: Whether the pages read in this run get source numbers.
        numbers: The number of each page read, by normalized final URL.
    """

    user: set[str] = field(default_factory=set)
    searched: set[str] = field(default_factory=set)
    derived: set[str] = field(default_factory=set)
    rejected: set[str] = field(default_factory=set)
    number_sources: bool = False
    numbers: dict[str, int] = field(default_factory=dict)


_REGISTRY: ContextVar[UrlRegistry | None] = ContextVar("golem_url_registry", default=None)


def activate(
    user_urls: Iterable[str], *, number_sources: bool = False
) -> Token[UrlRegistry | None]:
    """Install a fresh registry for the current context.

    Args:
        user_urls: URLs taken from the user's own message(s), seeding the
            ``USER`` set.
        number_sources: Whether to number the pages read in this run (see
            :func:`source_number`).

    Returns:
        The token to hand back to :func:`deactivate`, which the caller must do in
        a ``finally`` so a registry never outlives its run.
    """
    registry = UrlRegistry(
        user={normalize_url(url) for url in user_urls}, number_sources=number_sources
    )
    return _REGISTRY.set(registry)


def deactivate(token: Token[UrlRegistry | None]) -> None:
    """Restore whatever registry was installed before the matching :func:`activate`."""
    _REGISTRY.reset(token)


def record_searched(urls: Iterable[str]) -> None:
    """Record URLs returned by a search. No-op when no registry is active."""
    registry = _REGISTRY.get()
    if registry is None:
        return
    registry.searched.update(normalize_url(url) for url in urls)


def record_derived(urls: Iterable[str]) -> None:
    """Record URLs linked from a successfully fetched page.

    Capped at :data:`MAX_DERIVED_PER_PAGE` per call. No-op when no registry is
    active.

    Args:
        urls: Absolute URLs linked from the page just read.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return
    accepted = list(urls)[:MAX_DERIVED_PER_PAGE]
    registry.derived.update(normalize_url(url) for url in accepted)


def source_number(url: str) -> int | None:
    """Return the source number of a page that was just read, assigning one if new.

    Call it only for a successful read, with the page's final URL. Numbers start
    at 1 in reading order, and the same page always gets the same number.

    Args:
        url: The final URL of the page.

    Returns:
        The page's number, or ``None`` when no registry is active or the active
        one does not number its sources.
    """
    registry = _REGISTRY.get()
    if registry is None or not registry.number_sources:
        return None
    return registry.numbers.setdefault(normalize_url(url), len(registry.numbers) + 1)


def record_rejected(url: str) -> None:
    """Remember that ``url`` was refused this run. No-op when no registry is active.

    Kept separate from :func:`classify` on purpose: rejection memory is a
    different question from origin, and folding it in would make
    :class:`SourceOrigin` mean two things.

    Args:
        url: The URL that was refused.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return
    registry.rejected.add(normalize_url(url))


def was_rejected(url: str) -> bool:
    """Return whether ``url`` was already refused this run. Never raises.

    Comparison is normalized, so a retry differing only by a trailing slash or a
    tracking parameter is still recognized.

    Args:
        url: The URL about to be refused again.

    Returns:
        ``True`` when this URL was already refused in this run. ``False`` when no
        registry is active, failing open the way :func:`classify` returns
        ``UNKNOWN`` rather than raising.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return False
    return normalize_url(url) in registry.rejected


def classify(url: str) -> SourceOrigin:
    """Return how ``url`` was obtained in the current run. Never raises.

    Precedence is ``USER``, then ``SEARCHED``, then ``DERIVED``: a link the user
    supplied stays attributed to the user even if a search later returns it. All
    membership tests compare normalized URLs.

    Args:
        url: The URL about to be turned into a ``Source``.

    Returns:
        The origin, or :attr:`SourceOrigin.UNKNOWN` when no registry is active.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return SourceOrigin.UNKNOWN
    key = normalize_url(url)
    if key in registry.user:
        return SourceOrigin.USER
    if key in registry.searched:
        return SourceOrigin.SEARCHED
    if key in registry.derived:
        return SourceOrigin.DERIVED
    return SourceOrigin.MODEL
