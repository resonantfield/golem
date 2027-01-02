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
research worker can say which page backs which claim. Quick leaves it off. It
also keeps the pages and pictures the run tried to open, and which of them it did.

A research run's registry holds the pictures the user attached as well, by name
(``attachment:1``), so ``view_image`` can open one. Every registry keeps the newest
few picture files the run downloaded, so that looking at another part of one makes
no second request. They are let go when the run ends.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Literal

from golem.urls import normalize_url

logger = logging.getLogger(__name__)

# Ceiling on how many links one fetched page may contribute, so a link-heavy
# page (a site index, a search results page) cannot grow the registry without
# bound over a long run.
MAX_DERIVED_PER_PAGE: int = 2_000

# Picture files one run keeps. Each can have 10 MB.
MAX_KEPT_DOWNLOADS: int = 4

ATTACHMENT_PREFIX = "attachment:"
"""Opens the name of a picture the user attached, such as ``attachment:1``."""

type AttemptKind = Literal["page", "picture"]
"""What a run tried to open: a page to read or a picture to look at."""

type DownloadedFile = tuple[bytes, str]
"""A file as it was downloaded, and the address it came from in the end."""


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


@dataclass(frozen=True)
class Attempt:
    """One address a run tried to open.

    Args:
        url: The address as first requested.
        opened: Whether any attempt succeeded.
        final_url: The address that was read in the end, once one was.
    """

    url: str
    opened: bool = False
    final_url: str | None = None


def _no_attempts() -> dict[AttemptKind, dict[str, Attempt]]:
    """Return empty attempt records for both kinds."""
    return {"page": {}, "picture": {}}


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
        view_image: Whether the run's model is offered ``view_image``.
        attempts: The pages and pictures the run tried to open, by normalized
            requested URL, in order of the first attempt.
        attachments: The address of each picture the user attached, by name.
            Left out of ``repr``: most are ``data:`` addresses, the picture itself.
        downloads: The newest picture files downloaded, by normalized requested
            URL, the oldest first. Left out of ``repr`` for the same reason.
        download_locks: One lock per address, so that two calls in one turn
            share a download.
        ended: Whether the run is over and nothing may be kept any more.
    """

    user: set[str] = field(default_factory=set)
    searched: set[str] = field(default_factory=set)
    derived: set[str] = field(default_factory=set)
    rejected: set[str] = field(default_factory=set)
    number_sources: bool = False
    numbers: dict[str, int] = field(default_factory=dict)
    view_image: bool = False
    attempts: dict[AttemptKind, dict[str, Attempt]] = field(default_factory=_no_attempts)
    attachments: dict[str, str] = field(default_factory=dict, repr=False)
    downloads: dict[str, DownloadedFile] = field(default_factory=dict, repr=False)
    download_locks: dict[str, asyncio.Lock] = field(default_factory=dict, repr=False)
    ended: bool = False


_REGISTRY: ContextVar[UrlRegistry | None] = ContextVar("golem_url_registry", default=None)


def activate(
    user_urls: Iterable[str],
    *,
    number_sources: bool = False,
    view_image: bool = False,
    attachments: Mapping[str, str] | None = None,
    opened: Iterable[str] = (),
) -> Token[UrlRegistry | None]:
    """Install a fresh registry for the current context.

    Args:
        user_urls: URLs taken from the user's own message(s), seeding the
            ``USER`` set.
        number_sources: Whether to number the pages read in this run (see
            :func:`source_number`).
        view_image: Whether the run's model is offered ``view_image``. One
            ``fetch_webpage`` serves every topology, so it learns this per run.
        attachments: The address of each picture the user attached, by name, for
            a run that may open them (see :func:`attachment`).
        opened: Addresses opened earlier in the same request, by another worker.
            They count as ``DERIVED``.

    Returns:
        The token to hand back to :func:`deactivate`, which the caller must do in
        a ``finally`` so a registry never outlives its run.
    """
    registry = UrlRegistry(
        user={normalize_url(url) for url in user_urls},
        derived={normalize_url(url) for url in opened},
        number_sources=number_sources,
        view_image=view_image,
        attachments=dict(attachments or {}),
    )
    return _REGISTRY.set(registry)


def deactivate(token: Token[UrlRegistry | None]) -> None:
    """Restore whatever registry was installed before the matching :func:`activate`.

    The files the run downloaded are let go here. A task that was started in the run
    and is still stopping holds the registry a little longer.

    Args:
        token: What :func:`activate` returned.
    """
    registry = _REGISTRY.get()
    if registry is not None:
        registry.ended = True
        registry.downloads.clear()
    _REGISTRY.reset(token)


def record_searched(urls: Iterable[str]) -> None:
    """Record URLs returned by a search. No-op when no registry is active."""
    registry = _REGISTRY.get()
    if registry is None:
        return
    registry.searched.update(normalize_url(url) for url in urls)


def record_derived(urls: Iterable[str]) -> None:
    """Record URLs linked from or shown on a successfully fetched page.

    Capped at :data:`MAX_DERIVED_PER_PAGE` different URLs per call. No-op when no registry is
    active.

    Args:
        urls: Absolute URLs from the page just read, the most useful first.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return
    accepted = list(dict.fromkeys(normalize_url(url) for url in urls))
    registry.derived.update(accepted[:MAX_DERIVED_PER_PAGE])


def view_image_offered() -> bool:
    """Return whether the current run's model is offered ``view_image``."""
    registry = _REGISTRY.get()
    return registry is not None and registry.view_image


def is_attachment(name: str) -> bool:
    """Return whether ``name`` has the form of an attached picture's name."""
    return name.startswith(ATTACHMENT_PREFIX)


def attachment(name: str) -> str | None:
    """Return the address of a picture the user attached.

    Args:
        name: Its name, such as ``attachment:1``.

    Returns:
        A ``data:`` or web address, or ``None`` when the current run has no
        picture of that name.
    """
    registry = _REGISTRY.get()
    return None if registry is None else registry.attachments.get(name)


async def download_once(
    url: str, download: Callable[[str], Awaitable[DownloadedFile]]
) -> DownloadedFile:
    """Return a picture file, downloading it only if the run does not hold it.

    The newest :data:`MAX_KEPT_DOWNLOADS` files are kept, in memory and until the
    run ends. Whether the run may open ``url`` is for the caller to check first.

    Args:
        url: The address of the picture.
        download: Downloads it. What it raises is raised here, and nothing is kept.

    Returns:
        The file and its final address. Without an active registry it is always
        downloaded.
    """
    registry = _REGISTRY.get()
    if registry is None:
        return await download(url)
    key = normalize_url(url)
    async with registry.download_locks.setdefault(key, asyncio.Lock()):
        kept = registry.downloads.get(key)
        if kept is None:
            kept = await download(url)
            if not registry.ended:
                registry.downloads[key] = kept
                if len(registry.downloads) > MAX_KEPT_DOWNLOADS:
                    del registry.downloads[next(iter(registry.downloads))]
        return kept


def record_attempt(kind: AttemptKind, url: str) -> None:
    """Remember that the run tried to open ``url``. No-op when no registry is active.

    Args:
        kind: Whether it was opened as a page or as a picture.
        url: The requested address.
    """
    registry = _REGISTRY.get()
    if registry is not None:
        registry.attempts[kind].setdefault(normalize_url(url), Attempt(url=url))


def record_opened(kind: AttemptKind, url: str, final_url: str) -> None:
    """Remember that ``url`` was opened. No-op when no registry is active.

    A later failure does not take it back.

    Args:
        kind: Whether it was opened as a page or as a picture.
        url: The requested address.
        final_url: The address that was read in the end.
    """
    registry = _REGISTRY.get()
    if registry is not None:
        attempts = registry.attempts[kind]
        key = normalize_url(url)
        first = attempts.get(key, Attempt(url=url))
        attempts[key] = replace(first, opened=True, final_url=final_url)


def attempted(kind: AttemptKind) -> list[Attempt]:
    """Return what the run tried to open, in order of the first attempt.

    Args:
        kind: Pages or pictures.

    Returns:
        One record per address; empty when no registry is active.
    """
    registry = _REGISTRY.get()
    return [] if registry is None else list(registry.attempts[kind].values())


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
