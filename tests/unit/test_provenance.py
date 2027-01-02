"""Tests for the per-run URL provenance registry.

The registry answers one question: how did this URL reach the fetcher? It
measures, it never blocks, so these tests assert classification outcomes rather
than any effect on whether a fetch runs.
"""

import asyncio
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.agent.research.graph import research_user_urls
from golem.api.app import react_user_urls
from golem.tools.provenance import (
    SourceOrigin,
    activate,
    classify,
    deactivate,
    record_derived,
    record_searched,
)
from golem.urls import extract_links


@contextmanager
def _active(user_urls: Iterable[str] = ()) -> Iterator[None]:
    """Install a fresh registry for the duration of the block."""
    token = activate(user_urls)
    try:
        yield
    finally:
        deactivate(token)


def test_recorded_search_result_classifies_as_searched() -> None:
    with _active():
        record_searched(["https://example.test/a", "https://example.test/b"])
        assert classify("https://example.test/a") is SourceOrigin.SEARCHED


def test_relative_link_in_fetched_page_classifies_as_derived() -> None:
    """A Fed-style relative PDF link resolves against the page URL, not the root."""
    page = "https://www.federalreserve.gov/pubs/feds/1998/199820/default.htm"
    markdown = "Read the [full paper](/pubs/feds/1998/199820/199820pap.pdf) for details."
    with _active():
        record_derived(extract_links(markdown, page))
        assert (
            classify("https://www.federalreserve.gov/pubs/feds/1998/199820/199820pap.pdf")
            is SourceOrigin.DERIVED
        )


def test_url_from_the_user_message_classifies_as_user() -> None:
    with _active(["https://example.test/paper"]):
        assert classify("https://example.test/paper") is SourceOrigin.USER


def test_unrecorded_url_classifies_as_model() -> None:
    with _active(["https://example.test/paper"]):
        record_searched(["https://example.test/a"])
        assert classify("https://guessed.test/invented") is SourceOrigin.MODEL


def test_classify_without_a_registry_returns_unknown() -> None:
    """No registry active (a bare tool call, a test, a non-agent caller)."""
    assert classify("https://example.test/a") is SourceOrigin.UNKNOWN


def test_user_takes_precedence_over_searched() -> None:
    """A user-supplied link stays the user's even if search later returns it."""
    with _active(["https://example.test/paper"]):
        record_searched(["https://example.test/paper"])
        assert classify("https://example.test/paper") is SourceOrigin.USER


def test_membership_compares_normalized_urls() -> None:
    """Recorded with tracking params and a trailing slash, fetched without."""
    with _active():
        record_searched(["https://Example.test/a/?utm_source=newsletter"])
        assert classify("https://example.test/a") is SourceOrigin.SEARCHED


async def test_registries_are_isolated_across_concurrent_tasks() -> None:
    """Two gathered tasks each get their own registry and never see the other's.

    This is the property the whole ContextVar choice rests on: ``asyncio.gather``
    copies the context per task, so workers dispatched from one round stay
    isolated without any explicit plumbing. Both registries are deliberately live
    at the same time (the barrier holds each task past its own recording) so the
    test cannot pass by accident of sequencing.
    """
    go = asyncio.Event()
    # Three participants: both workers and the releaser, so the barrier trips
    # only once every worker has recorded and neither has classified yet.
    ready = asyncio.Barrier(3)

    async def worker(mine: str, theirs: str) -> tuple[SourceOrigin, SourceOrigin]:
        with _active():
            record_searched([mine])
            await ready.wait()
            await go.wait()
            return classify(mine), classify(theirs)

    async def release() -> None:
        await ready.wait()
        go.set()

    first, second, _ = await asyncio.gather(
        worker("https://a.test/1", "https://b.test/2"),
        worker("https://b.test/2", "https://a.test/1"),
        release(),
    )

    assert first == (SourceOrigin.SEARCHED, SourceOrigin.MODEL)
    assert second == (SourceOrigin.SEARCHED, SourceOrigin.MODEL)


def test_continuation_carry_forward_url_classifies_as_user() -> None:
    """Research continuation: the seed keeps only the approval turn, so a URL the
    user pasted in their first message survives only via ``carry_forward``."""
    carry_forward = "Prior report. The filing is at https://example.test/paper [1]."
    with _active(research_user_urls("continue", carry_forward)):
        assert classify("https://example.test/paper") is SourceOrigin.USER


def test_earlier_react_turn_url_classifies_as_user() -> None:
    """ReAct is multi-turn: a URL pasted in turn 1 is still the user's in turn 4."""
    messages: list[BaseMessage] = [
        HumanMessage(content="Read https://example.test/paper for me"),
        AIMessage(content="Here is a summary of that page."),
        HumanMessage(content="Now what does it say about tariffs?"),
    ]
    with _active(react_user_urls(messages)):
        assert classify("https://example.test/paper") is SourceOrigin.USER


def test_quick_links_come_from_the_text_and_never_from_an_image() -> None:
    """The line break after the link must end it, and an image's address is no link."""
    content = [
        {"type": "text", "text": "Read https://example.test/paper\nand compare it."},
        {"type": "image_url", "image_url": {"url": "https://pics.test/photo.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
        {"type": "text", "text": "Also https://example.test/second"},
        {"type": "text", "text": "please"},
    ]
    messages = [HumanMessage(content=content)]  # type: ignore[arg-type]  # parts as a client sends
    assert react_user_urls(messages) == [
        "https://example.test/paper",
        "https://example.test/second",
    ]
