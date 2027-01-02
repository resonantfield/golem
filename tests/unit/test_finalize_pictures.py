"""Section 5 of the zoom spec: the finalize call sees the worker's pictures."""

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from golem.agent.research.models import DraftState
from golem.agent.research.worker import _finalize, _total_chars, _trim_transcript
from golem.config import FinalizeSettings
from tests.unit.test_finalize_salvage import RecordingAdmission, _dl, _ok_message
from tests.unit.test_image_messages import _image_turn, _part, _shown, _text, _wire

SEED = HumanMessage(content="the subtask")
PER_PICTURE = 20_000


def _page(name: str, chars: int) -> list[BaseMessage]:
    call = {"id": name, "name": "fetch_webpage", "args": {}}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content="p" * chars, tool_call_id=name),
    ]


async def _sent(transcript: list[BaseMessage], limit: int) -> list[BaseMessage]:
    """Return what a finalize call is given, without its system prompt."""
    admission = RecordingAdmission([_ok_message()])
    await _finalize(
        transcript,
        admission=admission,  # type: ignore[arg-type]  # structural stand-in
        deadline=_dl(),
        settings=FinalizeSettings(transcript_max_chars=limit),
        draft_state=DraftState.ABSENT,
    )
    messages: list[BaseMessage] = admission.calls[0]["messages"]  # type: ignore[assignment]
    assert isinstance(messages[0], SystemMessage)
    return messages[1:]


@pytest.mark.parametrize(("pictures", "counted"), [(0, 0), (1, 1), (4, 4), (5, 4)])
def test_each_sent_picture_lowers_the_budget(pictures: int, counted: int) -> None:
    turns = [m for n in range(pictures) for m in _image_turn(str(n))]
    turns.append(AIMessage(content="the end"))
    transcript = [SEED, *_page("old", 5_000), *turns]
    fits = _total_chars(transcript) + counted * PER_PICTURE
    assert _trim_transcript(transcript, fits).messages == transcript
    over = _trim_transcript(transcript, fits - 1)
    assert over.messages == [SEED, *turns]  # the page is the oldest turn
    assert over.chars_limit == fits - 1 - counted * PER_PICTURE


def test_a_picture_that_is_dropped_with_its_turn_costs_nothing() -> None:
    page = _page("new", 15_000)
    trimmed = _trim_transcript([SEED, *_image_turn("a"), *page], 30_000)
    assert trimmed.messages == [SEED, *page]
    assert trimmed.chars_limit == 30_000


def test_the_newest_turn_keeps_its_pictures_in_a_small_budget() -> None:
    turn = [*_page("new", 9_000), _shown("a", "b")]
    trimmed = _trim_transcript([SEED, *_page("old", 10), *turn], 2 * PER_PICTURE + 1_000)
    assert trimmed.messages[0] == SEED
    assert trimmed.messages[-1] == turn[-1]
    assert len(trimmed.messages) == 4
    assert 900 < _total_chars(trimmed.messages) <= 1_000


async def test_without_pictures_the_request_is_the_same_as_before() -> None:
    transcript = [
        SystemMessage(content="worker"),
        SEED,
        *_page("one", 400),
        HumanMessage(content="[budget reminder] stop"),
        *_page("two", 300),
    ]
    clean = [transcript[1], *transcript[2:4], *transcript[5:]]
    assert await _sent(transcript, 1_000) == clean
    assert await _sent(transcript, 600) == [SEED, *transcript[5:]]


async def test_a_server_without_vision_gets_the_replacement_text() -> None:
    sent = await _sent([SEED, *_image_turn("a")], 48_000)
    assert sent[-1].content == _shown("a").content
    wire = await _wire(sent, capabilities=frozenset({"text"}))
    assert wire[-1]["content"] == [
        _text("[tool image] https://x.test/a"),
        _text("[image not shown: this model cannot see images]"),
    ]
    assert (await _wire(sent))[-1]["content"][1] == _part("a")
