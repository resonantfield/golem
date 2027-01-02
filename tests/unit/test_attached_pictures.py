"""Sections 5 to 7 of the keep-thinking spec, piece by piece.

Names of attached pictures, opening one, what the models are told about them, and
the evidence a finding needs.
"""

import base64
import logging
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from PIL import Image

from golem.agent.research import prompts
from golem.agent.research.attempts import (
    opened_addresses,
    picture_lines,
    render_pictures_section,
)
from golem.agent.research.conversation import CLARIFY_MARKER, run_pictures
from golem.agent.research.models import FindingStatus, SubtaskSpec
from golem.agent.research.pictures import AttachedPicture, named_pictures
from golem.agent.research.worker import _derive_status, worker_system_prompt
from golem.status import CollectingStatusEmitter
from golem.tools import provenance, view_image
from golem.tools.base import ToolResult
from golem.tools.view_image import ViewImageArgs, ViewImageTool
from tests.unit.test_opened_addresses import _finding, _tried
from tests.unit.test_view_image import _encode, _picture, _sent

UNKNOWN = "There is no attached picture with that name."
DAMAGED = "The image file is damaged. Do not retry it."


def _uri(data: bytes, kind: str = "png") -> str:
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"


# ---------------------------------------------------------------------------
# 5.1 and 7: the pictures of a run and their names
# ---------------------------------------------------------------------------


def _part(name: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"https://pics.test/{name}"}}


def _user(text: str, *names: str) -> HumanMessage:
    return HumanMessage(content=[{"type": "text", "text": text}, *map(_part, names)])


def _names(messages: list[BaseMessage]) -> list[tuple[str, str, bool]]:
    return [
        (picture.name, picture.address.rpartition("/")[2], picture.earlier)
        for picture in run_pictures(messages)
    ]


ASKED = AIMessage(content=f"Which one?\n\n{CLARIFY_MARKER}")


def test_pictures_are_named_in_the_order_of_the_conversation() -> None:
    assert _names([_user("q", "a", "b")]) == [
        ("attachment:1", "a", False),
        ("attachment:2", "b", False),
    ]
    assert _names([HumanMessage(content="q")]) == []


def test_the_previous_question_comes_first_and_older_ones_are_left_out() -> None:
    answer = AIMessage(content="An answer.")
    messages = [_user("1", "old"), answer, _user("2", "a"), answer, _user("3", "b")]
    assert _names(messages) == [("attachment:1", "a", True), ("attachment:2", "b", False)]
    # A question that was never answered is not the previous one.
    assert _names([_user("1", "a"), _user("2", "b")]) == [("attachment:1", "b", False)]


def test_a_clarified_question_has_the_pictures_of_both_turns() -> None:
    clarified = [_user("1", "a"), ASKED, _user("the red one", "b")]
    assert _names([*clarified]) == [("attachment:1", "a", False), ("attachment:2", "b", False)]
    later = [*clarified, AIMessage(content="An answer."), _user("2", "c")]
    assert _names(later) == [
        ("attachment:1", "a", True),
        ("attachment:2", "b", True),
        ("attachment:3", "c", False),
    ]


def test_an_address_can_be_a_plain_string_and_the_data_stays_out_of_repr() -> None:
    [picture] = run_pictures(
        [HumanMessage(content=[{"type": "image_url", "image_url": "data:image/png;base64,QUJD"}])]
    )
    assert picture.address == "data:image/png;base64,QUJD"
    assert "QUJD" not in repr(picture)
    assert AttachedPicture(name="attachment:1", part={"type": "image_url"}).address == ""


def test_the_names_a_plan_uses() -> None:
    def subtask(**fields: str) -> SubtaskSpec:
        base = {"label": "l", "objective": "o", "scope": "s", "output_format": "f"}
        return SubtaskSpec(**{**base, **fields})  # type: ignore[arg-type]

    assert named_pictures("See Attachment:2 and attachment:12.", []) == {
        "attachment:2",
        "attachment:12",
    }
    for field in ("label", "objective", "scope", "output_format", "source_hints"):
        assert named_pictures("", [subtask(**{field: "read attachment:1"})]) == {"attachment:1"}
    assert named_pictures("the attached picture", [subtask()]) == set()


# ---------------------------------------------------------------------------
# 5.2 Opening one
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        return ["10.0.0.5" if host == "inside.test" else "93.184.216.34"]

    monkeypatch.setattr(view_image, "_resolve", resolve)
    # respx matches by host name, which the checked transport replaces by an address.
    monkeypatch.setattr(view_image, "_CheckedTransport", httpx.AsyncHTTPTransport)


@pytest.fixture(autouse=True)
def cleared() -> Iterator[None]:
    token = provenance._REGISTRY.set(None)
    yield
    provenance._REGISTRY.reset(token)


async def _open(*addresses: str, name: str = "attachment:1") -> ToolResult:
    provenance.activate([], attachments={f"attachment:{n}": a for n, a in enumerate(addresses, 1)})
    return await ViewImageTool().run({"url": name}, CollectingStatusEmitter())


def _recorded() -> list[tuple[str, bool]]:
    return [(attempt.url, attempt.opened) for attempt in provenance.attempted("picture")]


async def test_a_picture_opens_by_its_name() -> None:
    result = await _open(_uri(b"no"), _uri(_encode(_picture())), name="attachment:2")
    assert _sent(result).size == (300, 200)
    assert result.data == "Image shown below: attachment:2 (300 x 200)"
    assert result.images[0].url == "attachment:2"
    assert result.sources == []
    assert _recorded() == [("attachment:2", True)]


async def test_a_name_is_read_tolerantly() -> None:
    result = await _open(_uri(_encode(_picture())), name=" Attachment:1 ")
    assert result.data.startswith("Image shown below: attachment:1 (")


async def test_a_percent_encoded_data_address_opens() -> None:
    assert _sent(await _open(f"data:image/png,{quote(_encode(_picture()))}")).size == (300, 200)


@pytest.mark.parametrize(
    ("size", "expected"),
    [((5120, 1000), (2560, 500)), ((2000, 1800), (2000, 1800)), ((40, 30), (40, 30))],
)
async def test_the_limits_of_an_attached_picture(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    result = await _open(_uri(_encode(_picture(*size), "JPEG"), "jpeg"))
    assert _sent(result).size == expected


async def test_a_rotated_photo_is_turned_upright() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    result = await _open(_uri(_encode(_picture(3000, 1500), "JPEG", exif=exif), "jpeg"))
    assert _sent(result).size == (1280, 2560)


@pytest.mark.parametrize("name", ["attachment:2", "attachment:", "attachment:photo"])
async def test_an_unknown_name_is_refused_and_not_recorded(name: str) -> None:
    result = await _open(_uri(_encode(_picture())), name=name)
    assert (result.success, result.error) == (False, UNKNOWN)
    assert _recorded() == []


async def test_without_a_registry_no_name_is_known() -> None:
    result = await ViewImageTool().run({"url": "attachment:1"}, CollectingStatusEmitter())
    assert result.error == UNKNOWN


@pytest.mark.parametrize(
    ("address", "error"),
    [
        ("data:image/png;base64,A", DAMAGED),
        ("data:image/png;base64,\u00e9", DAMAGED),
        ("data:image/png;base64,QUJD", "This is not a JPEG"),
        ("data:", "This is not a JPEG"),
        ("", "Only http or https"),
        ("file:///etc/passwd", "Only http or https"),
        ("https://inside.test/a.png", "The host of this image is not a public address."),
    ],
)
async def test_a_picture_that_cannot_be_opened(address: str, error: str) -> None:
    result = await _open(address)
    assert not result.success
    assert str(result.error).startswith(error)
    assert _recorded() == [("attachment:1", False)]


async def test_an_attached_web_address_is_downloaded_and_every_hop_checked() -> None:
    with respx.mock:
        respx.get("https://pics.test/a.png").respond(200, content=_encode(_picture(40, 30)))
        shown = await _open("https://pics.test/a.png")
        respx.get("https://pics.test/b.png").respond(
            302, headers={"location": "https://inside.test/a.png"}
        )
        refused = await _open("https://pics.test/b.png")
    assert shown.data == "Image shown below: attachment:1 (40 x 30)"
    assert "not a public address" in str(refused.error)


async def test_no_picture_data_leaves_the_tool(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    good, bad = _uri(_encode(Image.effect_noise((300, 200), 60))), _uri(b"broken" * 100)
    shown = await _open(good)
    seen = [repr(shown), repr(provenance._REGISTRY.get())]
    seen += [repr(await _open(bad)), " ".join(str(r.__dict__) for r in caplog.records)]
    for address in (good, bad, shown.images[0].data_uri):
        assert address.split(",")[1][:40] not in " ".join(seen)


def test_the_argument_accepts_a_web_address_or_a_name() -> None:
    field = ViewImageArgs.model_json_schema()["properties"]["url"]
    assert field["description"] == (
        "The full URL of one image, exactly as it is listed on a page you read, or the name of a "
        "picture the user attached, such as attachment:1."
    )
    assert field["type"] == "string"
    assert str(ViewImageArgs.model_validate({"url": "https://A.test/x"}).url) == "https://a.test/x"
    for wrong in ("photo", "ftp://a.test/x", "", None):
        with pytest.raises(ValueError):
            ViewImageArgs.model_validate({"url": wrong})


# ---------------------------------------------------------------------------
# 5.3 What the models are told
# ---------------------------------------------------------------------------

PLANNER_NOTE = (
    "\n\nThe user attached {n} picture(s), named {names}. Workers do not see them, but each "
    "worker can open one by its name. Write what matters for the research into background in "
    "words: what each picture shows, any names, model numbers or text you can read in it, and "
    "what you are unsure about. When a subtask needs a look at the picture itself, say so in the "
    "subtask and give its name."
)
OLD_NOTE = (
    "\n\nThe user attached 2 image(s). Workers cannot see them. Write what matters for the "
    "research into background and the subtasks in words: what the image shows, any names, model "
    "numbers or text you can read in it, and what you are unsure about."
)
WORKER_NOTE = (
    " The user attached {n} picture(s), named {names}. Open one by its name when your subtask "
    "needs a look at it. In your answer, call it the attached picture and give it no source "
    "number."
)
PRIVATE_NOTE = (
    "Do not put private details from an attached picture, such as account numbers, addresses or "
    "names of private people, into a search or a web address unless your subtask asks for it."
)
BLIND = "\n\nThe user attached 2 image(s) that you cannot see. Say so in your answer."


def _pictures(*numbers: int, earlier: int = 0) -> list[AttachedPicture]:
    return [
        AttachedPicture(name=f"attachment:{n}", part=_part(str(n)), earlier=n <= earlier)
        for n in numbers
    ]


def _build(step: str, **options: Any) -> tuple[str, Any]:  # noqa: ANN401
    if step == "decompose":
        system, human = prompts.decompose_messages("q", "", max_workers=3, **options)
    else:
        system, human = prompts.assess_messages("q", [], "", max_workers=3, **options)
    return str(system.content), human.content


@pytest.mark.parametrize("step", ["decompose", "assess"])
def test_the_planner_steps_are_told_the_names(step: str) -> None:
    plain, text = _build(step)
    options: dict[str, Any] = {"pictures": _pictures(1, 2, earlier=1), "vision": True}
    system, content = _build(step, view_image=True, **options)
    assert system == plain + PLANNER_NOTE.format(n=2, names="attachment:1 and so on")
    assert content == [
        {"type": "text", "text": text},
        {"type": "text", "text": "attachment:1 (from the earlier question)"},
        _part("1"),
        {"type": "text", "text": "attachment:2"},
        _part("2"),
    ]
    # Without the tool, both steps keep the old paragraph.
    system, same = _build(step, **options)
    assert (system, same) == (plain + OLD_NOTE, content)
    # A supervisor that cannot see gets neither pictures nor names.
    options["vision"] = False
    system, blind = _build(step, view_image=True, **options)
    assert system == plain
    assert isinstance(blind, str) and BLIND in blind and "attachment:" not in blind


@pytest.mark.parametrize("step", ["decompose", "assess"])
def test_nothing_changes_without_pictures(step: str) -> None:
    assert _build(step) == _build(step, vision=True, view_image=True)


@pytest.mark.parametrize(
    ("numbers", "names"),
    [
        ((1,), "attachment:1 and so on"),
        ((2,), "attachment:2"),
        ((1, 3), "attachment:1, attachment:3"),
    ],
)
def test_the_names_are_listed_when_a_number_is_missing(
    numbers: tuple[int, ...], names: str
) -> None:
    pictures = _pictures(*numbers)
    system, _ = _build("assess", pictures=pictures, vision=True, view_image=True)
    assert system.endswith(PLANNER_NOTE.format(n=len(numbers), names=names))
    prompt = worker_system_prompt(view_image=True, pictures=[p.name for p in pictures])
    assert WORKER_NOTE.format(n=len(numbers), names=names) in prompt


def test_the_worker_texts_stand_after_the_view_image_item() -> None:
    plain = worker_system_prompt(view_image=True)
    note = WORKER_NOTE.format(n=1, names="attachment:1 and so on")
    item_end = "if you say how old it is."
    assert worker_system_prompt(view_image=True, pictures=["attachment:1"]) == plain.replace(
        f"{item_end}\n\n", f"{item_end}{note}\n\n{PRIVATE_NOTE}\n\n"
    )
    assert "attached" not in plain
    assert "private" not in plain
    assert worker_system_prompt(view_image=False, pictures=["attachment:1"]) == (
        worker_system_prompt(view_image=False)
    )


def test_the_report_writer_sees_the_names() -> None:
    messages = prompts.synthesize_messages("q", [], [], "", pictures=_pictures(2), vision=True)
    assert messages[1].content[1:] == [{"type": "text", "text": "attachment:2"}, _part("2")]


# ---------------------------------------------------------------------------
# 5.2, 5.4 and 6: findings
# ---------------------------------------------------------------------------


def test_an_opened_picture_is_evidence() -> None:
    def status(content: str = "answer", *, opened: bool, **flags: Any) -> FindingStatus:  # noqa: ANN401
        options = {"errored": False, "stopped": False, **flags}
        return _derive_status(content, [], [], pictures_opened=opened, **options)

    assert status(opened=True) is FindingStatus.OK
    assert status(opened=True, stopped=True) is FindingStatus.PARTIAL
    assert status(opened=False) is FindingStatus.EMPTY
    assert status("", opened=True) is FindingStatus.EMPTY


def test_the_report_names_an_attached_picture_in_words() -> None:
    finding = _finding(
        pictures=(
            _tried("attachment:1", opened=True, final="attachment:1"),
            _tried("https://a.test/p.png", opened=True),
            _tried("attachment:2"),
        )
    )
    assert render_pictures_section([finding]) == (
        "## Pictures Golem looked at\n- your attached picture 1\n- https://a.test/p.png\n\n"
        "Could not be opened: your attached picture 2"
    )
    assert picture_lines(finding) == [
        "Pictures opened: attachment:1; https://a.test/p.png",
        "Pictures that could not be opened: attachment:2",
    ]


def test_the_addresses_a_later_round_gets() -> None:
    finding = _finding(
        pages=(
            _tried("https://a.test/", opened=True, final="https://a.test/b"),
            _tried("https://a.test/failed"),
        ),
        pictures=(
            _tried("https://a.test/p.png", opened=True, final="https://a.test/p.png"),
            _tried("attachment:1", opened=True, final="attachment:1"),
        ),
    )
    assert opened_addresses([finding, finding]) == [
        "https://a.test/",
        "https://a.test/b",
        "https://a.test/p.png",
    ]


def test_opened_addresses_classify_as_derived() -> None:
    provenance.activate(["https://a.test/u"], opened=["https://a.test/b", "https://a.test/u"])
    assert provenance.classify("https://a.test/b/") is provenance.SourceOrigin.DERIVED
    assert provenance.classify("https://a.test/u") is provenance.SourceOrigin.USER
    assert provenance.classify("https://a.test/c") is provenance.SourceOrigin.MODEL
