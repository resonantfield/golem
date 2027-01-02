"""Sections 5 to 7 of the keep-thinking spec, through the app.

Attached pictures for research workers, addresses from earlier rounds and the
picture from the previous question. The backends are mocked, so what is asserted
is what a model server or the user gets.
"""

import base64
import io
import json
import logging
from typing import Any

import httpx
import pytest
import respx
from PIL import Image

from golem.agent.research.graph import _continuation_offer
from golem.config import GolemConfig, ResearchRoleBudget
from tests.integration.test_research_chat import (
    ASKED,
    DONE,
    EARLY,
    Message,
    _assistant,
    _Backends,
    _chunks,
    _content,
    _continue,
    _plan,
    _user,
)
from tests.integration.test_research_images import (
    CHART,
    PICTURE_URL,
    SITE,
    _chart_page,
    _is_picture,
    _opens,
    _part,
    _real_tools,
    _vision_config,
    _with_tool,
    picture,
)
from tests.tracing.support import attrs
from tests.tracing.test_trace_tree import CHAT, WRK_URL, _call, _finalize_json, _open_app, _reply

__all__ = ["picture"]  # the fixture

UNKNOWN = "There is no attached picture with that name."
EARLIER = "attachment:1 (from the earlier question)"


def _photo(width: int = 300, height: int = 200) -> str:
    out = io.BytesIO()
    Image.effect_noise((width, height), 60).save(out, "PNG")
    return f"data:image/png;base64,{base64.b64encode(out.getvalue()).decode()}"


def _image(address: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": address}}


def _asks(text: str, *addresses: str) -> Message:
    return {"role": "user", "content": [_part(text), *map(_image, addresses)]}


def _looks(*names: str) -> httpx.Response:
    return _reply(
        tool_calls=[_call("view_image", {"url": n}, f"c{i}") for i, n in enumerate(names)]
    )


def _finds(text: str) -> httpx.Response:
    return _reply(_finalize_json(text))


def _config(*vision: str, **limits: object) -> GolemConfig:
    return _with_tool(_vision_config(*(vision or ("sup", "wrk")), interim_report=False, **limits))


def _human(messages: list[Message]) -> str:
    content = messages[1]["content"]
    return str(content if isinstance(content, str) else content[0]["text"])


def _pictures(messages: list[Message]) -> list[dict[str, Any]]:
    """The parts of the human message that follow its text."""
    content = messages[1]["content"]
    return [] if isinstance(content, str) else content[1:]


def _worker_prompt(backends: _Backends) -> str:
    return str(backends.to_workers[0][0]["content"])


async def test_a_worker_opens_an_attached_picture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    photo = _photo()
    plan = _plan("alpha", background="attachment:1 shows noise.")
    backends = _Backends(
        [plan, DONE, "The report."],
        workers={"find alpha": [_looks("attachment:1"), _finds("The attached picture is gray.")]},
    )
    async with _open_app(_config()) as app:
        response = await backends.ask(app, [_asks("What is this?", photo)])
        spans = [attrs(span) for span in app.mem.spans()]
    for messages in backends.to_supervisor:
        assert _pictures(messages) == [_part("attachment:1"), _image(photo)]
    decompose, assess, synthesize = (str(m[0]["content"]) for m in backends.to_supervisor)
    note = "The user attached 1 picture(s), named attachment:1 and so on. Workers do not see them"
    assert note in decompose and note in assess and note not in synthesize
    assert "The user attached 1 picture(s), named attachment:1 and so on. Open one" in (
        _worker_prompt(backends)
    )
    result, shown = backends.to_workers[1][-2:]
    assert result["content"] == "Image shown below: attachment:1 (300 x 200)"
    assert shown["content"][0] == _part("[tool image] attachment:1")
    assert _is_picture(shown["content"][1])
    # An opened picture is enough: the draft is accepted without a finalize call.
    assert len(backends.to_workers) == 2
    [worker] = [s for s in spans if "golem.finding.status" in s]
    assert worker["golem.finding.status"] == "ok"
    assert worker["golem.finding.sources"] == 0
    assert worker["golem.worker.finalize.path"] == "draft_accepted"
    content = _content(_chunks(response))
    assert content == "The report.\n\n## Pictures Golem looked at\n- your attached picture 1"
    assert "Pictures opened: attachment:1" in _human(backends.to_supervisor[2])
    # No picture data where it does not belong.
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    texts = [_human(messages) for messages in backends.to_supervisor]
    for address in (photo, shown["content"][1]["image_url"]["url"]):
        data = address.split(",")[1][:60]
        for text in (str(spans), logged, content, response.text, *texts):
            assert data not in text


async def test_an_opened_picture_is_enough_for_a_finding(picture: bytes) -> None:
    prose = _reply("A draft in prose about the picture.")
    backends = _Backends(
        [_plan("alpha", "beta", "gamma"), DONE, "The report."],
        workers={
            "find alpha": [_looks("attachment:1"), _finds("The attached one is gray.")],
            "find beta": [_looks(PICTURE_URL), prose, _finds("The one on the web is noisy.")],
            "find gamma": [_looks("attachment:2"), _finds("Made up from nothing.")],
        },
    )
    question = _asks(f"Compare with {PICTURE_URL}", _photo(), "data:image/png;base64,QUJD")
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.get(PICTURE_URL).respond(200, content=picture)
            response = await backends.ask(app, [question])
        spans = [attrs(span) for span in app.mem.spans()]
    workers = {s["golem.subtask.label"]: s for s in spans if "golem.finding.status" in s}
    assert {
        label: (
            s["golem.finding.status"],
            s["golem.worker.finalize.path"],
            s["golem.finding.sources"],
        )
        for label, s in workers.items()
    } == {
        "alpha": ("ok", "draft_accepted", 0),
        "beta": ("ok", "ran", 0),
        "gamma": ("empty", "no_sources", 0),
    }
    # The report writer gets the first two findings, and the third only as a gap.
    human = _human(backends.to_supervisor[2])
    findings, gaps = human.split("Gaps to surface:")
    assert "The attached one is gray." in findings
    assert "The one on the web is noisy." in findings
    assert "Made up from nothing." not in human
    assert "- Subtask came back empty: find gamma" in gaps
    assert "find gamma" not in findings
    assert _content(_chunks(response)).endswith(
        f"- your attached picture 1\n- {PICTURE_URL}\n\n"
        "Could not be opened: your attached picture 2"
    )


async def test_a_worker_whose_loop_is_cut_short_after_a_picture_is_partial() -> None:
    budget = ResearchRoleBudget(max_llm_calls=1, max_tool_calls=5, max_total_tokens=99999)
    config = _config(worker=budget)
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:1"), _finds("The picture is gray.")]},
    )
    async with _open_app(config) as app:
        await backends.ask(app, [_asks("What is this?", _photo())])
    assert "Finding 1 [status: partial]" in _human(backends.to_supervisor[2])


async def test_a_picture_that_dropped_out_can_be_opened_again() -> None:
    names = [f"attachment:{n}" for n in range(1, 6)]
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={
            "find alpha": [_looks(*names), _looks("attachment:1"), _finds("Five gray pictures.")]
        },
    )
    async with _open_app(_config()) as app:
        await backends.ask(app, [_asks("What are these?", *(_photo() for _ in names))])
    _first, second, third = backends.to_workers
    shown = second[-1]["content"]
    assert [shown[i]["text"] for i in range(0, 10, 2)] == [f"[tool image] {n}" for n in names]
    assert [_is_picture(shown[i]) for i in range(1, 10, 2)] == [False, True, True, True, True]
    again = third[-1]["content"]
    assert again[0] == _part("[tool image] attachment:1") and _is_picture(again[1])


async def test_quick_has_no_attachment_names() -> None:
    sent: list[dict[str, Any]] = []
    replies = [_looks("attachment:1"), _reply("It is gray.")]

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return replies[len(sent) - 1]

    question = _asks("What is this?", _photo())
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=server)
            await app.client.post(CHAT, json={"model": "quick", "messages": [question]})
    assert sent[0]["messages"][-1] == question  # no name in front of the picture
    assert UNKNOWN in sent[1]["messages"][-1]["content"]


async def test_without_the_tool_workers_get_no_names() -> None:
    backends = _Backends([_plan("alpha"), DONE, "The report [1]."], ("alpha",))
    async with _open_app(_vision_config("sup", interim_report=False)) as app:
        await backends.ask(app, [_asks("What is this?", _photo())])
    for step in backends.to_supervisor[:2]:
        assert "The user attached 1 image(s). Workers cannot see them." in step[0]["content"]
    assert "attached" not in _worker_prompt(backends)


async def test_a_supervisor_without_vision_still_lets_workers_look() -> None:
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:2"), _finds("The picture is gray.")]},
    )
    history = [_asks("Before?", _photo()), _assistant("An answer."), _asks("Now?", _photo())]
    async with _open_app(_config("wrk")) as app:
        await backends.ask(app, history)
    for messages in backends.to_supervisor:
        # Only the picture of this question is counted, and none is named.
        assert "The user attached 1 image(s) that you cannot see." in str(messages[1]["content"])
        assert "attachment:2 and" not in str(messages) and _pictures(messages) == []
    assert "1 picture(s), named attachment:2. Open one" in _worker_prompt(backends)
    assert _is_picture(backends.to_workers[1][-1]["content"][1])


# ---------------------------------------------------------------------------
# 6 Addresses from earlier rounds
# ---------------------------------------------------------------------------


async def test_a_later_round_can_open_what_an_earlier_one_opened(
    picture: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = "https://curve.test/only-listed"
    page = _chart_page().replace("</article>", f'<a href="{listed}">more</a></article>')
    backends = _Backends(
        [_plan("alpha"), _continue("beta"), DONE, "The report."],
        workers={
            "find alpha": [
                _opens("fetch_webpage", SITE),
                _opens("view_image", CHART),
                _finds("The chart rises [S1]."),
            ],
            # Round two opens only the picture, which is enough for a finding.
            "find beta": [
                _opens("view_image", CHART),
                _opens("fetch_webpage", listed),
                _opens("fetch_webpage", SITE),
                _finds("The chart rises a lot."),
            ],
        },
    )
    config = _real_tools(_vision_config("wrk", interim_report=False), monkeypatch)
    async with _open_app(config) as app:
        with respx.mock(assert_all_called=False) as mock:
            mock.get("http://browserless.test/active").respond(200)
            mock.post("http://browserless.test/content").respond(200, text=page)
            mock.get(CHART).respond(200, content=picture)
            await backends.ask(app, [_user("Look at curve.test")])
    beta = backends.to_workers[3:]
    assert f"Image shown below: {CHART}" in beta[1][-2]["content"]
    assert "carbon dioxide" not in beta[2][-1]["content"]  # a listed link is still refused
    assert "search" in beta[2][-1]["content"]
    assert "carbon dioxide" in beta[3][-1]["content"]


# ---------------------------------------------------------------------------
# 7 The picture from the previous question
# ---------------------------------------------------------------------------


def _history(earlier: str, *current: str) -> list[Message]:
    now = _asks("And the label?", *current) if current else _user("And the label?")
    return [_asks("What is this?", earlier), _assistant("A mat."), now]


async def test_an_earlier_picture_the_plan_names_goes_further() -> None:
    photo = _photo()
    backends = _Backends(
        [_plan("alpha", background="The label is in Attachment:1."), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:1"), _finds("The label is gray.")]},
    )
    async with _open_app(_config()) as app:
        response = await backends.ask(app, _history(photo))
    for messages in backends.to_supervisor:
        assert _pictures(messages) == [_part(EARLIER), _image(photo)]
    assert "1 picture(s), named attachment:1 and so on. Open one" in _worker_prompt(backends)
    assert _is_picture(backends.to_workers[1][-1]["content"][1])
    assert "- your attached picture 1" in _content(_chunks(response))


async def test_an_earlier_picture_the_plan_does_not_name_stops_there() -> None:
    photo = _photo()
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:1"), _reply("Nothing.")]},
    )
    async with _open_app(_config()) as app:
        await backends.ask(app, _history(photo))
    decompose, assess, synthesize = backends.to_supervisor
    assert _pictures(decompose) == [_part(EARLIER), _image(photo)]
    assert _pictures(assess) == _pictures(synthesize) == []
    assert "attached" not in assess[0]["content"].replace("user attached it", "")
    assert "attached" not in _worker_prompt(backends)
    assert UNKNOWN in backends.to_workers[1][-1]["content"]


async def test_names_stay_when_the_earlier_picture_is_left_out() -> None:
    earlier, current = _photo(), _photo(310, 200)
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:2"), _finds("The label is gray.")]},
    )
    async with _open_app(_config()) as app:
        await backends.ask(app, _history(earlier, current))
    decompose, assess, synthesize = backends.to_supervisor
    assert "2 picture(s), named attachment:1 and so on." in decompose[0]["content"]
    assert len(_pictures(decompose)) == 4
    assert "1 picture(s), named attachment:2. Workers" in assess[0]["content"]
    for messages in (assess, synthesize):
        assert _pictures(messages) == [_part("attachment:2"), _image(current)]
    assert "1 picture(s), named attachment:2. Open one" in _worker_prompt(backends)
    assert "attachment:2 (310 x 200)" in backends.to_workers[1][-2]["content"]


async def test_a_clarifying_question_in_between() -> None:
    first, second = _photo(), _photo(310, 200)
    history = [
        _asks("Buy this?", first),
        _assistant(ASKED),
        _asks("Or this one", second),
        _assistant("Buy the second."),
        _user("What does its label say?"),
    ]
    backends = _Backends(['{"kind": "answer", "answer": "Gray."}'])
    async with _open_app(_config()) as app:
        await backends.ask(app, history)
    assert _pictures(backends.to_supervisor[0]) == [
        _part(EARLIER),
        _image(first),
        _part("attachment:2 (from the earlier question)"),
        _image(second),
    ]


async def test_a_continuation_has_only_its_own_pictures() -> None:
    old, new = _photo(), _photo(310, 200)
    report = f"The report.\n\n{_continuation_offer('it hit a limit')}"
    history = [_asks("What is this?", old), _assistant(report), _asks("Continue", new)]
    backends = _Backends(['{"kind": "answer", "answer": "Gray."}'])
    async with _open_app(_config()) as app:
        await backends.ask(app, history)
    assert _pictures(backends.to_supervisor[0]) == [_part("attachment:1"), _image(new)]


async def test_the_interim_report_gets_no_pictures() -> None:
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={"find alpha": [_looks("attachment:1"), _finds("The picture is gray.")]},
        interim=_reply(EARLY),
    )
    config = _with_tool(_vision_config("sup", "wrk"))
    async with _open_app(config) as app:
        await backends.ask(app, [_asks("What is this?", _photo())])
    [interim] = backends.interim_requests
    assert isinstance(interim["messages"][1]["content"], str)
    assert "The picture is gray." in interim["messages"][1]["content"]
