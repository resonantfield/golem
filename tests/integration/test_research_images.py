"""Stage 3 of ``docs/spec-research-reports-chat-images.md``: attached images.

Requests go through the app and real LLM clients with the backends mocked, so
what is asserted is what a model server gets.
"""

import base64
import io
import json
import logging
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

from golem.agent.research.conversation import ResearchQuery, previous_exchange, research_query
from golem.agent.research.worker import _message_images, _message_text
from golem.config import FinalizeSettings, GolemConfig
from golem.tools import view_image
from tests.integration.test_research_chat import (
    ASKED,
    CLARIFIED_NOTE,
    DONE,
    EARLY,
    Message,
    _assistant,
    _Backends,
    _chunks,
    _content,
    _plan,
    _reads_a_page,
    _research_config,
    _user,
)
from tests.tracing.test_trace_tree import (
    CHAT,
    SUP_URL,
    WRK_URL,
    _call,
    _finalize_json,
    _open_app,
    _reply,
    _scripted,
    _sse,
)

DEFAULT_QUERY = "Explain what the attached image shows."
DECOMPOSE_NOTE = (
    "The user attached 1 image(s). Workers cannot see them. Write what matters for the research "
    "into background and the subtasks in words: what the image shows, any names, model numbers "
    "or text you can read in it, and what you are unsure about."
)
SYNTHESIS_NOTE = (
    "The user attached the image(s) shown with the query. Refer to them where that helps the "
    "answer."
)
UNSEEN = "The user attached 1 image(s) that you cannot see. Say so in your answer."


def _image(name: str = "photo") -> dict[str, Any]:
    # Long enough that a leak is unmistakable and that spans shorten it.
    data = base64.b64encode(name.encode() * 400).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def _part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _data(name: str = "photo") -> str:
    return str(_image(name)["image_url"]["url"]).split(",")[1][:60]


def _with_image(text: str | None, *names: str) -> Message:
    parts = [_image(name) for name in names or ("photo",)]
    return {
        "role": "user",
        "content": [*([{"type": "text", "text": text}] if text else []), *parts],
    }


def _vision_config(*backends: str, **limits: object) -> GolemConfig:
    config = _research_config(**limits)
    for name in backends:
        backend = config.backends[name]
        config.backends[name] = backend.model_copy(
            update={"capabilities": backend.capabilities | {"vision"}}
        )
    return config


def _research(**kwargs: Any) -> _Backends:  # noqa: ANN401
    return _Backends([_plan("alpha"), DONE, "The report [1]."], ("alpha",), **kwargs)


# ---------------------------------------------------------------------------
# Reading a turn
# ---------------------------------------------------------------------------


def test_message_text_is_only_the_text_parts() -> None:
    content = [{"type": "text", "text": "one"}, _image(), "two", {"type": "text", "text": "three"}]
    message = HumanMessage(content=content)  # type: ignore[arg-type]  # parts as a client sends
    assert _message_text(message) == "one\n\ntwo\n\nthree"
    assert _message_images(message) == [_image()]
    assert _message_text(HumanMessage(content="plain")) == "plain"
    assert _message_images(HumanMessage(content="plain")) == []


def test_the_query_has_the_text_and_the_images_of_its_turn() -> None:
    first = HumanMessage(content=_with_image("old", "old")["content"])
    turn = HumanMessage(content=_with_image("What is this?")["content"])
    messages = [first, AIMessage(content="a"), turn]
    assert research_query(messages) == ResearchQuery(
        text="What is this?", user_text="What is this?", images=(_image(),)
    )
    assert previous_exchange(messages) == ("old", "a")


def test_a_turn_without_text_asks_what_the_image_shows() -> None:
    turn = HumanMessage(content=_with_image(None)["content"])
    assert research_query([turn]).text == DEFAULT_QUERY
    later = [turn, AIMessage(content="A mat."), HumanMessage(content="Is it any good?")]
    assert previous_exchange(later) == (DEFAULT_QUERY, "A mat.")


def test_a_clarified_query_keeps_the_images_of_both_turns() -> None:
    messages = [
        HumanMessage(content=_with_image("Buy this?", "one")["content"]),
        AIMessage(content=ASKED),
        HumanMessage(content=_with_image("Like this one", "two")["content"]),
    ]
    query = research_query(messages)
    assert query.text == (
        "Buy this?\n\nGolem asked: What is your budget?\nThe user replied: Like this one"
    )
    assert query.images == (_image("one"), _image("two"))


# ---------------------------------------------------------------------------
# What the supervisor gets
# ---------------------------------------------------------------------------


async def test_a_supervisor_with_vision_gets_text_then_images() -> None:
    backends = _research(interim=_reply(EARLY))
    async with _open_app(_vision_config("sup")) as app:
        await backends.ask(app, [_with_image("What is this?")])
    decompose, assess, synthesize = backends.to_supervisor
    for messages in (decompose, assess, synthesize):
        text, name, image = messages[1]["content"]
        assert text["type"] == "text"
        assert name == _part("attachment:1")
        assert text["text"].startswith("Research query:\n\nWhat is this?")
        assert image == _image()
        assert "cannot see. Say so" not in str(messages)
    assert decompose[0]["content"].endswith(f"\n\n{DECOMPOSE_NOTE}")
    assert synthesize[0]["content"].endswith(f"\n\n{SYNTHESIS_NOTE}")
    assert synthesize[1]["content"][0]["text"].endswith("Write the report now.")
    # The interim report and the later steps know the subject from the plan.
    context = (
        "What is this?\n\nWhat the query refers to, according to the research lead:\n\n"
        "It is about X."
    )
    interim = backends.interim_requests[0]["messages"][1]["content"]
    for sent in (interim, assess[1]["content"][0]["text"], synthesize[1]["content"][0]["text"]):
        assert context in sent
    assert _data() not in json.dumps([backends.to_workers, backends.interim_requests])


async def test_a_supervisor_without_vision_gets_text_only() -> None:
    backends = _research()
    async with _open_app(_research_config(interim_report=False)) as app:
        await backends.ask(app, [_with_image("What is this?")])
    decompose, assess, synthesize = backends.to_supervisor
    assert decompose[1]["content"] == f"Research query:\n\nWhat is this?\n\n{UNSEEN}"
    for messages in (assess, synthesize):
        assert isinstance(messages[1]["content"], str)
        assert f"It is about X.\n\n{UNSEEN}\n\nFindings" in messages[1]["content"]
    assert DECOMPOSE_NOTE not in decompose[0]["content"]
    assert SYNTHESIS_NOTE not in synthesize[0]["content"]


async def test_the_number_of_images_is_stated() -> None:
    backends = _research()
    async with _open_app(_vision_config("sup", interim_report=False)) as app:
        await backends.ask(app, [_with_image(None, "one", "two")])
    system, human = backends.to_supervisor[0]
    assert "The user attached 2 image(s). Workers" in system["content"]
    assert human["content"][0]["text"] == f"Research query:\n\n{DEFAULT_QUERY}"
    assert human["content"][1:] == [
        _part("attachment:1"),
        _image("one"),
        _part("attachment:2"),
        _image("two"),
    ]


async def test_notes_for_a_clarified_query_with_an_image() -> None:
    backends = _research()
    history = [_with_image("Buy this?"), _assistant(ASKED), _user("300 dollars")]
    async with _open_app(_vision_config("sup", interim_report=False)) as app:
        await backends.ask(app, history)
    system, human = backends.to_supervisor[0]
    assert system["content"].endswith(f"{CLARIFIED_NOTE}\n\n{DECOMPOSE_NOTE}")
    assert human["content"][1:] == [_part("attachment:1"), _image()]


async def test_without_images_vision_changes_nothing() -> None:
    sent = []
    for config in (_vision_config("sup", "wrk"), _research_config()):
        backends = _research(interim=_reply(EARLY))
        async with _open_app(config) as app:
            await backends.ask(app, [_user("What is X?")])
        assert all(isinstance(m["content"], str) for call in backends.to_supervisor for m in call)
        sent.append((backends.to_supervisor, backends.to_workers, backends.interim_requests))
    assert sent[0] == sent[1]
    assert sent[0][0][1][1]["content"].startswith("Research query:\n\nWhat is X?\n\nFindings so")


async def test_no_image_data_in_logs_spans_or_the_next_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    first = _research(interim=_reply(EARLY))
    second = _Backends(['{"kind": "answer", "answer": "Fine."}'])
    question = _with_image("What is this?")
    async with _open_app(_vision_config("sup")) as app:
        stored = _content(_chunks(await first.ask(app, [question])))
        await second.ask(app, [question, _assistant(stored), _user("Is it good?")])
        spans = str([dict(span.attributes or {}) for span in app.mem.spans()])
    follow_up = second.to_supervisor[0][1]["content"][0]["text"]
    assert follow_up.startswith("Earlier question:\n\nWhat is this?\n\nEarlier answer:")
    assert "[image: " in spans  # the image is recorded as its size
    records = " ".join(str(record.__dict__) for record in caplog.records)
    for text in (spans, records, stored, follow_up):
        assert _data() not in text


# ---------------------------------------------------------------------------
# view_image, end to end
# ---------------------------------------------------------------------------

PICTURE_URL = "https://pics.test/chart.png"
ASK = f"What does {PICTURE_URL} show?"
PROMPT_LINE = "- view_image: look at one picture listed on a page you read."


@pytest.fixture
def picture(monkeypatch: pytest.MonkeyPatch) -> bytes:
    """A picture on a public host, without a real name lookup."""

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(view_image, "_resolve", resolve)
    # respx matches by host name, which the checked transport replaces by an address.
    monkeypatch.setattr(view_image, "_CheckedTransport", httpx.AsyncHTTPTransport)
    out = io.BytesIO()
    Image.effect_noise((300, 200), 60).save(out, "PNG")
    return out.getvalue()


def _with_tool(config: GolemConfig) -> GolemConfig:
    config.tools_manifest.append("golem.tools.view_image.ViewImageTool")
    return config


def _look(call_id: str = "look") -> httpx.Response:
    return _reply(tool_calls=[_call("view_image", {"url": PICTURE_URL}, call_id)])


def _tool_names(body: dict[str, Any]) -> set[str]:
    return {tool["function"]["name"] for tool in body["tools"]}


def _is_picture(part: dict[str, Any]) -> bool:
    return str(part.get("image_url", {}).get("url")).startswith("data:image/jpeg;base64,")


async def test_a_worker_looks_at_a_picture(picture: bytes) -> None:
    replies = [
        _reply(tool_calls=[_call("fetch_webpage", {}, "read")]),
        _look(),
        _reply("A draft in prose about the chart."),
        _reply(_finalize_json("The chart shows noise [S1].")),
    ]
    sent: list[dict[str, Any]] = []

    def worker(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return replies[len(sent) - 1]

    supervisor = _scripted([_sse(text) for text in (_plan("alpha"), DONE, "The report [1].")])
    config = _with_tool(_vision_config("wrk", interim_report=False))
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=supervisor)
            respx.post(WRK_URL).mock(side_effect=worker)
            respx.get(PICTURE_URL).respond(200, content=picture)
            answer = await app.chat("research", ASK)
        spans = str([dict(span.attributes or {}) for span in app.mem.spans()])
    assert "The report [1]." in answer.json()["choices"][0]["message"]["content"]
    first, _second, third, finalize = sent
    assert "view_image" in _tool_names(first)
    assert PROMPT_LINE in first["messages"][0]["content"]
    result, shown = third["messages"][-2:]
    assert result["content"] == f"Image shown below: {PICTURE_URL} (300 x 200)"
    text, image = shown["content"]
    assert (shown["role"], text) == ("user", _part(f"[tool image] {PICTURE_URL}"))
    assert _is_picture(image)
    # The finalize call sees the picture as well.
    assert "tools" not in finalize
    assert shown in finalize["messages"]
    data = image["image_url"]["url"].split(",")[1][:60]
    assert data not in spans


@pytest.mark.parametrize(
    ("vision", "offered"), [(("sup",), False), (("wrk",), True), (("wrk2",), True)]
)
async def test_workers_are_offered_the_tool_only_with_a_vision_backend(
    vision: tuple[str, ...], offered: bool
) -> None:
    config = _with_tool(_research_config(interim_report=False))
    config.backends["wrk2"] = config.backends["wrk"]
    config.topologies["research"].role_backends["worker"] = ["wrk", "wrk2"]
    for name in vision:
        backend = config.backends[name]
        config.backends[name] = backend.model_copy(
            update={"capabilities": backend.capabilities | {"vision"}}
        )
    sent: list[dict[str, Any]] = []
    replies = _scripted(_reads_a_page("alpha"))

    def worker(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return replies(request)

    supervisor = _scripted([_sse(text) for text in (_plan("alpha"), DONE, "The report [1].")])
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=supervisor)
            respx.post(WRK_URL).mock(side_effect=worker)
            await app.chat("research", "q")
    assert ("view_image" in _tool_names(sent[0])) is offered
    assert (PROMPT_LINE in sent[0]["messages"][0]["content"]) is offered


async def test_an_unregistered_tool_is_not_described_to_workers() -> None:
    backends = _research()
    async with _open_app(_vision_config("wrk", interim_report=False)) as app:
        await backends.ask(app, [_user("q")])
    assert "view_image" not in backends.to_workers[0][0]["content"]


def _zoom(*edges: float, url: str = PICTURE_URL) -> dict[str, Any]:
    names = ("left", "top", "right", "bottom")
    return _call("view_image", {"url": url, **dict(zip(names, edges, strict=True))}, f"z{edges}")


def _roomy_config() -> GolemConfig:
    """Workers with vision, and a finalize transcript with room for four pictures."""
    finalize = FinalizeSettings(transcript_max_chars=320_000)
    return _with_tool(_vision_config("wrk", interim_report=False, finalize=finalize))


async def test_a_worker_zooms_and_finalize_sees_it_twice(
    picture: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={
            "find alpha": [
                _look(),
                _reply(tool_calls=[_zoom(0, 0, 50, 50), _zoom(50, 50, 100, 100)]),
                _reply("A draft in prose about the chart."),
                _reply('{"content": "short"}'),  # a stub, so the second attempt runs
                _reply(_finalize_json("The chart shows noise.")),
            ]
        },
    )
    async with _open_app(_roomy_config()) as app:
        with respx.mock:
            route = respx.get(PICTURE_URL).respond(200, content=picture)
            response = await backends.ask(app, [_user(ASK)])
        spans = str([dict(span.attributes or {}) for span in app.mem.spans()])
    assert route.call_count == 1
    *_, after_zoom, finalize, salvage = backends.to_workers
    shown = after_zoom[-1]["content"]
    assert [shown[0], shown[2]] == [
        _part(f"[tool image] {PICTURE_URL}, left 0, top 0, right 50, bottom 50"),
        _part(f"[tool image] {PICTURE_URL}, left 50, top 50, right 100, bottom 100"),
    ]
    assert after_zoom[-3]["content"] == (
        f"Image shown below: {PICTURE_URL} (600 x 400). One region: left 0, top 0, right 50, "
        "bottom 50. It is shown 4.0 times as large as in the whole picture."
    )
    for attempt in (finalize, salvage):
        assert after_zoom[-1] in attempt
        assert sum(str(m["content"]).count("data:image/jpeg") for m in attempt) == 3
    content = _content(_chunks(response))
    assert content.endswith(f"## Pictures Golem looked at\n- {PICTURE_URL}")
    records = " ".join(str(record.__dict__) for record in caplog.records)
    for image in (shown[1], shown[3]):
        data = image["image_url"]["url"].split(",")[1][:60]
        for text in (spans, records, response.text, str(backends.to_supervisor)):
            assert data not in text


async def test_finalize_gets_the_newest_four_of_five_pictures(picture: bytes) -> None:
    looks = [_zoom(0, 0, right, 50) for right in (10, 20, 30, 40, 50)]
    backends = _Backends(
        [_plan("alpha"), DONE, "The report."],
        workers={
            "find alpha": [
                _reply(tool_calls=looks),
                _reply("A draft in prose."),
                _reply(_finalize_json("The chart shows noise.")),
            ]
        },
    )
    async with _open_app(_roomy_config()) as app:
        with respx.mock:
            respx.get(PICTURE_URL).respond(200, content=picture)
            await backends.ask(app, [_user(ASK)])
    [shown] = [m["content"] for m in backends.to_workers[-1] if isinstance(m["content"], list)]
    assert shown[1] == _part("[image no longer shown]")
    assert [_is_picture(part) for part in shown[3::2]] == [True] * 4


async def test_quick_zooms_with_one_download(picture: bytes) -> None:
    sent: list[dict[str, Any]] = []
    replies = [
        _look(),
        _reply(tool_calls=[_zoom(0, 60, 40, 100)]),
        _reply("It shows noise."),
    ]

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return replies[len(sent) - 1]

    async with _open_app(_with_tool(_vision_config("wrk"))) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=server)
            route = respx.get(PICTURE_URL).respond(200, content=picture)
            await app.chat("quick", ASK)
    assert route.call_count == 1
    marker, image = sent[2]["messages"][-1]["content"]
    assert marker == _part(f"[tool image] {PICTURE_URL}, left 0, top 60, right 40, bottom 100")
    assert _is_picture(image)


async def test_quick_looks_at_a_picture(picture: bytes) -> None:
    sent: list[dict[str, Any]] = []
    replies = [_look(), _reply("It shows noise.")]

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return replies[len(sent) - 1]

    async with _open_app(_with_tool(_vision_config("wrk"))) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(side_effect=server)
            respx.get(PICTURE_URL).respond(200, content=picture)
            answer = await app.chat("quick", ASK)
    assert answer.json()["choices"][0]["message"]["content"] == "It shows noise."
    assert "view_image" in _tool_names(sent[0])
    assert _is_picture(sent[1]["messages"][-1]["content"][1])


@pytest.mark.parametrize("vision", [True, False])
async def test_an_image_question_to_quick(vision: bool) -> None:
    config = _with_tool(_vision_config(*(["wrk"] if vision else [])))
    question = _with_image("What is this?")
    async with _open_app(config) as app:
        with respx.mock:
            route = respx.post(WRK_URL).mock(return_value=_reply("A mat."))
            body = {"model": "quick", "messages": [question]}
            answer = await app.client.post(CHAT, json=body)
    assert answer.json()["choices"][0]["message"]["content"] == "A mat."
    sent = json.loads(route.calls[0].request.content)
    assert ("view_image" in _tool_names(sent)) is vision
    if vision:
        assert sent["messages"][-1] == question
    else:
        assert sent["messages"][-1]["content"] == [
            _part("What is this?"),
            _part("[image not shown: this model cannot see images]"),
        ]


# ---------------------------------------------------------------------------
# 6.5 A picture the page's text does not mention, end to end
# ---------------------------------------------------------------------------

SITE = "https://curve.test/"
CHART = "https://curve.test/two_years.png"
CHART_LIST = (
    "\n\nPictures on this page that are not in the text above:\n"
    "- Two years: https://curve.test/two_years.png"
)
NAMED = "Open curve.test, look at the two-year chart and describe it."


def _chart_page() -> str:
    text = "A long and readable paragraph about carbon dioxide in the air. " * 8
    panel = '<div role="tabpanel" hidden><img src="/two_years.png" alt="Two years"></div>'
    return f"<html><body><article><p>{text}</p></article>{panel}</body></html>"


def _real_tools(config: GolemConfig, monkeypatch: pytest.MonkeyPatch) -> GolemConfig:
    monkeypatch.setenv("BROWSERLESS_URL", "http://browserless.test")
    config.tools_manifest[:] = [
        "golem.tools.fetch_webpage.FetchWebpageTool",
        "golem.tools.view_image.ViewImageTool",
    ]
    return config


def _opens(name: str, url: str) -> httpx.Response:
    return _reply(tool_calls=[_call(name, {"url": url}, name)])


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("found", [True, False])
async def test_a_named_site_and_its_unlisted_chart(
    picture: bytes, monkeypatch: pytest.MonkeyPatch, stream: bool, found: bool
) -> None:
    config = _real_tools(_vision_config("wrk", interim_report=False), monkeypatch)
    finding = _reply(_finalize_json("The chart rises [S1]."))
    turns = [_opens("fetch_webpage", SITE)]
    turns += [_opens("view_image", CHART), finding] if found else [_reply("Nothing to read.")]
    backends = _Backends(
        [_plan("alpha"), DONE, "The report [1]." if found else "Nothing was found."],
        workers={"find alpha": turns},
    )
    async with _open_app(config) as app:
        with respx.mock(assert_all_called=False) as mock:
            mock.get("http://browserless.test/active").respond(200)
            page = mock.post("http://browserless.test/content")
            page.respond(200 if found else 503, text=_chart_page())
            mock.get(CHART).respond(200, content=picture)
            response = await backends.ask(app, [_user(NAMED)], stream=stream)
    if stream:
        report = _content(_chunks(response))
    else:
        report = response.json()["choices"][0]["message"]["content"]
    human = str(backends.to_supervisor[-1][1]["content"])
    if found:
        assert str(backends.to_workers[1][-1]["content"]).endswith(CHART_LIST)
        assert f"Pictures opened: {CHART}" in human
        assert report == (
            f"The report [1].\n\n## Sources\n[1] {SITE}\n\n## Pictures Golem looked at\n- {CHART}"
        )
    else:
        assert report == (
            "> **Note:** Golem could not open https://curve.test, which you named in your "
            "question.\n\nNothing was found."
        )


@pytest.mark.parametrize("vision", [True, False])
async def test_quick_gets_the_picture_list_only_with_vision(
    monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    for stream in (False, True):
        config = _real_tools(_vision_config(*(["wrk"] if vision else [])), monkeypatch)
        sent: list[dict[str, Any]] = []
        replies = [_opens("fetch_webpage", SITE), _reply("Done.")]

        def server(
            request: httpx.Request,
            sent: list[dict[str, Any]] = sent,
            replies: list[httpx.Response] = replies,
        ) -> httpx.Response:
            sent.append(json.loads(request.content))
            return replies[len(sent) - 1]

        async with _open_app(config) as app:
            with respx.mock(assert_all_called=False) as mock:
                mock.get("http://browserless.test/active").respond(200)
                mock.post("http://browserless.test/content").respond(200, text=_chart_page())
                mock.post(WRK_URL).mock(side_effect=server)
                body = {"model": "quick", "stream": stream, "messages": [_user(NAMED)]}
                await app.client.post(CHAT, json=body)
        result = str(sent[1]["messages"][-1]["content"])
        assert "carbon dioxide" in result
        assert result.endswith(CHART_LIST) is vision
