"""How pictures travel to a model (section 6.2 of the chat images spec).

The tool node's image message, the worker's transcript handling, the client's
image limit and which models are offered ``view_image``.
"""

import json
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, ValidationError

from golem.agent.nodes import TOOL_IMAGE_MARKER, execute_tools
from golem.agent.research.models import DraftState
from golem.agent.research.worker import (
    WORKER_SYSTEM_PROMPT,
    _draft_state,
    _finalize,
    _total_chars,
    _trim_transcript,
    worker_system_prompt,
)
from golem.config import BackendConfig, FinalizeSettings, TopologyLimits
from golem.llm.client import LLMClient
from golem.status import CollectingStatusEmitter, StatusEmitter
from golem.tools.base import BaseTool, ToolImage, ToolMetadata, ToolResult
from golem.tools.registry import ToolRegistry
from tests.unit.test_finalize_salvage import RecordingAdmission, _dl, _ok_message

URL = "http://model.test/v1"


def _part(name: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{name}"}}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _shown(*names: str) -> HumanMessage:
    """The message the tool node appends for the named pictures."""
    parts: list[Any] = []
    for name in names:
        parts += [_text(f"[tool image] https://x.test/{name}"), _part(name)]
    return HumanMessage(content=parts)


# ---------------------------------------------------------------------------
# The tool node
# ---------------------------------------------------------------------------


class _Args(BaseModel):
    name: str


class _Picture(BaseTool[_Args]):
    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="view_image", description="d", args_schema=_Args, tags=frozenset({"research"})
        )

    async def execute(self, args: _Args, emitter: StatusEmitter) -> ToolResult:
        if args.name == "bad":
            return ToolResult(success=False, data="", error="refused")
        url = f"https://x.test/{args.name}"
        image = ToolImage(
            url=url,
            data_uri=_part(args.name)["image_url"]["url"],
            width=300,
            height=200,
            region="left 0, top 12.5, right 50, bottom 100" if args.name == "part" else None,
        )
        return ToolResult(success=True, data=f"Image shown below: {url}", images=[image])


class _Plain(BaseTool[_Args]):
    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(name="plain", description="d", args_schema=_Args)

    async def execute(self, args: _Args, emitter: StatusEmitter) -> ToolResult:
        return ToolResult(success=True, data=args.name)


async def _run_tools(*calls: tuple[str, str]) -> list[BaseMessage]:
    registry = ToolRegistry()
    registry.register(_Picture())
    registry.register(_Plain())
    tool_calls = [
        {"id": f"c{i}", "name": tool, "args": {"name": arg}} for i, (tool, arg) in enumerate(calls)
    ]
    update = await execute_tools(
        {
            "messages": [AIMessage(content="", tool_calls=tool_calls)],
            "status_updates": [],
            "correlation_id": "c",
            "date_line": "",
            "budget_usage": {"llm_calls": 1, "tool_calls": 0, "total_tokens": 0},
            "sources": [],
        },
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=TopologyLimits(),
    )
    messages: list[BaseMessage] = update["messages"]
    return messages


async def test_one_image_message_follows_all_tool_messages() -> None:
    messages = await _run_tools(
        ("view_image", "one"), ("plain", "p"), ("view_image", "bad"), ("view_image", "two")
    )
    assert [type(m) for m in messages] == [ToolMessage] * 4 + [HumanMessage]
    assert [m.tool_call_id for m in messages[:4]] == ["c0", "c1", "c2", "c3"]  # type: ignore[attr-defined]
    assert messages[0].content == "Image shown below: https://x.test/one"
    assert messages[2].content == "Error: refused"
    assert messages[4].content == _shown("one", "two").content
    assert TOOL_IMAGE_MARKER == "[tool image]"


async def test_the_marker_names_the_region() -> None:
    messages = await _run_tools(("view_image", "one"), ("view_image", "part"))
    texts = [part["text"] for part in messages[-1].content if part["type"] == "text"]  # type: ignore[index]  # parts are dicts
    assert texts == [
        "[tool image] https://x.test/one",
        "[tool image] https://x.test/part, left 0, top 12.5, right 50, bottom 100",
    ]


async def test_a_turn_without_images_adds_no_message() -> None:
    messages = await _run_tools(("plain", "p"), ("view_image", "bad"))
    assert [type(m) for m in messages] == [ToolMessage] * 2


# ---------------------------------------------------------------------------
# The worker's transcript
# ---------------------------------------------------------------------------


def _image_turn(name: str, result: str = "Image shown below") -> list[BaseMessage]:
    call = {"id": f"call-{name}", "name": "view_image", "args": {}}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=result, tool_call_id=f"call-{name}"),
        _shown(name),
    ]


def test_an_image_message_is_not_the_start_of_the_run() -> None:
    seed = HumanMessage(content="the subtask")
    assert _draft_state([seed, *_image_turn("a")]) is DraftState.ABSENT
    draft = AIMessage(content="A draft.", response_metadata={"finish_reason": "stop"})
    assert _draft_state([seed, *_image_turn("a"), draft]) is DraftState.COMPLETE
    assert _draft_state([seed, draft, _shown("a")]) is DraftState.COMPLETE


def test_image_data_does_not_count_as_characters() -> None:
    picture = HumanMessage(content=[_text("[tool image] u"), _part("x" * 100_000)])
    assert _total_chars([picture]) == len("[tool image] u")


def test_trim_keeps_or_drops_an_image_message_with_its_turn() -> None:
    seed = HumanMessage(content="the subtask")
    old, new = _image_turn("old", "o" * 500), _image_turn("new", "n" * 50)
    everything = [seed, *old, *new]
    kept = _trim_transcript(everything, _total_chars([seed, *new]) + 20_000 + 60)
    assert kept.messages == [seed, *new]
    tight = _trim_transcript(everything, 100).messages
    assert [type(m) for m in tight] == [HumanMessage, AIMessage, ToolMessage, HumanMessage]
    assert tight[-1] == new[-1]


async def test_finalize_gets_the_pictures() -> None:
    admission = RecordingAdmission([_ok_message()])
    transcript = [
        SystemMessage(content="worker"),
        HumanMessage(content="the subtask"),
        *_image_turn("a"),
        AIMessage(content="A draft."),
    ]
    await _finalize(
        transcript,
        admission=admission,  # type: ignore[arg-type]  # structural stand-in
        deadline=_dl(),
        settings=FinalizeSettings(),
        draft_state=DraftState.COMPLETE,
    )
    [call] = admission.calls
    sent = call["messages"]
    assert [m.content for m in sent[1:]] == [
        "the subtask",
        "",
        "Image shown below",
        _shown("a").content,
        "A draft.",
    ]


# ---------------------------------------------------------------------------
# The client's image limit
# ---------------------------------------------------------------------------


async def _wire(messages: list[BaseMessage], **config: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Send ``messages`` through a real client and return what the server gets."""
    settings: dict[str, Any] = {
        "url": URL,
        "model_name": "m",
        "capabilities": frozenset({"text", "vision"}),
        "server_type": "vllm",
        **config,
    }
    client = LLMClient(name="b", config=BackendConfig(**settings))
    reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    with respx.mock:
        route = respx.post(f"{URL}/chat/completions").mock(
            return_value=httpx.Response(200, json=reply)
        )
        await client.chat(messages)
        body: dict[str, Any] = json.loads(route.calls[0].request.content)
    await client.close()
    sent: list[dict[str, Any]] = body["messages"]
    return sent


GONE = _text("[image no longer shown]")
UNSEEN = _text("[image not shown: this model cannot see images]")


async def test_the_newest_images_are_kept() -> None:
    first = HumanMessage(content=[_text("look"), _part("1"), _part("2")])
    messages = [first, AIMessage(content="hm"), _shown("3"), _shown("4", "5")]
    sent = await _wire(messages)
    assert sent[0]["content"] == [_text("look"), GONE, _part("2")]
    assert [m["content"] for m in sent[1:]] == [m.content for m in messages[1:]]
    fewer = await _wire(messages, max_images_per_request=2)
    assert fewer[0]["content"] == [_text("look"), GONE, GONE]
    assert fewer[2]["content"] == [_text("[tool image] https://x.test/3"), GONE]
    assert fewer[3]["content"] == messages[3].content
    # The conversation itself is not changed.
    assert first.content == [_text("look"), _part("1"), _part("2")]


async def test_a_backend_without_vision_gets_no_image() -> None:
    sent = await _wire(
        [HumanMessage(content=[_text("look"), _part("1")]), HumanMessage(content="plain")],
        capabilities=frozenset({"text"}),
    )
    assert [m["content"] for m in sent] == [[_text("look"), UNSEEN], "plain"]


async def test_up_to_the_limit_nothing_changes() -> None:
    messages: list[BaseMessage] = [HumanMessage(content=[_part(str(n)) for n in range(4)])]
    assert (await _wire(messages))[0]["content"] == messages[0].content


@pytest.mark.parametrize("value", [0, -1])
def test_the_image_limit_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        BackendConfig(
            url=URL,
            model_name="m",
            capabilities=frozenset({"text"}),
            server_type="vllm",
            max_images_per_request=value,
        )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

LINE = (
    "- view_image: look at one picture listed on a page you read. Use it when a chart, diagram, "
    "label or photo holds information the text does not. Say in your answer what you saw and cite "
    "the page it came from. Give exact values only when they are printed in the image; otherwise "
    "call them estimates. If you could not open the picture you were asked about, say so in the "
    "first sentence of your answer. Do not describe how it looks from data, code or other pages. "
    "You may describe an older version you did see, if you say how old it is."
)


def test_the_worker_prompt_describes_the_tool_only_when_offered() -> None:
    assert worker_system_prompt(view_image=False) == WORKER_SYSTEM_PROMPT
    assert "view_image" not in WORKER_SYSTEM_PROMPT
    offered = worker_system_prompt(view_image=True)
    assert f"unit conversion you report.\n{LINE}\n\nEach page you read" in offered
    assert offered.replace(f"{LINE}\n", "") == WORKER_SYSTEM_PROMPT
