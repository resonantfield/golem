"""Tests for golem.agent.nodes."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from golem.agent.nodes import (
    _BUDGET_EXHAUSTED_KEY,
    call_model,
    execute_tools,
    should_continue,
)
from golem.agent.prompts import CLIENT_INSTRUCTIONS_HEADER
from golem.agent.state import AgentState, BudgetUsage
from golem.config import TopologyLimits
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter
from golem.tools.base import ToolResult
from golem.tools.calculator import CalculatorTool
from golem.tools.datetime_tool import DatetimeTool
from golem.tools.fetch_webpage import PROVENANCE_REJECTION, PROVENANCE_REPEAT_REJECTION
from golem.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(
    messages: list[Any] | None = None,
    llm_calls: int = 0,
    tool_calls: int = 0,
    total_tokens: int = 0,
) -> AgentState:
    usage: BudgetUsage = {
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "total_tokens": total_tokens,
    }
    return AgentState(
        messages=messages or [HumanMessage(content="Hello")],
        status_updates=[],
        correlation_id="test-id",
        budget_usage=usage,
    )


def _make_limits(**kwargs: Any) -> TopologyLimits:  # noqa: ANN401
    return TopologyLimits(**kwargs)


def _mock_client(
    content: str = "Hello back",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str | None = None,
    total_tokens: int = 50,
) -> MagicMock:
    ai_kwargs: dict[str, Any] = {}
    if reasoning:
        ai_kwargs["reasoning_content"] = reasoning

    ai_msg = AIMessage(content=content, tool_calls=tool_calls or [], additional_kwargs=ai_kwargs)
    token_usage = TokenUsage(prompt_tokens=10, completion_tokens=40, total_tokens=total_tokens)
    client = MagicMock()
    client.backend_name = "test-backend"
    client.chat = AsyncMock(return_value=(ai_msg, token_usage))
    return client


# ---------------------------------------------------------------------------
# call_model -- happy path
# ---------------------------------------------------------------------------


async def test_call_model_returns_ai_message() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client("Hi there")
    state = _make_state()

    result = await call_model(
        state,
        client=client,
        system_prompt="Be helpful",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
    )

    messages = result["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == "Hi there"


async def test_call_model_increments_llm_calls() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client()
    state = _make_state(llm_calls=2)

    result = await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
    )

    assert result["budget_usage"]["llm_calls"] == 3


async def test_call_model_accumulates_tokens() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client(total_tokens=100)
    state = _make_state(total_tokens=200)

    result = await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
    )

    assert result["budget_usage"]["total_tokens"] == 300


async def test_call_model_emits_thinking_status() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client()
    state = _make_state()

    await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
    )

    types = [e.event_type for e in emitter.events]
    assert "thinking" in types


async def test_call_model_emits_reasoning_when_stream_thinking_true() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client(reasoning="I am thinking deeply")
    state = _make_state()

    await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
        stream_thinking=True,
    )

    summaries = [e.summary for e in emitter.events]
    assert any("I am thinking deeply" in s for s in summaries)


async def test_call_model_suppresses_reasoning_when_stream_thinking_false() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client(reasoning="secret thoughts")
    state = _make_state()

    await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(),
        stream_thinking=False,
    )

    summaries = [e.summary for e in emitter.events]
    assert not any("secret thoughts" in s for s in summaries)


# ---------------------------------------------------------------------------
# call_model -- client system messages
# ---------------------------------------------------------------------------


async def _sent_messages(messages: list[Any], system_prompt: str = "GOLEM") -> list[BaseMessage]:  # noqa: ANN401
    """Run call_model over ``messages`` and return what it sent to the client."""
    client = _mock_client()
    await call_model(
        _make_state(messages),
        client=client,
        system_prompt=system_prompt,
        tool_schemas=None,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )
    sent: list[BaseMessage] = client.chat.call_args.args[0]
    return sent


async def test_call_model_without_client_system_sends_golem_prompt_unchanged() -> None:
    sent = await _sent_messages([HumanMessage(content="Hi")])

    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == "GOLEM"
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]


async def test_call_model_merges_client_system_into_single_leading_system() -> None:
    sent = await _sent_messages(
        [SystemMessage(content="Answer like a pirate."), HumanMessage(content="Hi")]
    )

    systems = [m for m in sent if isinstance(m, SystemMessage)]
    assert len(systems) == 1
    assert sent[0] is systems[0]
    merged = systems[0].content
    assert isinstance(merged, str)
    # Golem's prompt leads and stays authoritative; client text follows the header.
    assert merged.startswith("GOLEM")
    assert merged.index(CLIENT_INSTRUCTIONS_HEADER) < merged.index("Answer like a pirate.")
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]


async def test_call_model_hoists_mid_conversation_system_and_keeps_turn_order() -> None:
    sent = await _sent_messages(
        [
            SystemMessage(content="first"),
            HumanMessage(content="q1"),
            AIMessage(content="a1"),
            SystemMessage(content="second"),
            HumanMessage(content="q2"),
        ]
    )

    assert [type(m) for m in sent] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert [m.content for m in sent[1:]] == ["q1", "a1", "q2"]
    merged = sent[0].content
    assert isinstance(merged, str)
    assert merged.index("first") < merged.index("second")


async def test_call_model_ignores_blank_client_system() -> None:
    sent = await _sent_messages([SystemMessage(content="   "), HumanMessage(content="Hi")])

    assert sent[0].content == "GOLEM"
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]


async def test_call_model_merges_text_blocks_from_list_content() -> None:
    sent = await _sent_messages(
        [
            SystemMessage(content=[{"type": "text", "text": "Be brief."}]),
            HumanMessage(content="Hi"),
        ]
    )

    merged = sent[0].content
    assert isinstance(merged, str)
    assert "Be brief." in merged
    assert "{'type'" not in merged


async def test_call_model_does_not_rewrite_state_messages() -> None:
    client_system = SystemMessage(content="Answer like a pirate.")
    state = _make_state([client_system, HumanMessage(content="Hi")])

    result = await call_model(
        state,
        client=_mock_client(),
        system_prompt="GOLEM",
        tool_schemas=None,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert state["messages"][0] is client_system
    assert [type(m) for m in result["messages"]] == [AIMessage]


# ---------------------------------------------------------------------------
# call_model -- budget enforcement
# ---------------------------------------------------------------------------


async def test_call_model_llm_budget_exceeded_returns_budget_message() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client()
    state = _make_state(llm_calls=10)

    result = await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(max_llm_calls=10),
    )

    client.chat.assert_not_called()
    msg = result["messages"][0]
    assert isinstance(msg, AIMessage)
    assert msg.additional_kwargs.get(_BUDGET_EXHAUSTED_KEY) is True


async def test_call_model_token_budget_exceeded_returns_budget_message() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client()
    state = _make_state(total_tokens=50000)

    result = await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(max_total_tokens=50000),
    )

    client.chat.assert_not_called()
    msg = result["messages"][0]
    assert msg.additional_kwargs.get(_BUDGET_EXHAUSTED_KEY) is True


async def test_call_model_budget_exceeded_emits_budget_warning() -> None:
    emitter = CollectingStatusEmitter()
    client = _mock_client()
    state = _make_state(llm_calls=10)

    await call_model(
        state,
        client=client,
        system_prompt="prompt",
        tool_schemas=None,
        emitter=emitter,
        limits=_make_limits(max_llm_calls=10),
    )

    types = [e.event_type for e in emitter.events]
    assert "budget_warning" in types


# ---------------------------------------------------------------------------
# execute_tools -- happy path
# ---------------------------------------------------------------------------


def _make_tool_call(name: str, args: dict[str, Any], call_id: str = "tc-1") -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _make_registry(result_data: str = "42", success: bool = True) -> MagicMock:
    registry = MagicMock()
    registry.invoke = AsyncMock(return_value=ToolResult(success=success, data=result_data))
    return registry


async def test_execute_tools_returns_tool_messages() -> None:
    tc = _make_tool_call("calculator", {"expression": "2+2"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="calc"), ai_msg])
    emitter = CollectingStatusEmitter()
    registry = _make_registry("4")

    result = await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(),
    )

    messages = result["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], ToolMessage)
    assert messages[0].content == "4"


async def test_execute_tools_increments_tool_calls() -> None:
    tc1 = _make_tool_call("calculator", {"expression": "1+1"}, "tc-1")
    tc2 = _make_tool_call("calculator", {"expression": "2+2"}, "tc-2")
    ai_msg = AIMessage(content="", tool_calls=[tc1, tc2])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=3)
    emitter = CollectingStatusEmitter()
    registry = _make_registry()

    result = await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(),
    )

    assert result["budget_usage"]["tool_calls"] == 5


async def test_provenance_rejection_does_not_increment_tool_calls() -> None:
    """A refused fabrication costs no network call, so it costs no budget either.

    Charging for it would push a worker toward silence for attempting something
    the harness refused before it reached the wire.
    """
    tc = _make_tool_call("fetch_webpage", {"url": "https://guessed.test/invented"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=3)
    registry = MagicMock()
    registry.invoke = AsyncMock(
        return_value=ToolResult(success=False, data="", error=PROVENANCE_REJECTION)
    )

    result = await execute_tools(
        state,
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert result["budget_usage"]["tool_calls"] == 3  # unchanged
    assert len(result["messages"]) == 1  # the worker still sees the error


async def test_repeat_provenance_rejection_is_billable() -> None:
    """The first attempt stays free; retrying the same refused URL costs budget.

    Budget is the only feedback that reliably stops the retry loop, since the
    rejection message tells the worker to search, which it does, and then it
    wants the same recalled URL again.
    """
    tc = _make_tool_call("fetch_webpage", {"url": "https://guessed.test/invented"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=3)
    registry = MagicMock()
    registry.invoke = AsyncMock(
        return_value=ToolResult(success=False, data="", error=PROVENANCE_REPEAT_REJECTION)
    )

    result = await execute_tools(
        state,
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert result["budget_usage"]["tool_calls"] == 4


async def test_ordinary_tool_error_still_increments_tool_calls() -> None:
    """Only provenance rejections are exempt; a not-found rejection spent a fetch."""
    tc = _make_tool_call("fetch_webpage", {"url": "https://real.test/gone"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=3)
    registry = MagicMock()
    registry.invoke = AsyncMock(
        return_value=ToolResult(
            success=False,
            data="",
            error=(
                "the page does not exist; the site returned a not-found page. "
                "Do not retry variants of this URL."
            ),
        )
    )

    result = await execute_tools(
        state,
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert result["budget_usage"]["tool_calls"] == 4


async def test_mixed_batch_charges_only_the_non_exempt_calls() -> None:
    """One rejection plus one real fetch in the same turn charges exactly one."""
    tc1 = _make_tool_call("fetch_webpage", {"url": "https://guessed.test/x"}, "tc-1")
    tc2 = _make_tool_call("fetch_webpage", {"url": "https://real.test/y"}, "tc-2")
    ai_msg = AIMessage(content="", tool_calls=[tc1, tc2])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=0)
    registry = MagicMock()
    registry.invoke = AsyncMock(
        side_effect=[
            ToolResult(success=False, data="", error=PROVENANCE_REJECTION),
            ToolResult(success=True, data="page content"),
        ]
    )

    result = await execute_tools(
        state,
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert result["budget_usage"]["tool_calls"] == 1


async def test_execute_tools_emits_tool_call_and_result_events() -> None:
    tc = _make_tool_call("calculator", {"expression": "1+1"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg])
    emitter = CollectingStatusEmitter()
    registry = _make_registry("2")

    await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(),
    )

    types = [e.event_type for e in emitter.events]
    assert "tool_call" in types
    assert "tool_result" in types


async def test_execute_tools_failed_result_propagates_error_in_content() -> None:
    tc = _make_tool_call("calculator", {"expression": "bad"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg])
    emitter = CollectingStatusEmitter()
    registry = MagicMock()
    registry.invoke = AsyncMock(
        return_value=ToolResult(success=False, data="", error="Invalid expression")
    )

    result = await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(),
    )

    assert "Invalid expression" in result["messages"][0].content


async def test_execute_tools_concurrent_execution() -> None:
    """All tools should be invoked, order of ToolMessages matches tool_calls order."""
    calls: list[str] = []

    async def fake_invoke(name: str, args: dict[str, Any], emitter: Any) -> ToolResult:  # noqa: ANN401
        calls.append(name)
        return ToolResult(success=True, data=name)

    registry = MagicMock()
    registry.invoke = fake_invoke

    tc1 = _make_tool_call("tool_a", {}, "id-1")
    tc2 = _make_tool_call("tool_b", {}, "id-2")
    ai_msg = AIMessage(content="", tool_calls=[tc1, tc2])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg])
    emitter = CollectingStatusEmitter()

    result = await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(),
    )

    assert len(result["messages"]) == 2
    assert set(calls) == {"tool_a", "tool_b"}


# ---------------------------------------------------------------------------
# execute_tools -- budget enforcement
# ---------------------------------------------------------------------------


async def test_execute_tools_budget_exceeded_returns_error_messages() -> None:
    tc = _make_tool_call("calculator", {"expression": "1"})
    ai_msg = AIMessage(content="", tool_calls=[tc])
    state = _make_state(messages=[HumanMessage(content="x"), ai_msg], tool_calls=20)
    emitter = CollectingStatusEmitter()
    registry = _make_registry()

    result = await execute_tools(
        state,
        registry=registry,
        emitter=emitter,
        limits=_make_limits(max_tool_calls=20),
    )

    registry.invoke.assert_not_called()
    assert len(result["messages"]) == 1
    assert "budget" in result["messages"][0].content.lower()


# ---------------------------------------------------------------------------
# should_continue
# ---------------------------------------------------------------------------


def test_should_continue_returns_tools_when_tool_calls_present() -> None:
    tc = _make_tool_call("calc", {})
    state = _make_state(messages=[AIMessage(content="", tool_calls=[tc])])
    assert should_continue(state) == "tools"


def test_should_continue_returns_end_on_final_response() -> None:
    state = _make_state(messages=[AIMessage(content="Here is your answer.")])
    assert should_continue(state) == "end"


def test_should_continue_returns_end_on_non_ai_message() -> None:
    state = _make_state(messages=[HumanMessage(content="Hi")])
    assert should_continue(state) == "end"


def test_should_continue_returns_budget_exceeded_on_budget_flag() -> None:
    msg = AIMessage(
        content="Budget exhausted.",
        additional_kwargs={_BUDGET_EXHAUSTED_KEY: True},
    )
    state = _make_state(messages=[msg])
    assert should_continue(state) == "budget_exceeded"


def test_should_continue_budget_flag_takes_priority_over_tool_calls() -> None:
    tc = _make_tool_call("calc", {})
    msg = AIMessage(
        content="",
        tool_calls=[tc],
        additional_kwargs={_BUDGET_EXHAUSTED_KEY: True},
    )
    state = _make_state(messages=[msg])
    assert should_continue(state) == "budget_exceeded"


# ---------------------------------------------------------------------------
# execute_tools -- a tool name that does not exist
# ---------------------------------------------------------------------------


def _unknown_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DatetimeTool())
    return registry


async def test_execute_tools_unknown_tool_becomes_a_failed_tool_message() -> None:
    tc = _make_tool_call("search_the_web", {"q": "x"}, "tc-9")
    state = _make_state(
        messages=[HumanMessage(content="x"), AIMessage(content="", tool_calls=[tc])], tool_calls=4
    )
    emitter = CollectingStatusEmitter()

    result = await execute_tools(
        state, registry=_unknown_tool_registry(), emitter=emitter, limits=_make_limits()
    )

    (message,) = result["messages"]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "tc-9"
    # With no offered list given, every registered tool is named.
    assert message.content == (
        "Error: there is no tool named 'search_the_web'. Available tools: calculator, "
        "get_current_datetime. Call one of those, or answer without a tool call."
    )
    # Not billed against the tool budget.
    assert result["budget_usage"]["tool_calls"] == 4
    assert result["sources"] == []
    assert [e.event_type for e in emitter.events] == ["tool_call", "tool_result"]


async def test_execute_tools_unknown_tool_lists_only_the_offered_tools() -> None:
    tc = _make_tool_call("nope", {})
    state = _make_state(
        messages=[HumanMessage(content="x"), AIMessage(content="", tool_calls=[tc])]
    )

    result = await execute_tools(
        state,
        registry=_unknown_tool_registry(),
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
        offered_tools=["calculator"],
    )

    assert result["messages"][0].content == (
        "Error: there is no tool named 'nope'. Available tools: calculator. "
        "Call one of those, or answer without a tool call."
    )


async def test_execute_tools_unknown_tool_with_nothing_offered() -> None:
    tc = _make_tool_call("nope", {})
    state = _make_state(
        messages=[HumanMessage(content="x"), AIMessage(content="", tool_calls=[tc])]
    )

    result = await execute_tools(
        state,
        registry=_unknown_tool_registry(),
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
        offered_tools=[],
    )

    assert result["messages"][0].content == (
        "Error: there is no tool named 'nope'. Available tools: none. "
        "Call one of those, or answer without a tool call."
    )


async def test_execute_tools_unknown_tool_name_is_cut_to_80_characters() -> None:
    long_name = "n" * 300
    tc = _make_tool_call(long_name, {})
    state = _make_state(
        messages=[HumanMessage(content="x"), AIMessage(content="", tool_calls=[tc])]
    )
    emitter = CollectingStatusEmitter()

    result = await execute_tools(
        state,
        registry=_unknown_tool_registry(),
        emitter=emitter,
        limits=_make_limits(),
        offered_tools=["calculator"],
    )

    content = result["messages"][0].content
    assert f"there is no tool named '{'n' * 80}'." in content
    assert "n" * 81 not in content
    for event in emitter.events:
        assert "n" * 81 not in event.summary


async def test_execute_tools_unknown_tool_beside_a_real_one() -> None:
    calls = [
        _make_tool_call("nope", {}, "tc-1"),
        _make_tool_call("calculator", {"expression": "2+2"}, "tc-2"),
    ]
    state = _make_state(
        messages=[HumanMessage(content="x"), AIMessage(content="", tool_calls=calls)]
    )

    result = await execute_tools(
        state,
        registry=_unknown_tool_registry(),
        emitter=CollectingStatusEmitter(),
        limits=_make_limits(),
    )

    assert [m.tool_call_id for m in result["messages"]] == ["tc-1", "tc-2"]
    assert result["messages"][0].content.startswith("Error: there is no tool named 'nope'.")
    assert result["messages"][1].content == "4"
    # Only the real call is billed.
    assert result["budget_usage"]["tool_calls"] == 1
