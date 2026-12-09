"""Unit tests for golem.tracing.attributes: builders and the size cap."""

import json

from openinference.semconv.trace import (
    MessageAttributes,
    SpanAttributes,
    ToolAttributes,
    ToolCallAttributes,
)

from golem.tracing import attributes as attr

IN = SpanAttributes.LLM_INPUT_MESSAGES


class TestTruncate:
    """truncate keeps a prefix and appends a visible marker."""

    def test_under_limit_unchanged(self) -> None:
        assert attr.truncate("hello", 10) == ("hello", False)

    def test_at_limit_unchanged(self) -> None:
        assert attr.truncate("x" * 10, 10) == ("x" * 10, False)

    def test_over_limit_marked(self) -> None:
        value, truncated = attr.truncate("a" * 50, 10)
        assert truncated is True
        assert value == "a" * 10 + "\n...[golem: truncated, kept 10 of 50 chars]"


class TestMessages:
    """openai_messages_attributes flattens wire messages."""

    def test_roles_and_content(self) -> None:
        out = attr.openai_messages_attributes(
            IN,
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
        )
        assert out[f"{IN}.0.{MessageAttributes.MESSAGE_ROLE}"] == "system"
        assert out[f"{IN}.0.{MessageAttributes.MESSAGE_CONTENT}"] == "be brief"
        assert out[f"{IN}.1.{MessageAttributes.MESSAGE_ROLE}"] == "user"
        assert out[f"{IN}.1.{MessageAttributes.MESSAGE_CONTENT}"] == "hi"

    def test_tool_calls_and_tool_result(self) -> None:
        out = attr.openai_messages_attributes(
            IN,
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "name": "web_search", "content": "r"},
            ],
        )
        call = f"{IN}.0.{MessageAttributes.MESSAGE_TOOL_CALLS}.0"
        assert out[f"{call}.{ToolCallAttributes.TOOL_CALL_ID}"] == "call-1"
        assert out[f"{call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}"] == "web_search"
        assert (
            out[f"{call}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}"]
            == '{"query": "x"}'
        )
        assert out[f"{IN}.1.{MessageAttributes.MESSAGE_TOOL_CALL_ID}"] == "call-1"
        assert out[f"{IN}.1.{MessageAttributes.MESSAGE_NAME}"] == "web_search"
        assert out[f"{IN}.1.{MessageAttributes.MESSAGE_CONTENT}"] == "r"

    def test_none_content_is_omitted(self) -> None:
        out = attr.openai_messages_attributes(IN, [{"role": "assistant", "content": None}])
        assert f"{IN}.0.{MessageAttributes.MESSAGE_CONTENT}" not in out

    def test_list_content_is_json_with_images_replaced(self) -> None:
        data_uri = "data:image/png;base64," + "A" * 5000
        out = attr.openai_messages_attributes(
            IN,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "image_url", "image_url": {"url": "https://e.test/a.png"}},
                    ],
                }
            ],
        )
        content = out[f"{IN}.0.{MessageAttributes.MESSAGE_CONTENT}"]
        assert isinstance(content, str)
        blocks = json.loads(content)
        assert blocks[0] == {"type": "text", "text": "what is this"}
        assert blocks[1]["image_url"]["url"] == f"[image: {len(data_uri)} chars]"
        assert blocks[2]["image_url"]["url"] == "https://e.test/a.png"
        assert "AAAA" not in content


class TestMessagesJson:
    """messages_json renders a whole message list with images replaced."""

    def test_replaces_data_uris_and_keeps_input_untouched(self) -> None:
        data_uri = "data:image/jpeg;base64," + "B" * 300
        messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_uri}}]}
        ]
        rendered = attr.messages_json(messages)
        assert "BBBB" not in rendered
        assert f"[image: {len(data_uri)} chars]" in rendered
        assert messages[0]["content"][0]["image_url"]["url"] == data_uri


class TestOtherBuilders:
    """tools, invocation parameters, reasoning."""

    def test_tools_attributes(self) -> None:
        tool = {"type": "function", "function": {"name": "calc", "parameters": {}}}
        out = attr.tools_attributes([tool])
        key = f"{SpanAttributes.LLM_TOOLS}.0.{ToolAttributes.TOOL_JSON_SCHEMA}"
        assert json.loads(str(out[key])) == tool

    def test_invocation_parameters_drops_messages_and_tools(self) -> None:
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{}],
            "temperature": 0.7,
            "max_tokens": 12,
            "stream": False,
        }
        params = json.loads(attr.invocation_parameters(payload))
        assert params == {"model": "m", "temperature": 0.7, "max_tokens": 12, "stream": False}

    def test_reasoning_attributes(self) -> None:
        assert attr.reasoning_attributes("thinking", "reasoning_content") == {
            "golem.llm.reasoning": "thinking",
            "golem.llm.reasoning_key": "reasoning_content",
        }

    def test_reasoning_attributes_without_wire_key(self) -> None:
        assert attr.reasoning_attributes("thinking", None) == {"golem.llm.reasoning": "thinking"}
