"""Tests for golem.tools.registry.ToolRegistry."""

import pytest
from pydantic import BaseModel

from golem.exceptions import ConfigurationError, DuplicateToolError, ToolNotFoundError
from golem.llm.models import ToolSchema
from golem.status import CollectingStatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult
from golem.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _SimpleArgs(BaseModel):
    x: int = 0


def _make_tool(name: str, tags: frozenset[str] = frozenset()) -> BaseTool[_SimpleArgs]:
    class _T(BaseTool[_SimpleArgs]):
        @property
        def metadata(self) -> ToolMetadata:
            return ToolMetadata(
                name=name, description=f"Tool {name}", args_schema=_SimpleArgs, tags=tags
            )

        async def execute(self, args: _SimpleArgs, emitter: CollectingStatusEmitter) -> ToolResult:  # type: ignore[override]
            return ToolResult(success=True, data=str(args.x))

    return _T()


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture
def emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


# ---------------------------------------------------------------------------
# register / get
# ---------------------------------------------------------------------------


def test_register_and_get(registry: ToolRegistry) -> None:
    tool = _make_tool("alpha")
    registry.register(tool)
    assert registry.get("alpha") is tool


def test_register_duplicate_raises(registry: ToolRegistry) -> None:
    registry.register(_make_tool("dup"))
    with pytest.raises(DuplicateToolError):
        registry.register(_make_tool("dup"))


def test_get_unknown_raises(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError):
        registry.get("nope")


def test_get_error_message_includes_name(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError, match="nope"):
        registry.get("nope")


# ---------------------------------------------------------------------------
# list_tools / list_metadata
# ---------------------------------------------------------------------------


def test_list_tools_returns_all(registry: ToolRegistry) -> None:
    registry.register(_make_tool("a"))
    registry.register(_make_tool("b"))
    assert len(registry.list_tools()) == 2


def test_list_tools_filtered_by_tag(registry: ToolRegistry) -> None:
    registry.register(_make_tool("tagged", tags=frozenset({"utility"})))
    registry.register(_make_tool("plain"))
    tagged = registry.list_tools(tags={"utility"})
    assert len(tagged) == 1
    assert tagged[0].metadata.name == "tagged"


def test_list_tools_tag_filter_no_match(registry: ToolRegistry) -> None:
    registry.register(_make_tool("plain"))
    assert registry.list_tools(tags={"missing"}) == []


def test_list_metadata_returns_metadata_objects(registry: ToolRegistry) -> None:
    registry.register(_make_tool("t"))
    metas = registry.list_metadata()
    assert len(metas) == 1
    assert metas[0].name == "t"


# ---------------------------------------------------------------------------
# to_schemas
# ---------------------------------------------------------------------------


def test_to_schemas_returns_tool_schema_objects(registry: ToolRegistry) -> None:
    registry.register(_make_tool("calc"))
    schemas = registry.to_schemas()
    assert len(schemas) == 1
    assert isinstance(schemas[0], ToolSchema)


def test_to_schemas_correct_name_and_description(registry: ToolRegistry) -> None:
    registry.register(_make_tool("mytool"))
    schema = registry.to_schemas()[0]
    assert schema.function["name"] == "mytool"
    assert schema.function["description"] == "Tool mytool"


def test_to_schemas_parameters_is_json_schema(registry: ToolRegistry) -> None:
    registry.register(_make_tool("t"))
    params = registry.to_schemas()[0].function["parameters"]
    assert params["type"] == "object"
    assert "x" in params["properties"]


def test_to_schemas_no_title_at_top_level(registry: ToolRegistry) -> None:
    registry.register(_make_tool("t"))
    params = registry.to_schemas()[0].function["parameters"]
    assert "title" not in params


def test_to_schemas_filtered_by_tag(registry: ToolRegistry) -> None:
    registry.register(_make_tool("tagged", tags=frozenset({"math"})))
    registry.register(_make_tool("other"))
    schemas = registry.to_schemas(tags={"math"})
    assert len(schemas) == 1
    assert schemas[0].function["name"] == "tagged"


# ---------------------------------------------------------------------------
# invoke + hooks
# ---------------------------------------------------------------------------


async def test_invoke_returns_tool_result(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    registry.register(_make_tool("t"))
    result = await registry.invoke("t", {"x": 7}, emitter)
    assert result.success is True
    assert result.data == "7"


async def test_invoke_unknown_raises_tool_not_found(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    with pytest.raises(ToolNotFoundError):
        await registry.invoke("ghost", {}, emitter)


async def test_pre_hook_is_called(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    registry.register(_make_tool("t"))
    calls: list[tuple[str, dict[str, int]]] = []

    async def pre(name: str, args: dict[str, int]) -> None:
        calls.append((name, args))

    registry.add_pre_hook(pre)  # type: ignore[arg-type]
    await registry.invoke("t", {"x": 1}, emitter)
    assert calls == [("t", {"x": 1})]


async def test_post_hook_is_called(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    registry.register(_make_tool("t"))
    received: list[tuple[str, bool, float]] = []

    async def post(name: str, result: ToolResult, duration: float) -> None:
        received.append((name, result.success, duration))

    registry.add_post_hook(post)
    await registry.invoke("t", {"x": 0}, emitter)
    assert len(received) == 1
    name, success, duration = received[0]
    assert name == "t"
    assert success is True
    assert duration >= 0.0


async def test_pre_hook_exception_does_not_block_execution(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    registry.register(_make_tool("t"))

    async def bad_pre(name: str, args: dict[str, int]) -> None:
        raise RuntimeError("hook exploded")

    registry.add_pre_hook(bad_pre)  # type: ignore[arg-type]
    result = await registry.invoke("t", {"x": 5}, emitter)
    assert result.success is True  # hook failure must not block the tool


async def test_post_hook_exception_does_not_affect_result(
    registry: ToolRegistry, emitter: CollectingStatusEmitter
) -> None:
    registry.register(_make_tool("t"))

    async def bad_post(name: str, result: ToolResult, duration: float) -> None:
        raise RuntimeError("post hook exploded")

    registry.add_post_hook(bad_post)
    result = await registry.invoke("t", {}, emitter)
    assert isinstance(result, ToolResult)


# ---------------------------------------------------------------------------
# from_manifest
# ---------------------------------------------------------------------------


def test_from_manifest_loads_tools() -> None:
    registry = ToolRegistry.from_manifest(
        [
            "golem.tools.datetime_tool.DatetimeTool",
            "golem.tools.calculator.CalculatorTool",
        ]
    )
    assert registry.get("get_current_datetime") is not None
    assert registry.get("calculator") is not None


def test_from_manifest_bad_module_raises_config_error() -> None:
    with pytest.raises(ConfigurationError, match="import"):
        ToolRegistry.from_manifest(["golem.tools.nonexistent.SomeTool"])


def test_from_manifest_bad_class_raises_config_error() -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        ToolRegistry.from_manifest(["golem.tools.datetime_tool.NoSuchClass"])


def test_from_manifest_non_tool_class_raises_config_error() -> None:
    with pytest.raises(ConfigurationError, match="BaseTool"):
        ToolRegistry.from_manifest(["golem.tools.base.ToolResult"])


def test_from_manifest_invalid_path_format_raises_config_error() -> None:
    with pytest.raises(ConfigurationError):
        ToolRegistry.from_manifest(["NoDotInHere"])
