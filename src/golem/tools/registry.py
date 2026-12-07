"""Tool registry with lifecycle hooks."""

import importlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from golem.exceptions import ConfigurationError, DuplicateToolError, ToolNotFoundError
from golem.llm.models import ToolSchema
from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult

logger = logging.getLogger(__name__)

# Type aliases keep `Any` out of individual function-signature annotations.
_AnyTool = BaseTool[Any]
PreExecuteHook = Callable[[str, dict[str, Any]], Awaitable[None]]
PostExecuteHook = Callable[[str, ToolResult, float], Awaitable[None]]


class ToolRegistry:
    """Central registry for tool discovery, access, and lifecycle hooks.

    Tools are keyed by their :attr:`~golem.tools.base.ToolMetadata.name`.
    Pre- and post-execution hooks allow cross-cutting observation (logging,
    metrics, auditing) without modifying individual tools. Hooks observe; they
    cannot gate. A pre-hook has no veto return and its exceptions are swallowed,
    and the post-hook is not ``finally``-guaranteed, so nothing a pre-hook
    acquires has a reliable release. Concurrency limiting lives on
    :class:`~golem.tools.external.ExternalTool` instead.
    """

    def __init__(self) -> None:
        self._tools: dict[str, _AnyTool] = {}
        self._pre_hooks: list[PreExecuteHook] = []
        self._post_hooks: list[PostExecuteHook] = []

    def register(self, tool: _AnyTool) -> None:
        """Register a tool. Raises :exc:`~golem.exceptions.DuplicateToolError` on collision.

        Args:
            tool: A :class:`~golem.tools.base.BaseTool` instance to register.

        Raises:
            DuplicateToolError: If a tool with the same name is already registered.
        """
        name = tool.metadata.name
        if name in self._tools:
            raise DuplicateToolError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool
        logger.debug("Registered tool", extra={"tool": name})

    def get(self, name: str) -> _AnyTool:
        """Return a registered tool by name.

        Args:
            name: The tool's registered name.

        Returns:
            The matching :class:`~golem.tools.base.BaseTool` instance.

        Raises:
            ToolNotFoundError: If no tool with this name is registered.
        """
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{name}' is not registered. Known tools: {list(self._tools.keys())}"
            )
        return self._tools[name]

    def list_tools(self, tags: set[str] | None = None) -> list[_AnyTool]:
        """List all registered tools, optionally filtered by tags.

        Args:
            tags: If provided, only tools carrying every one of these tags are returned.

        Returns:
            List of matching :class:`~golem.tools.base.BaseTool` instances.
        """
        tools = list(self._tools.values())
        if tags is None:
            return tools
        return [t for t in tools if tags.issubset(t.metadata.tags)]

    def list_metadata(self, tags: set[str] | None = None) -> list[ToolMetadata]:
        """List metadata for all registered tools.

        Args:
            tags: If provided, only tools carrying every one of these tags are returned.

        Returns:
            List of :class:`~golem.tools.base.ToolMetadata` instances.
        """
        return [t.metadata for t in self.list_tools(tags)]

    def to_schemas(self, tags: set[str] | None = None) -> list[ToolSchema]:
        """Convert registered tools to OpenAI function-calling schemas.

        The ``parameters`` field is derived from each tool's Pydantic args
        schema via :meth:`~pydantic.BaseModel.model_json_schema`.

        Args:
            tags: If provided, only matching tools are included.

        Returns:
            List of :class:`~golem.llm.models.ToolSchema` instances ready
            to pass to ``/chat/completions``.
        """
        schemas = []
        for tool in self.list_tools(tags):
            meta = tool.metadata
            params = meta.args_schema.model_json_schema()
            params.pop("title", None)
            schemas.append(
                ToolSchema(
                    function={
                        "name": meta.name,
                        "description": meta.description,
                        "parameters": params,
                    }
                )
            )
        return schemas

    def add_pre_hook(self, hook: PreExecuteHook) -> None:
        """Register a hook to run before every tool execution.

        Args:
            hook: Async callable ``(tool_name, raw_args) -> None``.
        """
        self._pre_hooks.append(hook)

    def add_post_hook(self, hook: PostExecuteHook) -> None:
        """Register a hook to run after every tool execution.

        Args:
            hook: Async callable ``(tool_name, result, duration_seconds) -> None``.
        """
        self._post_hooks.append(hook)

    async def invoke(
        self,
        tool_name: str,
        raw_args: dict[str, Any],  # noqa: ANN401
        emitter: StatusEmitter,
    ) -> ToolResult:
        """Look up a tool, run lifecycle hooks, execute, and return the result.

        Pre-hooks run before execution; post-hooks run after. Exceptions in
        hooks are caught and logged -- they never block tool execution.

        Args:
            tool_name: Name of the registered tool to invoke.
            raw_args: Unvalidated argument dict from the LLM.
            emitter: Status emitter passed through to the tool.

        Returns:
            The :class:`~golem.tools.base.ToolResult` from the tool.

        Raises:
            ToolNotFoundError: If ``tool_name`` is not registered.
        """
        tool = self.get(tool_name)

        for pre_hook in self._pre_hooks:
            try:
                await pre_hook(tool_name, raw_args)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pre-hook raised", extra={"tool": tool_name, "error": str(exc)})

        start = time.monotonic()
        result = await tool.run(raw_args, emitter)
        duration = time.monotonic() - start

        for post_hook in self._post_hooks:
            try:
                await post_hook(tool_name, result, duration)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Post-hook raised", extra={"tool": tool_name, "error": str(exc)})

        return result

    @classmethod
    def from_manifest(cls, tool_paths: list[str]) -> "ToolRegistry":
        """Load and register tools from dotted import paths.

        Each path must point to a :class:`~golem.tools.base.BaseTool` subclass.
        The class is instantiated with no arguments.

        Args:
            tool_paths: Dotted import paths, e.g.
                ``["golem.tools.datetime_tool.DatetimeTool"]``.

        Returns:
            A populated :class:`ToolRegistry`.

        Raises:
            ConfigurationError: If a path cannot be imported, the named
                attribute does not exist, or the class is not a BaseTool subclass.
        """
        registry = cls()
        for path in tool_paths:
            parts = path.rsplit(".", 1)
            if len(parts) != 2:  # noqa: PLR2004
                raise ConfigurationError(
                    f"Invalid tool path {path!r}: expected 'module.ClassName'."
                )
            module_path, class_name = parts

            try:
                module = importlib.import_module(module_path)
            except ImportError as exc:
                raise ConfigurationError(
                    f"Cannot import tool module '{module_path}': {exc}"
                ) from exc

            cls_obj = getattr(module, class_name, None)
            if cls_obj is None:
                raise ConfigurationError(
                    f"Class '{class_name}' not found in module '{module_path}'."
                )
            if not (isinstance(cls_obj, type) and issubclass(cls_obj, BaseTool)):
                raise ConfigurationError(f"'{path}' is not a BaseTool subclass.")

            registry.register(cls_obj())
            logger.debug("Loaded tool from manifest", extra={"path": path})

        return registry
