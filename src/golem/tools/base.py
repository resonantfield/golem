"""Base classes for the Golem tool system."""

from abc import ABC, abstractmethod
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from golem.agent.research.models import Source
from golem.status import StatusEmitter

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolError(Exception):
    """A tool-level failure carrying a clean, agent-facing message.

    Raised from :meth:`ExternalTool._execute` to yield a ``ToolResult(success=False)``
    whose error is exactly ``message``: a typed failure the agent can reason about,
    distinct from a soft success message and without the generic wrapper
    :meth:`BaseTool.run` puts on unexpected exceptions. Only
    :meth:`ExternalTool.execute` translates it; raised from a plain
    :meth:`BaseTool.execute`, it gets that generic wrapper like any other
    exception.

    Args:
        message: The agent-facing error text.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ToolImage(BaseModel):
    """A picture a tool hands to the model.

    Args:
        url: The address the model asked for.
        data_uri: The picture as sent to the model, as a ``data:`` URI. Left out
            of ``repr`` so it cannot reach a log line by accident.
        width: Width of the picture as sent, in pixels.
        height: Height of the picture as sent, in pixels.
        region: The edges of the part that is shown, as the model reads them, or
            ``None`` for the whole picture.
    """

    model_config = ConfigDict(frozen=True)

    url: str
    data_uri: str = Field(repr=False)
    width: int
    height: int
    region: str | None = None


class ToolResult(BaseModel):
    """Standardized tool output returned by every tool.

    Args:
        success: Whether the tool executed successfully.
        data: String-serialised result. Always a string so the agent state
            can handle all tool outputs uniformly.
        error: Human-readable error message when ``success`` is False.
        sources: Citable pages the tool read while producing this result.
            Empty for tools that read no URLs (the common case); ``fetch_webpage``
            populates it so ``execute_tools`` can accumulate it into agent state.
        images: Pictures for the model to look at, which ``execute_tools`` puts
            in a message after the turn's tool results. Empty for every tool
            but ``view_image``.
    """

    success: bool
    data: str
    error: str | None = None
    sources: list[Source] = Field(default_factory=list)
    images: list[ToolImage] = Field(default_factory=list)


class ToolMetadata(BaseModel):
    """Discoverable tool information used for registration and schema generation.

    Args:
        name: Unique tool name used in LLM function calls.
        description: Human/LLM-readable description of what the tool does.
        args_schema: Pydantic model class defining the tool's argument schema.
        tags: Optional tags for filtering tools by category.
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    tags: frozenset[str] = frozenset()


class BaseTool[ArgsT: BaseModel](ABC):
    """Abstract base for all Golem tools.

    Subclass and implement :attr:`metadata` and :meth:`execute`.
    Never override :meth:`run` -- it is the harness entry point and handles
    argument validation and exception wrapping on your behalf.

    Example::

        class MyTool(BaseTool[MyArgs]):
            @property
            def metadata(self) -> ToolMetadata:
                return ToolMetadata(name="my_tool", ...)

            async def execute(self, args: MyArgs, emitter: StatusEmitter) -> ToolResult:
                ...
    """

    @property
    @abstractmethod
    def metadata(self) -> ToolMetadata:
        """Return this tool's metadata.

        Returns:
            A :class:`ToolMetadata` instance describing this tool.
        """

    @abstractmethod
    async def execute(self, args: ArgsT, emitter: StatusEmitter) -> ToolResult:
        """Execute the tool with validated arguments.

        This method may raise exceptions freely; :meth:`run` catches them.

        Args:
            args: Validated arguments, already parsed by Pydantic.
            emitter: Status emitter for reporting progress.

        Returns:
            A :class:`ToolResult` with the outcome.
        """

    async def run(self, raw_args: dict[str, Any], emitter: StatusEmitter) -> ToolResult:  # noqa: ANN401
        """Validate args and execute. Called by the harness, not by tool authors.

        Handles argument validation via Pydantic and wraps any exception from
        :meth:`execute` into a failed :class:`ToolResult`. Never raises.

        Args:
            raw_args: Unvalidated argument dict from the LLM tool call.
            emitter: Status emitter passed through to :meth:`execute`.

        Returns:
            A :class:`ToolResult`; ``success=False`` on validation or runtime errors.
        """
        try:
            validated = cast(ArgsT, self.metadata.args_schema.model_validate(raw_args))
        except ValidationError as exc:
            return ToolResult(
                success=False,
                data="",
                error=f"Invalid arguments: {exc}",
            )
        try:
            return await self.execute(validated, emitter)
        except Exception as exc:  # noqa: BLE001 -- intentional; tools must never crash the agent loop
            return ToolResult(
                success=False,
                data="",
                error=f"Tool execution failed: {type(exc).__name__}: {exc}",
            )
