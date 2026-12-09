"""Test-only tools loaded through the tools manifest by the tracing end-to-end tests."""

from pydantic import BaseModel

from golem.agent.research.models import Source
from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult

SOURCE_URL = "https://example.test/article"


class _NoArgs(BaseModel):
    pass


class FakeFetchTool(BaseTool[_NoArgs]):
    """A ``fetch_webpage`` stand-in that returns content and one citable source."""

    @property
    def metadata(self) -> ToolMetadata:
        """Tool metadata: named and tagged like the real fetch tool."""
        return ToolMetadata(
            name="fetch_webpage",
            description="fake fetch",
            args_schema=_NoArgs,
            tags=frozenset({"research"}),
        )

    async def execute(self, args: _NoArgs, emitter: StatusEmitter) -> ToolResult:
        """Return fixed page content and one source."""
        return ToolResult(
            success=True,
            data="page content",
            sources=[Source(url=SOURCE_URL, title="Article")],
        )
