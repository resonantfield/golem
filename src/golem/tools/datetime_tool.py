"""Built-in tool: current date and time."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult


class DatetimeArgs(BaseModel):
    """Arguments for the datetime tool.

    Args:
        timezone: IANA timezone name, e.g. ``"America/New_York"`` or ``"UTC"``.
    """

    timezone: str = "UTC"


class DatetimeTool(BaseTool[DatetimeArgs]):
    """Return the current date and time in the requested timezone.

    Accepts IANA timezone names. Returns an ISO 8601 formatted string.
    """

    @property
    def metadata(self) -> ToolMetadata:
        """Return tool metadata.

        Returns:
            ToolMetadata for the datetime tool.
        """
        return ToolMetadata(
            name="get_current_datetime",
            description=(
                "Get the current date and time in a specified timezone. "
                "Accepts IANA timezone names like 'America/New_York', "
                "'Europe/London', 'UTC'."
            ),
            args_schema=DatetimeArgs,
            tags=frozenset({"utility"}),
        )

    async def execute(self, args: DatetimeArgs, emitter: StatusEmitter) -> ToolResult:
        """Return the current datetime for the requested timezone.

        Args:
            args: Validated arguments containing the target timezone.
            emitter: Status emitter (unused by this tool).

        Returns:
            ToolResult with ISO 8601 datetime string, or a failure result
            if the timezone name is not recognised.
        """
        try:
            tz = ZoneInfo(args.timezone)
        except (ZoneInfoNotFoundError, KeyError):
            return ToolResult(
                success=False,
                data="",
                error=f"Unknown timezone: '{args.timezone}'. "
                "Use an IANA name such as 'America/New_York' or 'UTC'.",
            )

        now = datetime.now(tz)
        return ToolResult(success=True, data=now.isoformat())
