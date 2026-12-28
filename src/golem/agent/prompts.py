"""System prompt assembly for agent topologies."""

import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

from golem.agent.research.models import DraftState

logger = logging.getLogger(__name__)

_SEPARATOR = "\n\n---\n\n"

# Lead-in for system instructions supplied by the chat client (e.g. an Open
# WebUI system prompt or Memory block). Golem's own prompt carries the tool-use
# contract and golem.md, so it stays first and wins on conflict; the client text
# is appended beneath this header rather than sent as a second system message,
# which Qwen's chat template rejects ("System message must be at the beginning").
CLIENT_INSTRUCTIONS_HEADER: Final[str] = (
    "Additional instructions from the chat client follow. Apply them where they "
    "do not conflict with the instructions above; where they conflict, the "
    "instructions above take precedence."
)

# The research worker's finalize system instruction: the toolless consolidation
# call that turns the worker's research transcript into a WorkerResult. {schema}
# is the WorkerResult JSON schema dump and {draft_guidance} the
# FINALIZE_DRAFT_GUIDANCE paragraph for the loop's DraftState, both filled in at
# call time. Finalize preserves; it does not abstract: the loop's terminal
# write-up (when there is one) is its primary input, and the wording here is
# contract-tested, so edit deliberately. The thinking-off salvage retry reuses
# the same variant; disabling thinking is a request kwarg, not a prompt change.
FINALIZE_SYSTEM_PROMPT = (
    "You have finished researching the subtask shown in the transcript below. "
    "Write the finding now as a single JSON object and nothing else: no tool "
    "calls, no prose outside the object. It must match this schema:\n\n"
    "{schema}\n\n"
    "{draft_guidance}\n\n"
    "content is prose: one continuous paragraph in a single JSON string, with "
    "no markdown headings, lists, tables, or line breaks. Keep every [S#] marker "
    "with the claim it follows. List genuinely "
    "uncovered aspects in uncovered; use an empty list if none. Do not invent "
    "content or gaps."
)

# The draft paragraph of the finalize prompt, selected in code from the state
# of the loop's terminal turn (DraftState), never by the model. Each variant
# keeps the model inside the transcript: a draft is restructured, a truncated
# draft is completed from the pages read, and with no draft the finding is
# written from the pages alone.
FINALIZE_DRAFT_GUIDANCE: Final[Mapping[DraftState, str]] = {
    DraftState.COMPLETE: (
        "Your final message in the transcript is your draft. Treat it as the "
        "primary source for content, and the fetched pages as the record behind "
        "it. Restructure it into the schema and keep every claim tied to the "
        "pages in the transcript. Preserve every concrete fact, figure, date, "
        "named index or series, and source attribution that the draft and the "
        "pages established. Do not generalize, shorten, or summarize specifics "
        "away."
    ),
    DraftState.TRUNCATED: (
        "Your final message in the transcript is your draft, but it was cut off "
        "at the length limit. Keep what it says and complete it using only the "
        "pages in the transcript. Preserve every concrete fact, figure, date, "
        "named index or series, and source attribution that the draft and the "
        "pages established. Do not generalize, shorten, or summarize specifics "
        "away."
    ),
    DraftState.ABSENT: (
        "There is no draft: the transcript ends without a final message from "
        "you. Write the findings from the search results and pages in the "
        "transcript only, preserving every concrete fact, figure, date, and "
        "source attribution those pages established. Do not use knowledge that "
        "is not in the transcript."
    ),
}
"""Finalize draft guidance by :class:`DraftState`, filled into ``{draft_guidance}``."""

# English names spelled out here: strftime and the calendar module follow the
# process locale, and the prompts must not change with the container's.
_WEEKDAYS: Final = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS: Final = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

# Per-process golem.md cache keyed by path: (mtime_ns, text). Distinct paths do
# not collide, so this stays correct across topologies that share a process.
_golem_md_cache: dict[Path, tuple[int, str]] = {}


def resolve_golem_md(path: Path | None) -> str:
    """Return the golem.md content for a run, re-reading only when it changed.

    Stats the file's modification time and returns the cached text when the
    mtime is unchanged since the last read, re-reading and re-caching otherwise.
    This is the hot-reload mechanism for the research topology: each run resolves
    the current golem.md without a watcher thread, so edits take effect on the
    next run. An absent or unset path yields an empty string (no extra context).

    Args:
        path: The configured golem.md path, or ``None`` when unset.

    Returns:
        The current golem.md text, or ``""`` when the file is unset or absent.
    """
    if path is None or not path.exists():
        return ""
    mtime_ns = path.stat().st_mtime_ns
    cached = _golem_md_cache.get(path)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    text = path.read_text()
    _golem_md_cache[path] = (mtime_ns, text)
    logger.debug("Loaded golem.md", extra={"path": str(path), "chars": len(text)})
    return text


def current_date_line(timezone: str, *, now: datetime | None = None) -> str:
    """Return the line that tells a model today's date.

    Date only, no clock time, so every request on one day gets the same text
    and the backends' prefix caches still match. The API layer calls this once
    per request and carries the line in graph state, so a run that crosses
    midnight keeps one date throughout.

    Args:
        timezone: The IANA name of the timezone whose date to state. It is
            checked when the configuration loads.
        now: The instant to state the date of (timezone-aware), or ``None`` for
            the current time.

    Returns:
        For example ``"Today's date is Thursday, 24 December 2026."``.
    """
    today = (now or datetime.now(UTC)).astimezone(ZoneInfo(timezone))
    weekday = _WEEKDAYS[today.weekday()]
    month = _MONTHS[today.month - 1]
    return f"Today's date is {weekday}, {today.day} {month} {today.year}."


def assemble_system_prompt(
    topology_prompt: str,
    project_context: str | None = None,
    date_line: str = "",
) -> str:
    """Build the full system prompt from components.

    Order:
    1. Project context (from golem.md), if present
    2. Today's date, if given
    3. Topology-specific system prompt

    Sections are joined with a ``\\n\\n---\\n\\n`` separator so the LLM
    can clearly distinguish project instructions from role instructions.

    Args:
        topology_prompt: The role/topology-specific instructions.
        project_context: Optional project-level context (contents of golem.md).
        date_line: The request's date line (see :func:`current_date_line`), or
            ``""`` for none.

    Returns:
        A single string suitable for a ``SystemMessage``.
    """
    sections = [] if project_context is None else [project_context]
    if date_line:
        sections.append(date_line)
    return _SEPARATOR.join([*sections, topology_prompt])


def merge_client_instructions(system_prompt: str, client_instructions: list[str]) -> str:
    """Append chat-client system instructions beneath Golem's system prompt.

    Golem's prompt stays first and authoritative. Client instructions follow
    :data:`CLIENT_INSTRUCTIONS_HEADER`, in the order given, separated by the
    standard section separator. Blank entries are dropped.

    Args:
        system_prompt: Golem's assembled system prompt.
        client_instructions: System-message texts supplied by the chat client.

    Returns:
        ``system_prompt`` unchanged when there is no non-blank client
        instruction, otherwise the merged prompt.
    """
    kept = [text.strip() for text in client_instructions if text.strip()]
    if not kept:
        return system_prompt
    client_section = "\n\n".join(kept)
    return f"{system_prompt}{_SEPARATOR}{CLIENT_INSTRUCTIONS_HEADER}\n\n{client_section}"
