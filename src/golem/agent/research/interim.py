"""The frame of the interim report, written and taken out again.

The interim report is streamed as answer text while the full report is still
being worked on, so a chat client stores it in front of the report. The fixed
frame lets :func:`strip_interim_report` remove it on the next turn.
"""

import re

from golem.agent.research.citations import strip_bare_citations

INTERIM_FIRST_LINE = (
    "> **Interim report.** Early findings, not yet compared with each other. "
    "The full report follows below."
)
INTERIM_END_LINE = "*End of the interim report. Golem is now writing the full report.*"

# The end line with the rule under it. The rule is optional because a client may
# trim the text it stores.
_INTERIM_END_RE = re.compile(rf"^{re.escape(INTERIM_END_LINE)}[ \t]*$(?:\s*^---[ \t]*$)?", re.M)


def clean_interim_text(text: str) -> str:
    """Return a model's interim report without ``[n]`` markers and end line.

    Args:
        text: The model's reply.

    Returns:
        The stripped text. No source list follows an interim report, so a marker
        would point at nothing, and a copy of the end line would end the frame
        early.
    """
    lines = strip_bare_citations(text).splitlines()
    return "\n".join(line for line in lines if line.strip() != INTERIM_END_LINE).strip()


def frame_interim_report(text: str) -> str:
    """Return ``text`` in the frame it is sent in."""
    return f"{INTERIM_FIRST_LINE}\n\n{text}\n\n{INTERIM_END_LINE}\n\n---\n\n"


def strip_interim_report(text: str) -> str | None:
    """Return what follows the interim report in a stored reply.

    Args:
        text: An assistant turn as the client stored it.

    Returns:
        The stripped text after the frame, ``""`` when the frame never ended, or
        ``None`` when ``text`` does not start with an interim report.
    """
    if not text.lstrip().startswith(INTERIM_FIRST_LINE):
        return None
    end = _INTERIM_END_RE.search(text)
    return text[end.end() :].strip() if end is not None else ""
