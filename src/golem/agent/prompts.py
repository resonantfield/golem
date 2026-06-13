"""System prompt assembly for agent topologies."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_SEPARATOR = "\n\n---\n\n"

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


def assemble_system_prompt(
    topology_prompt: str,
    project_context: str | None = None,
) -> str:
    """Build the full system prompt from components.

    Order:
    1. Project context (from golem.md), if present
    2. Topology-specific system prompt

    Sections are joined with a ``\\n\\n---\\n\\n`` separator so the LLM
    can clearly distinguish project instructions from role instructions.

    Args:
        topology_prompt: The role/topology-specific instructions.
        project_context: Optional project-level context (contents of golem.md).

    Returns:
        A single string suitable for a ``SystemMessage``.
    """
    if project_context is None:
        return topology_prompt
    return f"{project_context}{_SEPARATOR}{topology_prompt}"
