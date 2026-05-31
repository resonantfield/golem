"""System prompt assembly for agent topologies."""

import logging

logger = logging.getLogger(__name__)

_SEPARATOR = "\n\n---\n\n"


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
