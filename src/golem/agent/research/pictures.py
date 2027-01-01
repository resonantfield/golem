"""The pictures a user attached, and the names a research run uses for them.

A picture is called ``attachment:1``, ``attachment:2`` and so on, in the order of
the conversation. The supervisor sees the name in front of the picture and can
write it into a subtask, and a worker opens the picture by it. A name never
changes within a run, also when an earlier picture is left out.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from golem.agent.research.models import SubtaskSpec
from golem.tools.provenance import ATTACHMENT_PREFIX

_NAME_RE = re.compile(rf"{re.escape(ATTACHMENT_PREFIX)}(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class AttachedPicture:
    """One picture of a run.

    Args:
        name: Its name, such as ``attachment:1``.
        part: The ``image_url`` part as the client sent it. Left out of ``repr``
            because it usually holds the picture itself.
        earlier: Whether it belongs to the previous question.
    """

    name: str
    part: dict[str, Any] = field(repr=False)
    earlier: bool = False

    @property
    def address(self) -> str:
        """The picture's ``data:`` or web address, or ``""`` when it has none."""
        image = self.part.get("image_url")
        address = image.get("url") if isinstance(image, dict) else image
        return address if isinstance(address, str) else ""

    @property
    def label(self) -> str:
        """The text that stands in front of the picture in a message."""
        return f"{self.name} (from the earlier question)" if self.earlier else self.name


def attachment_name(number: int) -> str:
    """Return the name of a run's picture, counted from 1."""
    return f"{ATTACHMENT_PREFIX}{number}"


def describe_names(names: Sequence[str]) -> str:
    """Return how a prompt refers to these pictures.

    Args:
        names: The names of the pictures passed on, in order.

    Returns:
        ``attachment:1 and so on``, or every name when a number is missing.
    """
    if list(names) == [attachment_name(n) for n in range(1, len(names) + 1)]:
        return f"{attachment_name(1)} and so on"
    return ", ".join(names)


def named_pictures(background: str, subtasks: Iterable[SubtaskSpec]) -> set[str]:
    """Return the names of attached pictures that a plan mentions.

    Args:
        background: The plan's background note.
        subtasks: The plan's subtasks.

    Returns:
        The names found in the background or in any field of a subtask.
    """
    texts = [background]
    for subtask in subtasks:
        texts += [value for value in subtask.model_dump().values() if isinstance(value, str)]
    return {
        attachment_name(int(match.group(1))) for text in texts for match in _NAME_RE.finditer(text)
    }
