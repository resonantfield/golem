"""What a research run reads from the conversation the client resends.

Golem keeps no state between requests, so the research query, a clarifying
question the user has just answered, the previous exchange and the attached
pictures are all derived from the message history. Every step of a run reads the query through
:func:`research_query`, so they all see the same text.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.agent.research.pictures import AttachedPicture, attachment_name
from golem.agent.research.worker import _message_images, _message_text

# Ends every clarifying question. Written by code, shown to the user, and found
# again on the next turn, so changing it orphans questions already asked.
CLARIFY_MARKER = '*Reply with your answer, or say "go ahead" to let me choose.*'

# The query of a turn that holds only images.
IMAGE_ONLY_QUERY = "Explain what the attached image shows."


@dataclass(frozen=True)
class ResearchQuery:
    """The query of a research run.

    Args:
        text: The query as every model call sees it. After a clarifying
            question, the original question and the reply together.
        user_text: Only what the user wrote, for the links that count as the
            user's own. Golem's clarifying question is not part of it.
        clarified: Whether the user has just answered a clarifying question.
        images: The ``image_url`` parts of the turns the query is made of.
    """

    text: str
    user_text: str
    clarified: bool = False
    images: tuple[dict[str, Any], ...] = ()


def clarifying_reply(question: str) -> str:
    """Return the reply that asks the user ``question``, ending with the marker."""
    return f"{question.strip()}\n\n{CLARIFY_MARKER}"


def _turn_text(message: BaseMessage) -> str:
    """Return what a user turn asks, also when it holds only images."""
    text = _message_text(message)
    return IMAGE_ONLY_QUERY if not text.strip() and _message_images(message) else text


def _split_at_query(
    messages: Sequence[BaseMessage],
) -> tuple[ResearchQuery, Sequence[BaseMessage]]:
    """Return the latest query and the messages that came before it.

    Args:
        messages: The conversation, or the part of it to read.

    Returns:
        The query, and the messages before the question that opened it. After a
        clarifying question that is the original question, not the reply.
    """
    humans = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if not humans:
        text = _message_text(messages[-1]) if messages else ""
        return ResearchQuery(text=text, user_text=text), []
    latest = humans[-1]
    asked = next(
        (i for i in range(latest - 1, -1, -1) if isinstance(messages[i], AIMessage)), None
    )
    if asked is not None:
        question = _message_text(messages[asked]).rstrip()
        original = next((i for i in reversed(humans) if i < asked), None)
        if question.endswith(CLARIFY_MARKER) and original is not None:
            first, reply = _turn_text(messages[original]), _message_text(messages[latest])
            images = _message_images(messages[original]) + _message_images(messages[latest])
            question = question.removesuffix(CLARIFY_MARKER).strip()
            query = ResearchQuery(
                text=f"{first}\n\nGolem asked: {question}\nThe user replied: {reply}",
                user_text=f"{first}\n\n{reply}",
                clarified=True,
                images=tuple(images),
            )
            return query, messages[:original]
    text = _turn_text(messages[latest])
    images = _message_images(messages[latest])
    return ResearchQuery(text=text, user_text=text, images=tuple(images)), messages[:latest]


def research_query(messages: Sequence[BaseMessage]) -> ResearchQuery:
    """Return the query a research run works on.

    Args:
        messages: The run's messages (the conversation history).

    Returns:
        The latest user turn. When the assistant turn before it is a clarifying
        question, the original question and the reply together. The images of
        those turns come with it, and a turn that holds only images asks what
        they show. Without a user turn, the last message's text, or ``""``.
    """
    query, _earlier = _split_at_query(messages)
    return query


def previous_exchange(messages: Sequence[BaseMessage]) -> tuple[str, str] | None:
    """Return the question and answer that came before the research query.

    The answer is the latest assistant turn before the query, and the question
    is the user turn before that. A run that never answered left no assistant
    turn, so the exchange before it is found instead. A clarifying question is
    not an answer: the exchange before the original question is used, and an
    earlier question that was itself clarified is returned with its reply.

    Args:
        messages: The conversation history.

    Returns:
        The question and the answer, or ``None`` when there is no such pair or
        one of the two has no text.
    """
    previous = _previous(messages)
    return None if previous is None else (previous[0].text, previous[1])


def run_pictures(messages: Sequence[BaseMessage]) -> list[AttachedPicture]:
    """Return the pictures of a research run, each with its name.

    Args:
        messages: The run's messages (the conversation history).

    Returns:
        The pictures of the previous question, when there is one, followed by
        those of the research query. A clarified question has those of both its
        turns. A continuation keeps only its own turn in the messages, so it has
        no earlier ones.
    """
    previous = _previous(messages)
    earlier = previous[0].images if previous is not None else ()
    parts = [*earlier, *research_query(messages).images]
    return [
        AttachedPicture(name=attachment_name(n), part=part, earlier=n <= len(earlier))
        for n, part in enumerate(parts, start=1)
    ]


def _previous(messages: Sequence[BaseMessage]) -> tuple[ResearchQuery, str] | None:
    """Return the previous question with its images, and its answer.

    See :func:`previous_exchange` for which question and answer that is.
    """
    _query, earlier = _split_at_query(messages)
    turns = [m for m in earlier if isinstance(m, HumanMessage | AIMessage)]
    while turns and not isinstance(turns[-1], AIMessage):
        turns.pop()
    if not turns:
        return None
    answer = _message_text(turns.pop())
    while turns and not isinstance(turns[-1], HumanMessage):
        turns.pop()
    if not turns:
        return None
    asked, _before = _split_at_query(turns)
    if not asked.text.strip() or not answer.strip():
        return None
    return asked, answer
