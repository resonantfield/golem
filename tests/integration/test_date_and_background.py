"""The date line and the planner background, checked on the payloads actually sent.

Each test drives real requests through the app over real LLM clients with the
backends mocked, so what is asserted is what a model server would receive.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.tracing.test_trace_tree import (
    SUP_URL,
    WRK_URL,
    _by_objective,
    _config,
    _open_app,
    _reply,
    _research_workers,
    _scripted,
    _sse,
    _subtask,
)

SEP = "\n\n---\n\n"
PROJECT_CONTEXT = "Project context from golem.md."
QUERY = "How is the zeppelin ministry doing?"
BACKGROUND = "The query is about Freedonia in December 2026."
FRAMED_BACKGROUND = (
    "Background from the research lead (it may repeat claims from the user that "
    f"nobody has checked): {BACKGROUND}\n\nObjective: "
)


def _recording(
    handler: Callable[[httpx.Request], httpx.Response], sent: list[list[dict[str, Any]]]
) -> Callable[[httpx.Request], httpx.Response]:
    """Wrap a scripted backend so every request's messages are recorded."""

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return handler(request)

    return record


@pytest.fixture
def date_lines(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the clock: every computation returns a new line and is recorded."""
    made: list[str] = []

    def next_line(timezone: str) -> str:
        made.append(f"Today's date is day {len(made) + 1} in {timezone}.")
        return made[-1]

    monkeypatch.setattr("golem.api.app.current_date_line", next_line)
    return made


async def test_research_run_sends_one_date_and_the_background_everywhere(
    tmp_path: Path, date_lines: list[str]
) -> None:
    context_file = tmp_path / "golem.md"
    context_file.write_text(PROJECT_CONTEXT)
    config = _config().model_copy(
        update={"project_context_file": context_file, "timezone": "America/New_York"}
    )
    supervisor = [
        json.dumps(
            {
                "kind": "plan",
                "plan": "investigate",
                "background": BACKGROUND,
                "subtasks": [_subtask("alpha"), _subtask("beta")],
            }
        ),
        # No background here: the round-two worker gets the first plan's.
        json.dumps({"kind": "continue", "plan": "dig deeper", "subtasks": [_subtask("gamma")]}),
        json.dumps({"kind": "done"}),
        "The report body cites its source [1].",
    ]
    to_supervisor: list[list[dict[str, Any]]] = []
    to_workers: list[list[dict[str, Any]]] = []
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_recording(_scripted([_sse(t) for t in supervisor]), to_supervisor)
            )
            respx.post(WRK_URL).mock(
                side_effect=_recording(_by_objective(_research_workers()), to_workers)
            )
            response = await app.chat("research", QUERY)
    assert response.status_code == 200

    # Computed once for the whole run, in the configured timezone.
    assert date_lines == ["Today's date is day 1 in America/New_York."]
    date = date_lines[0]

    # After the project context, before the role prompt.
    with_context = f"{PROJECT_CONTEXT}{SEP}{date}{SEP}"
    systems = [str(messages[0]["content"]) for messages in to_supervisor]
    assert len(systems) == 4
    for system, role in zip(
        systems,
        [
            "You are the supervisor of a research team.",  # decompose
            "You are the supervisor reviewing the findings",  # assess
            "You are the supervisor reviewing the findings",
            "You are the supervisor writing the final research report",  # synthesize
        ],
        strict=True,
    ):
        assert system.startswith(with_context + role)

    finalize_role = "You have finished researching the subtask"
    finalize = [m for m in to_workers if finalize_role in str(m[0]["content"])]
    loop = [m for m in to_workers if m not in finalize]
    assert len(finalize) == 2
    assert len(loop) == 5
    for messages in loop:
        system = str(messages[0]["content"])
        assert system.startswith(f"{with_context}You are a Golem research worker.")
    for messages in finalize:
        # golem.md still does not reach finalize; the date is the only addition.
        assert str(messages[0]["content"]).startswith(f"{date}{SEP}{finalize_role}")

    for messages in to_workers:
        assert str(messages[1]["content"]).startswith(FRAMED_BACKGROUND)
        # The user's question itself is never passed to a worker.
        assert QUERY not in json.dumps(messages)


async def test_quick_computes_the_date_per_request(tmp_path: Path, date_lines: list[str]) -> None:
    context_file = tmp_path / "golem.md"
    context_file.write_text(PROJECT_CONTEXT)
    config = _config().model_copy(update={"project_context_file": context_file})
    sent: list[list[dict[str, Any]]] = []
    async with _open_app(config) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_recording(_scripted([_reply("one"), _reply("two")]), sent)
            )
            # Two requests to the same compiled graph, a day apart.
            await app.chat("quick", "hello")
            await app.chat("quick", "hello again")

    assert date_lines == ["Today's date is day 1 in UTC.", "Today's date is day 2 in UTC."]
    for messages, date in zip(sent, date_lines, strict=True):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert str(messages[0]["content"]).startswith(
            f"{PROJECT_CONTEXT}{SEP}{date}{SEP}You are Golem, a helpful AI assistant."
        )
