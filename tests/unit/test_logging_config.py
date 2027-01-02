"""Tests for structured logging configuration.

The critical acceptance check: a log record emitted from a module that uses
stdlib ``logging.getLogger`` (like ``golem.llm.client``) must carry the
correlation ID bound via ``structlog.contextvars``. That only works if
``merge_contextvars`` is in the ProcessorFormatter ``foreign_pre_chain``,
not merely in the structlog ``configure(processors=...)`` list.
"""

import io
import json
import logging
import sys
from collections.abc import Iterator

import httpx
import pytest
import structlog

from golem.logging_config import configure_logging


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Save and restore global logging and structlog state around a test."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    try:
        yield
    finally:
        structlog.contextvars.clear_contextvars()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        structlog.reset_defaults()


def test_stdlib_log_record_carries_bound_correlation_id(
    restore_logging: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stdlib log emitted while an ID is bound includes that correlation_id."""
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)

    # Production mode (non-DEBUG) renders JSON, making the field easy to assert.
    configure_logging("INFO")
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(correlation_id="corr-abc-123")

    # Emulate a log line from the LLM client module during a request.
    logging.getLogger("golem.llm.client").info("chat request")

    output = buffer.getvalue()
    assert "corr-abc-123" in output
    assert "chat request" in output


def test_unbound_log_record_has_no_correlation_id(
    restore_logging: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing bound, a log record carries no correlation_id field."""
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)

    configure_logging("INFO")
    structlog.contextvars.clear_contextvars()

    logging.getLogger("golem.llm.client").info("no context here")

    output = buffer.getvalue()
    assert "no context here" in output
    assert "correlation_id" not in output


def test_trafilatura_noise_is_silenced_and_page_content_never_leaks(
    restore_logging: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trafilatura silencing: the extraction loggers are pinned to ERROR, so a
    WARNING-level line (which leaks fetched page content, e.g. 'missing link
    attribute: <text>') is dropped and never reaches golem's log output."""
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)

    # DEBUG for golem's own loggers: the trafilatura pin must be independent.
    configure_logging("DEBUG")

    assert logging.getLogger("trafilatura").getEffectiveLevel() == logging.ERROR
    logging.getLogger("trafilatura").warning("missing link attribute: SECRET_PAGE_CONTENT")

    output = buffer.getvalue()
    assert "SECRET_PAGE_CONTENT" not in output  # page content never leaks via this path


def _emit(level: str, log_format: str) -> str:
    """Configure logging and emit one INFO line, returning the rendered output."""
    buffer = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "stdout", buffer)
        configure_logging(level, log_format=log_format)
        logging.getLogger("golem.llm.client").info("render probe")
    return buffer.getvalue()


def _is_json(output: str) -> bool:
    """JSON output carries the quoted ``event`` key; the console renderer does not."""
    return '"event"' in output


def test_log_format_json_stays_json_even_at_debug(restore_logging: None) -> None:
    assert _is_json(_emit("DEBUG", "json"))


def test_log_format_console_is_human_readable_even_at_info(restore_logging: None) -> None:
    output = _emit("INFO", "console")
    assert not _is_json(output)
    assert "render probe" in output


def test_log_format_auto_tracks_level(restore_logging: None) -> None:
    # auto: JSON at INFO, console at DEBUG (the legacy coupling, preserved).
    assert _is_json(_emit("INFO", "auto"))
    assert not _is_json(_emit("DEBUG", "auto"))


def test_third_party_level_is_applied_independently(restore_logging: None) -> None:
    # Golem at INFO, but the httpcore firehose explicitly opted into at DEBUG.
    configure_logging("INFO", third_party_level="DEBUG")
    for name in ("httpx", "httpcore", "uvicorn.access"):
        assert logging.getLogger(name).level == logging.DEBUG


def test_third_party_level_defaults_to_warning(restore_logging: None) -> None:
    # Even at DEBUG verbosity, third-party loggers stay quiet unless asked.
    configure_logging("DEBUG")
    for name in ("httpx", "httpcore", "uvicorn.access"):
        assert logging.getLogger(name).level == logging.WARNING


def test_json_mode_renders_exception_traceback_as_text(
    restore_logging: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In JSON mode a logged exception carries its formatted traceback.

    Without an exception formatter in the JSON chain, the stdlib ``exc_info``
    tuple reaches ``JSONRenderer`` raw and serializes as
    ``"<traceback object at 0x...>"``, losing the traceback entirely.
    """
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)
    configure_logging("INFO", log_format="json")

    try:
        raise ValueError("boom-detail")
    except ValueError as exc:
        logging.getLogger("golem.agent.research.worker").warning("call failed", exc_info=exc)

    output = buffer.getvalue()
    assert "<traceback object" not in output
    record = json.loads(output.strip().splitlines()[-1])
    assert "Traceback (most recent call last)" in record["exception"]
    assert "ValueError: boom-detail" in record["exception"]


async def test_httpx_request_line_redacts_query_string(
    restore_logging: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """httpx's INFO request line never carries the URL query string.

    fetch_webpage and the Browserless health probe send the token as a query
    parameter, and web_search sends the user's query as ``q=``; httpx logs the
    full request URL at INFO, so ``log_third_party_level: INFO`` would write both
    to the logs. The line itself, with scheme, host, and path, must survive.
    """
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)
    configure_logging("INFO", log_format="json", third_party_level="INFO")

    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as client:
        await client.post("http://browserless:3000/content?launch=x&token=SECRET-TOKEN")
        await client.get("http://searxng:8080/search", params={"q": "private question"})

    output = buffer.getvalue()
    assert "SECRET-TOKEN" not in output
    assert "private" not in output
    assert "HTTP Request: POST http://browserless:3000/content?" in output
    assert "HTTP Request: GET http://searxng:8080/search?" in output


def test_pillow_does_not_log_picture_metadata(restore_logging: None) -> None:
    """At DEBUG, Pillow logs every EXIF tag with its value, a photo's location included."""
    configure_logging("DEBUG")
    assert logging.getLogger("PIL.TiffImagePlugin").getEffectiveLevel() == logging.ERROR
