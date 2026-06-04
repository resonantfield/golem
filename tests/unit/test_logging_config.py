"""Tests for structured logging configuration.

The critical acceptance check: a log record emitted from a module that uses
stdlib ``logging.getLogger`` (like ``golem.llm.client``) must carry the
correlation ID bound via ``structlog.contextvars``. That only works if
``merge_contextvars`` is in the ProcessorFormatter ``foreign_pre_chain``,
not merely in the structlog ``configure(processors=...)`` list.
"""

import io
import logging
import sys
from collections.abc import Iterator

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
