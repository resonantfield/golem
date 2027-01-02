"""Structured logging configuration for Golem.

Configures structlog with JSON output for production and human-readable
console output for development. Standard library loggers that propagate to the
root (httpx, langgraph) are routed through structlog. uvicorn's own loggers are
routed too only under ``python -m golem``, which starts uvicorn with
``log_config=None``; under the uvicorn CLI (the container CMD and ``make serve``)
uvicorn keeps its own handlers and its lines bypass structlog.

Call ``configure_logging`` once at process startup before any loggers are used.
"""

import logging
import sys

import httpx
import structlog

# Replaces a logged URL's query string. The query is dropped whole rather than
# per-parameter: the Browserless token (fetch_webpage and its health probe) and the
# user's search text (web_search's ``q``) both travel as query parameters.
_REDACTED_QUERY = "?<redacted>"


class _RedactUrlQueryFilter(logging.Filter):
    """Strip the query string from every ``httpx.URL`` passed as a log argument.

    httpx logs each request at INFO as ``HTTP Request: <method> <url> ...`` with
    the ``httpx.URL`` object as a ``%s`` argument, so the full query string,
    secrets included, would otherwise reach the log whenever
    ``log_third_party_level`` is ``INFO`` or ``DEBUG``. Attached to the root
    handler, so it covers every logger that propagates there, not only httpx.
    Plain-string arguments are left alone.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite any ``httpx.URL`` argument with a query, then let the record through.

        Args:
            record: The log record about to be emitted.

        Returns:
            Always ``True``; the filter redacts, it never drops a record.
        """
        if isinstance(record.args, tuple) and any(
            isinstance(arg, httpx.URL) and arg.query for arg in record.args
        ):
            record.args = tuple(
                f"{arg.copy_with(query=None)}{_REDACTED_QUERY}"
                if isinstance(arg, httpx.URL) and arg.query
                else arg
                for arg in record.args
            )
        return True


def configure_logging(
    log_level: str = "INFO",
    *,
    log_format: str = "auto",
    third_party_level: str = "WARNING",
) -> None:
    """Configure structlog and stdlib logging for the process.

    Verbosity, output format, and third-party noise are three independent knobs:

    - ``log_level`` sets the root logger's level, so it governs Golem's own loggers
      and every library logger without a level of its own.
    - ``log_format`` picks the renderer: ``"json"`` for structured one-object-per-line
      output, ``"console"`` for colourised human-readable output, or ``"auto"`` to
      pick console when ``log_level`` is ``DEBUG`` and JSON otherwise. In JSON
      output a logged exception's traceback is rendered as text under the
      ``exception`` key.
    - ``third_party_level`` sets the level for the chatty HTTP/server loggers
      (``httpx``, ``httpcore``, ``uvicorn.access``) independently of ``log_level``.
      ``"WARNING"`` keeps them quiet, ``"INFO"`` surfaces httpx request lines (with
      the URL query string redacted), and ``"DEBUG"`` includes the full httpcore
      firehose.

    Merges ``structlog.contextvars`` into every record, so the ``correlation_id``
    the request middleware binds once per request appears on all downstream log
    lines routed through structlog.

    Args:
        log_level: Root log level, e.g. ``"INFO"`` or ``"DEBUG"``.
        log_format: ``"auto"``, ``"json"``, or ``"console"``. Unknown values fall
            back to ``"auto"``.
        third_party_level: Level for ``httpx``/``httpcore``/``uvicorn.access``,
            e.g. ``"WARNING"`` (default), ``"INFO"``, or ``"DEBUG"``.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    if log_format == "json":
        use_console = False
    elif log_format == "console":
        use_console = True
    else:  # "auto" (and any unknown value): console only at DEBUG, JSON otherwise.
        use_console = log_level.upper() == "DEBUG"

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    render_chain: list[structlog.types.Processor]
    if use_console:
        # ConsoleRenderer formats exc_info itself (and warns if it was pre-formatted).
        render_chain = [structlog.dev.ConsoleRenderer()]
    else:
        # JSONRenderer has no exception handling of its own: without format_exc_info
        # the stdlib exc_info tuple serializes as "<traceback object at 0x...>".
        render_chain = [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            *render_chain,
        ],
        # ExtraAdder pulls stdlib ``extra=`` fields into the event dict so records
        # from modules using ``logging.getLogger(...).info(msg, extra={...})`` (the
        # health monitor's transition events, the admission layer's timeout
        # classification) render their payload instead of the bare message. It
        # belongs in the foreign chain only; native structlog calls carry their
        # kwargs directly.
        foreign_pre_chain=[*shared_processors, structlog.stdlib.ExtraAdder()],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(_RedactUrlQueryFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Pin the chatty third-party loggers to their own level, independent of the
    # root level, so DEBUG for Golem does not drag in the httpcore firehose unless
    # explicitly asked for.
    tp_level = getattr(logging, third_party_level.upper(), logging.WARNING)
    # opentelemetry and the HTTP stack its OTLP exporter uses (requests over
    # urllib3) are pinned here too: the exporter logs every failed batch, which
    # is useful at WARNING and above, and urllib3 logs each connection at DEBUG.
    for noisy in ("httpx", "httpcore", "uvicorn.access", "opentelemetry", "requests", "urllib3"):
        logging.getLogger(noisy).setLevel(tp_level)

    # Silence trafilatura's extraction chatter (fetch_webpage). Its DEBUG/WARNING
    # lines dominate research-run log volume and, worse, leak fetched page content
    # at WARNING level (e.g. "missing link attribute: <footnote text>"). Pin the
    # extraction logger tree to ERROR so page content never reaches golem's logs
    # via this path, independent of log_level.
    # Pillow (view_image) is pinned for the same reason: at DEBUG it logs every
    # metadata tag of a picture with its value.
    for extraction_noisy in ("trafilatura", "htmldate", "justext", "courlan", "PIL"):
        logging.getLogger(extraction_noisy).setLevel(logging.ERROR)
