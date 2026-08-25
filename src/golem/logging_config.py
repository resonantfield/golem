"""Structured logging configuration for Golem.

Configures structlog with JSON output for production and human-readable
console output for development. Standard library loggers (httpx, uvicorn,
langgraph) are routed through structlog so all output is consistent.

Call ``configure_logging`` once at process startup before any loggers are used.
"""

import logging
import sys

import structlog


def configure_logging(
    log_level: str = "INFO",
    *,
    log_format: str = "auto",
    third_party_level: str = "WARNING",
) -> None:
    """Configure structlog and stdlib logging for the process.

    Verbosity, output format, and third-party noise are three independent knobs:

    - ``log_level`` sets the level for Golem's own loggers.
    - ``log_format`` picks the renderer: ``"json"`` for structured one-object-per-line
      output, ``"console"`` for colourised human-readable output, or ``"auto"`` to
      pick console when ``log_level`` is ``DEBUG`` and JSON otherwise.
    - ``third_party_level`` sets the level for the chatty HTTP/server loggers
      (``httpx``, ``httpcore``, ``uvicorn.access``) independently of ``log_level``.
      ``"WARNING"`` keeps them quiet, ``"INFO"`` surfaces httpx request lines, and
      ``"DEBUG"`` includes the full httpcore firehose.

    Binds a ``correlation_id`` slot via ``structlog.contextvars`` so middleware can
    populate it once per request and all downstream log calls include it.

    Args:
        log_level: Level for Golem's own loggers, e.g. ``"INFO"`` or ``"DEBUG"``.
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

    if use_console:
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer()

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
            renderer,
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

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Pin the chatty third-party loggers to their own level, independent of the
    # root level, so DEBUG for Golem does not drag in the httpcore firehose unless
    # explicitly asked for.
    tp_level = getattr(logging, third_party_level.upper(), logging.WARNING)
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(tp_level)

    # Silence trafilatura's extraction chatter (fetch_webpage). Its DEBUG/WARNING
    # lines dominate research-run log volume and, worse, leak fetched page content
    # at WARNING level (e.g. "missing link attribute: <footnote text>"). Pin the
    # extraction logger tree to ERROR so page content never reaches golem's logs
    # via this path, independent of log_level.
    for extraction_noisy in ("trafilatura", "htmldate", "justext", "courlan"):
        logging.getLogger(extraction_noisy).setLevel(logging.ERROR)
