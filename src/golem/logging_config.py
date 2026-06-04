"""Structured logging configuration for Golem.

Configures structlog with JSON output for production and human-readable
console output for development. Standard library loggers (httpx, uvicorn,
langgraph) are routed through structlog so all output is consistent.

Call ``configure_logging`` once at process startup before any loggers are used.
"""

import logging
import sys

import structlog


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog and stdlib logging for the process.

    In production (log_level != "DEBUG"), emits structured JSON. In
    development (DEBUG), emits colourised human-readable output.

    Binds a ``correlation_id`` slot via ``structlog.contextvars`` so
    middleware can populate it once per request and all downstream log
    calls include it automatically.

    Args:
        log_level: Logging level string, e.g. ``"INFO"`` or ``"DEBUG"``.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    is_dev = log_level.upper() == "DEBUG"

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if is_dev:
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
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Quiet noisy third-party loggers in production
    if not is_dev:
        for noisy in ("httpx", "httpcore", "uvicorn.access"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
