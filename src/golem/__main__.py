"""CLI entrypoint: ``python -m golem`` or ``uv run golem``."""

import uvicorn

from golem.config import load_config
from golem.logging_config import configure_logging


def main() -> None:
    """Load config, configure logging, and start the uvicorn server."""
    config = load_config()
    configure_logging(config.log_level)

    uvicorn.run(
        "golem.api.app:create_app",
        factory=True,
        host=config.server.host,
        port=config.server.port,
        log_config=None,  # structlog owns all log output
    )


if __name__ == "__main__":
    main()
