"""Dependency setup for the Golem FastAPI app.

All long-lived resources (clients, registry, graphs) are created once at
startup via ``setup_dependencies`` and stored on ``app.state``.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from golem.agent.graph import build_react_graph
from golem.config import GolemConfig, load_config
from golem.llm.client import LLMClient
from golem.llm.router import ModelRouter
from golem.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


async def setup_dependencies(
    app: FastAPI,
    config: GolemConfig | None = None,
    yaml_path: Path = Path("golem.yaml"),
) -> None:
    """Create and store all shared resources on ``app.state``.

    Creates ``LLMClient`` instances, a ``ModelRouter``, a ``ToolRegistry``
    from the tools manifest, and compiled graphs for every topology whose
    builder is ``"react"``.

    Args:
        app: The FastAPI application instance.
        config: Pre-built config to use instead of loading from disk.
            Useful for tests.
        yaml_path: Path to ``golem.yaml``; ignored when ``config`` is given.
    """
    if config is None:
        config = load_config(yaml_path)

    clients: dict[str, LLMClient] = {}
    for name, backend_cfg in config.backends.items():
        clients[name] = LLMClient(name=name, config=backend_cfg)
        logger.info("Created LLM client", extra={"backend": name})

    await _check_backends(clients)

    router = ModelRouter(clients=clients, configs=config.backends)

    registry = ToolRegistry.from_manifest(config.tools_manifest)
    logger.info(
        "Loaded tools",
        extra={"count": len(registry.list_tools()), "tools": config.tools_manifest},
    )

    graphs: dict[str, Any] = {}  # noqa: ANN401
    for name, topology in config.topologies.items():
        if topology.builder != "react":
            logger.info(
                "Skipping non-react topology",
                extra={"topology": name, "builder": topology.builder},
            )
            continue
        graphs[name] = build_react_graph(registry, router, topology, config)
        logger.info("Built graph", extra={"topology": name})

    app.state.golem_config = config
    app.state.router = router
    app.state.registry = registry
    app.state.graphs = graphs
    app.state.clients = clients


async def _check_backends(clients: dict[str, LLMClient]) -> None:
    """Health-check all backends concurrently, warning on unreachable ones.

    This is best-effort startup validation: a down backend logs a warning
    but must never prevent startup. Each check is bounded by a short timeout
    so a hung backend cannot stall the whole process.

    Args:
        clients: Mapping of backend name to its LLM client.
    """

    async def _check_one(name: str, client: LLMClient) -> tuple[str, bool]:
        try:
            reachable = await asyncio.wait_for(client.health_check(), timeout=5.0)
        except Exception:  # noqa: BLE001 -- any failure or timeout means unreachable; never fatal
            reachable = False
        return name, reachable

    results = await asyncio.gather(*(_check_one(name, client) for name, client in clients.items()))
    for name, reachable in results:
        if reachable:
            logger.info("Backend reachable", extra={"backend": name})
        else:
            logger.warning("Backend unreachable at startup", extra={"backend": name})


async def teardown_dependencies(app: FastAPI) -> None:
    """Close all HTTP client connections.

    Args:
        app: The FastAPI application instance.
    """
    clients: dict[str, LLMClient] = getattr(app.state, "clients", {})
    for name, client in clients.items():
        await client.close()
        logger.info("Closed LLM client", extra={"backend": name})


def get_graph(app: FastAPI, model_name: str) -> Any:  # noqa: ANN401
    """Return the compiled graph for the requested topology.

    Args:
        app: The FastAPI application instance.
        model_name: The topology name from the request ``model`` field.

    Raises:
        HTTPException: 404 if the topology is not known; 400 if it exists
            in config but has no compiled graph (non-react builder).
    """
    config: GolemConfig = app.state.golem_config
    graphs: dict[str, Any] = app.state.graphs  # noqa: ANN401

    if model_name not in config.topologies:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")
    if model_name not in graphs:
        raise HTTPException(
            status_code=400,
            detail=f"Topology '{model_name}' has no runnable graph in M1.",
        )
    return graphs[model_name]
