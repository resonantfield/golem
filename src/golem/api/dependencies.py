"""Dependency setup for the Golem FastAPI app.

All long-lived resources (clients, registry, graphs) are created once at
startup via ``setup_dependencies`` and stored on ``app.state``.
"""

import asyncio
import contextlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from golem import __version__
from golem.agent.graph import build_react_graph
from golem.agent.research.graph import build_research_graph
from golem.config import (
    ConfigSource,
    GolemConfig,
    ResearchLimits,
    TopologyConfig,
    describe_config_source,
    load_config,
)
from golem.exceptions import ConfigurationError, InvalidRequestError, ModelNotFoundError
from golem.health.monitor import HealthMonitor
from golem.health.probes import BackendProbe, build_probe
from golem.llm.admission import AdmissionRouter
from golem.llm.client import LLMClient
from golem.llm.router import ModelRouter
from golem.tools.external import ExternalTool
from golem.tools.registry import ToolRegistry
from golem.tracing import EndpointCheck, TracingRuntime, build_tracing

logger = logging.getLogger(__name__)


def _resolve_role_backends(
    role_backends: dict[str, str | list[str]],
) -> dict[str, list[str]]:
    """Normalize every role's backend reference to a list for the admission layer.

    The config keeps ``supervisor`` as a single name and ``worker`` as a list;
    the :class:`AdmissionRouter` wants every role as a (priority-ordered) list.

    Args:
        role_backends: A topology's role-to-backend mapping.

    Returns:
        The mapping with every value as a list of backend names.
    """
    return {
        role: ([ref] if isinstance(ref, str) else list(ref)) for role, ref in role_backends.items()
    }


def _warn_unsupported_thinking_budget(
    name: str, topology: TopologyConfig, config: GolemConfig
) -> None:
    """Warn once when a research thinking budget cannot reach its supervisor.

    A thinking budget is sent only to a backend that declares
    ``supports_thinking_budget``. Without it the budget is silently unused and
    the completion cap alone bounds the call, so say so at startup. Not an
    error: the topology runs as it did before the budget was configured.

    Args:
        name: The research topology's key.
        topology: The research topology's config.
        config: The loaded configuration, for the backend definitions.
    """
    limits = topology.limits
    if not isinstance(limits, ResearchLimits):
        return
    configured = {
        "synthesis": limits.synthesis.thinking_budget_tokens,
        "decision": limits.decision.thinking_budget_tokens,
    }
    unused = sorted(section for section, tokens in configured.items() if tokens is not None)
    if not unused:
        return
    supervisor = topology.role_backends.get("supervisor")
    if not isinstance(supervisor, str):
        return
    if config.backends[supervisor].supports_thinking_budget:
        return
    logger.warning(
        "thinking budget configured but the supervisor backend does not support it; "
        "the budget will not be sent",
        extra={"topology": name, "backend": supervisor, "settings": unused},
    )


async def setup_dependencies(
    app: FastAPI,
    config: GolemConfig | None = None,
    yaml_path: Path = Path("golem.yaml"),
    *,
    config_source: ConfigSource | None = None,
    probe_factory: Callable[[str], BackendProbe] = build_probe,
    tracing: TracingRuntime | None = None,
    config_sha256: str | None = None,
) -> None:
    """Create and store all shared resources on ``app.state``.

    Creates ``LLMClient`` instances, a ``ModelRouter``, a ``ToolRegistry``
    from the tools manifest, a ``HealthMonitor``, and compiled graphs for every
    topology with a supported builder (``"react"`` or ``"research"``), and the
    tracing runtime.

    Args:
        app: The FastAPI application instance.
        config: Pre-built config to use instead of loading from disk.
            Useful for tests.
        yaml_path: Path to ``golem.yaml``; ignored when ``config`` is given.
        config_source: Where a pre-built ``config`` came from, for the status
            page. Ignored when ``config`` is ``None``, since loading from
            ``yaml_path`` records its own.
        probe_factory: Builds the health-probe strategy for a backend's
            ``server_type``; defaults to the real registry. Tests inject a
            no-network strategy here.
        tracing: A pre-built tracing runtime to use instead of building one
            from ``config.observability.tracing``. Tests inject one with an
            in-memory exporter. An injected runtime is not endpoint-checked
            here.
        config_sha256: SHA-256 of the golem.yaml bytes, recorded in trace
            metadata. ``None`` when the config was not loaded from a file.
    """
    if config is None:
        config_source = describe_config_source(yaml_path)
        config = load_config(yaml_path)
    if config_source is not None:
        logger.info(
            "Config source",
            extra={
                "path": str(config_source.path),
                "modified_at": (
                    config_source.modified_at.isoformat() if config_source.modified_at else None
                ),
            },
        )

    clients: dict[str, LLMClient] = {}
    for name, backend_cfg in config.backends.items():
        clients[name] = LLMClient(name=name, config=backend_cfg)
        logger.info("Created LLM client", extra={"backend": name})

    router = ModelRouter(clients=clients, configs=config.backends)

    registry = ToolRegistry.from_manifest(config.tools_manifest)
    logger.info(
        "Loaded tools",
        extra={"count": len(registry.list_tools()), "tools": config.tools_manifest},
    )

    # One health monitor covers backends and external tools. It is built before
    # the graphs so the research builder's admission layer can consult it for
    # live placement. The initial probe is awaited (superseding the M1 one-shot
    # backend check) so health is populated before serving; the periodic task
    # keeps it fresh. The monitor never raises, so a down dependency does not
    # block startup.
    external_tools = [t for t in registry.list_tools() if isinstance(t, ExternalTool)]
    monitor = HealthMonitor(
        router.backends(),
        external_tools,
        interval=config.health_interval,
        timeout=config.health_timeout,
        probe_factory=probe_factory,
    )

    # Dispatch on the topology builder: react builds the M1 graph; research
    # builds the supervisor graph over an AdmissionRouter sized from this
    # topology's role backends and retry budget. Other builders are skipped and
    # 400 at request time via get_graph.
    graphs: dict[str, Any] = {}
    for name, topology in config.topologies.items():
        if topology.builder == "react":
            graphs[name] = build_react_graph(registry, router, topology, config)
            logger.info("Built graph", extra={"topology": name, "builder": "react"})
        elif topology.builder == "research":
            if not isinstance(topology.limits, ResearchLimits):
                raise ConfigurationError(
                    f"Topology '{name}' uses the 'research' builder but its limits are "
                    f"not the nested research shape (ResearchLimits)."
                )
            _warn_unsupported_thinking_budget(name, topology, config)
            role_backends = _resolve_role_backends(topology.role_backends)
            admission = AdmissionRouter(
                router,
                monitor,
                role_backends,
                max_call_retries=topology.limits.max_call_retries,
                supervisor_stall_timeout_seconds=topology.limits.supervisor_stall_timeout_seconds,
            )
            graphs[name] = build_research_graph(
                registry,
                admission,
                topology,
                worker_context_tokens=min(
                    config.backends[backend].max_context_tokens
                    for backend in role_backends["worker"]
                ),
                supervisor_vision=any(
                    config.backends[backend].vision for backend in role_backends["supervisor"]
                ),
                worker_vision=any(
                    config.backends[backend].vision for backend in role_backends["worker"]
                ),
            )
            logger.info("Built graph", extra={"topology": name, "builder": "research"})
        else:
            logger.info(
                "Skipping topology with unsupported builder",
                extra={"topology": name, "builder": topology.builder},
            )

    await monitor.check_all()
    health_task = asyncio.create_task(monitor.run_periodic())

    # The tracing runtime is per process, like the monitor and the admission
    # slot counts; the deployment runs one uvicorn worker. The endpoint check
    # runs in the background: startup never waits on the trace store or fails
    # because of it.
    tracing_check_task: asyncio.Task[EndpointCheck] | None = None
    if tracing is None:
        tracing = build_tracing(config.observability.tracing, service_version=__version__)
        if tracing.available:
            tracing_check_task = asyncio.create_task(tracing.check_endpoint())

    app.state.golem_config = config
    app.state.config_source = config_source
    app.state.router = router
    app.state.registry = registry
    app.state.graphs = graphs
    app.state.clients = clients
    app.state.health_monitor = monitor
    app.state.health_task = health_task
    app.state.tracing = tracing
    app.state.tracing_check_task = tracing_check_task
    app.state.config_sha256 = config_sha256


async def teardown_dependencies(app: FastAPI) -> None:
    """Cancel the background tasks, close the HTTP clients and shut tracing down.

    Args:
        app: The FastAPI application instance.
    """
    health_task: asyncio.Task[None] | None = getattr(app.state, "health_task", None)
    if health_task is not None:
        health_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await health_task

    clients: dict[str, LLMClient] = getattr(app.state, "clients", {})
    for name, client in clients.items():
        await client.close()
        logger.info("Closed LLM client", extra={"backend": name})

    check_task: asyncio.Task[EndpointCheck] | None = getattr(app.state, "tracing_check_task", None)
    if check_task is not None and not check_task.done():
        check_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await check_task
    tracing: TracingRuntime | None = getattr(app.state, "tracing", None)
    if tracing is not None:
        # Off the event loop: the flush blocks for up to its timeout when the
        # trace store is unreachable.
        await asyncio.to_thread(tracing.shutdown)


def get_graph(app: FastAPI, model_name: str) -> Any:  # noqa: ANN401 -- compiled LangGraph type is not exported from the public API
    """Return the compiled graph for the requested topology.

    Args:
        app: The FastAPI application instance.
        model_name: The topology key, already resolved from the request's
            ``model`` field (which may be the key or the display name).

    Raises:
        ModelNotFoundError: If the topology is not known (answered 404).
        InvalidRequestError: If it exists in config but has no compiled graph,
            an unsupported builder (answered 400).
    """
    config: GolemConfig = app.state.golem_config
    graphs: dict[str, Any] = app.state.graphs

    if model_name not in config.topologies:
        raise ModelNotFoundError(f"Model '{model_name}' not found.")
    if model_name not in graphs:
        raise InvalidRequestError(
            f"Topology '{model_name}' has no runnable graph (unsupported builder).",
            param="model",
        )
    return graphs[model_name]
