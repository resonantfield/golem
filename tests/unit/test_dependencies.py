"""Tests for builder dispatch in setup_dependencies.

A config carrying both a react and a research topology must build a graph for
each, and ``get_graph`` must serve the research graph rather than 400. An
unsupported builder is skipped and 400s at request time. The health monitor's
initial probe runs against unreachable local backends, which fails fast and does
not block startup (the point of the non-fatal probe).
"""

from typing import Any

import pytest
from fastapi import FastAPI, HTTPException

from golem.api.dependencies import get_graph, setup_dependencies, teardown_dependencies
from golem.config import (
    BackendConfig,
    GolemConfig,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
    TopologyLimits,
)


def _backend() -> BackendConfig:
    # Port 9 (discard) refuses fast, so the monitor's initial probe returns
    # quickly without blocking startup.
    return BackendConfig(
        url="http://localhost:9/v1",
        model_name="m",
        capabilities=frozenset({"text"}),
        server_type="llama-server",
    )


def _config() -> GolemConfig:
    research_limits = ResearchLimits(
        supervisor=ResearchRoleBudget(max_llm_calls=20, max_tool_calls=0, max_total_tokens=1000),
        worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=1000),
        max_workers=3,
        max_rounds=2,
        max_wall_clock_seconds=60,
        max_call_retries=2,
    )
    return GolemConfig(
        backends={"sup": _backend(), "worker": _backend()},
        topologies={
            "quick": TopologyConfig(
                display_name="Quick",
                builder="react",
                role_backends={"default": "sup"},
                limits=TopologyLimits(),
            ),
            "research": TopologyConfig(
                display_name="Research",
                builder="research",
                role_backends={"supervisor": "sup", "worker": ["worker"]},
                limits=research_limits,
            ),
            "collab": TopologyConfig(
                display_name="Collab",
                builder="collaborative",
                role_backends={"organizer": "sup"},
                limits=TopologyLimits(),
            ),
        },
        tools_manifest=[],
        project_context_file=None,
    )


async def test_dispatch_builds_react_and_research_and_skips_unsupported() -> None:
    app = FastAPI()
    await setup_dependencies(app, config=_config())
    try:
        graphs: dict[str, Any] = app.state.graphs
        assert set(graphs) == {"quick", "research"}  # collab skipped

        # get_graph serves both built graphs.
        assert get_graph(app, "research") is graphs["research"]
        assert get_graph(app, "quick") is graphs["quick"]

        # The react graph is unchanged: it still compiles with a checkpointer.
        assert graphs["quick"].checkpointer is not None

        # An unsupported builder 400s rather than serving a graph.
        with pytest.raises(HTTPException) as excinfo:
            get_graph(app, "collab")
        assert excinfo.value.status_code == 400
    finally:
        await teardown_dependencies(app)
