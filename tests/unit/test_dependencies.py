"""Tests for builder dispatch in setup_dependencies.

A config carrying both a react and a research topology must build a graph for
each, and ``get_graph`` must serve the research graph rather than 400. An
unsupported builder is skipped and 400s at request time. The health monitor's
initial probe runs against unreachable local backends, which fails fast and does
not block startup (the point of the non-fatal probe).
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI

from golem.api.dependencies import get_graph, setup_dependencies, teardown_dependencies
from golem.config import (
    BackendConfig,
    ConfigSource,
    GolemConfig,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
    TopologyLimits,
)
from golem.exceptions import InvalidRequestError, ModelNotFoundError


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
        with pytest.raises(InvalidRequestError) as excinfo:
            get_graph(app, "collab")
        assert excinfo.value.param == "model"
        assert "unsupported builder" in excinfo.value.message
        # An unknown topology key is a different error (answered 404).
        with pytest.raises(ModelNotFoundError):
            get_graph(app, "nope")
    finally:
        await teardown_dependencies(app)


async def test_loading_from_yaml_records_config_source(tmp_path: Path) -> None:
    yaml_path = tmp_path / "golem.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "backends": {
                    "sup": {
                        "url": "http://localhost:9/v1",
                        "model_name": "m",
                        "capabilities": ["text"],
                        "server_type": "llama-server",
                    }
                },
                "topologies": {
                    "quick": {
                        "display_name": "Quick",
                        "builder": "react",
                        "role_backends": {"default": "sup"},
                    }
                },
                "project_context_file": None,
            }
        )
    )
    app = FastAPI()
    await setup_dependencies(app, yaml_path=yaml_path)
    try:
        source: ConfigSource = app.state.config_source
        assert source.path == yaml_path.resolve()
        assert source.modified_at is not None
    finally:
        await teardown_dependencies(app)


async def test_prebuilt_config_stores_the_supplied_source() -> None:
    source = ConfigSource(
        path=Path("/app/golem.yaml"), modified_at=None, loaded_at=datetime.now(UTC)
    )
    app = FastAPI()
    await setup_dependencies(app, config=_config(), config_source=source)
    try:
        assert app.state.config_source is source
    finally:
        await teardown_dependencies(app)


async def test_prebuilt_config_without_a_source_records_none() -> None:
    app = FastAPI()
    await setup_dependencies(app, config=_config())
    try:
        assert app.state.config_source is None
    finally:
        await teardown_dependencies(app)
