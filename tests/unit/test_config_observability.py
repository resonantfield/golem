"""Unit tests for the ``observability`` section of golem.config."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from golem.config import (
    ObservabilityConfig,
    TracingConfig,
    TracingExportConfig,
    load_config,
)
from golem.exceptions import ConfigurationError

_BASE: dict[str, Any] = {
    "backends": {
        "my-backend": {
            "url": "http://localhost:8080/v1",
            "model_name": "test-model",
            "capabilities": ["text"],
            "server_type": "llama-server",
        }
    },
    "topologies": {
        "default": {
            "display_name": "Default",
            "builder": "react",
            "role_backends": {"default": "my-backend"},
        }
    },
}


def _write(tmp_path: Path, observability: object | None) -> Path:
    """Write a minimal golem.yaml, with an ``observability`` block when given."""
    data = dict(_BASE)
    if observability is not None:
        data["observability"] = observability
    path = tmp_path / "golem.yaml"
    path.write_text(yaml.dump(data))
    return path


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own GOLEM_OBSERVABILITY out of these tests."""
    monkeypatch.delenv("GOLEM_OBSERVABILITY", raising=False)


class TestObservabilityDefaults:
    """The section is optional and tracing is off by default."""

    def test_defaults_without_the_key(self, tmp_path: Path) -> None:
        """A golem.yaml with no ``observability`` key loads with tracing off."""
        config = load_config(_write(tmp_path, None))
        tracing = config.observability.tracing
        assert tracing.enabled is False
        assert tracing.endpoint is None
        assert tracing.api_key_env == "PHOENIX_API_KEY"
        assert tracing.project == "golem"
        assert tracing.eval_project == "golem-evals"
        assert tracing.max_attribute_chars == 262_144
        assert tracing.export == TracingExportConfig(
            max_queue_size=512, max_batch_size=16, schedule_delay_ms=2000, timeout_seconds=10.0
        )

    def test_model_defaults_match(self) -> None:
        """The model's own defaults are the documented ones."""
        assert ObservabilityConfig().tracing == TracingConfig()


class TestObservabilityYaml:
    """The YAML block from the spec loads."""

    def test_yaml_block_loads(self, tmp_path: Path) -> None:
        """Every documented key is read from golem.yaml."""
        block = {
            "tracing": {
                "enabled": True,
                "endpoint": "http://phoenix:6006/v1/traces",
                "api_key_env": "MY_KEY",
                "project": "p",
                "eval_project": "p-evals",
                "max_attribute_chars": 4096,
                "export": {"max_queue_size": 64, "max_batch_size": 4},
            }
        }
        tracing = load_config(_write(tmp_path, block)).observability.tracing
        assert tracing.enabled is True
        assert tracing.endpoint == "http://phoenix:6006/v1/traces"
        assert tracing.api_key_env == "MY_KEY"
        assert tracing.project == "p"
        assert tracing.eval_project == "p-evals"
        assert tracing.max_attribute_chars == 4096
        assert tracing.export.max_queue_size == 64
        assert tracing.export.max_batch_size == 4
        assert tracing.export.schedule_delay_ms == 2000

    def test_endpoint_without_enabled_is_valid(self, tmp_path: Path) -> None:
        """An endpoint with tracing off is the normal 'available but off' state."""
        block = {"tracing": {"endpoint": "https://phoenix.example/v1/traces"}}
        tracing = load_config(_write(tmp_path, block)).observability.tracing
        assert tracing.enabled is False
        assert tracing.endpoint == "https://phoenix.example/v1/traces"


class TestObservabilityValidation:
    """Bad values fail at load."""

    def test_enabled_without_endpoint_raises(self, tmp_path: Path) -> None:
        """``enabled: true`` with no endpoint names both keys."""
        with pytest.raises(ConfigurationError) as excinfo:
            load_config(_write(tmp_path, {"tracing": {"enabled": True}}))
        message = str(excinfo.value)
        assert "observability.tracing.enabled" in message
        assert "observability.tracing.endpoint" in message

    @pytest.mark.parametrize(
        "block",
        [
            {"tracing": {"bogus": 1}},
            {"tracing": {"export": {"bogus": 1}}},
            {"metrics": {}},
        ],
    )
    def test_unknown_keys_rejected(self, tmp_path: Path, block: dict[str, Any]) -> None:
        """Unknown keys at every level under ``observability`` are rejected."""
        with pytest.raises(ValidationError):
            load_config(_write(tmp_path, block))

    @pytest.mark.parametrize("endpoint", ["phoenix:6006/v1/traces", "grpc://phoenix:4317", ""])
    def test_bad_endpoint_scheme_rejected(self, tmp_path: Path, endpoint: str) -> None:
        """The endpoint must be an http or https URL."""
        with pytest.raises(ValidationError):
            load_config(_write(tmp_path, {"tracing": {"endpoint": endpoint}}))

    @pytest.mark.parametrize(
        "tracing",
        [
            {"export": {"max_queue_size": 16, "max_batch_size": 17}},
            {
                "endpoint": "http://phoenix:6006/v1/traces",
                "export": {"max_queue_size": 16, "max_batch_size": 17},
            },
            # The default queue size (512) is the bound when only the batch is set.
            {"export": {"max_batch_size": 513}},
        ],
        ids=["no-endpoint", "with-endpoint", "default-queue"],
    )
    def test_batch_larger_than_queue_raises(self, tmp_path: Path, tracing: dict[str, Any]) -> None:
        """A batch larger than the queue fails at load, endpoint or not, naming both keys."""
        with pytest.raises(ConfigurationError) as excinfo:
            load_config(_write(tmp_path, {"tracing": tracing}))
        message = str(excinfo.value)
        assert "observability.tracing.export.max_batch_size" in message
        assert "observability.tracing.export.max_queue_size" in message

    def test_batch_equal_to_queue_loads(self, tmp_path: Path) -> None:
        """A batch exactly as large as the queue is allowed."""
        block = {"tracing": {"export": {"max_queue_size": 16, "max_batch_size": 16}}}
        export = load_config(_write(tmp_path, block)).observability.tracing.export
        assert export.max_batch_size == 16
        assert export.max_queue_size == 16

    def test_bounds(self) -> None:
        """The numeric lower bounds hold."""
        with pytest.raises(ValidationError):
            TracingConfig(max_attribute_chars=10)
        with pytest.raises(ValidationError):
            TracingExportConfig(max_queue_size=1)
        with pytest.raises(ValidationError):
            TracingExportConfig(timeout_seconds=0)


class TestObservabilityEnvOverride:
    """GOLEM_OBSERVABILITY is a JSON object deep-merged over the YAML value."""

    def test_env_json_deep_merges_over_yaml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The env object changes only the keys it names; siblings keep YAML values."""
        block = {
            "tracing": {
                "endpoint": "http://phoenix:6006/v1/traces",
                "project": "from-yaml",
                "export": {"max_queue_size": 64},
            }
        }
        monkeypatch.setenv(
            "GOLEM_OBSERVABILITY",
            json.dumps({"tracing": {"enabled": True, "export": {"max_batch_size": 2}}}),
        )
        tracing = load_config(_write(tmp_path, block)).observability.tracing
        assert tracing.enabled is True
        assert tracing.endpoint == "http://phoenix:6006/v1/traces"
        assert tracing.project == "from-yaml"
        assert tracing.export.max_queue_size == 64
        assert tracing.export.max_batch_size == 2

    def test_env_enabled_without_any_endpoint_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cross-field check runs on the merged result."""
        monkeypatch.setenv("GOLEM_OBSERVABILITY", json.dumps({"tracing": {"enabled": True}}))
        with pytest.raises(ConfigurationError):
            load_config(_write(tmp_path, None))
