"""Unit tests for golem.config."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from golem.config import BackendConfig, GolemConfig, TopologyLimits, load_config
from golem.exceptions import ConfigurationError

MINIMAL_VALID_YAML = {
    "backends": {
        "my-backend": {
            "url": "http://localhost:8080/v1",
            "model_name": "test-model",
            "capabilities": ["text"],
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


def write_yaml(tmp_path: Path, data: object) -> Path:
    """Write a YAML file to tmp_path and return its path."""
    p = tmp_path / "golem.yaml"
    p.write_text(yaml.dump(data))
    return p


class TestLoadConfig:
    """Tests for load_config."""

    def test_loads_valid_yaml(self, tmp_path: Path) -> None:
        """load_config returns a GolemConfig for a valid YAML file."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert isinstance(config, GolemConfig)

    def test_backends_loaded(self, tmp_path: Path) -> None:
        """Backends are parsed from YAML correctly."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert "my-backend" in config.backends

    def test_topologies_loaded(self, tmp_path: Path) -> None:
        """Topologies are parsed from YAML correctly."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert "default" in config.topologies

    def test_invalid_role_backends_raises_configuration_error(self, tmp_path: Path) -> None:
        """Referencing an unknown backend in role_backends raises ConfigurationError."""
        bad_yaml = {
            "backends": {
                "real-backend": {
                    "url": "http://localhost:8080/v1",
                    "model_name": "test-model",
                    "capabilities": ["text"],
                }
            },
            "topologies": {
                "bad-topology": {
                    "display_name": "Bad",
                    "builder": "react",
                    "role_backends": {"default": "nonexistent-backend"},
                }
            },
        }
        yaml_path = write_yaml(tmp_path, bad_yaml)
        with pytest.raises(ConfigurationError, match="nonexistent-backend"):
            load_config(yaml_path)

    def test_missing_required_fields_raises_validation_error(self, tmp_path: Path) -> None:
        """A YAML file missing required fields raises pydantic ValidationError."""
        yaml_path = tmp_path / "golem.yaml"
        yaml_path.write_text("log_level: DEBUG\n")
        with pytest.raises(ValidationError):
            load_config(yaml_path)

    def test_nonexistent_yaml_raises_validation_error(self, tmp_path: Path) -> None:
        """A nonexistent YAML path raises pydantic ValidationError (required fields missing)."""
        yaml_path = tmp_path / "does_not_exist.yaml"
        with pytest.raises(ValidationError):
            load_config(yaml_path)

    def test_default_log_level(self, tmp_path: Path) -> None:
        """Default log_level is INFO when not specified in YAML."""
        data = dict(MINIMAL_VALID_YAML)
        yaml_path = write_yaml(tmp_path, data)
        config = load_config(yaml_path)
        assert config.log_level == "INFO"

    def test_yaml_log_level_override(self, tmp_path: Path) -> None:
        """log_level from YAML is applied."""
        data = {**MINIMAL_VALID_YAML, "log_level": "DEBUG"}
        yaml_path = write_yaml(tmp_path, data)
        config = load_config(yaml_path)
        assert config.log_level == "DEBUG"

    def test_server_defaults(self, tmp_path: Path) -> None:
        """Server defaults to 0.0.0.0:8100 when not specified."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert config.server.host == "0.0.0.0"
        assert config.server.port == 8100

    def test_tools_manifest_defaults_to_empty(self, tmp_path: Path) -> None:
        """tools_manifest defaults to empty list when not specified."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert config.tools_manifest == []


class TestBackendConfig:
    """Tests for BackendConfig."""

    def test_capabilities_is_frozenset(self) -> None:
        """capabilities field is a frozenset."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=["text", "vision"],  # type: ignore[arg-type]
        )
        assert isinstance(backend.capabilities, frozenset)

    def test_capabilities_contains_expected_values(self) -> None:
        """capabilities frozenset contains the supplied values."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=["text", "vision"],  # type: ignore[arg-type]
        )
        assert "text" in backend.capabilities
        assert "vision" in backend.capabilities

    def test_mtp_enabled_defaults_to_false(self) -> None:
        """mtp_enabled defaults to False."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
        )
        assert backend.mtp_enabled is False

    def test_reasoning_format_defaults_to_none(self) -> None:
        """reasoning_format defaults to None."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
        )
        assert backend.reasoning_format is None


class TestTopologyLimits:
    """Tests for TopologyLimits defaults."""

    def test_default_max_llm_calls(self) -> None:
        """Default max_llm_calls is 10."""
        limits = TopologyLimits()
        assert limits.max_llm_calls == 10

    def test_default_max_tool_calls(self) -> None:
        """Default max_tool_calls is 20."""
        limits = TopologyLimits()
        assert limits.max_tool_calls == 20

    def test_default_max_total_tokens(self) -> None:
        """Default max_total_tokens is 50000."""
        limits = TopologyLimits()
        assert limits.max_total_tokens == 50000

    def test_default_max_wall_clock_seconds(self) -> None:
        """Default max_wall_clock_seconds is 120."""
        limits = TopologyLimits()
        assert limits.max_wall_clock_seconds == 120

    def test_custom_limits(self) -> None:
        """Custom limits are applied correctly."""
        limits = TopologyLimits(
            max_llm_calls=30,
            max_tool_calls=50,
            max_total_tokens=100000,
            max_wall_clock_seconds=600,
        )
        assert limits.max_llm_calls == 30
        assert limits.max_tool_calls == 50
        assert limits.max_total_tokens == 100000
        assert limits.max_wall_clock_seconds == 600
