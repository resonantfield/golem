"""Unit tests for golem.config."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from golem.config import (
    BackendConfig,
    GolemConfig,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyLimits,
    describe_config_source,
    load_config,
)
from golem.exceptions import ConfigurationError

MINIMAL_VALID_YAML = {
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
                    "server_type": "llama-server",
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

    def test_log_format_and_third_party_defaults(self, tmp_path: Path) -> None:
        """log_format defaults to auto and third-party level to WARNING."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        assert config.log_format == "auto"
        assert config.log_third_party_level == "WARNING"

    def test_log_format_and_third_party_override(self, tmp_path: Path) -> None:
        """log_format and log_third_party_level from YAML are applied."""
        data = {
            **MINIMAL_VALID_YAML,
            "log_format": "json",
            "log_third_party_level": "DEBUG",
        }
        yaml_path = write_yaml(tmp_path, data)
        config = load_config(yaml_path)
        assert config.log_format == "json"
        assert config.log_third_party_level == "DEBUG"

    def test_invalid_log_format_rejected(self, tmp_path: Path) -> None:
        """An out-of-enum log_format fails validation at load time."""
        data = {**MINIMAL_VALID_YAML, "log_format": "text"}
        yaml_path = write_yaml(tmp_path, data)
        with pytest.raises(ValidationError):
            load_config(yaml_path)

    def test_env_overrides_log_format(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """GOLEM_LOG_FORMAT overrides the YAML value (env wins)."""
        data = {**MINIMAL_VALID_YAML, "log_format": "auto"}
        yaml_path = write_yaml(tmp_path, data)
        monkeypatch.setenv("GOLEM_LOG_FORMAT", "console")
        config = load_config(yaml_path)
        assert config.log_format == "console"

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
            server_type="llama-server",
        )
        assert isinstance(backend.capabilities, frozenset)

    def test_capabilities_contains_expected_values(self) -> None:
        """capabilities frozenset contains the supplied values."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=["text", "vision"],  # type: ignore[arg-type]
            server_type="llama-server",
        )
        assert "text" in backend.capabilities
        assert "vision" in backend.capabilities

    def test_mtp_enabled_defaults_to_false(self) -> None:
        """mtp_enabled defaults to False."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
            server_type="llama-server",
        )
        assert backend.mtp_enabled is False

    def test_reasoning_format_defaults_to_none(self) -> None:
        """reasoning_format defaults to None."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
            server_type="llama-server",
        )
        assert backend.reasoning_format is None

    @pytest.mark.parametrize("server_type", ["llama-server", "vllm", "openai-generic"])
    def test_server_type_accepts_each_allowed_value(self, server_type: str) -> None:
        """Each allowed server_type constructs a BackendConfig."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
            server_type=server_type,  # type: ignore[arg-type]
        )
        assert backend.server_type == server_type

    def test_missing_server_type_fails_load_naming_the_backend(self, tmp_path: Path) -> None:
        """A backend without server_type fails load, naming it and the allowed values."""
        bad_yaml = {
            "backends": {
                "my-backend": {
                    "url": "http://localhost:8080/v1",
                    "model_name": "test-model",
                    "capabilities": ["text"],
                    # server_type deliberately omitted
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
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(write_yaml(tmp_path, bad_yaml))
        message = str(exc_info.value)
        assert "my-backend" in message
        assert "server_type" in message
        assert "llama-server" in message
        assert "vllm" in message
        assert "openai-generic" in message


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


def _backend(slots: int | None = None) -> dict[str, object]:
    """Build a minimal backend config dict, optionally with ``slots``."""
    cfg: dict[str, object] = {
        "url": "http://localhost:8080/v1",
        "model_name": "test-model",
        "capabilities": ["text"],
        "server_type": "llama-server",
    }
    if slots is not None:
        cfg["slots"] = slots
    return cfg


_RESEARCH_LIMITS = {
    "supervisor": {"max_llm_calls": 20, "max_tool_calls": 0, "max_total_tokens": 120000},
    "worker": {"max_llm_calls": 12, "max_tool_calls": 20, "max_total_tokens": 32000},
    "max_workers": 9,
    "max_rounds": 4,
    "max_wall_clock_seconds": 600,
    "max_call_retries": 2,
}


def _research_yaml(worker: object) -> dict[str, object]:
    """Build a research-topology YAML dict with the given ``worker`` value."""
    return {
        "backends": {
            "sup": _backend(),
            "w1": _backend(slots=8),
            "w2": _backend(),
        },
        "topologies": {
            "research": {
                "display_name": "Research",
                "builder": "research",
                "role_backends": {"supervisor": "sup", "worker": worker},
                "limits": _RESEARCH_LIMITS,
            }
        },
    }


class TestResearchTopologyConfig:
    """Tests for the research topology config: worker list and nested limits."""

    def test_worker_string_normalizes_to_one_element_list(self, tmp_path: Path) -> None:
        """A bare-string ``worker`` becomes a one-element list."""
        yaml_path = write_yaml(tmp_path, _research_yaml("w1"))
        config = load_config(yaml_path)
        assert config.topologies["research"].role_backends["worker"] == ["w1"]

    def test_worker_list_preserves_order(self, tmp_path: Path) -> None:
        """A ``worker`` list keeps its priority order."""
        yaml_path = write_yaml(tmp_path, _research_yaml(["w1", "w2"]))
        config = load_config(yaml_path)
        assert config.topologies["research"].role_backends["worker"] == ["w1", "w2"]

    def test_supervisor_stays_a_string(self, tmp_path: Path) -> None:
        """The ``supervisor`` role is not normalized to a list."""
        yaml_path = write_yaml(tmp_path, _research_yaml(["w1"]))
        config = load_config(yaml_path)
        assert config.topologies["research"].role_backends["supervisor"] == "sup"

    def test_unknown_worker_backend_rejected(self, tmp_path: Path) -> None:
        """A worker referencing an undefined backend raises ConfigurationError."""
        yaml_path = write_yaml(tmp_path, _research_yaml(["w1", "ghost"]))
        with pytest.raises(ConfigurationError, match="ghost"):
            load_config(yaml_path)

    def test_nested_limits_parse(self, tmp_path: Path) -> None:
        """The nested research limits parse into ResearchLimits."""
        yaml_path = write_yaml(tmp_path, _research_yaml(["w1", "w2"]))
        config = load_config(yaml_path)
        limits = config.topologies["research"].limits
        assert isinstance(limits, ResearchLimits)
        assert limits.supervisor.max_llm_calls == 20
        assert limits.supervisor.max_tool_calls == 0
        assert limits.worker.max_tool_calls == 20
        assert limits.max_workers == 9
        assert limits.max_rounds == 4
        assert limits.max_wall_clock_seconds == 600
        assert limits.max_call_retries == 2


class TestBackendSlots:
    """Tests for the backend ``slots`` field."""

    def test_slots_defaults_to_one(self) -> None:
        """slots defaults to 1 when not specified."""
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="test",
            capabilities=frozenset(["text"]),
            server_type="llama-server",
        )
        assert backend.slots == 1

    def test_slots_explicit_value(self, tmp_path: Path) -> None:
        """An explicit slots value is parsed; an omitted one defaults to 1."""
        yaml_path = write_yaml(tmp_path, _research_yaml(["w1", "w2"]))
        config = load_config(yaml_path)
        assert config.backends["w1"].slots == 8
        assert config.backends["w2"].slots == 1


class TestReactTopologyStillParses:
    """The react topology keeps its flat TopologyLimits shape."""

    def test_react_default_limits(self, tmp_path: Path) -> None:
        """A react topology with no limits gets the flat default TopologyLimits."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        config = load_config(yaml_path)
        limits = config.topologies["default"].limits
        assert isinstance(limits, TopologyLimits)
        assert limits.max_llm_calls == 10

    def test_react_flat_limits(self, tmp_path: Path) -> None:
        """A react topology with flat limits parses into TopologyLimits."""
        data = {
            "backends": {"b": _backend()},
            "topologies": {
                "quick": {
                    "display_name": "Quick",
                    "builder": "react",
                    "role_backends": {"default": "b"},
                    "limits": {
                        "max_llm_calls": 10,
                        "max_tool_calls": 20,
                        "max_total_tokens": 50000,
                        "max_wall_clock_seconds": 120,
                    },
                }
            },
        }
        yaml_path = write_yaml(tmp_path, data)
        config = load_config(yaml_path)
        limits = config.topologies["quick"].limits
        assert isinstance(limits, TopologyLimits)
        assert limits.max_tool_calls == 20


class TestFinalizeSettings:
    """Finalize-salvage config: finalize call parameters and the backend thinking-off switch."""

    def test_defaults(self) -> None:
        from golem.config import FinalizeSettings

        settings = FinalizeSettings()
        assert settings.max_tokens == 8192
        assert settings.temperature == 0.7
        assert settings.top_p == 0.95
        assert settings.top_k == 20
        assert settings.presence_penalty == 1.0
        assert settings.content_floor_chars == 400
        assert settings.salvage_retry is True

    def test_research_limits_carry_finalize_defaults(self) -> None:
        from golem.config import FinalizeSettings

        limits = ResearchLimits(
            supervisor={"max_llm_calls": 1, "max_tool_calls": 0, "max_total_tokens": 1},
            worker={"max_llm_calls": 1, "max_tool_calls": 1, "max_total_tokens": 1},
            max_workers=1,
            max_rounds=1,
            max_wall_clock_seconds=1,
            max_call_retries=1,
        )
        assert limits.finalize == FinalizeSettings()

    def test_worker_turn_max_tokens_default_is_8192(self) -> None:
        limits = ResearchLimits(
            supervisor={"max_llm_calls": 1, "max_tool_calls": 0, "max_total_tokens": 1},
            worker={"max_llm_calls": 1, "max_tool_calls": 1, "max_total_tokens": 1},
            max_workers=1,
            max_rounds=1,
            max_wall_clock_seconds=1,
            max_call_retries=1,
        )
        assert limits.worker_turn_max_tokens == 8192

    def test_backend_thinking_off_kwargs_defaults_and_empty(self) -> None:
        backend = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="m",
            capabilities=frozenset({"text"}),
            server_type="llama-server",
        )
        assert backend.thinking_off_kwargs == {"enable_thinking": False}
        # An empty dict is the "cannot disable thinking per request" marker.
        disabled = BackendConfig(
            url="http://localhost:8080/v1",
            model_name="m",
            capabilities=frozenset({"text"}),
            server_type="llama-server",
            thinking_off_kwargs={},
        )
        assert disabled.thinking_off_kwargs == {}

    def test_finalize_block_parses_from_yaml(self, tmp_path: Path) -> None:
        data = {
            "backends": MINIMAL_VALID_YAML["backends"],
            "topologies": {
                "research": {
                    "display_name": "Research",
                    "builder": "research",
                    "role_backends": {"supervisor": "my-backend", "worker": ["my-backend"]},
                    "limits": {
                        "supervisor": {
                            "max_llm_calls": 20,
                            "max_tool_calls": 0,
                            "max_total_tokens": 120000,
                        },
                        "worker": {
                            "max_llm_calls": 12,
                            "max_tool_calls": 20,
                            "max_total_tokens": 32000,
                        },
                        "max_workers": 9,
                        "max_rounds": 4,
                        "max_wall_clock_seconds": 600,
                        "max_call_retries": 2,
                        "worker_turn_max_tokens": 8192,
                        "finalize": {
                            "max_tokens": 4096,
                            "temperature": 0.5,
                            "salvage_retry": False,
                        },
                    },
                }
            },
        }
        config = load_config(write_yaml(tmp_path, data))
        limits = config.topologies["research"].limits
        assert isinstance(limits, ResearchLimits)
        assert limits.finalize.max_tokens == 4096
        assert limits.finalize.temperature == 0.5
        assert limits.finalize.salvage_retry is False
        assert limits.finalize.top_p == 0.95  # unset fields keep their defaults

    def test_example_yaml_validates_with_finalize_values(self) -> None:
        example = Path(__file__).resolve().parents[2] / "golem.yaml.example"
        config = load_config(example)
        limits = config.topologies["research"].limits
        assert isinstance(limits, ResearchLimits)
        assert limits.worker_turn_max_tokens == 8192
        assert limits.finalize.max_tokens == 8192
        assert limits.finalize.salvage_retry is True

    def test_example_yaml_has_limits_that_real_runs_need(self) -> None:
        """One request of a worker can be longer than its whole former budget."""
        example = Path(__file__).resolve().parents[2] / "golem.yaml.example"
        topologies = load_config(example).topologies
        quick, research = topologies["quick"].limits, topologies["research"].limits
        assert quick == TopologyLimits(
            max_llm_calls=50,
            max_tool_calls=80,
            max_total_tokens=1_000_000,
            max_wall_clock_seconds=300,
        )
        assert isinstance(research, ResearchLimits)
        assert research.worker == ResearchRoleBudget(
            max_llm_calls=100, max_tool_calls=160, max_total_tokens=5_000_000
        )

    def test_example_yaml_probes_every_ten_seconds(self) -> None:
        """The example config sets the faster interval explicitly."""
        example = Path(__file__).resolve().parents[2] / "golem.yaml.example"
        assert load_config(example).health_interval == 10.0

    def test_health_interval_code_default_stays_thirty(self, tmp_path: Path) -> None:
        """A config without the setting keeps the 30s default, so only configs
        that opt in probe faster."""
        config = load_config(write_yaml(tmp_path, MINIMAL_VALID_YAML))
        assert config.health_interval == 30.0


class TestDescribeConfigSource:
    """Tests for describe_config_source, the provenance shown on the status page."""

    def test_records_resolved_path_and_mtime(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A relative path is resolved, and the file's mtime is recorded in UTC."""
        yaml_path = write_yaml(tmp_path, MINIMAL_VALID_YAML)
        modified = datetime(2026, 11, 4, 11, 58, 2, tzinfo=UTC)
        os.utime(yaml_path, (modified.timestamp(), modified.timestamp()))
        monkeypatch.chdir(tmp_path)
        before = datetime.now(UTC)

        source = describe_config_source(Path("golem.yaml"))

        assert source.path == yaml_path.resolve()
        assert source.path.is_absolute()
        assert source.modified_at == modified
        assert source.loaded_at >= before

    def test_missing_file_has_no_mtime(self, tmp_path: Path) -> None:
        """A missing file is recorded with its path and no modification time."""
        source = describe_config_source(tmp_path / "absent.yaml")

        assert source.path == (tmp_path / "absent.yaml").resolve()
        assert source.modified_at is None


class TestSynthesisAndDecisionSettings:
    """Supervisor call caps and thinking budgets (research reliability, stage 1)."""

    def _limits(self, **extra: object) -> ResearchLimits:
        return ResearchLimits.model_validate({**_RESEARCH_LIMITS, **extra})

    def test_defaults_reproduce_the_former_constants(self) -> None:
        limits = self._limits()
        assert limits.synthesis.max_tokens == 16384
        assert limits.synthesis.thinking_budget_tokens is None
        assert limits.decision.max_tokens == 8192
        assert limits.decision.thinking_budget_tokens is None

    def test_configured_values_parse(self) -> None:
        limits = self._limits(
            synthesis={"max_tokens": 32768, "thinking_budget_tokens": 16384},
            decision={"max_tokens": 4096, "thinking_budget_tokens": 1024},
        )
        assert limits.synthesis.thinking_budget_tokens == 16384
        assert limits.decision.thinking_budget_tokens == 1024

    @pytest.mark.parametrize(
        ("section", "values"),
        [
            ("synthesis", {"max_tokens": 0}),
            ("synthesis", {"max_tokens": -1}),
            ("synthesis", {"thinking_budget_tokens": 0}),
            ("synthesis", {"max_tokens": 1000, "thinking_budget_tokens": 1000}),
            ("synthesis", {"max_tokens": 1000, "thinking_budget_tokens": 2000}),
            ("synthesis", {"unknown_key": 1}),
            ("decision", {"max_tokens": 0}),
            ("decision", {"thinking_budget_tokens": -5}),
            ("decision", {"max_tokens": 100, "thinking_budget_tokens": 100}),
            ("decision", {"unknown_key": 1}),
        ],
    )
    def test_bad_values_are_rejected(self, section: str, values: dict[str, int]) -> None:
        with pytest.raises(ValidationError):
            self._limits(**{section: values})

    def test_supports_thinking_budget_defaults_false(self) -> None:
        backend = BackendConfig.model_validate(_backend())
        assert backend.supports_thinking_budget is False

    def test_support_flag_on_llama_server_loads(self, tmp_path: Path) -> None:
        data = _research_yaml(["w1"])
        data["backends"]["sup"]["supports_thinking_budget"] = True  # type: ignore[index]
        config = load_config(write_yaml(tmp_path, data))
        assert config.backends["sup"].supports_thinking_budget is True

    @pytest.mark.parametrize("server_type", ["vllm", "openai-generic"])
    def test_support_flag_on_another_server_type_is_rejected(
        self, tmp_path: Path, server_type: str
    ) -> None:
        data = _research_yaml(["w1"])
        data["backends"]["w1"]["server_type"] = server_type  # type: ignore[index]
        data["backends"]["w1"]["supports_thinking_budget"] = True  # type: ignore[index]
        with pytest.raises(ConfigurationError, match="w1"):
            load_config(write_yaml(tmp_path, data))


class TestTimezone:
    """The top-level timezone setting."""

    def test_defaults_to_utc(self, tmp_path: Path) -> None:
        assert load_config(write_yaml(tmp_path, MINIMAL_VALID_YAML)).timezone == "UTC"

    def test_iana_name_accepted(self, tmp_path: Path) -> None:
        data = {**MINIMAL_VALID_YAML, "timezone": "America/New_York"}
        assert load_config(write_yaml(tmp_path, data)).timezone == "America/New_York"

    @pytest.mark.parametrize("name", ["Mars/Base", "", "../etc/passwd", "/etc/localtime"])
    def test_unknown_name_rejected_at_load(self, tmp_path: Path, name: str) -> None:
        data = {**MINIMAL_VALID_YAML, "timezone": name}
        with pytest.raises(ConfigurationError, match="timezone") as exc_info:
            load_config(write_yaml(tmp_path, data))
        assert repr(name) in str(exc_info.value)
