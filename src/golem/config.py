"""Configuration models and YAML loader for Golem.

Loads ``golem.yaml`` at startup via a custom pydantic-settings source,
with environment variables (``GOLEM_`` prefix) taking priority.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from golem.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

# The allowed backend server types, kept as a constant so the loader's
# missing-field message and the ``BackendConfig.server_type`` Literal stay in
# sync. Keep this in lockstep with that Literal.
SERVER_TYPES: tuple[str, ...] = ("llama-server", "vllm", "openai-generic")


def _default_thinking_off_kwargs() -> dict[str, bool | int | str]:
    """Default per-request thinking-off switch, honored by both Qwen3 serving stacks."""
    return {"enable_thinking": False}


class BackendConfig(BaseModel):
    """A single llama-server endpoint.

    Args:
        url: Base URL for the llama-server instance (e.g. ``http://host:8080/v1``).
        model_name: Model identifier as reported by the server.
        capabilities: Set of capability tags (e.g. ``{"text", "vision", "reasoning"}``).
        server_type: The backend's server implementation, which selects the
            health-probe strategy: ``"llama-server"`` (launch with ``--metrics``
            for rich probing), ``"vllm"``, or ``"openai-generic"`` (liveness
            only). Required, with no default.
        mtp_enabled: Whether multi-token prediction is enabled on this backend.
        max_context_tokens: Maximum context window in tokens.
        max_predict_tokens: Maximum tokens the model will generate per request.
        reasoning_format: Output format for reasoning traces, e.g. ``"deepseek"``.
        slots: Number of concurrent in-flight LLM calls this backend can serve.
            One for an MTP llama-server (``--parallel 1``); higher for a backend
            that batches (e.g. vLLM). The research admission layer sizes its
            per-backend slot pool from this.
        llm_request_timeout_seconds: Per-request HTTP timeout for chat calls to
            this backend, in seconds. Sized for long local generations; raise it
            for slow backends. Superseded by stall-based timeouts in a future
            change.
        supports_structured_output: Whether this backend honors a JSON-schema
            structured-output constraint on the request (e.g. vLLM's
            ``structured_outputs`` parameter). When false, structured-output
            requests are issued without the constraint and callers rely on
            tolerant parsing.
        thinking_off_kwargs: The ``chat_template_kwargs`` that disable thinking
            on this backend for a single request; both production serving
            stacks (vLLM and llama.cpp) honor ``{"enable_thinking": False}``.
            An empty dict means this backend cannot disable thinking per
            request; the finalize salvage retry then runs without the field.
    """

    url: str
    model_name: str
    capabilities: frozenset[str]
    server_type: Literal["llama-server", "vllm", "openai-generic"]
    mtp_enabled: bool = False
    max_context_tokens: int = 8192
    max_predict_tokens: int = 4096
    reasoning_format: str | None = None
    slots: int = 1
    llm_request_timeout_seconds: float = 900.0
    supports_structured_output: bool = False
    thinking_off_kwargs: dict[str, bool | int | str] = Field(
        default_factory=_default_thinking_off_kwargs
    )


class TopologyLimits(BaseModel):
    """Resource budget for a single request through a topology.

    Args:
        max_llm_calls: Maximum number of LLM calls allowed.
        max_tool_calls: Maximum number of tool calls allowed.
        max_total_tokens: Maximum total tokens (prompt + completion) allowed.
        max_wall_clock_seconds: Maximum wall-clock time allowed in seconds.
    """

    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int = 10
    max_tool_calls: int = 20
    max_total_tokens: int = 50000
    max_wall_clock_seconds: int = 120


class ResearchRoleBudget(BaseModel):
    """Per-agent budget for one role in the research topology.

    Args:
        max_llm_calls: Maximum LLM calls this role may make.
        max_tool_calls: Maximum tool calls this role may make.
        max_total_tokens: Maximum total tokens (prompt + completion) for the role.
    """

    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int
    max_tool_calls: int
    max_total_tokens: int


class FinalizeSettings(BaseModel):
    """Parameters for the research worker's finalize call and its salvage retry.

    Replaces the former worker-module constants (temperature 0.2, max_tokens
    3000) with thinking-safe values: sampling matched to Qwen3 thinking mode
    and headroom that reasoning cannot consume.

    Args:
        max_tokens: Completion cap for a finalize call.
        temperature: Sampling temperature; matches the research loop.
        top_p: Nucleus sampling cap.
        top_k: Top-k sampling cap.
        presence_penalty: Qwen3 thinking-mode guidance against repetition.
        content_floor_chars: Below this an OK-shaped result is classified STUB.
        salvage_retry: Whether to retry once with thinking off when attempt 1
            classifies REASONING_ONLY or STUB.
    """

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.0
    content_floor_chars: int = 400
    salvage_retry: bool = True


class ResearchLimits(BaseModel):
    """Nested resource budget for the research topology.

    The supervisor and each worker own separate per-agent budgets; the
    remaining fields bound the overall run. ``extra="forbid"`` keeps this shape
    disjoint from the flat :class:`TopologyLimits` so the ``limits`` union
    resolves unambiguously.

    Args:
        supervisor: The supervisor's per-agent budget.
        worker: Each worker's per-agent budget.
        max_workers: Breadth cap on subtasks dispatched per round.
        max_rounds: Iteration depth cap.
        max_wall_clock_seconds: Master wall-clock stop for the whole run.
        max_call_retries: Failover attempts per failed LLM call.
        supervisor_stall_timeout_seconds: Liveness bound for a streaming
            supervisor call: the maximum silence (seconds since the last token
            event) tolerated before the stream is aborted as stalled. Healthy
            Spark decode is ~16.8 tok/s, so 90s of silence is far beyond any
            healthy inter-token gap while legitimate generations run 5+ minutes.
            This is a liveness bound, not a duration cap: a call that keeps
            emitting tokens never trips it.
        worker_turn_max_tokens: Completion cap (max_tokens) for a single worker
            loop turn. Without it, a backend defaults to all remaining context and
            a turn at the context edge truncates or 400s; this caps each turn well
            under the window, turning edge behavior into a clean length-stop. It
            bounds one turn, not the worker's whole run (that is the worker
            budget's max_total_tokens), and is separate from the finalize call's
            own cap. Sized so the loop's terminal write-up (thinking on) fits:
            the write-up is the finalize call's primary input.
        finalize: The worker finalize call's parameters and salvage switch.
    """

    model_config = ConfigDict(extra="forbid")

    supervisor: ResearchRoleBudget
    worker: ResearchRoleBudget
    max_workers: int
    max_rounds: int
    max_wall_clock_seconds: int
    max_call_retries: int
    supervisor_stall_timeout_seconds: float = 90.0
    worker_turn_max_tokens: int = 8192
    finalize: FinalizeSettings = Field(default_factory=FinalizeSettings)


class TopologyConfig(BaseModel):
    """How a topology maps roles to backends.

    Args:
        display_name: Human-readable name shown in the model selector.
        builder: Name of the graph builder function to use (e.g. ``"react"``).
        stream_thinking: Whether to stream reasoning traces to the user.
        role_backends: Mapping of role names to backend keys. A single role
            value is one backend name, except ``worker`` which may be an ordered
            list (priority order) and is normalized to a list.
        limits: Resource budget. The flat :class:`TopologyLimits` for the
            ``react`` builder, or the nested :class:`ResearchLimits` for the
            ``research`` builder.
    """

    display_name: str
    builder: str
    stream_thinking: bool = True
    role_backends: dict[str, str | list[str]]
    limits: ResearchLimits | TopologyLimits = Field(
        default_factory=TopologyLimits, union_mode="left_to_right"
    )

    @field_validator("role_backends", mode="before")
    @classmethod
    def _normalize_worker_backends(cls, value: object) -> object:
        """Normalize a bare-string ``worker`` backend into a one-element list.

        The ``worker`` role may be configured as a single backend name or an
        ordered list whose order is priority. Every other role stays a single
        string. Existence of the named backends is checked in ``load_config``.

        Args:
            value: The raw ``role_backends`` mapping from configuration.

        Returns:
            The mapping with ``worker`` wrapped in a list when it was a string,
            otherwise the value unchanged.
        """
        if isinstance(value, dict) and isinstance(value.get("worker"), str):
            return {**value, "worker": [value["worker"]]}
        return value


class ServerConfig(BaseModel):
    """FastAPI server settings.

    Args:
        host: Host address to bind the server to.
        port: Port number to listen on.
    """

    host: str = "0.0.0.0"
    port: int = 8100


class GolemConfig(BaseSettings):
    """Root configuration. Loaded from golem.yaml at startup.

    Args:
        backends: Mapping of backend name to BackendConfig.
        topologies: Mapping of topology name to TopologyConfig.
        personas_dir: Directory containing persona definition files.
        tools_manifest: Dotted import paths for tool classes to register.
        project_context_file: Path to the golem.md project context file.
        log_level: Level for Golem's own loggers (e.g. ``"INFO"``, ``"DEBUG"``).
        log_format: Log renderer: ``"auto"`` (console at DEBUG, JSON otherwise),
            ``"json"``, or ``"console"`` (``GOLEM_LOG_FORMAT``).
        log_third_party_level: Level for the chatty ``httpx``/``httpcore``/
            ``uvicorn.access`` loggers, independent of ``log_level``. ``"WARNING"``
            keeps them quiet; ``"DEBUG"`` includes the httpcore firehose
            (``GOLEM_LOG_THIRD_PARTY_LEVEL``).
        server: FastAPI server settings.
        health_interval: Seconds between periodic health probes
            (``GOLEM_HEALTH_INTERVAL``).
        health_timeout: Per-probe timeout for the health monitor in seconds
            (``GOLEM_HEALTH_TIMEOUT``).
    """

    backends: dict[str, BackendConfig]
    topologies: dict[str, TopologyConfig]
    personas_dir: Path = Path("personas")
    tools_manifest: list[str] = []
    project_context_file: Path | None = Path("golem.md")
    log_level: str = "INFO"
    log_format: Literal["auto", "json", "console"] = "auto"
    log_third_party_level: str = "WARNING"
    server: ServerConfig = ServerConfig()
    health_interval: float = 30.0
    health_timeout: float = 5.0

    model_config = SettingsConfigDict(env_prefix="GOLEM_")


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Pydantic-settings source that reads a YAML file.

    Args:
        settings_cls: The settings class being constructed.
        yaml_path: Path to the YAML file to read.
    """

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        yaml_path: Path,
    ) -> None:
        super().__init__(settings_cls)
        self._yaml_path = yaml_path

    def get_field_value(  # noqa: ANN401 -- pydantic-settings interface requires Any here
        self,
        field: FieldInfo,
        field_name: str,
    ) -> tuple[Any, str, bool]:
        """Return placeholder; __call__ provides the full data dict.

        The pydantic-settings framework calls __call__ to get all values at
        once, so this method is not used for actual data retrieval.

        Args:
            field: The pydantic FieldInfo for the field.
            field_name: The name of the field.

        Returns:
            A tuple of (None, '', False) as a no-op placeholder.
        """
        return None, "", False

    def __call__(self) -> dict[str, Any]:  # noqa: ANN401 -- pydantic-settings interface requires Any here
        """Read the YAML file and return its contents as a dict.

        Returns:
            Dictionary of configuration values from the YAML file,
            or an empty dict if the file does not exist.
        """
        if not self._yaml_path.exists():
            logger.debug("YAML config file not found: %s", self._yaml_path)
            return {}
        with self._yaml_path.open() as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return {}
        return data


class ConfigSource(BaseModel):
    """Where the loaded configuration came from, shown on the status page.

    Args:
        path: The YAML file's resolved absolute path.
        modified_at: The file's modification time (UTC), or ``None`` when the
            file did not exist and the config came from defaults and
            ``GOLEM_`` environment variables alone.
        loaded_at: When the file was read (UTC).
    """

    model_config = ConfigDict(frozen=True)

    path: Path
    modified_at: datetime | None
    loaded_at: datetime


def describe_config_source(yaml_path: Path) -> ConfigSource:
    """Record the config file's resolved path and modification time.

    Call this just before :func:`load_config` reads the same path. Statting
    first means the recorded time can be older than the content loaded but
    never newer, so the page never vouches for an edit that was not loaded.

    Args:
        yaml_path: The path that will be passed to :func:`load_config`.

    Returns:
        The provenance record for the status page.
    """
    path = yaml_path.resolve()
    try:
        modified_at: datetime | None = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except FileNotFoundError:
        # load_config treats a missing file as empty, so a missing file is a
        # valid state to record rather than an error.
        modified_at = None
    return ConfigSource(path=path, modified_at=modified_at, loaded_at=datetime.now(UTC))


def _raise_for_missing_server_type(exc: ValidationError) -> None:
    """Re-raise a missing/invalid ``server_type`` as a friendly ConfigurationError.

    A backend without ``server_type`` (or with an unrecognized one) surfaces from
    Pydantic as a terse ``missing``/``literal_error`` on
    ``backends -> <name> -> server_type``. This turns that into a
    ConfigurationError naming the offending backend and the allowed values, and
    returns without raising for any other validation error so the original
    ``ValidationError`` propagates unchanged.

    Args:
        exc: The validation error raised while building the config.

    Raises:
        ConfigurationError: If any error concerns a backend's ``server_type``.
    """
    offenders = [
        str(error["loc"][1])
        for error in exc.errors()
        if len(error["loc"]) >= 3
        and error["loc"][0] == "backends"
        and error["loc"][2] == "server_type"
    ]
    if offenders:
        allowed = ", ".join(repr(value) for value in SERVER_TYPES)
        raise ConfigurationError(
            f"Backend(s) {offenders} must set 'server_type' to one of: {allowed}."
        ) from exc


def load_config(yaml_path: Path = Path("golem.yaml")) -> GolemConfig:
    """Load and validate Golem configuration.

    Reads ``golem.yaml``, then applies any ``GOLEM_``-prefixed environment
    variable overrides. Environment variables take priority over YAML values.

    After loading, validates that every ``role_backends`` value references
    a key present in ``backends``.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        A validated GolemConfig instance.

    Raises:
        ConfigurationError: If any topology references a backend that is not
            defined in the ``backends`` section.
        pydantic.ValidationError: If required fields are missing or values
            are invalid.
    """
    # Build a subclass that closes over yaml_path to inject the custom source.
    yaml_path_captured = yaml_path

    class _ConfigWithYaml(GolemConfig):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            """Return settings sources with env vars taking priority over YAML.

            Args:
                settings_cls: The settings class being configured.
                init_settings: Source for constructor keyword arguments.
                env_settings: Source for environment variables.
                dotenv_settings: Source for .env file values.
                file_secret_settings: Source for file-based secrets.

            Returns:
                Tuple of settings sources in priority order (highest first).
            """
            return (
                env_settings,
                YamlSettingsSource(settings_cls, yaml_path_captured),
            )

    try:
        config = _ConfigWithYaml()
    except ValidationError as exc:
        _raise_for_missing_server_type(exc)
        raise

    # Validate that every role_backends value is a known backend key. A value
    # is a single name except for ``worker``, which is normalized to a list.
    for topology_name, topology in config.topologies.items():
        for role, backend_ref in topology.role_backends.items():
            names = backend_ref if isinstance(backend_ref, list) else [backend_ref]
            for backend_name in names:
                if backend_name not in config.backends:
                    raise ConfigurationError(
                        f"Topology '{topology_name}' role '{role}' references unknown "
                        f"backend '{backend_name}'. Known backends: "
                        f"{list(config.backends.keys())}"
                    )

    return config
