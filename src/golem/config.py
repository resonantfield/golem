"""Configuration models and YAML loader for Golem.

Loads ``golem.yaml`` at startup via a custom pydantic-settings source,
with environment variables (``GOLEM_`` prefix) taking priority.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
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
    """A single LLM backend endpoint (llama-server, vLLM, or another OpenAI-compatible server).

    Args:
        url: The backend's OpenAI-compatible base URL, normally ending in
            ``/v1`` (e.g. ``http://host:8080/v1``). Chat calls go to
            ``{url}/chat/completions``; health probes use the same URL with a
            trailing ``/v1`` removed.
        model_name: Model identifier as reported by the server.
        capabilities: Set of capability tags (e.g. ``{"text", "vision", "reasoning"}``).
            Only ``vision`` changes behavior: images are sent to a backend only
            when it is listed (see :attr:`vision`).
        server_type: The backend's server implementation, which selects the
            health-probe strategy: ``"llama-server"`` (launch with ``--metrics``
            for rich probing), ``"vllm"``, or ``"openai-generic"`` (liveness
            only). Required, with no default.
        mtp_enabled: Placeholder: meant to record whether multi-token
            prediction is enabled on this backend, but no code reads it; it is
            only shown on the status page.
        max_context_tokens: Context window in tokens. Shown on the status page
            and, on a research worker backend, used to time the worker's
            wrap-up reminder. Prompts are not truncated by it.
        max_predict_tokens: Placeholder: no code reads it and it is never sent
            with requests; it is only shown on the status page. Generation caps
            come from the research limits (``worker_turn_max_tokens``,
            ``finalize.max_tokens``, ``synthesis.max_tokens``,
            ``decision.max_tokens``) and a fixed repair cap; Quick sends no
            ``max_tokens``, so the server's own limit applies.
        reasoning_format: ``"deepseek"`` strips inline ``<think>...</think>``
            reasoning out of message content; any other value, or ``None``,
            leaves content as returned. Reasoning the server returns in a
            separate field (``reasoning`` or ``reasoning_content``) is read
            either way.
        slots: Number of concurrent in-flight LLM calls this backend can serve.
            One for an MTP llama-server (``--parallel 1``); higher for a backend
            that batches (e.g. vLLM). The research admission layer sizes its
            per-backend slot pool from this.
        llm_request_timeout_seconds: httpx timeout in seconds for chat calls to
            this backend, applied to each of connect, read, write and pool. Quick
            and research worker calls do not stream, so for them the read timeout
            bounds how long one generation may take; sized for long local
            generations, raise it for slow backends. Research supervisor calls
            stream with no read timeout and are bounded by
            ``limits.supervisor_stall_timeout_seconds`` instead; for them this
            value covers only connect, write and pool.
        supports_structured_output: Whether to send vLLM's ``structured_outputs``
            JSON-schema constraint on requests that carry a schema (only the
            research worker's finalize call does). No other structured-output
            form is sent, so enable it only for vLLM. When false, those requests
            go without the constraint and callers rely on tolerant parsing.
        thinking_off_kwargs: The ``chat_template_kwargs`` that disable thinking
            on this backend for a single request; both production serving
            stacks (vLLM and llama.cpp) honor ``{"enable_thinking": False}``.
            An empty dict means this backend cannot disable thinking per
            request; the finalize salvage retry then runs without the field.
        supports_thinking_budget: Whether this backend honors llama.cpp's
            per-request thinking cap (``reasoning_budget_tokens`` and
            ``reasoning_budget_message``). Only then are the research
            supervisor's configured thinking budgets sent. Allowed only with
            ``server_type: llama-server``; ``load_config`` rejects it elsewhere.
        max_images_per_request: How many images one request to this backend may
            carry, at least 1. The newest are kept and each older one is
            replaced by a short text. Set it to the server's own limit when
            that is lower.
        keep_thinking: Whether Quick and the research workers send the model's
            own thinking from the earlier steps of the same request back to this
            backend. It makes each later prompt longer.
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
    supports_thinking_budget: bool = False
    max_images_per_request: int = Field(default=4, ge=1)
    keep_thinking: bool = True

    @property
    def vision(self) -> bool:
        """Whether this backend is declared to accept images."""
        return "vision" in self.capabilities


class TopologyLimits(BaseModel):
    """Resource budget for a single request through a topology.

    Args:
        max_llm_calls: Maximum number of LLM calls allowed.
        max_tool_calls: Maximum number of tool calls allowed.
        max_total_tokens: Maximum total tokens (prompt + completion) allowed.
        max_wall_clock_seconds: Placeholder: parsed and shown on the status page
            but not enforced, because the ``react`` (Quick) topology sets no
            wall-clock deadline. Only the research topology enforces one
            (``ResearchLimits.max_wall_clock_seconds``).
    """

    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int = 10
    max_tool_calls: int = 20
    max_total_tokens: int = 50000
    max_wall_clock_seconds: int = 120


class ResearchRoleBudget(BaseModel):
    """Per-agent budget for one role in the research topology.

    Args:
        max_llm_calls: For a worker, the cap on research-loop turns (the
            finalize call and its retries are not counted). For the supervisor,
            checked only before each assess step, so decompose and synthesis
            always run and a run can end above it.
        max_tool_calls: For a worker, the cap on tool calls; a turn whose batch
            of tool calls would cross it ends the loop. Not read for the
            supervisor, which has no tools.
        max_total_tokens: Cumulative prompt plus completion tokens over the
            role's counted calls. A worker checks it between loop steps; the
            supervisor checks it with ``max_llm_calls`` before each assess step.
    """

    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int
    max_tool_calls: int
    max_total_tokens: int


class FinalizeSettings(BaseModel):
    """Parameters for the research worker's finalize call and its salvage retry.

    Replaces the former worker-module constants (temperature 0.2, max_tokens
    3000) with values for thinking mode: sampling matched to Qwen3 thinking
    mode and a larger completion cap. Reasoning tokens count against that cap,
    so a long reasoning trace can still use all of it; that is the
    ``REASONING_ONLY`` outcome the salvage retry handles.

    Args:
        max_tokens: Completion cap for a finalize call.
        temperature: Sampling temperature; matches the research loop.
        top_p: Nucleus sampling cap.
        top_k: Top-k sampling cap.
        presence_penalty: Qwen3 thinking-mode guidance against repetition.
        content_floor_chars: Below this an OK-shaped result is classified STUB.
        salvage_retry: Whether to retry once with thinking off when attempt 1
            classifies REASONING_ONLY or STUB.
        accept_valid_draft: Whether a complete draft that already follows the
            schema and clears ``content_floor_chars`` becomes the finding as it
            is, without a finalize call. Rewriting a valid draft loses detail.
        transcript_max_chars: Character limit for the transcript a finalize call
            is given; a longer one loses its oldest turns first. The default
            suits a 32K-token context window. Each picture that is sent, at most
            four, takes 20000 of them.
    """

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.0
    content_floor_chars: int = 400
    salvage_retry: bool = True
    accept_valid_draft: bool = True
    transcript_max_chars: int = Field(default=48000, gt=0)


def _check_thinking_budget(thinking_budget_tokens: int | None, max_tokens: int) -> None:
    """Reject a thinking budget that leaves no room for the answer.

    Args:
        thinking_budget_tokens: The configured thinking cap, or ``None``.
        max_tokens: The call's completion cap, which covers thinking plus answer.

    Raises:
        ValueError: If the thinking budget is not below ``max_tokens``.
    """
    if thinking_budget_tokens is not None and thinking_budget_tokens >= max_tokens:
        raise ValueError(
            f"thinking_budget_tokens ({thinking_budget_tokens}) must be less than "
            f"max_tokens ({max_tokens})"
        )


class SynthesisSettings(BaseModel):
    """Caps for the research synthesis call.

    Args:
        max_tokens: Completion cap for a synthesis call and for the citation
            repair call. It covers thinking plus the report, so a long
            reasoning trace can use all of it unless ``thinking_budget_tokens``
            bounds the thinking.
        thinking_budget_tokens: Cap on the thinking part alone; when it is
            reached the backend closes the reasoning and the model starts the
            report. ``None`` sends no separate cap. Sent only to a supervisor
            backend that declares ``supports_thinking_budget``. Must be below
            ``max_tokens``.
    """

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(default=16384, gt=0)
    thinking_budget_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _thinking_budget_below_cap(self) -> Self:
        """Require the thinking budget to leave room for the report."""
        _check_thinking_budget(self.thinking_budget_tokens, self.max_tokens)
        return self


class DecisionSettings(BaseModel):
    """Caps for the supervisor's decision calls (decompose and assess).

    Args:
        max_tokens: Completion cap for the first decompose or assess call,
            covering thinking plus the JSON answer. The JSON repair call keeps
            its own fixed, smaller cap.
        thinking_budget_tokens: Cap on the thinking part alone; ``None`` sends
            no separate cap. Sent only to a supervisor backend that declares
            ``supports_thinking_budget``. Must be below ``max_tokens``. The
            repair call sends the same budget, limited to half of its own cap.
    """

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(default=8192, gt=0)
    thinking_budget_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _thinking_budget_below_cap(self) -> Self:
        """Require the thinking budget to leave room for the answer."""
        _check_thinking_budget(self.thinking_budget_tokens, self.max_tokens)
        return self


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
        max_wall_clock_seconds: Wall-clock budget for the research phase,
            counted from when the request starts the run. It bounds slot waits,
            ends worker loops between turns, and stops assess from starting
            another round (assess also stops when under 120 s remain). Calls
            already running are not interrupted and synthesis is exempt, so the
            response can arrive after it.
        max_call_retries: Total attempts one research LLM call gets, the first
            included, before ``BackendsExhaustedError`` is raised. An unreachable
            backend (marked down, then failed over), a call timeout, or a stream
            stall each uses one attempt; a timed-out or stalled backend that a
            fresh probe does not show dead or stalled may be retried. 2 means
            one retry; 0 or 1 means a single attempt. HTTP error responses are
            not retried.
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
        synthesis: The synthesis call's caps.
        decision: The decompose and assess calls' caps.
        clarify: Whether the supervisor may ask the user one question instead of
            planning, when the query cannot be planned well without the answer.
            It never asks on a continuation or twice in a row.
        interim_report: Whether a streaming run sends a short interim report
            after the first round, written by the worker model while the
            supervisor assesses the findings.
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
    synthesis: SynthesisSettings = Field(default_factory=SynthesisSettings)
    decision: DecisionSettings = Field(default_factory=DecisionSettings)
    clarify: bool = True
    interim_report: bool = True


class TopologyConfig(BaseModel):
    """How a topology maps roles to backends.

    Args:
        display_name: The model id this topology is listed under in
            ``/v1/models``, so the name chat clients such as Open WebUI show and
            send. A request's ``model`` may be the topology key or this name;
            uniqueness is not checked.
        builder: Which graph to build: ``"react"`` (Quick) or ``"research"``. Any
            other value is skipped at startup with a log line; the topology is
            still listed in ``/v1/models``, but requests to it get HTTP 400.
        stream_thinking: Whether to stream reasoning traces to the user as
            status events. React streams the agent's reasoning each turn;
            research streams each worker's reasoning each loop turn and never
            the supervisor's (decompose, assess and synthesis show status lines
            instead).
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
    """Bind address and port, read only by the ``python -m golem`` entry point.

    The container image's CMD and ``make serve`` start uvicorn with
    ``--host 0.0.0.0 --port 8100`` and ignore these.

    Args:
        host: Host address ``python -m golem`` binds to.
        port: Port ``python -m golem`` listens on.
    """

    host: str = "0.0.0.0"
    port: int = 8100


class TracingExportConfig(BaseModel):
    """Batching parameters for the background trace exporter.

    One span can carry hundreds of kilobytes of content, so the queue is
    bounded to cap memory while the trace store is unreachable and batches are
    small to keep each export request modest.

    Args:
        max_queue_size: Finished spans held for export; when full, the oldest
            waiting span is dropped.
        max_batch_size: Spans sent per export request. Must not exceed
            ``max_queue_size``; ``load_config`` rejects a larger value.
        schedule_delay_ms: Milliseconds between export rounds.
        timeout_seconds: Time one export request may take, retries included.
    """

    model_config = ConfigDict(extra="forbid")

    max_queue_size: int = Field(default=512, ge=16)
    max_batch_size: int = Field(default=16, ge=1)
    schedule_delay_ms: int = Field(default=2000, ge=100)
    timeout_seconds: float = Field(default=10.0, gt=0)


class TracingConfig(BaseModel):
    """OpenTelemetry trace export to an OTLP/HTTP endpoint (Phoenix).

    Args:
        enabled: The startup value of the runtime tracing switch. Requires
            ``endpoint``.
        endpoint: Full OTLP/HTTP traces URL, e.g.
            ``http://phoenix:6006/v1/traces``. ``None`` makes tracing
            unavailable: nothing is ever traced and the switch is hidden.
        api_key_env: NAME of the environment variable holding the bearer token.
            The token itself never goes in golem.yaml, because the status page
            renders every config value without auth.
        project: Project that switch-on traces are sent to.
        eval_project: Project that header-forced traces are sent to.
        max_attribute_chars: Per-attribute size cap; a longer value is cut with
            a visible marker.
        export: Batching parameters for the background exporter.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    endpoint: str | None = None
    api_key_env: str = "PHOENIX_API_KEY"
    project: str = "golem"
    eval_project: str = "golem-evals"
    max_attribute_chars: int = Field(default=262_144, ge=1024)
    export: TracingExportConfig = Field(default_factory=TracingExportConfig)

    @field_validator("endpoint")
    @classmethod
    def _require_http_scheme(cls, value: str | None) -> str | None:
        """Reject an endpoint that is not an http or https URL.

        Args:
            value: The configured endpoint, or ``None``.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value does not start with ``http://`` or
                ``https://``.
        """
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError("endpoint must start with http:// or https://")
        return value


class ObservabilityConfig(BaseModel):
    """Observability settings.

    Args:
        tracing: Trace export settings.
    """

    model_config = ConfigDict(extra="forbid")

    tracing: TracingConfig = Field(default_factory=TracingConfig)


class GolemConfig(BaseSettings):
    """Root configuration. Loaded from golem.yaml at startup.

    Args:
        backends: Mapping of backend name to BackendConfig.
        topologies: Mapping of topology name to TopologyConfig.
        personas_dir: Placeholder reserved for the planned collaborative
            topology's persona library; no code reads it. It is only shown on
            the status page.
        tools_manifest: Dotted import paths for tool classes to register.
        project_context_file: Path to the golem.md project context file.
        timezone: IANA name of the timezone whose date the system prompts state,
            for example ``"America/New_York"`` (``GOLEM_TIMEZONE``). An unknown
            name is rejected by :func:`load_config`.
        log_level: Root logging level (e.g. ``"INFO"``, ``"DEBUG"``): it applies
            to Golem and to every library logger without its own level. The
            ``httpx``, ``httpcore`` and ``uvicorn.access`` loggers follow
            ``log_third_party_level`` instead, and the trafilatura extraction
            loggers are pinned to ERROR. An unrecognized name falls back to INFO
            (``GOLEM_LOG_LEVEL``).
        log_format: Log renderer: ``"auto"`` (console at DEBUG, JSON otherwise),
            ``"json"``, or ``"console"`` (``GOLEM_LOG_FORMAT``).
        log_third_party_level: Level for the chatty ``httpx``/``httpcore``/
            ``uvicorn.access`` loggers, independent of ``log_level``. ``"WARNING"``
            keeps them quiet; ``"INFO"`` adds httpx's request lines, with each
            URL's query string redacted; ``"DEBUG"`` also includes the httpcore
            firehose (``GOLEM_LOG_THIRD_PARTY_LEVEL``).
        server: Bind address and port for ``python -m golem``.
        health_interval: Seconds between periodic health probes
            (``GOLEM_HEALTH_INTERVAL``).
        health_timeout: Per-probe timeout for the health monitor in seconds
            (``GOLEM_HEALTH_TIMEOUT``).
        observability: Trace export settings (``GOLEM_OBSERVABILITY`` as a JSON
            object).
    """

    backends: dict[str, BackendConfig]
    topologies: dict[str, TopologyConfig]
    personas_dir: Path = Path("personas")
    tools_manifest: list[str] = []
    project_context_file: Path | None = Path("golem.md")
    timezone: str = "UTC"
    log_level: str = "INFO"
    log_format: Literal["auto", "json", "console"] = "auto"
    log_third_party_level: str = "WARNING"
    server: ServerConfig = ServerConfig()
    observability: ObservabilityConfig = ObservabilityConfig()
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
            defined in the ``backends`` section, a backend other than a
            llama-server declares ``supports_thinking_budget``, ``timezone`` is
            not a known IANA name, tracing is enabled with no endpoint, or the
            trace export batch size exceeds the queue size.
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

    # The thinking cap is sent as llama.cpp request fields; no other server
    # type is known to honor them, so the flag elsewhere is a config mistake.
    for backend_name, backend in config.backends.items():
        if backend.supports_thinking_budget and backend.server_type != "llama-server":
            raise ConfigurationError(
                f"Backend '{backend_name}' sets supports_thinking_budget but its "
                f"server_type is '{backend.server_type}'. The thinking budget is only "
                "supported with server_type 'llama-server'."
            )

    try:
        ZoneInfo(config.timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        # ValueError covers names that are not a valid relative key, such as an
        # empty string or an absolute path.
        raise ConfigurationError(
            f"timezone {config.timezone!r} is not a known IANA timezone name. Use a "
            "name such as 'UTC' or 'America/New_York'."
        ) from exc

    tracing = config.observability.tracing
    if tracing.enabled and tracing.endpoint is None:
        raise ConfigurationError(
            "observability.tracing.enabled is true but observability.tracing.endpoint "
            "is not set. Set the endpoint to the OTLP/HTTP traces URL, or disable tracing."
        )
    # Checked here, endpoint or not, so a bad pair fails at load with both keys
    # named. Otherwise the OpenTelemetry SDK raises a bare ValueError at
    # startup, and only once an endpoint is configured.
    export = tracing.export
    if export.max_batch_size > export.max_queue_size:
        raise ConfigurationError(
            f"observability.tracing.export.max_batch_size ({export.max_batch_size}) is "
            f"larger than observability.tracing.export.max_queue_size "
            f"({export.max_queue_size}). Lower the batch size or raise the queue size."
        )

    return config
