"""FastAPI application factory and endpoint definitions."""

import asyncio
import logging
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError
from starlette.types import Send

from golem import tracing
from golem.agent.nodes import offers_view_image
from golem.agent.prompts import current_date_line, resolve_golem_md
from golem.agent.research.conversation import previous_exchange
from golem.agent.research.graph import parse_continuation, research_recursion_limit
from golem.agent.research.worker import _message_text
from golem.agent.state import BudgetUsage
from golem.api.dependencies import get_graph, setup_dependencies, teardown_dependencies
from golem.api.error_reply import (
    CORRELATION_ID_STATE_KEY,
    record_in_scope_state,
    request_error_handler,
    unexpected_error_handler,
    validation_error_handler,
)
from golem.api.failures import (
    RUN_FAILURE_TYPES,
    classify_failure,
    failure_chat_text,
    failure_response,
    log_run_failed,
    mark_failure_on_root,
)
from golem.api.graph_run import GraphRun
from golem.api.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    GolemRunSummary,
    HealthResponse,
    ModelObject,
    TracedChatCompletionResponse,
)
from golem.api.run_trace import (
    config_sha256,
    request_attributes,
    summarize_run,
    summary_attributes,
    usage_attributes,
)
from golem.api.status_page import TracingStatus, render_status_page
from golem.api.streaming import (
    CompletionEnvelope,
    final_answer_text,
    format_done,
    format_interim_report,
    format_status_event,
    format_token,
    format_usage_chunk,
    neutralize_reasoning_tags,
)
from golem.api.tracing_middleware import TracingMiddleware
from golem.config import (
    ConfigSource,
    GolemConfig,
    ResearchLimits,
    TopologyConfig,
    describe_config_source,
    load_config,
)
from golem.exceptions import InvalidRequestError, ModelNotFoundError
from golem.health.monitor import HealthMonitor
from golem.llm.usage import UsageTally, activate_usage_tally, deactivate_usage_tally
from golem.logging_config import configure_logging
from golem.status import StatusEvent, current_correlation_id, new_correlation_id
from golem.tools.provenance import activate, deactivate
from golem.tracing import TraceMode, TracingRuntime
from golem.urls import extract_user_urls

logger = logging.getLogger(__name__)

# An SSE comment line (starts with ':'). Clients ignore it for content but it
# keeps the connection alive; used to collapse repeated heartbeat status lines to
# a single visible line per phase.
_SSE_KEEPALIVE = ": keepalive\n\n"
# How much of the previous exchange a research follow-up shows the planner.
_PREVIOUS_QUESTION_MAX_CHARS = 4_000
_PREVIOUS_ANSWER_MAX_CHARS = 120_000
_SOURCES_HEADING_RE = re.compile(r"^## Sources[ \t]*$", re.MULTILINE)

# Minimal ASGI type aliases. Pure ASGI (not BaseHTTPMiddleware) so the bound
# correlation ID propagates into the endpoint, graph nodes, and SSE generator,
# which all run in the same context as the middleware.
ASGIScope = dict[str, Any]
ASGIMessage = dict[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]]


class CorrelationIdMiddleware:
    """Bind a request-scoped correlation ID for structured logging.

    Pure ASGI middleware: the downstream app is awaited in the same context
    as the binding, so the ID is visible to the endpoint, the graph nodes,
    and the SSE generator. ``BaseHTTPMiddleware`` is deliberately avoided
    because it runs the downstream in a separate task, which breaks
    contextvar propagation for streaming responses.

    For each HTTP request, reuses an inbound ``x-request-id`` or
    ``x-correlation-id`` header when present, otherwise generates a fresh
    UUID7. The ID is bound via ``structlog.contextvars`` so every log record
    routed through structlog during the request carries it, and is cleared
    afterwards so it never leaks across requests on the same worker. It is
    also recorded in the ASGI scope state, where the unexpected-error handler
    reads it to put ``x-request-id`` on a 500 reply. An
    unhandled exception escapes after the clear, so uvicorn's error line for it
    carries no ID.

    Args:
        app: The downstream ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        """Bind the correlation ID, await the downstream app, then clear it."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        cid = self._resolve_id(scope)
        # For the unexpected-error reply, which is sent from outside this
        # middleware and so never passes _send_with_header below.
        record_in_scope_state(scope, CORRELATION_ID_STATE_KEY, cid)

        async def _send_with_header(message: ASGIMessage) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", cid.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        structlog.contextvars.bind_contextvars(correlation_id=cid)
        try:
            await self._app(scope, receive, _send_with_header)
        finally:
            structlog.contextvars.clear_contextvars()

    @staticmethod
    def _resolve_id(scope: ASGIScope) -> str:
        """Return an inbound request/correlation ID header, or a new one."""
        for raw_name, raw_value in scope.get("headers", []):
            if raw_name in (b"x-request-id", b"x-correlation-id"):
                value: str = raw_value.decode("latin-1").strip()
                if value:
                    return value
        return new_correlation_id()


def _convert_messages(raw: list[dict[str, Any]]) -> list[Any]:  # noqa: ANN401
    """Convert OpenAI-format message dicts to langchain-core message objects.

    Only ``user``, ``assistant``, and ``system`` roles are converted; others
    (``tool``) are skipped, as is an assistant turn with no text. Golem's own
    status lines are removed from assistant turns (see ``_convert_message``).
    The whole converted history is returned. Quick sends all of it to the
    model; Research reads the latest user turn plus the previous exchange or a
    carried-forward report (see ``_seed_research_state``).

    Args:
        raw: List of OpenAI-format message dicts.

    Returns:
        List of langchain-core ``BaseMessage`` instances.

    Raises:
        InvalidRequestError: If a message's content is neither a string nor a
            list of content parts; the error names the message's index.
    """
    result: list[BaseMessage] = []
    cleaned = 0
    for index, msg in enumerate(raw):
        try:
            converted = _convert_message(msg)
        except ValidationError as exc:
            # langchain-core message models reject content that is not a string
            # or a list of parts (a number, a bool, a bare object). The
            # pydantic error would echo the input, so only the index is named.
            raise InvalidRequestError(
                f"messages[{index}].content: must be a string or a list of content parts.",
                param="messages",
            ) from exc
        if converted is not None:
            result.append(converted)
        original = msg.get("content")
        if (
            msg.get("role") == "assistant"
            and isinstance(original, str)
            and original != (converted.content if converted is not None else "")
        ):
            cleaned += 1
    # The count only: the text is the user's conversation.
    logger.debug("assistant history cleaned", extra={"assistant_turns_cleaned": cleaned})
    return result


def _convert_message(msg: dict[str, Any]) -> BaseMessage | None:  # noqa: ANN401
    """Convert one OpenAI-format message dict, or return ``None`` to drop it.

    A streamed reply comes back with its status lines in front of the answer.
    They are removed from an assistant turn's text here, before any topology
    reads the history, so a model never sees them as something it said.
    Assistant content that is a list of parts, and every user and system turn,
    passes unchanged.

    Args:
        msg: One OpenAI-format message dict.

    Returns:
        The langchain-core message, or ``None`` for a role that is not
        converted and for an assistant turn with no text, one that holds
        only status lines included.

    Raises:
        pydantic.ValidationError: If the content has a type the message
            models do not accept.
    """
    role = msg.get("role", "")
    # The OpenAI format allows an explicit ``"content": null``.
    # ``.get(key, default)`` only covers a missing key, and langchain-core
    # messages reject None, so normalize null too.
    content = msg.get("content")
    if content is None:
        content = ""
    if role == "user":
        return HumanMessage(content=content)
    if role == "assistant":
        # A text-less assistant turn is a client-side tool call (Open WebUI
        # appends one after the latest user turn to preload memories,
        # skills, or knowledge). Golem does not replay client tool calls and
        # already drops their ``tool`` results, and an empty assistant turn
        # would trail the user's question and shadow the research
        # continuation marker, which only the latest assistant turn carries.
        if isinstance(content, str):
            content = final_answer_text(content)
        if not content:
            return None
        return AIMessage(content=content)
    if role == "system":
        return SystemMessage(content=content)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: configure logging, build clients and graphs. Shutdown: close clients.

    Config is loaded here so logging is configured from ``log_level`` before any
    component logs. This is the entry point the container uses (uvicorn
    ``--factory``); the ``python -m golem`` entry point also configures logging
    before serving, and ``configure_logging`` is idempotent, so configuring twice
    is harmless.

    Args:
        app: The FastAPI application instance.

    Yields:
        Control to the running application.
    """
    yaml_path = Path("golem.yaml")
    config_source = describe_config_source(yaml_path)
    config_digest = config_sha256(yaml_path)
    config = load_config(yaml_path)
    configure_logging(
        config.log_level,
        log_format=config.log_format,
        third_party_level=config.log_third_party_level,
    )
    await setup_dependencies(
        app, config=config, config_source=config_source, config_sha256=config_digest
    )
    logger.info("Golem startup complete")
    yield
    await teardown_dependencies(app)
    logger.info("Golem shutdown complete")


def _supervisor_backends(app: FastAPI) -> frozenset[str]:
    """Return the backend names used in a ``supervisor`` role across topologies.

    The status page flags a nonzero waiting count on these backends. A research
    topology admits at most ``slots`` calls to each backend at once, so a queue
    there means the backend got more concurrent calls than it serves: calls from
    outside that one admission pool (a Quick topology on the same backend, which
    bypasses admission, or a second research topology sharing it), more
    configured ``slots`` than the server has, or a double-dispatch. Returns an
    empty set if no config is present yet.

    Args:
        app: The FastAPI application instance.

    Returns:
        The set of supervisor backend names.
    """
    config: GolemConfig | None = getattr(app.state, "golem_config", None)
    if config is None:
        return frozenset()
    names: set[str] = set()
    for topology in config.topologies.values():
        ref = topology.role_backends.get("supervisor")
        if isinstance(ref, str):
            names.add(ref)
        elif isinstance(ref, list):
            names.update(ref)
    return frozenset(names)


def create_app(config: GolemConfig | None = None) -> FastAPI:
    """Factory function for the FastAPI application.

    Args:
        config: Pre-built config for testing. When ``None``, config is
            loaded from ``golem.yaml`` during the lifespan startup.

    Returns:
        A configured FastAPI instance with all routes registered.
    """
    if config is not None:

        @asynccontextmanager
        async def _test_lifespan(app: FastAPI) -> AsyncIterator[None]:
            await setup_dependencies(app, config=config)
            yield
            await teardown_dependencies(app)

        app = FastAPI(title="Golem", lifespan=_test_lifespan)
    else:
        app = FastAPI(title="Golem", lifespan=lifespan)

    # Starlette runs the middleware added last outermost. The tracing middleware
    # must run inside the correlation-id one, so the correlation id is already
    # bound when the root span is opened.
    app.add_middleware(TracingMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    # Every error reply Golem writes has the OpenAI error shape. FastAPI hands
    # a handler registered for Exception to Starlette's outermost
    # ServerErrorMiddleware, which sends its reply and then re-raises, so the
    # server still logs the exception. The other three run inside both
    # middlewares above. HTTPException keeps FastAPI's handler, which leaves
    # Starlette's own 404 (unknown path) and 405 as they are.
    app.add_exception_handler(Exception, unexpected_error_handler)
    app.add_exception_handler(ModelNotFoundError, request_error_handler)
    app.add_exception_handler(InvalidRequestError, request_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    # -------------------------------------------------------------------------
    # Health
    # -------------------------------------------------------------------------

    @app.get("/health")
    async def health(request: Request) -> HealthResponse:
        """Return 200 with cached component health from the monitor.

        Always returns HTTP 200 (this is a liveness endpoint the container
        HEALTHCHECK relies on). ``status`` is ``"degraded"`` only when a backend
        is not available (unavailable or not yet probed); a down tool is shown in
        ``components`` but does not flip it.
        """
        monitor: HealthMonitor | None = getattr(request.app.state, "health_monitor", None)
        if monitor is None:
            return HealthResponse(status="ok", components={})
        return HealthResponse(
            status="degraded" if monitor.is_degraded() else "ok",
            components=monitor.components(),
        )

    # -------------------------------------------------------------------------
    # Status page (human-facing; kept out of the OpenAPI schema)
    # -------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def status_page(request: Request) -> HTMLResponse:
        """Render the human-facing HTML status page from the monitor and config.

        Auto-refreshes client-side via an HTML meta refresh at half the probe
        interval. Reads the same monitor off ``app.state`` that ``/health``
        uses, plus the loaded config and where it came from; renders an empty
        health view if the monitor is not yet present.
        """
        monitor: HealthMonitor | None = getattr(request.app.state, "health_monitor", None)
        config: GolemConfig | None = getattr(request.app.state, "golem_config", None)
        config_source: ConfigSource | None = getattr(request.app.state, "config_source", None)
        runtime: TracingRuntime | None = getattr(request.app.state, "tracing", None)
        tracing_status = TracingStatus.from_runtime(runtime) if runtime is not None else None
        now = datetime.now(UTC)
        if monitor is None:
            body = render_status_page(
                degraded=False,
                backends={},
                tools={},
                now=now,
                config=config,
                config_source=config_source,
                tracing=tracing_status,
            )
        else:
            body = render_status_page(
                degraded=monitor.is_degraded(),
                backends=monitor.backend_rows(),
                tools=monitor.tool_components(),
                now=now,
                supervisor_backends=_supervisor_backends(request.app),
                config=config,
                config_source=config_source,
                tracing=tracing_status,
            )
        return HTMLResponse(body)

    # -------------------------------------------------------------------------
    # Tracing switch (the status page's form buttons post here; no auth)
    # -------------------------------------------------------------------------

    def _switch_tracing(request: Request, *, enabled: bool) -> Response:
        """Flip the runtime tracing switch and send the browser back to the page.

        Args:
            request: The request, for ``app.state``.
            enabled: The new switch state.

        Returns:
            A 303 redirect to the status page, or 409 with a one-line reason
            when no trace endpoint is configured.
        """
        runtime: TracingRuntime | None = getattr(request.app.state, "tracing", None)
        if runtime is None or not runtime.available:
            return PlainTextResponse(
                "Tracing is not configured: set observability.tracing.endpoint in golem.yaml.",
                status_code=409,
            )
        runtime.set_enabled(enabled)
        logger.info("tracing switched on" if enabled else "tracing switched off")
        if enabled:
            # Held on app.state so the task is not garbage-collected mid-flight
            # and teardown can cancel it.
            request.app.state.tracing_check_task = asyncio.create_task(runtime.check_endpoint())
        return RedirectResponse("/", status_code=303)

    @app.post("/tracing/on", include_in_schema=False)
    async def tracing_on(request: Request) -> Response:
        """Turn tracing on until the next restart, then redirect to the status page."""
        return _switch_tracing(request, enabled=True)

    @app.post("/tracing/off", include_in_schema=False)
    async def tracing_off(request: Request) -> Response:
        """Turn tracing off until the next restart, then redirect to the status page."""
        return _switch_tracing(request, enabled=False)

    # -------------------------------------------------------------------------
    # Models
    # -------------------------------------------------------------------------

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:  # noqa: ANN401
        """Return available topologies as OpenAI-compatible model objects.

        Returns:
            OpenAI ``/v1/models`` compatible response dict.
        """
        cfg: GolemConfig = request.app.state.golem_config
        objects = [ModelObject(id=topology.display_name) for topology in cfg.topologies.values()]
        return {"object": "list", "data": [m.model_dump() for m in objects]}

    # -------------------------------------------------------------------------
    # Chat completions
    # -------------------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
    ) -> Any:  # noqa: ANN401
        """Handle a chat completion request.

        Supports both streaming (SSE) and blocking modes. The ``model``
        field selects the topology by display name or internal key.

        Args:
            body: The parsed request body.
            request: The raw FastAPI request (for app.state access).

        Returns:
            ``StreamingResponse`` for SSE, or a ``ChatCompletionResponse``
            for blocking requests. A blocking run that ends in one of
            ``RUN_FAILURE_TYPES`` returns a JSON error reply in the OpenAI
            shape instead (see :mod:`golem.api.failures`).
        """
        started = time.perf_counter()
        cfg: GolemConfig = request.app.state.golem_config

        # Resolve model name: try the internal key first, then display_name.
        topology_key = _resolve_topology(cfg, body.model)
        topology = cfg.topologies[topology_key]
        tracing.rename(tracing.REQUEST_SCOPE, f"golem.{topology_key}")
        graph = get_graph(request.app, topology_key)

        # Reuse the ID the middleware bound for logging so logs, agent state,
        # and status events all share one correlation ID.
        correlation_id = current_correlation_id()
        messages = _convert_messages(body.messages)
        if not messages:
            raise InvalidRequestError("No messages provided.", param="messages")
        user_urls = react_user_urls(messages)
        # Research decides this per worker, like its registry.
        view_image = topology.builder != "research" and _quick_offers_view_image(
            request.app, cfg, topology
        )
        # Once per request, carried in state: every call of a run states the
        # same date, even when the run crosses midnight.
        date_line = current_date_line(cfg.timezone)

        # The research topology runs over ResearchState with a per-run golem.md
        # snapshot, a wall-clock deadline, and a recursion limit sized to its
        # round cap; every other (react) topology runs over the flat AgentState.
        # Both read the final answer the same way: result["messages"][-1].
        recursion_limit: int | None = None
        if topology.builder == "research" and isinstance(topology.limits, ResearchLimits):
            golem_md = resolve_golem_md(cfg.project_context_file)
            initial_state = _seed_research_state(
                messages,
                topology.limits,
                correlation_id,
                golem_md,
                date_line,
                stream=body.stream,
            )
            recursion_limit = research_recursion_limit(topology.limits)
        else:
            initial_budget: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
            initial_state = {
                "messages": messages,
                "status_updates": [],
                "correlation_id": correlation_id,
                "date_line": date_line,
                "budget_usage": initial_budget,
            }
        # The checkpointer thread_id is a fresh server-generated id per
        # invocation, never the client-supplied correlation id. State identity
        # must not be client-controllable: a reused x-request-id must not alias a
        # live MemorySaver thread (the degrade-then-research state bleed). The
        # correlation id stays the observability label; these are separate
        # concepts and both are kept.
        thread_id = new_correlation_id()
        # One invoke event per graph run: keys only, never values, so a state-bleed
        # variant can be read off a single log line.
        logger.info(
            "graph invoke",
            extra={
                "thread_id": thread_id,
                "topology": topology_key,
                "state_keys": sorted(initial_state.keys()),
            },
        )

        if tracing.is_active():
            tracing.annotate(
                tracing.REQUEST_SCOPE,
                request_attributes(
                    cfg=cfg,
                    topology_key=topology_key,
                    request_messages=body.messages,
                    stream=body.stream,
                    thread_id=thread_id,
                    monitor=getattr(request.app.state, "health_monitor", None),
                    config_digest=getattr(request.app.state, "config_sha256", None),
                ),
            )

        completion_id = f"chatcmpl-{correlation_id}"

        if body.stream:
            # The usage chunk is sent only when the client asked for it, as
            # OpenAI does: a client that never set include_usage may index
            # choices[0] on every chunk, and the usage chunk's choices is empty.
            include_usage = (
                body.stream_options is not None and body.stream_options.include_usage is True
            )
            usage_envelope = (
                CompletionEnvelope(id=completion_id, created=int(time.time()), model=body.model)
                if include_usage
                else None
            )
            return _GraphStreamingResponse(
                _stream_graph(
                    graph,
                    initial_state,
                    thread_id,
                    correlation_id,
                    recursion_limit=recursion_limit,
                    user_urls=None if topology.builder == "research" else user_urls,
                    view_image=view_image,
                    usage_envelope=usage_envelope,
                ),
                media_type="text/event-stream",
            )

        # Blocking mode
        config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if recursion_limit is not None:
            config["recursion_limit"] = recursion_limit
        # Research seeds its registry per worker (each round dispatches its own);
        # ReAct has no such boundary, so the whole run shares one registry
        # installed here. A ContextVar set inside a graph node would not survive
        # to the next node, and ReAct records a search in one tools turn and
        # fetches in a later one.
        react_token = (
            None if topology.builder == "research" else activate(user_urls, view_image=view_image)
        )
        # The usage tally, unlike the registry, is one per request for both
        # topologies: every LLM call of the run, research workers included,
        # records into it.
        usage_tally, usage_token = activate_usage_tally()
        run = GraphRun(graph, config, thread_id=thread_id, correlation_id=correlation_id)
        try:
            result = await run.invoke(initial_state)
        except RUN_FAILURE_TYPES as exc:
            # An expected way for a run to end: a backend refused, failed, timed
            # out or could not be reached. Nothing has been sent yet, so the
            # caller gets a JSON error with a fitting status. Anything outside
            # these types is a bug and takes the unexpected-error path.
            failure = classify_failure(exc)
            log_run_failed(exc, failure)
            tracing.record_exception(exc, scope=tracing.REQUEST_SCOPE)
            mark_failure_on_root(failure)
            return failure_response(failure)
        finally:
            run.close()
            _log_request_usage(usage_tally, correlation_id=correlation_id, thread_id=thread_id)
            if tracing.is_active():
                tracing.annotate(tracing.REQUEST_SCOPE, usage_attributes(usage_tally))
            deactivate_usage_tally(usage_token)
            if react_token is not None:
                deactivate(react_token)
        # One summary feeds both the root span and the response block, so the
        # two cannot disagree. Built only for a traced request.
        run_summary = summarize_run(result) if tracing.is_active() else None
        if run_summary is not None:
            tracing.annotate(tracing.REQUEST_SCOPE, summary_attributes(run_summary))
        final_message = result["messages"][-1]
        content: str = final_message.content if hasattr(final_message, "content") else ""
        # Same neutralization the streaming path applies in format_token, so
        # both modes return the same text.
        content = neutralize_reasoning_tags(content)

        # Usage is always reported on a blocking response, as OpenAI does; there
        # is no opt-in for it (stream_options applies only to streaming).
        choices = [ChatCompletionChoice(message={"role": "assistant", "content": content})]
        usage = CompletionUsage.from_token_usage(usage_tally.snapshot())
        trace_id = tracing.current_trace_id()
        # Eval mode means the request was forced with x-golem-trace and traced.
        # Only then does the response carry the run summary; every other
        # response keeps the plain shape, so Open WebUI never sees the field.
        if (
            run_summary is not None
            and trace_id is not None
            and tracing.current_mode() is TraceMode.EVAL
        ):
            return TracedChatCompletionResponse(
                id=completion_id,
                model=body.model,
                choices=choices,
                usage=usage,
                golem=GolemRunSummary(
                    trace_id=trace_id,
                    topology=topology_key,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    direct=run_summary.direct,
                    rounds=run_summary.rounds,
                    stop_reason=run_summary.stop_reason,
                    stopped_on_limit=run_summary.stopped_on_limit,
                    report_outcome=run_summary.report_outcome,
                    findings=run_summary.findings,
                    usage=usage,
                    llm_calls=usage_tally.llm_calls,
                    calls_without_usage=usage_tally.calls_without_usage,
                ),
            )
        return ChatCompletionResponse(
            id=completion_id, model=body.model, choices=choices, usage=usage
        )

    return app


def _limit_text(text: str, max_chars: int) -> str:
    """Return ``text`` cut to ``max_chars`` at a line break.

    Args:
        text: The text to limit.
        max_chars: The most characters to keep.

    Returns:
        ``text`` unchanged when it fits, otherwise its whole lines that fit, or
        its first ``max_chars`` characters when the first line alone is longer.
    """
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars + 1)
    return text[: cut if cut > 0 else max_chars]


def _limit_answer(text: str) -> str:
    """Return an earlier answer limited in length, with its source list whole.

    A follow-up may ask about any of the sources, so the text before the last
    ``## Sources`` heading gives way first.

    Args:
        text: The earlier answer.

    Returns:
        ``text`` unchanged when it fits. Otherwise its beginning, cut at a line
        break, and everything from that heading on. Without such a heading, or
        when that part alone is over the limit, ``text`` cut from the end.
    """
    if len(text) <= _PREVIOUS_ANSWER_MAX_CHARS:
        return text
    headings = list(_SOURCES_HEADING_RE.finditer(text))
    if headings:
        start = headings[-1].start()
        room = _PREVIOUS_ANSWER_MAX_CHARS - (len(text) - start) - len("\n\n")
        if room >= 0:
            return f"{_limit_text(text[:start], room).rstrip()}\n\n{text[start:]}"
    return _limit_text(text, _PREVIOUS_ANSWER_MAX_CHARS)


def _seed_research_state(
    messages: list[BaseMessage],
    limits: ResearchLimits,
    correlation_id: str,
    golem_md: str,
    date_line: str = "",
    *,
    stream: bool = False,
) -> dict[str, Any]:
    """Seed the initial ``ResearchState`` for a research run.

    Sets the wall-clock deadline on the running loop's clock (the same base the
    admission layer waits against), zeroes the supervisor budget and round, and
    carries the per-run golem.md snapshot so every node and worker reads one
    consistent project context.

    Continuation is detected from the request history: when the latest assistant
    turn carries the continuation marker (a prior run that stopped at a limit),
    the prior report is carried forward as decompose context and only the new
    user turn is kept as the query, so context stays bounded. Budgets, deadline,
    round, and findings always start fresh, so each continuation is its own
    bounded run. A request without the marker seeds a fresh run; when an earlier
    question was answered in the conversation, that question and its answer are
    seeded too, so decompose can tell what a follow-up refers to.

    Args:
        messages: The converted request messages (the conversation history).
        limits: The research topology's nested limits.
        correlation_id: The request's correlation id.
        golem_md: The resolved golem.md snapshot for this run.
        date_line: The request's date line, or ``""`` for none.
        stream: Whether the reply is streamed. Only a streamed run can send an
            interim report.

    Returns:
        A fully populated ``ResearchState`` as a plain dict.
    """
    deadline = asyncio.get_running_loop().time() + limits.max_wall_clock_seconds
    carry_forward = parse_continuation(messages)
    if carry_forward is not None:
        latest_user = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        seeded_messages = [latest_user] if latest_user is not None else messages
        exchange = None
    else:
        seeded_messages = messages
        exchange = previous_exchange(messages)
    previous_question: str | None = None
    previous_answer: str | None = None
    if exchange is not None:
        previous_question = _limit_text(exchange[0], _PREVIOUS_QUESTION_MAX_CHARS)
        previous_answer = _limit_answer(exchange[1])
    return {
        "messages": seeded_messages,
        "findings": [],
        "plan": None,
        "direct": False,
        "round": 0,
        "deadline": deadline,
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
        "stopped_on_limit": False,
        "stop_reason": None,
        "report": None,
        "report_outcome": None,
        "carry_forward": carry_forward,
        "previous_question": previous_question,
        "previous_answer": previous_answer,
        "interim_requested": stream and limits.interim_report,
        "query_context": None,
        "earlier_pictures": [],
        "correlation_id": correlation_id,
        "golem_md": golem_md,
        "date_line": date_line,
        "status_updates": [],
    }


def react_user_urls(messages: Sequence[BaseMessage]) -> list[str]:
    """Return the URLs to attribute to the user for a ReAct run.

    Reads every human turn, not just the latest: ReAct is multi-turn, so a URL
    pasted in turn 1 and followed up on in turn 4 must still classify as ``USER``
    when it is fetched. This deliberately differs from the research topology,
    which seeds from what its planner reads: the latest query plus the previous
    exchange or the carried-forward report. Only the text of a turn is read: an
    attached image's address or data is not a link the user gave.

    Args:
        messages: The converted request messages (full conversation history).

    Returns:
        The URLs to seed the provenance registry with, deduplicated in order.
    """
    urls: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, HumanMessage):
            continue
        for url in extract_user_urls(_message_text(message)):
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def _quick_offers_view_image(app: FastAPI, config: GolemConfig, topology: TopologyConfig) -> bool:
    """Return whether a ReAct topology's model is offered ``view_image``.

    Args:
        app: The application, which holds the tool registry.
        config: The loaded Golem config.
        topology: The ReAct topology.

    Returns:
        The same answer the graph builder reached at startup.
    """
    backend = topology.role_backends["default"]
    # The builder has refused a list already; this narrows the type.
    if not isinstance(backend, str):
        return False
    return offers_view_image(
        app.state.registry, vision="vision" in config.backends[backend].capabilities
    )


def _resolve_topology(config: GolemConfig, model_name: str) -> str:
    """Resolve an OpenAI model name to a topology key.

    Checks internal keys first, then display names.

    Args:
        config: The loaded Golem config.
        model_name: The ``model`` field from the request.

    Returns:
        The internal topology key.

    Raises:
        ModelNotFoundError: If no matching topology is found (answered 404).
    """
    if model_name in config.topologies:
        return model_name
    for key, topology in config.topologies.items():
        if topology.display_name == model_name:
            return key
    raise ModelNotFoundError(f"Model '{model_name}' not found.")


class _GraphStreamingResponse(StreamingResponse):
    """A streaming response that closes its body when it ends, however it ends.

    Starlette leaves the body generator of a client that went away to the garbage
    collector, so the graph behind it would run on until then.
    """

    async def stream_response(self, send: Send) -> None:
        """Send the body, then close it.

        Args:
            send: The ASGI send callable.
        """
        body = self.body_iterator
        assert isinstance(body, AsyncGenerator)  # _stream_graph is the only caller's body
        async with aclosing(body):
            await super().stream_response(send)


async def _stream_graph(
    graph: Any,  # noqa: ANN401
    initial_state: dict[str, Any],  # noqa: ANN401
    thread_id: str,
    correlation_id: str,
    *,
    recursion_limit: int | None = None,
    user_urls: Sequence[str] | None = None,
    view_image: bool = False,
    usage_envelope: CompletionEnvelope | None = None,
) -> AsyncIterator[str]:
    """Drive the graph and yield SSE chunks in real time.

    Status events emitted by nodes through the LangGraph custom stream are
    sent as reasoning text as they occur, except an interim report, which is
    sent as answer text. Once the graph completes, the final assistant message
    follows as answer text, then the usage chunk when requested, and the
    terminal sentinel. A run that raises ends the same way, with a
    fixed failure text (see :mod:`golem.api.failures`) in place of the answer;
    nothing is re-raised.

    Args:
        graph: Compiled LangGraph graph.
        initial_state: Initial agent state dict.
        thread_id: LangGraph thread identifier.
        correlation_id: Request-scoped ID for log correlation.
        recursion_limit: LangGraph supersteps budget for this run; ``None`` keeps
            the default (the research topology sets one sized to its round cap).
        user_urls: URLs from the user's own turns, seeding a provenance registry
            for the whole run. ``None`` for research, which seeds per worker.
        view_image: Whether that registry says the model is offered ``view_image``.
        usage_envelope: The completion's id, created timestamp and model when
            the client asked for ``stream_options.include_usage``; the stream
            then ends with one usage chunk before ``[DONE]``. ``None`` sends no
            usage chunk.

    Yields:
        SSE-formatted strings.
    """
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if recursion_limit is not None:
        config["recursion_limit"] = recursion_limit
    logger.debug(
        "Starting stream",
        extra={"correlation_id": correlation_id, "thread_id": thread_id},
    )
    last_visible: tuple[str, str, str] | None = None
    # Torn down in a finally rather than after the loop, so an early client
    # disconnect (which closes this generator with GeneratorExit, not an
    # Exception) cannot leave a registry installed to misattribute a later request.
    token = None if user_urls is None else activate(user_urls, view_image=view_image)
    # Installed here, in the generator body, because this body runs in the
    # response's stream task after chat_completions has returned; installing it
    # in the endpoint would not reach the graph. Held locally so the usage chunk
    # after the finally can still read it once it is deactivated.
    usage_tally, usage_token = activate_usage_tally()
    run = GraphRun(graph, config, thread_id=thread_id, correlation_id=correlation_id)
    try:
        async for event in run.events(initial_state):
            if isinstance(event, StatusEvent):
                # One visible line per phase. A status identical to the last
                # visible one (a heartbeat re-emitting the same line) becomes an
                # SSE keepalive comment, not another stacked visible line.
                key = (event.agent_name, event.event_type, event.summary)
                if key == last_visible:
                    yield _SSE_KEEPALIVE
                    continue
                last_visible = key
                if event.event_type == "interim_report":
                    yield format_interim_report(event.summary)
                else:
                    yield format_status_event(event)
        snapshot = await graph.aget_state(config)
        if tracing.is_active():
            tracing.annotate(
                tracing.REQUEST_SCOPE, summary_attributes(summarize_run(snapshot.values))
            )
        final = snapshot.values["messages"][-1]
        content: str = final.content if hasattr(final, "content") else ""
        if content:
            yield format_token(content)
    except (asyncio.CancelledError, GeneratorExit):
        # A client disconnect ends this generator early: by cancellation of the
        # response task, or by closing the generator. Mark the trace and let it
        # propagate. Work still in flight ends later and joins the same trace.
        tracing.annotate(tracing.REQUEST_SCOPE, {tracing.CLIENT_DISCONNECTED: True})
        raise
    except Exception as exc:  # noqa: BLE001 -- a stream must always end cleanly
        # Sanctioned broad except (see CLAUDE.md): the 200 and the headers are
        # already sent, so the only way to tell the caller anything is to end
        # the stream properly, with a message in it.
        logger.exception(
            "Graph execution error during streaming",
            exc_info=exc,
            extra={"correlation_id": correlation_id},
        )
        # Swallowed here, so it never reaches the root span's own block.
        tracing.record_exception(exc, scope=tracing.REQUEST_SCOPE)
        failure = classify_failure(exc)
        mark_failure_on_root(failure)
        # A fixed text in place of the answer, sent the way an answer is.
        yield format_token(failure_chat_text(failure, correlation_id))
    finally:
        # The final state has been read, or never will be.
        run.close()
        # Logged here, not after the finally: a client disconnect cancels this
        # generator, skipping everything below, so the log is the only record of
        # what a cancelled run consumed.
        _log_request_usage(usage_tally, correlation_id=correlation_id, thread_id=thread_id)
        if tracing.is_active():
            tracing.annotate(tracing.REQUEST_SCOPE, usage_attributes(usage_tally))
        deactivate_usage_tally(usage_token)
        if token is not None:
            deactivate(token)
    # Reached on success and after a swallowed graph error alike, so a failed run
    # still reports what it consumed. Before [DONE], where OpenAI places it
    # (openai-python stops reading at [DONE]).
    if usage_envelope is not None:
        yield format_usage_chunk(
            usage_envelope, CompletionUsage.from_token_usage(usage_tally.snapshot())
        )
    yield format_done()


def _log_request_usage(tally: UsageTally, *, correlation_id: str, thread_id: str) -> None:
    """Log one request's summed token usage, whatever the client asked for.

    Emitted for every graph run, streaming or blocking, so per-request usage is
    observable server-side even for clients that never request it and for runs a
    client disconnect cut short.

    Args:
        tally: The request's usage tally.
        correlation_id: The request's correlation id.
        thread_id: The run's checkpointer thread id, matching the "graph invoke"
            log line.
    """
    snapshot = tally.snapshot()
    logger.info(
        "request usage",
        extra={
            "correlation_id": correlation_id,
            "thread_id": thread_id,
            "prompt_tokens": snapshot.prompt_tokens,
            "completion_tokens": snapshot.completion_tokens,
            "total_tokens": snapshot.total_tokens,
            "llm_calls": tally.llm_calls,
            "calls_without_usage": tally.calls_without_usage,
        },
    )
