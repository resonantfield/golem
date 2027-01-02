# Golem

[![check](https://github.com/resonantfield/golem/actions/workflows/check.yml/badge.svg)](https://github.com/resonantfield/golem/actions/workflows/check.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.13%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

Golem is an agentic harness for locally served LLMs. It exposes an OpenAI-compatible API, so Open WebUI or any OpenAI-compatible client can use it unchanged, and it runs each request through a LangGraph agent topology selected by the model name. It talks to any OpenAI-compatible model server (llama-server, vLLM, or a generic endpoint), streams what its agents are doing while they work, and keeps every run inside configured budgets. Tools are registered from a manifest rather than wired into the graphs.

**Status:** v0.2.0. Two topologies, Quick and Research, are implemented; a collaborative multi-agent topology is planned. The design is described in [docs/architecture.md](docs/architecture.md) and every setting in [docs/configuration.md](docs/configuration.md).

## Topologies

Each topology appears to clients as one model, named by its `display_name`.

### Quick (ReAct)

One agent in a tool-calling loop: call the model; if it asks for tools, run them concurrently and loop; otherwise return its answer.

```
request -> agent (LLM) --tool calls--> tools
              ^                          |
              +--------------------------+
           final answer -> response
```

Quick is offered every registered tool and is bounded by an LLM-call, tool-call and token budget. It suits direct questions, lookups and calculations.

### Research (bounded supervisor and workers)

A supervisor splits the question into non-overlapping subtasks, dispatches one isolated worker per subtask in parallel, assesses what came back, and either runs another round or writes a cited report. When the question plainly needs no fresh information it answers directly instead, and when it cannot be planned well without knowing more it asks you one question first.

```
decompose --answer--> direct answer (or one clarifying question)
decompose --plan----> run_round (one worker per subtask, in parallel)
run_round -> assess --continue--> run_round
                    --done------> synthesize -> cited report
```

- **Workers** are ReAct loops restricted to the `research`-tagged tools (`web_search`, `fetch_webpage`, `calculator` and, with a vision backend, `view_image`), each with its own LLM-call, tool-call and token budget.
- **Bounds.** A round cap, a supervisor budget and a wall-clock deadline stop the research phase. A stopped run still writes its report (synthesis is exempt from the deadline) and ends it with an offer to continue. A report cut off at its length limit carries a notice instead of that offer. The next message in that conversation starts a fresh bounded run that carries the previous report forward.
- **Follow-ups.** The planner also sees the previous question and its answer, so "which of these is best?" works. It answers from the earlier report when that already holds the answer, and otherwise plans new research that names everything in full. Workers, the assessment and the report writer never see the earlier report.
- **One question first.** When different likely answers would send the research in different directions (a purchase without a budget, a name with two meanings), the planner may ask one short question instead of guessing. Your reply is read together with the original question; "go ahead" leaves the choice to Golem. It never asks twice in a row, and `limits.clarify: false` turns it off.
- **Interim report.** In a streamed run, the worker model writes a short interim report after the first round while the supervisor assesses the findings, so there is something to read while the full report is being made. It is not part of the report. `limits.interim_report: false` turns it off.
- **Images.** A supervisor backend that lists `vision` sees the images attached to the question and describes what matters for the research to the workers. Without `vision` it is told that there are images it cannot see. Workers can open an attached image, and pictures on the pages they read, with `view_image`, whole or one region cut from the original at full detail; a follow-up can use the images of the question before it; the report then lists, in a section written by code, which pictures were opened and which could not be. Small things in a photo, such as an account number in the background, can be read this way, and a worker's searches go to an outside service. Workers are told not to put private details from an attached picture into a search or a web address unless their subtask asks for it. That is an instruction to the model, not a guarantee.
- **Pages you name.** You can name a page with or without `https://`, in letters of any script (`münchen.de`). If no worker could open it, a note above the report says so.
- **Citations.** Workers mark each claim with the page it came from, and code turns those marks into the report's source numbers. The report cites sources inline as `[n]`, drawn only from a numbered set built from the pages workers actually fetched. A citation that does not resolve gets one repair attempt and is then stripped, and a `## Sources` list of the cited pages follows the report text (every gathered page when no citation survives). Remaining gaps (angles a worker could not cover, empty or failed subtasks) are handed to synthesis to state in the report.
- **Placement.** Every Research LLM call goes through the admission layer described below, so workers run concurrently across backends up to their free slots.

## Architecture

```
Open WebUI, or any OpenAI-compatible client
    |
    |  GET /v1/models, POST /v1/chat/completions (SSE or blocking)
    v
FastAPI: model id -> topology -> compiled LangGraph graph
    |
    +--> Quick (ReAct loop) ---------------------------------+
    |                                                        |
    +--> Research (supervisor + parallel workers)            |
              |                                              v
              +--> AdmissionRouter ------------------> LLMClient --> llama-server, vLLM,
                   (slots, health, failover)                         other OpenAI-compatible
                        ^
                        |
                   HealthMonitor (probes backends and tools) --> GET /health, GET /

Tools (ToolRegistry, loaded from tools_manifest):
    get_current_datetime, calculator, web_search -> SearXNG, fetch_webpage -> Browserless,
    view_image -> the image's own host
```

- **API** (`golem/api/`): the OpenAI-compatible routes, SSE streaming of status lines, `/health` and the HTML status page. It holds no agent logic.
- **Agent graphs** (`golem/agent/`, `golem/agent/research/`): the Quick and Research graphs, built from plain async node functions that receive their dependencies as arguments.
- **LLM layer** (`golem/llm/`): an httpx client that accepts and returns langchain-core messages, separates reasoning from the answer and records each call's token usage. Research supervisor calls stream with a stall bound; Quick and worker calls are plain requests.
- **Admission layer** (`golem/llm/admission.py`): places each Research call on the first healthy backend for its role that has a free slot (a slot is one in-flight call), waits for a slot up to the run deadline, fails over to the next candidate on a transport error, and falls back to the supervisor backend when no worker backend is healthy.
- **Tools** (`golem/tools/`): the `BaseTool` and `ExternalTool` base classes, the manifest-loaded registry, per-tool concurrency caps and URL provenance tracking.
- **Health** (`golem/health/`): a background monitor that probes each backend by its `server_type` (liveness, plus Prometheus metrics for llama-server and vLLM to tell idle from busy and detect stalled decoding) and each external tool. It feeds `/health`, the status page and Research placement.
- **Status streaming** (`golem/status.py`): nodes emit status events that reach the client as reasoning text (`delta.reasoning_content`), labelled `golem` for Quick and `Supervisor` or `Researcher:<label>` for Research.

## Reference deployment

Golem runs anywhere it can reach its model servers. The deployment it is developed against:

- **Research supervisor:** one llama-server on an NVIDIA DGX Spark, one slot (MTP speculative decoding runs with `--parallel 1`), vision on.
- **Research workers and Quick:** one vLLM server with 4 slots, vision on (enabled after the benchmarks below were run). Keeping Quick off the single-slot supervisor backend matters because Quick calls bypass the admission layer (see [Known limitations](#known-limitations)).
- **Tool services:** SearXNG and Browserless as Docker services on the Open WebUI network, which the Golem container joins.
- **Client:** Open WebUI 0.13.5.

Host-side tooling for the vLLM worker (launch scripts, systemd units, the engine config template and a benchmark harness) lives in [serving/](serving/). Benchmark reports, including how the worker's slot count was chosen, are in [docs/benchmarks/](docs/benchmarks/). Neither is part of the container image.

## Requirements

- Python 3.13+ and [uv](https://docs.astral.sh/uv/).
- One or more OpenAI-compatible model servers that support tool calling: llama-server (launch it with `--metrics` for occupancy probes), vLLM, or a generic server (probed for liveness only).
- Optional, for the research tools: [SearXNG](https://github.com/searxng/searxng) with its JSON output format enabled (`web_search` requests `format=json`; its scholarly search also needs a science engine enabled) and [Browserless](https://github.com/browserless/browserless) (`fetch_webpage`).
- For the container workflow: Docker with the compose plugin, and `zstd` for `make save`.

## Quickstart (local)

```bash
make install-dev                    # uv sync --extra dev
cp golem.yaml.example golem.yaml    # then point the backends at your servers

# Optional: the research tools. Nothing loads a .env file outside Docker Compose.
export SEARXNG_URL=http://<searxng-host>:8080
export BROWSERLESS_URL=http://<browserless-host>:3000
export BROWSERLESS_TOKEN=<token>    # if your Browserless enforces one

uv run python -m golem
```

`python -m golem` binds `server.host` and `server.port` from `golem.yaml` (default `0.0.0.0:8100`). For development, `make serve` runs uvicorn with `--reload` on a hardcoded `0.0.0.0:8100` and ignores the `server` block. Open `http://localhost:8100/` for the status page.

Without the tool variables, `web_search` and `fetch_webpage` stay registered and answer that they are currently unavailable (not configured); the status page lists them as unavailable with reason `not_configured`.

**Optional project context.** A `golem.md` in the working directory (or the file named by `project_context_file`) is prepended to Golem's system prompts (the research worker's finalize calls use their own prompt without it). Quick reads it at startup; Research re-reads it on the next run after it changes. A missing file means no extra context.

## Using with Open WebUI

In Open WebUI, add an OpenAI-compatible connection whose base URL ends in `/v1`, since Golem serves its OpenAI routes under `/v1`:

- `http://<golem-host>:8100/v1`, or
- `http://golem:8100/v1` from a container on the same Docker network (compose names the container `golem`).

Golem checks no API key. Each topology appears as one model whose id is its `display_name` (`Golem Quick` and `Golem Research` in the example config). A request may name a topology by its `display_name` or by its config key; an unknown name returns 404 (see [Error replies](#error-replies)).

**Token usage.** Golem reports usage in the OpenAI `usage` shape: always on a blocking response, and on a streamed one only when the request sets `stream_options.include_usage`, which Open WebUI sends when a model's Usage capability is on. The figures sum every backend call the request made, so they are many times the size of the conversation (see Token Usage Reporting in [docs/architecture.md](docs/architecture.md)).

**Context compaction breaks Research continuation.** Open WebUI's context compaction triggers on that reported figure. On the turn after a limit-stopped research report it can summarize the report away, and with it the continuation marker, so Golem starts a fresh run on the literal follow-up text. Keep compaction off, or leave the Usage capability off for Golem Research. If compaction is on for other models, set its Context Compaction Model to a non-Golem model; otherwise the chat model writes the summary, which on Golem Research is a full research run.

What appears in the chat: status lines while the run works, in one collapsible block, then the final answer in one chunk. Status travels as `delta.reasoning_content` and the answer as `delta.content`. A client that ignores `reasoning_content` shows nothing until the answer starts. The status text of a Quick turn looks like:

```
*[thinking]* Calling LLM...

**[golem]** calculator({"expression": "sqrt(144)"})

**[golem]** calculator -> success

*[thinking]* Calling LLM...
```

In Quick, each LLM call adds a `Calling LLM...` line. `[thinking]` lines carry no agent label; in Research the other lines carry `Supervisor` or `Researcher:<label>`. A status line identical to the previous one is sent as an SSE keepalive comment instead of being repeated.

A streamed Research run also sends its interim report as `delta.content`, between a line that says what it is and an end line, with the full report below it.

Open WebUI sends the answer text back on the next turn, and with a connection's Provider on Default not the reasoning text. Golem removes an interim report from earlier assistant turns before any model reads them, and also the status lines that older chats still hold in their answers, and drops a turn whose run never answered.

| Endpoint | Description |
|---|---|
| `GET /v1/models` | One OpenAI model object per topology, id = `display_name` |
| `POST /v1/chat/completions` | `stream: true` (SSE) or `stream: false`; `stream_options.include_usage` is honored |
| `GET /health` | Always 200. `ok`, or `degraded` when a backend is down; per-component health for backends and tools |
| `GET /` | HTML status page: live health plus the loaded config, with each backend's settings checked against what its server reports |
| `GET /docs` | FastAPI's generated API docs (schema at `/openapi.json`) |

## Error replies

Every error reply Golem writes has the OpenAI error shape, with `x-request-id` (and `x-golem-trace-id` when the request is traced) in the headers:

```json
{"error": {"message": "The request is longer than the model's context window.", "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
```

**A request Golem cannot run** (`type` `invalid_request_error`):

| Status | `code` | When |
|---|---|---|
| 404 | `model_not_found` | `model` names no topology |
| 400 | `invalid_request` | no usable messages, message content that is neither a string nor a list of parts, a topology whose builder is unsupported, or a body that fails validation (the reply names up to three fields and never echoes the input) |

**A run that fails.** When a model server refuses, fails, times out or cannot be reached, the failure is classified into one of six kinds:

| `code` | When | Status (not streamed) | `type` |
|---|---|---|---|
| `context_length_exceeded` | the model server answered 400 and said the prompt exceeds its context window | 400 | `invalid_request_error` |
| `backend_timeout` | the call timed out or its stream stalled | 504 | `server_error` |
| `backend_rejected` | the model server answered another 4xx | 502 | `server_error` |
| `backend_error` | the model server answered 5xx | 502 | `server_error` |
| `backend_unavailable` | the model server could not be reached, or no backend answered within the retries or the deadline | 503 | `server_error` |
| `internal_error` | anything else | 500 | `server_error` |

- **Not streamed:** the reply is the JSON error with the status above.
- **Streamed:** the status (200) is already sent, so the failure arrives in the stream in place of the answer: a fixed sentence for the kind, then `Reference: <request id>`, then the usage chunk (if requested) and `[DONE]`. Give that reference to whoever runs the server; it is the `correlation_id` of the request's log lines.
- **No model server text is shown to a caller.** The messages are fixed texts written by Golem, with at most the upstream status code. The model server's own error body stays in the log (`run failed`, `chat request failed`) and in the trace.
- **Context length** is recognized from vLLM's error text. A llama-server context overflow is reported as `backend_rejected` until its error text has been captured.
- **Research contains most model server failures itself**: a failed planning call returns a short fallback message, and a failed synthesis returns a report compiled from the findings, both as an ordinary 200 answer. The kinds above reach a Research caller only for what Research does not contain.

**A tool name the model invents** is not a failed run. The call becomes a failed tool result that names the tools on offer, the model continues, and the call is not charged to the tool budget.

Starlette's own replies for an unknown path (404) and a wrong method (405) keep their `{"detail": ...}` body, and the tracing switch routes are unchanged.

## Docker deployment

The image holds only Golem: no models and nothing GPU-related. It reaches the model backends at the URLs in `golem.yaml` (use addresses the container can reach, not `localhost`) and the tool services by service name on a shared Docker network.

1. **Tool env:** copy `.env.example` to `.env` and set `BROWSERLESS_TOKEN`. `compose.yaml` defaults `SEARXNG_URL` to `http://searxng:8080` and `BROWSERLESS_URL` to `http://browserless:3000`; override either in `.env`.

   ```bash
   cp .env.example .env
   ```

2. **Config:** copy `golem.yaml.example` to `golem.yaml` and edit it. Compose mounts it read-only at `/app/golem.yaml`.

   ```bash
   cp golem.yaml.example golem.yaml
   ```

3. **Network:** in `compose.yaml`, set `networks.openwebui.name` to your existing Open WebUI network (find it with `docker network ls`; it is often `<compose-project>_default`).

4. **Build and run on this machine:**

   ```bash
   make build   # tags resonantfield/golem:<version> and :latest
   make up      # starts the <version> tag 'make build' produced from this checkout
   make logs    # tail logs
   make down    # stop
   ```

**Versioning.** The version comes from `git describe --tags --always --dirty` with the leading `v` stripped. A clean checkout of a release tag gives the tag (`v0.2.0` becomes `0.2.0`), commits past a tag give a post-release with the commit hash (`0.2.0.post3+g<hash>`), and uncommitted changes append `+dirty` on a tag or `.dirty` past one. The image tag replaces `+` with `-`, since Docker tags cannot contain `+`. The version is passed in as a build argument, so the build never needs a `.git` directory; override it with `make build PKG_VERSION=0.2.0` (and pass the same override to `make save` and `make up`, which otherwise compute the version again). Every build runs with `--no-cache`. `make up` runs `docker compose up -d --pull never --no-build` with that image tag, so it fails instead of pulling or rebuilding when the tag is missing (for example, when the tree went dirty after `make build`).

The Make targets invoke `sudo docker`, so they prompt for a password unless your user is in the `docker` group. The build passes `--network=host` so its dependency downloads resolve through the host's DNS; BuildKit's isolated network may not reach a host-only resolver such as Tailscale MagicDNS.

### Deploying to another host

There is no registry push. Export the image and load it on the target:

```bash
make save    # writes golem-<version>.tar.zst (both tags, zstd-compressed)
```

Copy `golem-<version>.tar.zst`, `compose.yaml`, `golem.yaml` and `.env` to the target host, then (with `sudo` if your user is not in the `docker` group):

```bash
docker load < golem-<version>.tar.zst
docker compose up -d
```

With `VERSION` unset, compose runs `resonantfield/golem:latest`, which the tarball carries.

### Container behavior

- **Port 8100, always.** The container command runs uvicorn on `0.0.0.0:8100` and ignores the `server` block in `golem.yaml`. To publish a different host port, change `ports` in `compose.yaml`.
- **One uvicorn worker.** Golem keeps its coordination state in process: the admission layer's slot accounting, the health monitor's view of each backend and the per-tool concurrency caps. Each extra worker would hold its own copy, so two workers could each place a call on the same single-slot backend.
- **Non-root and tolerant at startup.** It runs as the `golem` user, a Docker `HEALTHCHECK` polls `/health`, and it starts even when backends or tool services are unreachable (they show as down until they answer).
- **No golem.md by default.** Compose mounts only `golem.yaml`. To give the container project context, add a mount next to it:

  ```yaml
      volumes:
        - ./golem.yaml:/app/golem.yaml:ro
        - ./golem.md:/app/golem.md:ro   # optional project context
  ```

## Configuration

Golem reads `golem.yaml` from its working directory at startup (`/app/golem.yaml` in the container). Start from [golem.yaml.example](golem.yaml.example), which ships both topologies and all five tools in the reference layout. A minimal config with the same shape:

```yaml
backends:
  supervisor-llm:
    url: "http://supervisor-host:8080/v1"
    model_name: "your-supervisor-model"
    capabilities: [text, vision, reasoning]
    server_type: llama-server   # launch with --metrics for occupancy probes
    slots: 1                    # one call at a time (llama-server with MTP, --parallel 1)
  worker-llm:
    url: "http://worker-host:8000/v1"
    model_name: "your-worker-model"
    capabilities: [text, vision, reasoning]
    server_type: vllm
    max_context_tokens: 32768   # research workers wrap up when their context nears it
    slots: 4                    # concurrent calls the research admission layer places here

topologies:
  quick:
    display_name: "Golem Quick"
    builder: react
    role_backends:
      default: worker-llm
  research:
    display_name: "Golem Research"
    builder: research
    role_backends:
      supervisor: supervisor-llm
      worker: [worker-llm]      # a list in priority order
    limits:
      supervisor: {max_llm_calls: 20, max_tool_calls: 0, max_total_tokens: 120000}
      worker: {max_llm_calls: 100, max_tool_calls: 160, max_total_tokens: 5000000}
      max_workers: 9
      max_rounds: 4
      max_wall_clock_seconds: 600
      max_call_retries: 2

tools_manifest:
  - golem.tools.datetime_tool.DatetimeTool
  - golem.tools.calculator.CalculatorTool
  - golem.tools.web_search.WebSearchTool
  - golem.tools.fetch_webpage.FetchWebpageTool
  - golem.tools.view_image.ViewImageTool
```

Top-level keys can be overridden with `GOLEM_`-prefixed environment variables (for example `GOLEM_LOG_LEVEL=DEBUG`). The research tools read `SEARXNG_URL`, `BROWSERLESS_URL` and `BROWSERLESS_TOKEN`, without the prefix. [docs/configuration.md](docs/configuration.md) lists every setting with its default and constraints, marks the few that are accepted but not yet used, and covers the environment variables, load precedence and validation.

## Observability

- **Logging.** Golem logs through structlog, with three independent knobs, each with a `GOLEM_` override: `log_level` (the root level), `log_format` (`json`, `console`, or `auto`: console at `DEBUG`, JSON otherwise) and `log_third_party_level` (the `httpx`, `httpcore` and `uvicorn.access` loggers, default `WARNING`). In JSON output a logged exception's traceback is rendered as text under the `exception` key. The log handler replaces the query string of any logged `httpx.URL` with `?<redacted>`, so httpx's `HTTP Request:` lines do not carry the Browserless token or search queries. The page-extraction libraries are pinned to `ERROR` so their warnings do not copy fetched page text into the logs.
- **Correlation IDs.** Each request gets a correlation ID (UUID7), reused from an inbound `x-request-id` or `x-correlation-id` header when present and returned as `x-request-id`. It is bound to every log line of the request and threaded into agent state and status events. The checkpointer thread is a separate server-generated id, so a reused client header never aliases a run, and it is deleted when the request is over. Error replies carry `x-request-id` too, the 500 for an unexpected failure included, and a failed stream prints the id as its `Reference:` line.
- **Per-run log lines.** Every graph run logs a `graph invoke` line (thread id, topology, state keys) and a `request usage` line (summed prompt and completion tokens and call counts), including runs a client disconnect cut short.
- **Tracing (optional).** With an OTLP/HTTP endpoint configured under `observability.tracing`, Golem exports an OpenTelemetry trace per chat request to a trace store such as Phoenix: one root span, and beneath it a span for every graph node, research worker, admission decision, LLM call (the request as sent, the reply, reasoning and token counts) and tool call. A switch on the status page turns tracing on for ordinary traffic, and a request carrying `x-golem-trace: 1` is always traced, into a separate eval project. Export runs in the background and never fails a request. Spans carry a status: OK when their work finished, ERROR when an exception left them, the reply status was 400 or above, the run failed (the root span then also carries `golem.failure.kind`) or a tool reported failure; a failed tool marks only its own span, and a client disconnect leaves the root unset. A traced reply, error replies included, carries the trace id in `x-golem-trace-id`. Research spans also record whether the planner was shown a previous exchange (`golem.follow_up`), the wall clock left when each assessment starts (`golem.assess.*`) and what the worker finalize trim removed (`golem.finalize.transcript.*`). Traces hold full request content, client system prompts included. Setup, the per-request rules and the privacy note are in [docs/configuration.md](docs/configuration.md#tracing).
- **Health.** The monitor probes backends and tools at startup and then every `health_interval` seconds (`health_timeout` per probe). Only a down backend marks the system `degraded`; a down tool is shown but does not. A request-path transport failure marks a backend down until the next probe sees it answer.

## Adding tools

A tool is a class registered by its dotted path in `tools_manifest`; the registry instantiates it with no arguments. Use `BaseTool[ArgsT]` for a self-contained tool and implement the `metadata` property and the async `execute()` method. Never override `run()`: it validates arguments and turns any exception into a failed `ToolResult`, so a tool cannot crash the agent loop.

```python
from pydantic import BaseModel, Field

from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult


class ReverseArgs(BaseModel):
    text: str = Field(description="The text to reverse.")


class ReverseTextTool(BaseTool[ReverseArgs]):
    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="reverse_text",
            description="Reverse the characters of a string.",
            args_schema=ReverseArgs,
            tags=frozenset({"utility"}),
        )

    async def execute(self, args: ReverseArgs, emitter: StatusEmitter) -> ToolResult:
        # No emit needed: execute_tools already reports the call and its result.
        return ToolResult(success=True, data=args.text[::-1])
```

Use `ExternalTool[ArgsT]` for a tool backed by an HTTP service. Set `health_path`, resolve connection config from the environment in `__init__`, and implement `_execute()` (not `execute()`), which returns the text for the agent and the citable sources it read. The base class adds a health check that feeds the monitor and `/health`, an invoke-time availability gate with readable "currently unavailable" messages, and a concurrency cap (`max_concurrency`, default 64; `web_search` and `fetch_webpage` use 3, and scholarly searches run one at a time).

```python
import os

import httpx
from pydantic import BaseModel, Field

from golem.agent.research.models import Source
from golem.health.models import HealthReason
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool


class LookupArgs(BaseModel):
    term: str = Field(description="The term to look up.")


class LookupTool(ExternalTool[LookupArgs]):
    health_path = "/healthz"  # probed by the health monitor and the invoke-time gate
    max_concurrency = 4  # optional cap on this tool's in-flight calls (default 64)

    def __init__(self, base_url: str | None = None) -> None:
        # Unset means NOT_CONFIGURED at probe and invoke time, not a startup error.
        super().__init__(base_url=base_url or os.environ.get("LOOKUP_URL"))

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="lookup",
            description="Look up a term and return its definition.",
            args_schema=LookupArgs,
            tags=frozenset({"research"}),  # research workers get only research-tagged tools
        )

    async def _execute(self, args: LookupArgs) -> tuple[str, list[Source]]:
        assert self._base_url is not None  # the availability gate guarantees a URL
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self._base_url}/lookup", params={"q": args.term})
        except httpx.TimeoutException:
            self._mark_unavailable(HealthReason.TIMEOUT)
            return f"{self.name} timed out.", []
        except httpx.RequestError:
            self._mark_unavailable(HealthReason.UNREACHABLE)
            return f"{self.name}: service unreachable.", []
        if not resp.is_success:
            self._mark_unavailable(HealthReason.ERROR)
            return f"{self.name}: request failed (HTTP {resp.status_code}).", []
        definition = resp.json().get("definition")
        if not definition:
            # A typed failure: success=False with exactly this message.
            raise ToolError(f"no definition found for {args.term!r}")
        # Return a Source only for a page the tool actually read and that may be cited.
        return str(definition), []
```

```yaml
tools_manifest:
  - golem.tools.lookup.LookupTool
```

Notes:

- Quick is offered every registered tool; Research workers only those whose tags include `research`.
- Soft results (an unavailable service, a known HTTP failure, an informational empty result) return as `success=True` text the agent reads as content. Raise `ToolError` for a failure the agent should see as one.
- A tool that shows the agent URLs it may want to read next should record them with `golem.tools.provenance.record_searched`, as `web_search` does; otherwise `fetch_webpage` and `view_image` refuse them as model-invented.
- The image installs only `src/golem`, so for a container deployment the tool must live in the package (for example `src/golem/tools/`) or in a custom image.
- [calculator.py](src/golem/tools/calculator.py) and [web_search.py](src/golem/tools/web_search.py) are the reference implementations.

## Development

`make` (or `make help`) lists every target.

| Command | What it does |
|---|---|
| `make install-dev` | `uv sync --extra dev`: runtime plus dev tools (pytest, pytest-asyncio, respx, mypy, ruff, pytest-cov, type stubs) |
| `make install` | `uv sync`: runtime dependencies only |
| `make check` | Runs `lint`, `fmt-check`, `type-check` and `test` |
| `make lint` / `make lint-fix` | `ruff check` over `src/` and `tests/`, without or with `--fix` |
| `make fmt` / `make fmt-check` | `ruff format` over `src/` and `tests/`, writing or only checking |
| `make type-check` | `mypy src/` in strict mode with the pydantic plugin |
| `make test` | `pytest` over `tests/` and `serving/vllm-worker/tests/` |
| `make coverage` | Tests with coverage; HTML report in `htmlcov/index.html` |
| `make serve` | uvicorn with `--reload` on `0.0.0.0:8100` |
| `make clean` | Remove `.venv`, the tool caches, coverage output and `__pycache__` directories |
| `make version` | Print `git describe --tags --dirty --always` |
| `make release v=0.2.0` | Maintainers: run `make check`, then create tag `v0.2.0` and push it to origin |
| `make build` / `save` / `up` / `down` / `logs` | Container targets; see [Docker deployment](#docker-deployment) |

### CI

- [check.yml](.github/workflows/check.yml) runs on every pull request and every push to `main`: it installs the locked dev environment on Python 3.13 (`uv sync --locked --extra dev`, which fails if `uv.lock` is out of date) and runs `make check`.
- [shellcheck.yml](.github/workflows/shellcheck.yml) runs ShellCheck over the serving scripts in `serving/vllm-worker/bin/` on pushes and pull requests that change a serving shell script or the workflow.

## Known limitations

- **Quick bypasses the admission layer.** Quick calls its backend directly, so its calls are not counted against any backend's `slots`. If Quick shares a single-slot backend with the Research supervisor, a Quick request during a research run takes that backend's only slot unannounced and one of the two calls queues inside the server; the status page flags a waiting count on supervisor backends for this reason.
- **Request `temperature` and `max_tokens` are ignored.** They are accepted for compatibility; Golem applies its own sampling settings.
- **Research reads only the latest user turn and the previous exchange** (the question before it and its answer), or the carried-forward report on a continuation. Of the earlier research it knows only what the report says: findings that did not reach the report are not available. Older turns and client system prompts (such as Open WebUI's) do not reach it. Quick receives the whole history and merges client system prompts beneath its own.
- **Images need `vision` in the config.** A backend that does not list it under `capabilities` gets no images, Quick's included.
- **The final answer is not token-streamed.** Status lines stream live; the answer arrives as one chunk when the run finishes.
- **A failed stream ends with a fixed message, not an HTTP error.** A streamed request has already answered 200 when the run starts, so a failure arrives as a short text and a reference id in place of the answer (see [Error replies](#error-replies)). The stream carries no machine-readable error, and the text becomes part of the chat history the client resends.
- **A llama-server context overflow is not recognized as one.** Only vLLM's context-length error text is matched today; other servers' overflows are reported as `backend_rejected`.
- **No authentication.** Run Golem on a trusted network or behind a proxy that adds auth.
- **`fetch_webpage` and `view_image` refuse URLs the model invented.** A fetchable URL must come from a user message, a `web_search` result or a link or picture on a page already fetched in the same run (in Research, by the same worker, or one that an earlier round opened). Asking for a page by a URL the model has to guess gets a refusal telling it to search instead.
- **Open WebUI context compaction breaks Research continuation** when usage is reported; see [Using with Open WebUI](#using-with-open-webui).
- **uvicorn's own log lines stay plain text in the container.** Under the container command and `make serve` (the uvicorn CLI), uvicorn's startup, access and error lines keep uvicorn's format. Everything else follows `log_format`. `python -m golem` routes uvicorn's lines through structlog too.

## How this was built

Golem is developed with AI assistance. Claude Code implements each change from a written milestone spec that fixes its contracts; a human reviews every change, and `make check` (ruff lint, ruff format check, mypy strict, pytest) must pass locally and runs in CI on every pull request.

## Roadmap

The milestone history and what comes next are in the Roadmap section of [docs/architecture.md](docs/architecture.md). Shipped in v0.2.1 (M2.5): OpenTelemetry tracing to Phoenix, and clear replies for failed requests. Planned: final-answer token streaming.

## License

Apache 2.0; see [LICENSE](LICENSE).
