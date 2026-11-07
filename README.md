# Golem

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

An expandable agentic harness for local LLMs running on an NVIDIA DGX Spark. Exposes an OpenAI-compatible API so Open WebUI connects to it out of the box.

## Architecture

```
Open WebUI  ->  FastAPI (/v1/chat/completions)
                   |
            LangGraph ReAct graph
           /                     \
     call_model              execute_tools
    (LLMClient)             (ToolRegistry)
         |                       |
   llama-server      datetime, calculator, web_search, fetch_webpage
   (DGX Spark)       (web_search/fetch_webpage call SearXNG/Browserless)
```

- **Config** (`golem.yaml`) -- backends, topologies, tool manifest, budget limits
- **LLM client** -- httpx, accepts/returns langchain-core message types, SSE streaming, deepseek reasoning extraction
- **Tool registry** -- pre/post hooks, manifest loading, concurrent execution
- **Agent graph** -- LangGraph ReAct loop with budget enforcement and status streaming
- **Health monitor** -- background task that probes backends and tools and backs `/health` and the status page
- **API** -- OpenAI-compatible `/v1/models`, `/v1/chat/completions` (streaming + blocking), `/health`, and a human status page at `/`

Host-side serving tooling for the model servers Golem talks to (vLLM worker launch scripts, systemd units, benchmark harness) lives in [serving/](serving/); it is support material, excluded from the image, and its benchmark reports are under [docs/benchmarks/](docs/benchmarks/).

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A running `llama-server` instance (local or on the DGX Spark)

## Setup

First-time setup -- installs pytest, mypy, ruff, and pytest-cov into the project virtualenv:

```bash
make install-dev
```

> Run `make install` instead if you only need production dependencies.

Copy and edit the config:

```bash
cp golem.yaml.example golem.yaml   # if present, else edit golem.yaml directly
```

Configure your backends in `golem.yaml`:

```yaml
backends:
  my-model:
    url: "http://localhost:8080/v1"
    model_name: "my-model-name"
    capabilities: [text]
    server_type: llama-server   # required: llama-server | vllm | openai-generic

topologies:
  quick:
    display_name: "Golem Quick"
    builder: "react"
    role_backends:
      default: "my-model"
```

## Running

```bash
uv run python -m golem
```

This reads `server.host` and `server.port` from `golem.yaml` (defaults: `0.0.0.0:8100`) and emits structured logs.

For local development with auto-reload:

```bash
make serve
```

`make serve` runs uvicorn directly with `--reload` and a **hardcoded** `--host 0.0.0.0 --port 8100`, so it ignores the `server` block in `golem.yaml`. Use `python -m golem` when you need the configured host/port.

Point Open WebUI at `http://<host>:8100` as an OpenAI-compatible endpoint.

## Running with Docker

Golem ships as a lightweight container that holds no models and nothing GPU-related. It reaches the Spark (llama-server) by host address and the tool services by service name on the shared Docker network.

1. **Tool env:** copy `.env.example` to `.env` and set `BROWSERLESS_TOKEN` (and optionally override `SEARXNG_URL` / `BROWSERLESS_URL`):

   ```bash
   cp .env.example .env
   ```

2. **Config:** copy `golem.yaml.example` to `golem.yaml` and set your backend and topology config. The Spark backend URLs live here (use the Spark's host address, not `localhost`). This file is mounted read-only into the container at `/app/golem.yaml`:

   ```bash
   cp golem.yaml.example golem.yaml
   ```

3. **Network:** edit `compose.yaml` and set `networks.openwebui.name` to the name of your existing Open WebUI network (find it with `docker network ls`; it is often `<compose-project>_default`).

4. **Build:**

   ```bash
   make build   # builds resonantfield/golem:<version> and :latest
   ```

5. **Run:**

   ```bash
   make up      # start on the shared network (docker compose up -d)
   make logs    # tail logs
   make down    # stop
   ```

The Make targets invoke `sudo docker`, so they prompt for a password unless your user is in the `docker` group. The build passes `--network=host` so its dependency downloads resolve through the host's DNS; without it, BuildKit's isolated network cannot reach a Tailscale/MagicDNS resolver and `uv` fails with a DNS lookup error.

The image version comes from the latest git tag (`git describe --tags --abbrev=0`, with the leading `v` stripped) and is passed in as a build argument, so the build never needs a `.git` directory. Override it with `make build PKG_VERSION=0.2.0`. The container runs as a non-root `golem` user and a **single uvicorn worker**: the `MemorySaver` checkpointer is in-process, so multiple workers would fragment conversation state. It starts even when the Spark or tool services are unreachable (the health monitor's initial probe of backends and tools warns but does not crash).

### Deploying to another host

There is no registry push; deploy by exporting the image and loading it on the target:

```bash
make save    # writes golem-<version>.tar (the version tag plus :latest)
```

Copy `golem-<version>.tar`, `compose.yaml`, your `golem.yaml`, and `.env` to the target host, then:

```bash
sudo docker load -i golem-<version>.tar
sudo docker compose up -d   # or: make up
```

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Human HTML status page: live backend and tool health plus the loaded config (auto-refreshes at half the probe interval) |
| `GET /health` | Liveness plus per-component health (backends and tools), `ok` or `degraded` |
| `GET /v1/models` | Lists topologies as OpenAI model objects |
| `POST /v1/chat/completions` | Chat endpoint, supports `stream: true` and `stream: false` |

## Observability

- **Structured logging** -- structlog emits JSON in production and human-readable console output when `log_level` is `DEBUG`. Standard-library loggers (httpx, uvicorn, langgraph) are routed through the same pipeline.
- **Request correlation IDs** -- every request is assigned a correlation ID, bound for the duration of the request so every log line it produces carries the same `correlation_id`. The same ID is threaded into agent state and status events. If the client sends an `x-request-id` or `x-correlation-id` header, that value is reused; otherwise one is generated. The ID is returned on the response as `x-request-id`.
- **Health monitor** -- a background `HealthMonitor` probes backends and tools at startup and then every `health_interval` seconds (`health_timeout` per probe). Unreachable components are recorded and surfaced in `/health` but never block startup, so the harness comes up even if the DGX Spark or a tool service is offline. Only a down backend marks the system `degraded`; a down tool does not.

## Configuration

`golem.yaml` fields:

| Field | Default | Description |
|---|---|---|
| `backends` | required | Named llama-server endpoints |
| `topologies` | required | Named agent configurations |
| `tools_manifest` | `[]` | Dotted paths to `BaseTool` subclasses to register |
| `project_context_file` | `"golem.md"` | Optional project context prepended to system prompt |
| `log_level` | `"INFO"` | `DEBUG` enables console logging; production emits JSON |
| `server.host` | `"0.0.0.0"` | Bind address |
| `server.port` | `8100` | Listen port |
| `health_interval` | `30.0` | Seconds between periodic health probes |
| `health_timeout` | `5.0` | Per-probe timeout for the health monitor (seconds) |

### Budget limits (per topology)

```yaml
limits:
  max_llm_calls: 10
  max_tool_calls: 20
  max_total_tokens: 50000
  max_wall_clock_seconds: 120
```

### SSE streaming format

Status events appear as visible markdown in the stream, readable in Open WebUI without frontend changes. They stream in real time as the graph runs. Once the graph finishes, a `---` separator divides the status block from the final answer so the answer renders as its own paragraph rather than being absorbed into the status blockquote:

```
> *[thinking]* analyzing the request...
> **[golem]** calculator({"expression": "sqrt(144)"})
> **[golem]** calculator -> success

---

Here is the answer: 12
```

## Adding tools

There are two base classes. Use `BaseTool[ArgsT]` for a self-contained tool: implement the `metadata` property and the async `execute()` method. Use `ExternalTool[ArgsT]` for a tool backed by an HTTP service (as `web_search` and `fetch_webpage` are): implement `_execute()` instead of `execute()`, set `health_path`, and read connection config from `os.environ`. An `ExternalTool` inherits an availability gate, a health check that feeds the monitor and `/health`, and soft-failure messages, so a down or unconfigured service returns a readable result rather than an error. Never override `run()` on either base.

For a self-contained tool, implement `BaseTool[ArgsT]` and add the dotted path to `tools_manifest` in `golem.yaml`:

```python
from pydantic import BaseModel
from golem.tools.base import BaseTool, ToolMetadata, ToolResult
from golem.status import StatusEmitter

class MyArgs(BaseModel):
    query: str

class MyTool(BaseTool[MyArgs]):
    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="my_tool",
            description="Does something useful.",
            args_schema=MyArgs,
        )

    async def execute(self, args: MyArgs, emitter: StatusEmitter) -> ToolResult:
        await emitter.emit("tool_call", f"Running my_tool({args.query})")
        return ToolResult(success=True, data="result")
```

```yaml
tools_manifest:
  - "mypackage.tools.MyTool"
```

## Development

Once installed, `make` (or `make help`) lists all available commands.

### Common tasks

| Command | What it does |
|---|---|
| `make check` | Run all quality checks (lint, format, type-check, tests) |
| `make test` | Run tests only |
| `make lint` | Ruff lint check |
| `make lint-fix` | Auto-fix lint issues |
| `make fmt` | Auto-format with ruff |
| `make type-check` | mypy strict type check |
| `make coverage` | Run tests with coverage; HTML report written to `htmlcov/index.html` |
| `make serve` | Start uvicorn with `--reload` on a hardcoded `0.0.0.0:8100` (dev only) |
| `make clean` | Remove virtualenv, caches, and build artifacts |
