# Golem Architecture

## What is Golem?

Golem is an expandable agentic harness for local LLMs. It orchestrates multiple agent topologies -- from simple single-agent loops to multi-agent collaborative sessions -- against locally-served models, with a plugin-based tool system and real-time status streaming.

Named after the animated beings from Jewish folklore: crafted from raw materials, brought to life to follow instructions and carry out tasks.

## Design Goals

1. **Local-first inference.** All LLM calls target locally-served models (currently Qwen 3.6 via llama-server). Cloud backends (e.g., OpenRouter) are supported as optional fallbacks, not dependencies.

2. **Multiple agent topologies.** Different tasks call for different orchestration patterns. A simple question shouldn't invoke a 15-step research pipeline, and a complex research task shouldn't be squeezed through a single ReAct loop.

3. **Plugin-based extensibility.** Adding a tool or persona should never require modifying core orchestration code. New capabilities are registered, not wired in.

4. **Intermediate visibility.** Long-running agent sessions (research, collaborative analysis) stream status updates in real-time. The user always knows which agent is working and what it's doing.

5. **Production-quality code.** Strict typing, structured logging, typed exceptions, and comprehensive tests. This is open source software intended to be read and evaluated.

---

## Hardware Context

The reference deployment runs on an NVIDIA DGX Spark:

- 128 GB unified memory, 273 GB/s bandwidth
- Two llama-server instances serving Qwen 3.6 models:
  - **Qwen 3.6-27B** (dense, 27B active parameters): strong reasoning, used for supervisor roles and complex tasks
  - **Qwen 3.6-35B-A3B** (MoE, ~3B active parameters): fast inference, used for focused worker tasks
- Both models: 131K context, q8_0 KV cache, MTP speculative decoding, multimodal support via mmproj
- MTP constrains each instance to a single parallel slot (`--parallel 1`)

The harness itself runs in a Docker container, separate from the inference hardware. It connects to the llama-server endpoints over the network.

### Parallelism Constraints

The single-slot constraint from MTP means the only path to concurrent LLM execution is cross-model parallelism -- sending requests to both the 27B and 35B-A3B simultaneously. Intra-model parallelism (multiple requests to the same model) would require disabling MTP or running additional instances.

This constraint directly influenced the topology design: the supervisor pattern is valuable not primarily for speed (calls are largely sequential) but for separation of concerns -- giving each agent a focused tool set, a tuned system prompt, and potentially a different model.

Tool execution, however, is genuinely parallelizable. Tools don't touch the GPU, so `asyncio.gather()` on concurrent tool calls is free performance.

---

## System Architecture

```
Open WebUI (frontend)
    |
    | OpenAI-compatible API (SSE streaming)
    v
FastAPI Layer
    |
    | Resolves topology from model name
    v
Graph Registry
    |
    | Returns compiled LangGraph for the requested topology
    v
LangGraph Agent Graph  (react: single loop; research: supervisor + workers)
    |
    +---> Node: call_model() ---> LLM Client -----------------> llama-server
    |          (research routes via AdmissionRouter: slot + health placement)
    |
    +---> Node: execute_tools() ---> Tool Registry ---> Tool implementations
    |                                                    (web_search, fetch_webpage call out)
    |
    +---> StatusEmitter ---> SSE queue ---> streamed to user

Health Monitor (background) ---> probes backends + tools ---> /health, status page
                            \--> consulted by AdmissionRouter for live placement
```

### Layer Responsibilities

**FastAPI Layer** (`golem/api/`): Thin HTTP surface. Validates requests, resolves topology, streams responses. Implements the OpenAI-compatible chat completions API so Open WebUI (or any OpenAI-compatible client) can connect without modification. Does not contain business logic.

**Agent Layer** (`golem/agent/`): LangGraph graph definitions, reusable node functions, and agent state models. Node functions are plain async functions with dependency injection -- they receive LLM clients, tool registries, and status emitters as parameters, making them testable in isolation.

**Tool Layer** (`golem/tools/`): Plugin-based tool system. Tools inherit from `BaseTool`, register with the `ToolRegistry`, and are discovered at startup from an explicit manifest. The registry supports pre/post execution hooks for logging, metrics, and auditing; hooks observe rather than gate, so concurrency limiting lives on `ExternalTool` instead (see Tool Lifecycle Hooks).

**LLM Layer** (`golem/llm/`): Async HTTP client wrapping `httpx`, targeting OpenAI-compatible endpoints. Handles reasoning format parsing (extracting `<think>` blocks), error recovery, and timeout management. The `ModelRouter` selects backends based on capability requirements. For the research topology, an `AdmissionRouter` sits in front of the client: it routes every supervisor and worker call through a slot-and-health-aware admission layer (placement on a healthy backend with a free slot, deadline-bounded waiting under contention, transport-error failover, and a degraded fallback to the supervisor backend when no worker backend is healthy). The client's `chat` also records each call's token usage into a request-scoped tally that the API layer reports per request (see Token Usage Reporting).

**Health Monitor** (`golem/health/`): A background task that probes every backend and external tool on a fixed interval and records an immutable per-component health snapshot (state, reason, latency). It backs the `/health` endpoint and the human status page, and the research admission layer consults it for live backend placement and marks a backend down on a request-path transport failure. A down backend marks the system `degraded`; a down tool is surfaced but does not, since tools are optional.

**Status System** (`golem/status.py`): The `StatusEmitter` protocol is injected into every node function and tool. Status events are pushed to an async queue, read by the SSE streaming handler, and formatted as inline markdown in the response stream. This provides real-time visibility into agent activity without requiring frontend changes. In the research topology, each worker emits under a `Researcher:<label>` name and the supervisor under `Supervisor`, threaded through one stream.

---

## Agent Topologies

Golem supports multiple orchestration patterns, exposed to the user as different "models" in the Open WebUI interface. The user selects a topology by choosing the appropriate model name.

### Quick (ReAct)

A single agent with a tool-calling loop. The LLM decides on each iteration whether to call a tool or produce a final response.

```
User -> [Agent] -> tool call? -> [Tools] -> back to Agent
                -> final answer? -> Response
```

Best for: simple questions, quick lookups, calculations, single-step tasks.

### Research (Bounded Supervisor/Worker)

A supervisor agent decomposes a query into focused, non-overlapping subtasks and dispatches an isolated ReAct worker per subtask, then assesses the gathered findings over bounded rounds and synthesizes a cited report. At decomposition the supervisor may instead answer directly, when the query plainly needs no fresh external information.

```
START -> decompose
decompose --answer--> finalize_direct -> END
decompose --plan----> run_round   (dispatch all subtasks as workers, in parallel)
run_round -> assess
assess --continue--> run_round    (new subtasks; bounded by max_rounds)
assess --done------> synthesize -> END
```

Each worker is the Quick ReAct loop reused in isolation, restricted to the `research`-tagged tools (`web_search`, `fetch_webpage`) and given its own per-agent budget. The supervisor runs on the 27B model (stronger reasoning for decomposition and synthesis); workers run on the configured worker backends. The graph fans out every subtask and the admission layer (below) throttles them to available slots, so independent workers run concurrently across backends (cross-model parallelism) up to the live slot capacity.

The whole run is bounded: a configurable round cap, separate per-agent LLM/tool/token budgets for the supervisor and each worker, and a global wall-clock deadline as the master stop. When any hard limit is hit the run still synthesizes a report (graceful synthesize-on-stop) and appends a human-gated continuation offer; on the next turn the prior report is carried forward and the supervisor re-plans from its stated gaps.

Synthesis is grounded. The report cites sources inline as `[n]` drawn only from a fixed, deduped, numbered set built from the pages workers actually fetched. An integrity guard verifies every citation resolves (one repair retry, then any still-dangling marker is stripped), the numbered set is split into cited ("used") and gathered-but-uncited ("referenced") sources appended as a sources section, and remaining gaps (uncovered angles, empty or errored subtasks) are surfaced in the report.

Best for: research questions, multi-faceted analysis, tasks requiring multiple information sources.

### Collaborative (Multi-Agent Deliberation) -- planned (M3, not yet implemented)

Multiple agents with distinct personas take turns contributing to a shared conversation. An organizer agent selects which personas to include based on the task, and a router manages turn order and termination.

```
User -> [Organizer] -> select personas, define session
            |
            v
        [Router] -> who speaks next?
            |
            +--> [Researcher] -> findings
            +--> [Critic] -> weaknesses identified
            +--> [Writer] -> revised draft
            +--> [Researcher] -> additional evidence
            |
        [Router] -> done? -> synthesize -> Response
```

Personas are defined as templates (system prompt + optional tool set) stored in a persona library. The organizer selects and parameterizes them dynamically -- two instances of the same "advocate" persona can defend opposing positions.

Best for: writing and editing, design evaluation, multi-perspective analysis, deep learning/understanding.

---

## Key Design Decisions

### Why a custom LLM client instead of LangChain's ChatOpenAI?

LangChain's `ChatOpenAI` works but introduces the `langchain-openai` dependency tree, obscures error handling with local endpoints, and makes it harder to implement model routing between multiple local backends. A custom `httpx` wrapper provides full control over:

- Timeout management (local models can take 30+ seconds on long generations)
- Reasoning format parsing (`<think>` block extraction for Qwen's deepseek format)
- Error handling with typed exceptions specific to our backend configuration
- Health checking against llama-server's `/health` endpoint

The client accepts and returns `langchain-core` message types directly, avoiding a conversion layer while maintaining compatibility with LangGraph's state management.

### Why langchain-core message types instead of custom types?

LangGraph uses `langchain-core` message types (`HumanMessage`, `AIMessage`, `ToolMessage`) throughout its state management and reducers. Defining parallel custom types and maintaining conversion functions would add an adapter layer with no practical benefit. The LLM client handles OpenAI-format serialization internally -- that conversion is a client implementation detail, not an architectural boundary.

### Why ABC for tools instead of Protocol?

Tools use `BaseTool` as an Abstract Base Class (with `Generic[ArgsT]` for type-safe argument handling) rather than a structural Protocol. The reasons:

- **Shared validation logic.** `BaseTool.run()` handles argument validation via Pydantic and exception wrapping for every tool. Tool authors implement only `execute()` with the business logic.
- **Immediate error detection.** Forgetting to implement an abstract method raises `TypeError` at instantiation, not at call time during an agent session.
- **Clean contract.** "Inherit from `BaseTool[YourArgsType]`, implement `metadata` and `execute()`" is a simple, enforceable contract.

The coupling cost (tools import the base class) is acceptable because all tools live in the same codebase.

### Why StatusEmitter is a Protocol (not ABC)

Unlike tools, `StatusEmitter` is an injection point -- nodes and tools receive it as a dependency. A Protocol enables different implementations without inheritance:

- `StreamingStatusEmitter`: production use, pushes to an async queue for SSE
- `CollectingStatusEmitter`: testing, collects events for assertions

Any callable matching the interface works, which simplifies testing.

### Why expose topologies as model names?

Open WebUI queries `/v1/models` and presents available models in a dropdown. By mapping each topology to a model name (`golem-quick`, `golem-research`, `golem-collab`), users select their orchestration pattern through the existing UI with zero frontend work. This also means any OpenAI-compatible client can use Golem by targeting the appropriate model name.

### Why capability-tagged backends?

Each backend declares its capabilities (`text`, `vision`, `reasoning`). The `ModelRouter` matches task requirements to capable backends. This abstraction handles:

- **Current state**: two local models with overlapping capabilities
- **Future state**: cloud backends (OpenRouter) alongside local models, with cost and capability differences
- **Hardware changes**: adding or removing models requires only config changes, not code changes

### Why budget tracking?

Agent loops can run away. A research topology with multiple workers generating long outputs can consume the 131K context window or run for minutes. Per-topology configurable limits on LLM calls, tool calls, total tokens, and wall-clock time prevent runaway execution and provide resource usage visibility. The research topology carries separate budgets for the supervisor and each worker, plus a round cap and a global wall-clock deadline; hitting any of them stops the run gracefully into synthesis rather than erroring.

### Why a slot-and-health-aware admission layer?

MTP pins each llama-server to a single slot, so concurrency comes only from spreading calls across backends, and a backend can be unreachable at any moment. Rather than choosing a backend once at build time (health-blind), the research topology routes every LLM call through an `AdmissionRouter`: a slot is one in-flight call, held only for its duration. Each call is placed on the first healthy candidate backend with a free slot (worker calls prefer the configured worker backends in priority order, falling back to the supervisor backend when none are healthy), waits under contention bounded by the run deadline, and fails over to the next candidate on a transport error, marking the failed backend down. Capacity is therefore the live sum of free slots over healthy backends, recomputed per call, with no restart or config reload when a backend appears or disappears.

### Why inline citations from a fixed source set?

A research report is only trustworthy if its claims trace to sources. Synthesis is handed a numbered set built deterministically from the pages workers fetched (deduped by URL), and is told to cite only from it. The numbers that resolve are enforced in code, not trusted from the model: an integrity guard does one repair retry and then strips any dangling marker, so the report never ships a citation that points nowhere. Keeping the citable set fixed and external to the model also keeps the door open for a separate citation pass over richer stored findings later (M4) without reworking synthesis.

---

## Tool System

### Adding a New Tool

1. Create a file in `golem/tools/` (e.g., `web_search.py`)
2. Define a Pydantic model for the tool's arguments
3. Subclass `BaseTool[YourArgsType]`
4. Implement the `metadata` property (name, description, args schema, tags)
5. Implement `execute()` with the tool's logic
6. Add the dotted import path to the `tools_manifest` list in `golem.yaml`

No core code changes required. The registry discovers and registers the tool at startup.

### Tool Lifecycle Hooks

The `ToolRegistry` supports pre-execution and post-execution hooks -- async callables that run before and after every tool invocation. Uses include:

- **Logging**: record every tool call with inputs, outputs, and duration
- **Metrics**: track call counts, durations, and failure rates per tool
- **Auditing**: record tool usage for post-hoc analysis of agent behavior

Hooks observe; they do not gate. A pre-hook returns `None` and its exceptions are caught and logged, so it cannot block, delay, or veto a call, and the post-hook is not `finally`-guaranteed, so anything a pre-hook acquires has no reliable release. Gating uses -- concurrency limiting, rate limiting, and the eventual human approval of high-impact tool calls -- therefore cannot be built on hooks as they stand; each needs a change to the invoke contract.

Concurrency limiting accordingly lives on `ExternalTool.execute` instead. Each external tool holds its own `asyncio.Semaphore`, sized by a `max_concurrency` class attribute that subclasses override. The permit is taken before the availability check (which issues its own outbound re-probe) and released in a `finally` on every exit path, and a caller that waits past `acquire_timeout` gets a failed result without taking a permit. Because tool instances are process singletons shared by every worker, this bounds a tool's total outbound concurrency for the process. `web_search` caps at 3, a measured value set by an upstream engine's bot-blocker threshold rather than a preference; the base default of 64 is deliberately non-binding.

Hooks are registered on the registry, not on individual tools. They apply uniformly.

---

## Configuration

Golem uses a layered configuration approach:

### golem.yaml

Runtime configuration: backend definitions, topology settings, tool manifest, budget limits. This file contains environment-specific values (endpoint URLs, model names) and should not be committed to version control. A `golem.yaml.example` with placeholder values is provided.

### golem.md

Project context injected into every agent's system prompt. Contains persistent instructions about user preferences, available services, and behavioral guidelines. Think of it as the agent's long-term memory that doesn't require a database -- editable with a text editor, version-controllable, and effective immediately on restart.

### Environment Variables

All configuration values can be overridden via environment variables with the `GOLEM_` prefix. Secrets (API keys for cloud backends) should always use environment variables, never config files.

---

## Observability

### Structured Logging

All logging routes through `structlog`. Three independent knobs control output, all in `golem.yaml` (each with a `GOLEM_`-prefixed env override): `log_level` sets the verbosity of Golem's own loggers; `log_format` picks the renderer (`json` for one structured object per line, `console` for colourised human-readable, or `auto` = console at DEBUG and JSON otherwise); and `log_third_party_level` sets the level for the chatty `httpx`/`httpcore`/`uvicorn.access` loggers separately, so raising Golem to DEBUG does not pull in the httpcore firehose unless asked. Logging is configured at process startup on both entry points (`python -m golem` and the container's `uvicorn --factory`). Every log entry within a request includes a correlation ID (UUID7, time-ordered) that threads through all LLM calls, tool executions, and status events for that request. Filter by correlation ID to trace a single request through the entire system.

### Health Monitor and Status Page

A background `HealthMonitor` probes every backend and external tool at startup and then every `health_interval` seconds. Each probe records an immutable `HealthStatus` snapshot (state, reason, last-checked time, latency). `GET /health` returns 200 always (it is a liveness endpoint) with a per-component map and an `ok`/`degraded` status driven by backend health; `GET /` renders the same data as a human status page, together with the loaded configuration: the file it came from and when that file last changed, each backend's settings checked against what its server reports (model, context length, slots, vision), the topologies, and the remaining settings. The research admission layer reads the monitor for placement and marks a backend unavailable on a request-path transport failure, which the next periodic probe clears once the backend returns.

### Status Streaming

Status events stream to the user in real-time as inline markdown within the SSE response:

```
> **[Supervisor]** Decomposing task into 3 subtopics...
> **[Researcher:US]** Searching for "US AI regulation 2025"...
> **[Researcher:US]** Reading whitehouse.gov/ai-executive-order...
> *[thinking]* The US approach focuses on executive orders rather than legislation...

Here is my analysis:
...
```

Thinking tokens (from the model's `<think>` blocks) are optionally streamed, controlled by `stream_thinking` per topology.

### Token Usage Reporting

Each response reports what the request consumed, in the OpenAI `usage` shape (`prompt_tokens`, `completion_tokens`, `total_tokens`). A streaming request gets it only when it asks for `stream_options.include_usage`: the stream then ends with one extra chunk carrying an empty `choices` array and the usage object, sent after the final answer and before `data: [DONE]`. A blocking response always carries `usage`. In Open WebUI, the per-model Usage capability is what sends `include_usage`, so for streamed replies that checkbox decides whether a Golem model's replies carry usage; a model whose Stream Chat Response parameter is off gets the blocking path and always carries it. Golem's content chunks still carry only `choices`, so openai-python's `.stream()` helper, which keeps only chunks marked `object: "chat.completion.chunk"`, sees just the usage chunk and returns a completion with empty `choices`; plain iteration over `create(stream=True)` gets both the content and the usage.

The figures are the sum over every successful backend call the request made: every ReAct turn for Quick; for Research, every supervisor call (decompose, assess, synthesize and their repair calls), every worker loop turn, and the worker finalize and salvage calls that the per-agent budgets deliberately leave uncounted. `total_tokens` is always `prompt_tokens + completion_tokens`. Four consequences follow:

- **The numbers are not the conversation's size.** Each call re-sends its own growing context, so `prompt_tokens` counts tokens presented to the backends, once per call, and a research run's total is many times the size of its chat. With prefix caching on the backends, much of that is cache hits, so it is not compute either. Open WebUI reads the latest reply's `prompt_tokens + completion_tokens` as the chat's size for its context counter and for context compaction, so the counter shows the inflated sum for Golem models.
- **With Open WebUI context compaction on, reported usage breaks research continuation.** Compaction triggers on that same figure, and one research run can exceed the default 80,000-token threshold by itself. On the next turn Open WebUI then summarizes away the earlier messages. For the common case (a limit-stopped first report, then "continue") that includes the report carrying the continuation marker, so Golem finds no marker and starts a fresh run on the literal follow-up text. Compaction is a global Open WebUI switch (off by default), and a per-model threshold cannot exempt a model unless the global token cap is raised. So either keep compaction off, or leave the Usage capability off on Golem Research (Open WebUI then estimates the chat's size from its text, as it did before Golem reported usage). Separately, if compaction is on for other models, point its Context Compaction Model at a non-Golem model; otherwise compaction asks the chat model itself to write the summary, which for Golem Research is a full research run.
- **Reported usage exceeds the budget tallies.** The budgets are per-agent control signals that keep only `total_tokens` and never roll up (see Why budget tracking?), so they are not a per-request figure. Usage is collected separately and does not change budget enforcement.
- **It is a lower bound.** A call that times out, stalls or fails over before the backend returns contributes nothing, because no usage is observable for it, and a backend that omits usage counts as zero.

Collection happens at one point: `LLMClient._parse_response`, which both paths of `LLMClient.chat` go through (the plain POST and the stall-bounded stream used for supervisor calls), records each call's usage into a request-scoped tally (`golem.llm.usage`) before parsing the reply, so a reply that fails to parse still counts. Every production LLM call goes through `chat`. The raw-line `LLMClient.chat_stream`, which has no callers today, does not record usage, so a future caller (for example M2.5 answer streaming) must record it itself. The tally lives in a `ContextVar` installed once per request by the API layer (inside the SSE generator for streaming, around `ainvoke` for blocking). LangGraph and `asyncio` copy the context into every node, gathered worker and heartbeat task, and the copy holds the same tally object, so the whole run records into one place. Every graph run also logs one `request usage` line (with the correlation id and the thread id of its `graph invoke` line), including runs a client disconnect cut short, so per-request usage is visible server-side whatever the client asked for.

---

## Roadmap

### M1: Walking Skeleton -- delivered
ReAct topology end-to-end. Config, LLM client, tool registry, status streaming, FastAPI layer. Two example tools (datetime, calculator). Open WebUI integration.

### M1.5: Containerization, Research Tools, Health Substrate -- delivered
Docker image and compose deployment. The `research`-tagged external tools `web_search` (SearXNG) and `fetch_webpage` (Browserless + trafilatura), backed by an `ExternalTool` base with an availability gate and soft-failure messages. The health package (`HealthStatus`, `HealthCheckable`, shared HTTP probe, `HealthMonitor`), backends conformed to it, and a `/health` endpoint plus a human status page that read the monitor.

### M2: Research Topology -- delivered
Bounded supervisor/worker research graph: decompose, parallel worker dispatch, assess over bounded rounds, graceful synthesize-on-stop. The slot-and-health-aware `AdmissionRouter` (per-call placement, deadline-bounded slot waits, transport-error failover, degraded supervisor floor) for cross-model concurrency. Source capture from `fetch_webpage`, inline `[n]` citations grounded in a fixed numbered set with a deterministic integrity guard and used/referenced split, gap surfacing, and human-gated continuation across a limit boundary. Hot-reload for `golem.md`.

### M3: Collaborative Topology -- planned
Persona library and registry. Collaborative organizer. Turn-based multi-agent deliberation. Dynamic persona selection.

### M4: Memory and Polish -- planned
Long-term memory store (SQLite or Redis). Conversation persistence (a durable checkpointer in place of the in-process `MemorySaver`). Compaction and pinning, a raw-findings store with a separate citation pass over richer findings. Error recovery and retry logic. Documentation.

### Future
- Cloud backend support via OpenRouter (fallback, benchmarking)
- Final-answer token-level streaming for the research report (M2.5)
- Self-escalation (ReAct agent recognizes when to invoke a more complex topology)
- Planning tools (explicit plan creation and tracking in agent state)
- MCP connectors and additional tools (file I/O, Home Assistant)
- Human-in-the-loop approval for high-impact tool calls
