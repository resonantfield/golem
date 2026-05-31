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
LangGraph Agent Graph
    |
    +---> Node: call_model() ---> LLM Client ---> llama-server
    |
    +---> Node: execute_tools() ---> Tool Registry ---> Tool implementations
    |
    +---> StatusEmitter ---> SSE queue ---> streamed to user
```

### Layer Responsibilities

**FastAPI Layer** (`golem/api/`): Thin HTTP surface. Validates requests, resolves topology, streams responses. Implements the OpenAI-compatible chat completions API so Open WebUI (or any OpenAI-compatible client) can connect without modification. Does not contain business logic.

**Agent Layer** (`golem/agent/`): LangGraph graph definitions, reusable node functions, and agent state models. Node functions are plain async functions with dependency injection -- they receive LLM clients, tool registries, and status emitters as parameters, making them testable in isolation.

**Tool Layer** (`golem/tools/`): Plugin-based tool system. Tools inherit from `BaseTool`, register with the `ToolRegistry`, and are discovered at startup from an explicit manifest. The registry supports pre/post execution hooks for logging, rate limiting, and auditing.

**LLM Layer** (`golem/llm/`): Async HTTP client wrapping `httpx`, targeting OpenAI-compatible endpoints. Handles reasoning format parsing (extracting `<think>` blocks), error recovery, and timeout management. The `ModelRouter` selects backends based on capability requirements.

**Status System** (`golem/status.py`): The `StatusEmitter` protocol is injected into every node function and tool. Status events are pushed to an async queue, read by the SSE streaming handler, and formatted as inline markdown in the response stream. This provides real-time visibility into agent activity without requiring frontend changes.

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

### Research (Adaptive Hierarchical)

A supervisor agent decomposes complex tasks into subtasks and delegates to worker agents. The supervisor decides per-subtask whether to handle it directly (simple lookup) or spawn a full ReAct worker (multi-step investigation). The depth of the hierarchy emerges from task complexity rather than being configured.

```
User -> [Supervisor] -> decompose task
            |
            +--> simple subtask -> direct tool call
            +--> complex subtask -> [Worker Agent (ReAct loop)]
            +--> complex subtask -> [Worker Agent (ReAct loop)]
            |
        [Supervisor] -> synthesize results -> Response
```

The supervisor runs on the 27B model (stronger reasoning for decomposition and synthesis). Workers can run on either model, enabling cross-model parallelism for independent subtasks.

Best for: research questions, multi-faceted analysis, tasks requiring multiple information sources.

### Collaborative (Multi-Agent Deliberation)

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

Agent loops can run away. A research topology with multiple workers generating long outputs can consume the 131K context window or run for minutes. Per-topology configurable limits on LLM calls, tool calls, total tokens, and wall-clock time prevent runaway execution and provide resource usage visibility.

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
- **Rate limiting**: prevent runaway loops from calling a tool excessively
- **Approval**: pause for user confirmation before executing high-impact tools (future)
- **Auditing**: record tool usage for post-hoc analysis of agent behavior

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

All logging uses `structlog` with JSON output. Every log entry within a request includes a correlation ID (UUID7, time-ordered) that threads through all LLM calls, tool executions, and status events for that request. Filter by correlation ID to trace a single request through the entire system.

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

---

## Roadmap

### M1: Walking Skeleton
ReAct topology end-to-end. Config, LLM client, tool registry, status streaming, FastAPI layer. Two example tools (datetime, calculator). Open WebUI integration.

### M2: Research Topology
Adaptive hierarchical graph. Supervisor with worker dispatch. Cross-model routing (27B supervisor, 35B-A3B workers). Hot-reload for `golem.md`.

### M3: Collaborative Topology
Persona library and registry. Collaborative organizer. Turn-based multi-agent deliberation. Dynamic persona selection.

### M4: Memory and Polish
Long-term memory store (SQLite or Redis). Conversation persistence. Compaction and pinning. Error recovery and retry logic. Documentation.

### Future
- Cloud backend support via OpenRouter (fallback, benchmarking)
- Containerization (Dockerfile, compose.yaml)
- Self-escalation (ReAct agent recognizes when to invoke a more complex topology)
- Planning tools (explicit plan creation and tracking in agent state)
- Additional tools (web search via SearXNG, page fetching via Browserless, file I/O, Home Assistant)
- Human-in-the-loop approval for high-impact tool calls
