# Golem Architecture

## What is Golem?

Golem is an expandable agentic harness for local LLMs. It orchestrates agent topologies against locally served models, with a plugin-based tool system and real-time status streaming. Two topologies run today: a single-agent ReAct loop (Quick) and a bounded supervisor/worker research topology (Research). A multi-agent collaborative topology is planned (M3).

Named after the animated beings from Jewish folklore: crafted from raw materials, brought to life to follow instructions and carry out tasks.

## Design Goals

1. **Local-first inference.** All LLM calls target locally served models through OpenAI-compatible servers (llama-server and vLLM in the reference deployment).

2. **Multiple agent topologies.** Different tasks call for different orchestration patterns. A simple question shouldn't invoke a 15-step research pipeline, and a complex research task shouldn't be squeezed through a single ReAct loop.

3. **Plugin-based extensibility.** Adding a tool or persona should never require modifying core orchestration code. New capabilities are registered, not wired in. Tools meet this today, with two couplings for tools meant for research workers (see Adding a New Tool); personas arrive with the collaborative topology.

4. **Intermediate visibility.** Long-running agent sessions (research today, collaborative analysis later) stream status updates in real time. Status lines name the agent that is working and what it is doing; thinking lines are the one exception (see Status Streaming).

5. **Production-quality code.** Strict typing, structured logging, typed exceptions, and comprehensive tests, enforced in CI: every pull request and every push to main runs `make check` (ruff lint, ruff format check, mypy strict, pytest), and ShellCheck lints the host-side serving scripts whenever they change. This is open source software intended to be read and evaluated.

---

## Hardware Context

Golem reaches its model servers over HTTP through the OpenAI-compatible API and knows each one through its `golem.yaml` entry, chiefly a URL, a `server_type` (`llama-server`, `vllm` or `openai-generic`, which selects the health-probe strategy) and a `slots` count, the number of calls it can serve at once. Topologies map their roles to these backends by name, so changing hardware is a config change, not a code change.

### Reference deployment

| Role | Server | Hardware | Slots | Vision |
|---|---|---|---|---|
| Research supervisor | llama-server with MTP speculative decoding | NVIDIA DGX Spark (128 GB unified memory, 273 GB/s bandwidth) | 1 | on |
| Research workers and Quick | vLLM | one dedicated GPU | 4 | on |

The vLLM worker's host-side tooling (launch scripts, systemd units, smoke gate, benchmark harness) lives in [serving/vllm-worker](../serving/vllm-worker/README.md), and the measurements behind its configuration, including the 4-slot choice, are in the [benchmark report](benchmarks/2026-11-01-qwen38-27b-rtx3090.md). Image input was off for those benchmark runs and was enabled afterwards. None of the serving tooling is part of the Golem image.

The harness itself runs in a Docker container, separate from the inference hardware. It reaches the model servers at the URLs in `golem.yaml`, and the tool services (SearXNG for `web_search`, Browserless for `fetch_webpage`) by service name on the Docker network it shares with Open WebUI. It runs as a single uvicorn worker: the admission layer's slot counts, the health monitor and the `MemorySaver` checkpointer all live in process memory, so a second worker would keep its own slot counts and over-admit the backends. Build and deployment steps are in the [README](../README.md).

### Parallelism Constraints

MTP constrains a llama-server instance to a single parallel slot (`--parallel 1`), so the supervisor backend serves one call at a time. A batching server such as vLLM serves several calls at once, up to its `max-num-seqs` and what its KV cache can hold; the reference worker serves 4. Research capacity is the live sum of free slots over healthy backends (see Why a slot-and-health-aware admission layer?).

The supervisor's own calls are inherently sequential (decompose, then an assessment after each round, then synthesis), so the supervisor pattern is valuable not primarily for speed but for separation of concerns: each agent gets a focused tool set, a tuned system prompt, and potentially a different model. The parallelism comes from the workers, whose calls in a round run concurrently on the batching backend.

Tool execution is parallel too. Tools don't touch the GPU, so the tool calls of one model turn run concurrently via `asyncio.gather()`, bounded per tool by `ExternalTool.max_concurrency` (see Tool Lifecycle Hooks).

---

## System Architecture

```
Open WebUI (or any OpenAI-compatible client)
    |
    | /v1/chat/completions (SSE streaming or blocking)
    v
FastAPI Layer
    |
    | Resolves the topology from the model name (config key or display_name)
    v
Compiled LangGraph graph (one per topology, built at startup)
    |
    +---> Quick: agent node ----------------------------------------> LLMClient ---> backend
    |
    +---> Research: decompose / assess / synthesize, worker loops
    |         ---> AdmissionRouter (slot + health placement, failover) ---> LLMClient ---> backends
    |
    +---> tools node ---> Tool Registry ---> Tool implementations
    |                                         (web_search -> SearXNG, fetch_webpage -> Browserless,
    |                                          view_image -> the image's own host)
    |
    +---> StatusEmitter ---> LangGraph custom stream ---> SSE handler ---> streamed to user

Backends: llama-server, vLLM, or another OpenAI-compatible server.

Health Monitor (background) ---> probes backends + tools ---> /health, status page
                            \--> consulted by AdmissionRouter for live placement
```

### Layer Responsibilities

**FastAPI Layer** (`golem/api/`): Thin HTTP surface with no agent logic. It serves `POST /v1/chat/completions` (streaming and blocking), `GET /v1/models` (one model per topology, with the topology's `display_name` as its id), `GET /health`, and a human status page at `GET /`. It implements the OpenAI-compatible chat completions API so Open WebUI (or any OpenAI-compatible client) can connect without modification. A request names its topology by display name or config key; an unknown name gets HTTP 404, and a topology whose builder is neither `react` nor `research` gets HTTP 400. Every error reply the layer writes has the OpenAI error shape, and a run that fails is answered with a classified, fixed text (see Error Replies). The layer converts the OpenAI messages to langchain-core types (user, assistant and system turns; tool turns and text-less assistant turns are dropped), removes interim reports and, in older chats, status lines from earlier assistant turns (see Status Streaming), seeds the topology's initial state, installs the request-scoped usage tally (and, for Quick, the URL provenance registry), and streams status and the final answer. The request's `temperature` and `max_tokens` are accepted but not used: sampling is set by Golem's own call sites.

**Agent Layer** (`golem/agent/`): LangGraph graph definitions, reusable node functions, prompts, and agent state models. `graph.py` and `nodes.py` hold the Quick ReAct loop; `agent/research/` holds the research supervisor graph, the worker subgraph and its finalize phase, the citation helpers, and the research data models. Node functions are plain async functions with dependency injection: the builders close over the dependencies and pass them as keyword arguments, so nodes are testable in isolation. Quick's model node receives an `LLMClient`; research nodes receive the `AdmissionRouter` instead. Tool registries and status emitters are injected the same way.

**Tool Layer** (`golem/tools/`): Plugin-based tool system. Tools inherit from `BaseTool` (self-contained) or `ExternalTool` (backed by an HTTP service), are loaded at startup from the `tools_manifest` list of dotted class paths, and register by name with the `ToolRegistry`. The registry supports pre/post execution hooks for logging, metrics, and auditing; hooks observe rather than gate, so concurrency limiting lives on `ExternalTool` instead (see Tool Lifecycle Hooks). `fetch_webpage` is the only tool that produces citable sources, and a per-run URL provenance registry decides which URLs it and `view_image` may fetch (see URL provenance and source integrity).

**LLM Layer** (`golem/llm/`): `LLMClient` is an async HTTP client wrapping `httpx`, one per OpenAI-compatible backend. It converts messages to and from the wire format, extracts reasoning (the server's split reasoning field, plus `<think>` blocks when the backend's `reasoning_format` is `deepseek`), applies a JSON-schema structured-output constraint only on backends that declare `supports_structured_output`, can send per-request `chat_template_kwargs` (the thinking-off switch) and, on backends that declare `supports_thinking_budget`, a per-request cap on thinking, keeps only the newest `max_images_per_request` images of a request (and none for a backend that does not list `vision`; a short text stands in for each one left out), sends the model's earlier thinking back when the caller asks for it (see Kept thinking), and maps failures to typed exceptions. A call is either a plain POST bounded by the backend's `llm_request_timeout_seconds` or, for research supervisor calls, a stream that is aborted when it goes silent for `supervisor_stall_timeout_seconds`. A stream that ends with neither a finish reason nor `[DONE]` is an error, not a reply, and so is a stream in which the server reports an `error` event, whatever text came before it. The `ModelRouter` holds one client per configured backend and returns them by name; each topology maps its roles to backend names in config. For the research topology, an `AdmissionRouter` sits in front of the clients: it routes every supervisor and worker call through a slot-and-health-aware admission layer (placement on a healthy backend with a free slot, deadline-bounded waiting under contention, failover on transport errors, and a degraded fallback to the supervisor backend when no worker backend is available). Quick bypasses it and calls its backend's client directly. The client's `chat` also records each call's token usage into a request-scoped tally that the API layer reports per request (see Token Usage Reporting).

**Health Monitor** (`golem/health/`): A background task that probes every backend and external tool at startup and then on a fixed interval. Backends are probed through a strategy chosen by `server_type` that classifies occupancy (dead, idle, busy, unknown) and token progress without running inference; tools get a liveness check of their service. It backs the `/health` endpoint and the human status page, the research admission layer consults it for live backend placement, and the admission layer marks a backend down on a request-path failure. A down backend marks the system `degraded`; a down tool is surfaced but does not, since tools are optional.

**Status System** (`golem/status.py`): The `StatusEmitter` protocol is injected into every node function and tool. The production emitter wraps the node's LangGraph `StreamWriter`: each event goes onto the graph's custom stream, which the SSE streaming handler consumes (`astream(stream_mode="custom")`) and sends as reasoning text in the response stream. This provides real-time visibility into agent activity without requiring frontend changes. In the research topology the supervisor emits under `Supervisor` and each worker under `Researcher:<label>`. LangGraph does not carry the writer across the worker subgraph's imperative invocation, so the research graph passes its writer to each worker through the invocation config and every event reaches the one stream. Tools receive an emitter, but the current tools emit nothing; the tools node reports each call and its result.

---

## Agent Topologies

Golem supports multiple orchestration patterns, exposed to the user as different "models" in the Open WebUI interface. The user selects a topology by choosing the appropriate model name. Behavioral limits worth knowing before relying on either topology are listed under [Known limitations](../README.md#known-limitations) in the README.

### Quick (ReAct)

A single agent with a tool-calling loop. The LLM decides on each iteration whether to call a tool or produce a final response.

```
User -> [Agent] -> tool call? -> [Tools] -> back to Agent
                -> final answer? -> Response
```

Quick runs on the backend mapped to its `default` role and calls that backend's client directly. It does not go through the admission layer, so its calls are not counted against the backend's `slots`, are not placed by health, and get no failover. It is offered every registered tool, not only the `research`-tagged ones, except that `view_image` needs a backend that lists `vision`. It sends the conversation the client resent, without the status lines of earlier answers, with one leading system message: Golem's prompt (golem.md, if present, then today's date, then the ReAct instructions), with any client system messages (an Open WebUI system prompt or memory block, for example) merged beneath it. Other message content, images included, passes through to the backend unchanged, up to the backend's image limit.

Quick's budget is the flat `max_llm_calls`, `max_tool_calls` and `max_total_tokens`. When the LLM-call or token budget runs out, the loop ends with a short budget message as the reply; once the tool budget is spent, further tool calls get a budget-exhausted result instead of running. A call to a tool name that does not exist gets a failed result naming the tools on offer, is not charged to the tool budget, and the loop continues; the research worker shares this tool node, so the same holds there. The flat `max_wall_clock_seconds` is accepted but nothing enforces it for Quick (see [configuration.md](configuration.md)). Quick reads golem.md once, when its graph is built at startup.

**Kept thinking.** Quick and the research worker loop send the thinking of the earlier steps of the same request back with each assistant message, so a later step can build on it. The client puts it, exactly as received, in a field of its own beside `content`, under the name the server used in its last reply that held thinking (`reasoning` or `reasoning_content`, the latter before the first one). A worker that moves to another backend therefore uses the new server's name. `keep_thinking: false` on a backend turns it off. The supervisor steps, repair calls, finalize and the interim report never send it, nor does a call with thinking switched off, and thinking from earlier chat turns is not restored. Prompts grow faster this way; a worker's reminder at 75 percent of the context window covers that.

Best for: simple questions, quick lookups, calculations, single-step tasks.

### Research (Bounded Supervisor/Worker)

A supervisor agent decomposes a query into focused, non-overlapping subtasks and dispatches an isolated ReAct worker per subtask, then assesses the gathered findings over bounded rounds and synthesizes a cited report. At decomposition the supervisor may instead answer directly, when the query plainly needs no fresh external information, or ask the user one question (see below).

```
START -> decompose
decompose --answer--> finalize_direct -> END   (also a clarifying question)
decompose --plan----> run_round   (dispatch all subtasks as workers, in parallel)
run_round -> assess
assess --continue--> run_round    (new subtasks; bounded by max_rounds)
assess --done------> synthesize -> END
```

Each worker is an isolated ReAct loop. It reuses Quick's tool node but has its own model node, which routes every call through the admission layer as the `worker` role, and it is offered only the `research`-tagged tools (`web_search`, `fetch_webpage`, `calculator`, and `view_image` when at least one configured worker backend lists `vision`). A separate finalize phase then turns the worker's draft or transcript into a structured finding. The supervisor runs on the backend mapped to the `supervisor` role; workers run on the `worker` backends in priority order. The graph fans out every subtask of a round at once (at most `max_workers`; a larger plan is trimmed) and the admission layer throttles them to free slots, so workers run concurrently across and within backends up to the live slot capacity.

The supervisor plans from the latest user turn plus, on a follow-up, the previous exchange (see below) or, on a continuation, the carried-forward report. Older turns and client system messages are not passed to the supervisor or the workers.

**Attached images.** The images of a run are the `image_url` parts of the previous question, if there is one, followed by those of the turns that make up the query. They are named `attachment:1`, `attachment:2` and so on in that order (`agent/research/pictures.py`), and a name never changes within the run. When the supervisor backend lists `vision`, the human message of decompose, assess and synthesize is the text followed by those images, each after its name. Decompose and assess are told to put what matters in them into the plan's background in words, because workers do not see them, and to name an image in a subtask that needs a look at it. A worker opens it with `view_image` by that name, and its instructions say not to put private details from an attached picture into a search or a web address unless the subtask asks for it. That is an instruction, not a guarantee. Where workers have no `view_image`, both steps are told instead that workers cannot see the images.

Decompose sees the previous question's images with `(from the earlier question)` after the name. Only those whose name appears in the stored plan's background or subtasks go further, to assess, synthesis and the workers; the state keeps their names (`earlier_pictures`). Images of older questions are never used, and a continuation has only those of its own turn. Without `vision` the supervisor gets text only, with a sentence saying how many images of the current query it cannot see; workers can still open those, and earlier images go no further. A turn that holds only images asks "Explain what the attached image shows." The images are read from `messages` at each step, not copied into the state.

**Follow-up questions.** When the conversation holds an earlier answered question and the request is not a continuation, the API layer seeds the latest assistant turn before the query (`previous_answer`, at most 120,000 characters) and the user turn before that (`previous_question`, at most 4,000), both cut at a line break. A longer answer loses text before its last `## Sources` heading, so the source list stays whole; without that heading, or when the list alone is too long, it is cut from the end. A run that never answered is skipped. Only decompose reads them, with a note on how to use them: ignore the exchange when the query is about something else, answer directly when the earlier answer already contains what is asked, and otherwise plan research that names everything in full. A direct answer on a follow-up loses any bare `[n]` marker, because no source list follows it; numbered links such as `[1](https://...)` are kept. Assess and synthesis get the first plan's `background` as `query_context` (also when images are attached), placed after the query, instead of the earlier report, whose `[n]` numbers would clash with the new source list. Workers get neither. The images of the previous question are described under Attached images. Nothing is stored: the exchange comes from the history the client resends, so findings that did not reach the earlier report are not available.

**One clarifying question.** With `limits.clarify` on (the default), the planner may return `clarify` with one question instead of a plan, when the query cannot be planned well without the answer. The question goes out the way a direct answer does, followed by a fixed marker line, and no worker starts. When the latest assistant turn ends with that marker, the next request is the reply: `research_query` (`agent/research/conversation.py`), the one function every step reads the query from, returns the original question, Golem's question and the reply together. The previous exchange is then the one before the original question, and links are taken from the original question and the reply, not from Golem's question. The option is left out of the prompt, and a `clarify` reply goes to the repair call, when the setting is off, on a continuation, or when the user has just answered a question, so Golem never asks twice in a row.

Workers never see the user's query. The planner writes their context instead: each plan carries a `background` note of two to four sentences naming the country, people, organizations and time period, with anything the query takes for granted marked as the user's claim. Code puts it at the head of every worker's first message, so no subtask depends on the planner repeating the context. It is limited to 1,200 characters, cut at a sentence end. A plan without one, or with `null`, is logged as a warning and costs no repair call; when assess continues without one, the previous plan's is reused.

#### Workers: research loop, then finalize

A worker starts from a fresh state: the worker instructions with golem.md and today's date prepended, then the plan's background and the subtask framed from its spec (objective, scope, output format, optional source hints), a zeroed budget, and no sources. Each loop turn is capped at `worker_turn_max_tokens`. The loop ends when the model sends a turn with no tool calls, or when one of its stops fires: any of the three worker budgets (the tool budget is batch-aware, so a turn whose requested tool calls would overshoot it is not executed), the run deadline, LangGraph recursion headroom, or a contained failure of a loop call. A worker budget ends only that worker, never the run: the worker goes on to finalize (if it read a page or opened a picture), and its finding is at best PARTIAL. When one LLM call remains, or fewer tokens than the larger of 12,000 and twice what the previous call used, or when the previous prompt filled more than 75 percent of the smallest context window among the configured worker backends, a short wrap-up reminder is appended to the next loop call.

A worker that neither read a page nor opened a picture skips finalize and returns a contentless finding (EMPTY, or ERRORED when the loop itself failed). One opened picture, attached or from the web, is enough evidence, although it is not a source. A complete draft that already is `WorkerResult` JSON (bare or in a code fence) and is not a stub becomes the finding as it is, because rewriting it loses detail (`accept_valid_draft`, on by default). Otherwise the worker makes one toolless consolidation call as the `worker` role, outside its budget. The call sees the transcript with the wrap-up reminders and the worker's system message removed (so golem.md does not reach it; today's date is added to its own prompt), trimmed when it exceeds `transcript_max_chars`, and instructions to restructure the last draft (completing it if it was cut off, or, with no draft, writing from the pages read) into a `WorkerResult` JSON object. Backends that declare `supports_structured_output` also receive the schema as a constraint; a tolerant parser (whole text, fenced block, first balanced object, then the text as prose) reads the reply. A reply with no content, one that ignored the schema, or a stub (shorter than `content_floor_chars`, or cut off mid-structure) gets one salvage retry with thinking turned off through the placed backend's `thinking_off_kwargs` (when `salvage_retry` is on, the default). Each finalize call is retried once on a transport failure. If the first call fails both times, the loop's last assistant message is parsed instead; if only the salvage call fails, the first call's result stands.

The call gets the pictures the worker opened, too, on both attempts, and the client applies its usual limit (the newest four, a replacement text for a server without `vision`). Each picture that is sent, at most four, lowers the character budget by 20,000; picture data does not count as text.

The trim works in whole turns, so a tool call and its results are kept or left out together. The subtask always stays, turns are considered newest first, one that does not fit is left out, and the newest is kept with its longest tool results shortened and marked. A tool call at the end that never ran is not sent; its text, if any, is.

The finding's status follows from what came back: ERRORED when a failure left no content; EMPTY when there is no content, or neither a source nor an opened picture; PARTIAL when the loop was cut short, the finalize outcome was not clean, or the worker listed uncovered gaps; OK otherwise. A terminal turn cut off by the per-turn cap adds a code-written entry to `uncovered`. The finding's sources are the pages the worker read, and they survive every stop path.

#### Bounds, stops and continuation

The run is bounded by the round cap (`max_rounds`), the supervisor's own LLM-call and token budget, each worker's budget, and a wall-clock deadline (`max_wall_clock_seconds`) set when the run is seeded. The deadline bounds slot waits, new worker turns, and new rounds. A call already in flight is not interrupted, and synthesis is exempt, so a run can finish after the deadline has passed.

Before each assessment, hard guards route straight to synthesis, in this order: the round cap, the deadline, less than 120 seconds of wall clock left (too little to finish another round), and the spent supervisor budget. An assess call that fails outright (no slot before the deadline, retries exhausted, or a backend error) also routes there. Each of these is a limit stop: it records a stop reason, and the run still synthesizes a report (graceful synthesize-on-stop). Only the model's own "done" decision, or an assess reply still unparseable after its one repair, ends the run without a limit stop.

A limit-stopped report ends with a continuation offer appended in code, not written by the model, which names the stop reason and carries the marker `[golem:continue]`. The one exception is a report that was itself cut off (see Report length and cutoff): it gets no offer, because a continued run would restart from the cut report. Golem keeps no conversation state between requests (each graph run gets a fresh, server-generated `thread_id`), so continuation is detected from the history the client resends: when the latest assistant turn carries the marker, the prior report (offer stripped) is handed to decompose as context, with instructions to plan from its stated gaps, and only the new user turn is kept as the query. Budgets, deadline, round count, and findings all start fresh, so each continuation is its own bounded run. Only the report is carried forward, never the raw findings, so context stays bounded across continuations.

#### Interim report

In a streamed run with `limits.interim_report` on (the default), the first assess step has company: when at least one finding has content, one `worker` call writes a short interim report from the query and the findings as assess sees them. It has thinking on, a 4,096-token cap and its own system prompt without golem.md. It is sent as soon as it is written, usually before assess is done; otherwise the run waits for it at most 60 seconds after assess and then drops it. A failure, a timeout, an empty reply or one cut at the cap means no interim report and one `no interim report` log line. It never changes the run: it is not in state, not part of the report, not shown to a later model call and not charged to the supervisor budget, though its tokens count in the request usage. If no worker backend is available the call falls back to the supervisor backend like any worker call, and can then hold the slot assess needs.

#### URL provenance and source integrity

A source is a page a worker actually read, not a search hit. Each run keeps a URL provenance registry of three sets: URLs in the user's own text (never an attached image's address), where a host name written without `https://`, in letters of any script, counts as well, URLs that `web_search` returned (results and infobox links), and the pictures and links of pages fetched successfully (up to 2,000 addresses per page, pictures first). The last set is read from the raw HTML (`html_references` in `golem/urls.py`) as well as from the extracted markdown, because the extraction drops many of both. Research installs one registry per worker, seeded from the latest user turn and the previous exchange or carried-forward report, so a page the earlier report cited can be opened, and with the pages and pictures that earlier rounds of the run opened (`opened_addresses`, classified as derived), but not with the links that were only listed there; Quick installs one per request, seeded from every user turn. `fetch_webpage` classifies the requested URL before any network call and refuses one that appears in none of the sets, telling the model to search instead. The first refusal of a URL is not charged to the tool budget; a repeat attempt at the same URL is. Addresses are compared normalized: letters outside ASCII count as their percent codes in path and query, and as the `xn--` form in the host.

A fetched page can still be refused. A page with no extractable content returns a plain message, and a not-found page, a bot-block or challenge page (recognized by its title, first heading or text), or a short extraction (under 200 characters) becomes a typed tool error. So does a page whose site answered with status 400 or higher, which Browserless reports in its `X-Response-Code` header, unless at least 1,500 characters were extracted, because some sites answer 403 first and then load. None of them yields a source or takes a source number. A page that declares a canonical URL on the same host is cited under that canonical URL. Only a successful read returns a `Source`; `web_search` returns none. Its `science` category searches scholarly papers, and any result that carries them shows authors, year, journal and DOI.

Each worker's registry also numbers the pages it reads, by normalized final URL. `fetch_webpage` puts `Source S3: <title>` and the URL above the page text and records the number on the `Source` (`ref`), and the worker writes `[S3]` after each claim that page supports. Quick does not number pages.

**Pictures on pages.** The extracted text shows some of a page's images as markdown links. Where `view_image` is offered (the registry says so, because one `fetch_webpage` instance serves both topologies), `fetch_webpage` lists up to 20 others below the text, outside `max_chars`, with their alt text or file name; pictures in `nav`, `header` or `footer`, SVG images and those declared smaller than 100 pixels are left out. `view_image` opens one. It applies the same provenance rule, with the same messages and the same memory of refused URLs. It then downloads the picture directly, following at most five redirects by hand: each target must be http or https on a host whose every address is public and not multicast, where an address in the NAT64 prefix `64:ff9b::/96` is judged by the IPv4 address in its last 32 bits. The file (JPEG, PNG, WebP or GIF, by content and not by name) is decoded with Pillow and written again as a JPEG of at most 1,536 pixels on the longer side, which also removes its metadata. The connection goes to one of the addresses that were checked, without a second look-up, so a name that changes its address in between cannot lead the download into the home network. The host name stays in the `Host` header and is what the TLS certificate is checked against, and every redirect gets a new connection. The tool returns the picture in `ToolResult.images`, and since a tool message cannot carry one, `execute_tools` appends one user message after the turn's tool messages with `[tool image] <url>` in front of each picture (and the edges after it, for a region). The worker's trim keeps that message with its tool turn, and the finalize call gets the pictures as well. A picture is not a source: the worker cites the page that shows it.

**Zoom.** With `left`, `top`, `right` and `bottom`, each from 0 to 100, `view_image` shows one region. The checks above apply to the whole picture first. The region is cut after the rotation and before any shrinking, so it has the detail of the original. A side under 64 pixels grows around its center, at most to the edge of the picture; a region whose longer side is under 1,280 pixels is enlarged to that, at most four times, and one over the limit for its kind of picture is shrunk to it. The result text states the edges and how many times as large things are as in the whole picture. Edges that do not make a region are refused and never corrected, because a model that uses another scale would get the wrong part without noticing, and the refusal is not recorded as a failed picture. A region is one tool call and one picture of the request.

The registry keeps the newest four downloaded picture files of its run, as downloaded and in memory only, so opening a picture again, whole or in part, makes no request. `deactivate` lets them go, also when the run is stopped. Decoding, cutting and encoding run on a pool of two threads shared by all workers and Quick.

`view_image` also opens a picture the user attached, by its name, when the run's registry holds it. Only research workers get them; Quick sees attached images anyway. The picture goes through the same decoding, with a longer side of up to 2,560 pixels, so small text stays readable, and without the 100-pixel minimum. One the client gave as a web address goes through the same address checks and download. An unknown name is refused and not recorded as tried. It gets no source number either.

**What was opened.** The registry also records the pages and pictures a run tried to open, by normalized address. A page counts as opened when it got a source number, a picture when it was shown, and opened once is opened. Each `Finding` carries its worker's records (`pages`, `pictures`), and `agent/research/attempts.py` turns them into text no model writes. In the input of assess, synthesis and the interim report, each finding (or its gap entry, when it has no content) gets the lines `Pictures opened: ...` and `Pictures that could not be opened: ...`. When any worker called `view_image`, the report ends its source list with a `## Pictures Golem looked at` section, merged over all workers, in which an attached picture is called `your attached picture 1`. When the user named a page that no worker opened, a note above the report says so; a name without `https://` and without a path, which may be a product such as Node.js, counts only when a worker tried it. Both go on every report, the modelless one included, and the citation check does not see them. They do not catch a false sentence in the report itself.

Synthesis is grounded. The citable set is the sources of every finding that has content, deduplicated by normalized URL (a trailing slash or a tracking parameter does not mint a second number) and numbered by first appearance, so a number does not change when a later round adds findings. Before assess, synthesis or the report compiled from the findings uses a finding, `apply_source_numbers` removes bare `[n]` markers (copied from page text) and replaces the worker's `[S#]` markers with the numbers of that set, dropping any the finding has no source for and any other text in the marker (`[S20/S8-cited]` keeps only S20's number). The stored finding keeps the worker's text. The report cites sources inline as `[n]` drawn only from that set. An integrity guard verifies every citation resolves (one repair retry, then any still-dangling marker is stripped). A `[Gaps]` marker, the gaps list cited like a source, is removed from the report first. The appended `## Sources` section lists only the sources the final text cites; if no citation survived, it lists the whole numbered set instead. Remaining gaps (uncovered angles, empty or errored subtasks) are surfaced in the report.

#### Report length and cutoff

A synthesis call's completion cap (`limits.synthesis.max_tokens`) covers thinking plus the report, and the amount of thinking varies widely between runs of the same request. Three things keep that from silently costing the report:

- **A thinking budget.** `limits.synthesis.thinking_budget_tokens` caps the thinking alone on a supervisor backend that declares `supports_thinking_budget` (a llama-server). When the cap is reached the backend closes the reasoning with a fixed sentence and the model starts writing. Thinking is never turned off. Decompose and assess have the same setting under `limits.decision`.
- **Writing rules.** The writing brief at the end of the synthesis message, after the findings, asks the model to edit rather than transcribe: choose the few ideas that answer the question, open with a `## Summary` and a list of the sections, and stop when nothing important is missing. It names no word count, because the model did not keep to one.
- **A check on every reply.** A reply with no report text counts as a failed attempt (one retry, then the report compiled from the findings). A report the backend stopped at the token cap is kept but trimmed to its last complete sentence or list item; it gets no citation repair call (unresolved markers are stripped), a code-written notice above it saying it ends early, and no continuation offer. A citation repair reply that is empty, cut off, or shorter than 80 percent of the original report (both measured without citation markers) is discarded in favor of the original, because a repair should change markers, not text.

The run records which of these happened as its report outcome: `complete`, `truncated`, or `modelless`. It is separate from `stopped_on_limit`, which describes the research phase.

#### Supervisor resilience

Supervisor calls (decompose, assess, synthesis, and their repairs) stream from the backend and are bounded by liveness rather than duration: a stream silent for `supervisor_stall_timeout_seconds` is aborted as stalled, while a generation that keeps producing tokens can run for minutes. Each call also carries a cap on generated tokens (`limits.decision.max_tokens`, `limits.synthesis.max_tokens`, and a fixed cap for a decision repair), and a stream that ends without a finish reason or `[DONE]`, or that carries an `error` event, counts as a failed call. While a supervisor call runs, a heartbeat status line is emitted every 15 seconds so the stream never sits silent. A decompose or assess reply that fails to parse gets one repair call, counted against the supervisor budget. When decompose still cannot be parsed, or its call fails outright, the run returns a short fallback message instead of researching, with no synthesis and no continuation offer. Synthesis cannot fail the run: it waits for a slot under its own 120-second window instead of the run deadline, retries once after a failed call or a reply with no report text, and after a second failure returns a report compiled directly from the findings, listing every gathered source and ending with the continuation offer.

Best for: research questions, multi-faceted analysis, tasks requiring multiple information sources.

### Collaborative (Multi-Agent Deliberation): planned (M3, not yet implemented)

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

Personas are defined as templates (system prompt + optional tool set) stored in a persona library. The organizer selects and parameterizes them dynamically, so two instances of the same "advocate" persona can defend opposing positions.

Best for: writing and editing, design evaluation, multi-perspective analysis, deep learning/understanding.

---

## Key Design Decisions

### Why a custom LLM client instead of LangChain's ChatOpenAI?

LangChain's `ChatOpenAI` works but introduces the `langchain-openai` dependency tree, obscures error handling with local endpoints, and makes per-call placement across several local backends harder. A custom `httpx` wrapper provides full control over:

- Timeout management (local models can take 30+ seconds on long generations): a per-backend request timeout for plain calls, and a stall clock instead of a duration cap for streamed supervisor calls
- Reasoning extraction, from both a server-split reasoning field and inline `<think>` blocks (Qwen's deepseek format)
- Per-backend request features: structured output only where the backend supports it, and per-request `chat_template_kwargs` such as the thinking-off switch
- Error handling with typed exceptions specific to our backend configuration

The client accepts and returns `langchain-core` message types directly, avoiding a conversion layer while maintaining compatibility with LangGraph's state management.

### Why langchain-core message types instead of custom types?

LangGraph uses `langchain-core` message types (`HumanMessage`, `AIMessage`, `ToolMessage`) throughout its state management and reducers. Defining parallel custom types and maintaining conversion functions would add an adapter layer with no practical benefit. The LLM client handles OpenAI-format serialization internally; that conversion is a client implementation detail, not an architectural boundary.

### Why ABC for tools instead of Protocol?

Tools use `BaseTool` as an Abstract Base Class (with `Generic[ArgsT]` for type-safe argument handling) rather than a structural Protocol. The reasons:

- **Shared validation logic.** `BaseTool.run()` handles argument validation via Pydantic and exception wrapping for every tool. A self-contained tool implements only `metadata` and `execute()` with the business logic. `ExternalTool` implements `execute()` itself (the concurrency permit and the availability gate), so a service-backed tool implements `metadata` and `_execute()` instead.
- **Immediate error detection.** Forgetting to implement an abstract method raises `TypeError` at instantiation, not at call time during an agent session.
- **Clean contract.** "Inherit from `BaseTool[YourArgsType]`, implement `metadata` and `execute()`" (or, for a service, "inherit from `ExternalTool[YourArgsType]`, implement `metadata` and `_execute()`") is a simple, enforceable contract.

The coupling cost (tools import the base class) is acceptable because all tools live in the same codebase.

### Why StatusEmitter is a Protocol (not ABC)

Unlike tools, `StatusEmitter` is an injection point: nodes and tools receive it as a dependency. A Protocol enables different implementations without inheritance:

- `StreamingStatusEmitter`: production use, writes each event to the LangGraph custom stream through the node's `StreamWriter`
- `CollectingStatusEmitter`: testing, collects events for assertions

Any object with an async `emit(event_type, summary)` method satisfies the interface, which simplifies testing.

### Why expose topologies as model names?

Open WebUI queries `/v1/models` and presents available models in a dropdown. Golem lists one model per topology, using the topology's `display_name` as the model id (for example `Golem Quick`), and a request may name a topology by that display name or by its config key. Users select their orchestration pattern through the existing UI with zero frontend work. This also means any OpenAI-compatible client can use Golem by targeting the appropriate model name.

### Why roles map to named backends?

Each topology maps its roles to backends by name in `golem.yaml` (`default` for Quick; `supervisor` and an ordered `worker` list for Research), and each backend declares its `server_type` and `slots`. This handles:

- **Current state**: a single-slot llama-server for the supervisor and a batching vLLM server for the workers and Quick
- **Hardware changes**: adding, removing, or moving a model server requires only config changes, not code changes
- **Live capacity**: research capacity follows the declared slots of whichever backends are healthy, with no restart when one appears or disappears

Of a backend's `capabilities` tags only `vision` has an effect: it decides whether images are sent to the backend and whether `view_image` is offered, and the status page checks it against what the server reports. Routing does not use the tags.

### Why budget tracking?

Agent loops can run away. A research topology with multiple workers generating long outputs can fill a backend's context window or run for minutes. Configurable limits on LLM calls, tool calls, and total tokens prevent runaway execution in both topologies. The research topology carries separate budgets for the supervisor and each worker, plus a round cap and a global wall-clock deadline. A worker budget ends only that worker's research loop, and the worker still returns a finding; the round cap, the deadline, and the supervisor budget stop the run gracefully into synthesis rather than erroring. Quick has no enforced wall-clock limit. Budgets are control signals, not usage reports; for what a request consumed, see Token Usage Reporting.

### Why a slot-and-health-aware admission layer?

A backend serves a fixed number of concurrent calls (one for an MTP llama-server, several for a batching server such as vLLM), and a backend can be unreachable at any moment. Rather than choosing a backend once at build time (health-blind), the research topology routes every LLM call through an `AdmissionRouter`: a slot is one in-flight call, held only for its duration. Each call is placed on the first available candidate backend with a free slot (worker calls prefer the configured worker backends in priority order, falling back to the supervisor backend when none is available) and waits under contention, bounded by the run deadline.

A transport error other than a timeout (the backend did not answer) marks the backend down and fails over to the next candidate. A call timeout or a stream stall triggers a fresh probe instead: the backend is marked down only if the probe finds it dead, or busy and stalled (no token progress for 60 seconds), and otherwise the retry may reuse it. `max_call_retries` caps the total attempts per call, the first included, so a value of 2 allows one retry; an HTTP error from a reachable backend is not retried. Capacity is therefore the live sum of free slots over healthy backends, recomputed per call, with no restart or config reload when a backend appears or disappears. The layer covers Research only: Quick calls its backend directly, so its calls do not count against `slots`.

### Why inline citations from a fixed source set?

A research report is only trustworthy if its claims trace to sources. Synthesis is handed a numbered set built deterministically from the pages workers read successfully (deduped by normalized URL; refused URLs, rejected pages, and search hits never enter it; see URL provenance and source integrity), and is told to cite only from it. The numbers that resolve are enforced in code, not trusted from the model: an integrity guard does one repair retry and then strips any dangling marker, so the report never ships a citation that points nowhere. Keeping the citable set fixed and external to the model also keeps the door open for a separate citation pass over richer stored findings later (M4) without reworking synthesis.

---

## Tool System

### Adding a New Tool

1. Create a module for the tool (e.g., `golem/tools/my_tool.py`)
2. Define a Pydantic model for the tool's arguments
3. Subclass `BaseTool[YourArgsType]` for a self-contained tool, or `ExternalTool[YourArgsType]` for one backed by an HTTP service
4. Implement the `metadata` property (name, description, args schema, tags)
5. Implement the operation:
   - `BaseTool`: `async execute(args, emitter) -> ToolResult`. Report a failure by returning `ToolResult(success=False, data="", error=...)` (`data` is required); an exception is also caught by `run()` and returned as a failed result.
   - `ExternalTool`: set `health_path`, read the base URL (and any token) from `os.environ` in `__init__` so the class still constructs with no arguments, and implement `async _execute(args) -> tuple[str, list[Source]]`. Return soft messages as text, raise `ToolError` for a typed failure, and call `_mark_unavailable()` on a per-call service failure. Do not override `execute()`, which holds the concurrency permit and the availability gate; a tool that must note every call, also one that the gate stops, overrides `_on_call()`. Override `max_concurrency` when the upstream service has a known limit.
   - Never override `run()` on either base.
6. Add the dotted class path (`"package.module.ClassName"`) to the `tools_manifest` list in `golem.yaml` (and in `golem.yaml.example` for a tool that ships with Golem)

The registry imports and instantiates every listed class at startup with no arguments; a bad path, or a class that is not a `BaseTool`, fails startup with a configuration error. An `ExternalTool` is picked up by the health monitor automatically. Quick is offered every registered tool; research workers are offered only tools whose tags include `research`. For a research tool, two couplings apply, and apart from them no core code changes are required:

- The worker prompt describes `web_search`, `fetch_webpage`, `calculator` and `view_image` by name, so a new research tool is offered to workers but not described to them until the prompt is updated.
- A tool that returns URLs the agent may later read must record them with `golem.tools.provenance.record_searched()`, as `web_search` does, or `fetch_webpage` and `view_image` refuse them.

### Tool Lifecycle Hooks

The `ToolRegistry` supports pre-execution and post-execution hooks: async callables that run before and after every tool invocation. None is registered today. Intended uses include:

- **Logging**: record every tool call with inputs, outputs, and duration
- **Metrics**: track call counts, durations, and failure rates per tool
- **Auditing**: record tool usage for post-hoc analysis of agent behavior

Hooks observe; they do not gate. A pre-hook returns `None` and its exceptions are caught and logged, so it cannot block, delay, or veto a call, and the post-hook is not `finally`-guaranteed, so anything a pre-hook acquires has no reliable release. Gating uses (concurrency limiting, rate limiting, and the eventual human approval of high-impact tool calls) therefore cannot be built on hooks as they stand; each needs a change to the invoke contract.

Concurrency limiting accordingly lives on `ExternalTool.execute` instead. Each external tool holds its own `asyncio.Semaphore`, sized by a `max_concurrency` class attribute that subclasses override. The permit is taken before the availability check (which issues its own outbound re-probe) and released in a `finally` on every exit path, and a caller that waits past `acquire_timeout` gets a failed result without taking a permit. Because tool instances are process singletons shared by every worker, this bounds a tool's total outbound concurrency for the process. `web_search` caps at 3, a value measured in August 2026 against an upstream search engine's bot-blocker threshold rather than a preference. Its science searches have their own single permit instead, taken without holding one of those three, because SearXNG suspends the scholarly engines quickly; when they are all suspended the tool tells the worker not to retry and to use the general category. `fetch_webpage` also caps at 3, reasoned (not measured) from the reference deployment's Browserless limits as they were configured when the cap was set (`CONCURRENT=5`, `QUEUED=5`), leaving headroom for Open WebUI, which shared that instance. The base default of 64 is deliberately non-binding.

Hooks are registered on the registry, not on individual tools. They apply uniformly.

---

## Configuration

Golem uses a layered configuration approach. The complete settings reference (every field and default, which settings are enforced and which are placeholders, environment variables, loading and validation) is in [configuration.md](configuration.md).

### golem.yaml

Runtime configuration: backend definitions, topologies (role mapping, limits, thinking display), the tool manifest, the golem.md path, the timezone, logging, health probing, and server settings. Golem reads `golem.yaml` from its working directory once at startup, so a change takes effect on restart. This file contains environment-specific values (endpoint URLs, model names) and is gitignored. `golem.yaml.example`, with placeholder values, is the annotated starting point.

### golem.md

Optional project context prepended to Golem's system prompts: persistent instructions about user preferences, available services, and behavioral guidelines. Think of it as long-term memory that doesn't require a database: editable with a text editor and version-controllable. Its reach and reload behavior differ by topology:

- **Quick** reads it once at startup, into its single system prompt; edits take effect on restart.
- **Research** re-reads it at the start of each run whenever the file's modification time changed, so edits take effect on the next run. It reaches the decompose, assess, and synthesis prompts and every worker's loop prompt, but not the worker finalize and salvage calls, which use their own system prompt.

A missing file means no extra context. The path is `project_context_file` (default `golem.md`, relative to the working directory). The shipped `compose.yaml` mounts only `golem.yaml`, so the container runs without a golem.md unless one is mounted at `/app/golem.md`.

### Today's date

Every system prompt states today's date (`Today's date is Thursday, 24 December 2026.`), after golem.md and before the role prompt. The API layer computes the line once per request, in the configured `timezone`, and carries it in graph state, so every call of a run sends the same text, prefix caching still works, and a run that crosses midnight keeps one date. Quick reads golem.md at startup but assembles its system prompt per call, so its date is never the startup date.

### Environment Variables

Top-level settings can be overridden with `GOLEM_`-prefixed environment variables (for example `GOLEM_LOG_LEVEL` or `GOLEM_HEALTH_INTERVAL`), which take priority over `golem.yaml`. A nested section (`backends`, `topologies`, `server`) is overridden with a JSON object, deep-merged into the YAML, and the `tools_manifest` list with a JSON list, which replaces the YAML list; there is no nested delimiter, so a form like `GOLEM_SERVER__PORT` is ignored. The external tools read their own unprefixed variables, `SEARXNG_URL`, `BROWSERLESS_URL`, and `BROWSERLESS_TOKEN`, and a tool whose URL is unset reports itself as not configured. Golem loads no `.env` file itself; in the container, compose supplies `.env` through `env_file`, which is where `BROWSERLESS_TOKEN`, the only secret today, belongs.

---

## Observability

### Structured Logging

All logging routes through `structlog`. Three independent knobs control output, all in `golem.yaml` (each with a `GOLEM_`-prefixed env override): `log_level` sets the root logger's level, so it governs Golem's own loggers and every library logger without a level of its own; `log_format` picks the renderer (`json` for one structured object per line, `console` for colourised human-readable, or `auto` = console at DEBUG and JSON otherwise); and `log_third_party_level` sets the level for the chatty `httpx`/`httpcore`/`uvicorn.access` loggers separately, so raising Golem to DEBUG does not pull in the httpcore firehose unless asked. In JSON output, a logged exception's traceback is rendered as text under the `exception` key. The root log handler redacts the query string of every `httpx.URL` log argument, so httpx's INFO `HTTP Request:` line shows `?<redacted>` in place of the query: the Browserless token and `web_search` queries, which travel as query parameters, stay out of those lines. Golem's own log lines are not redacted: `web_search` logs the query text at WARNING when a search comes back empty with engines unresponsive. The extraction libraries behind `fetch_webpage` (trafilatura and its helpers) are pinned to ERROR so fetched page content does not leak into the logs through them, and so is Pillow, which logs picture metadata at DEBUG.

Logging is configured at process startup on both entry points (`python -m golem` and the container's `uvicorn --factory`). Under `python -m golem`, uvicorn's own loggers flow through structlog too; under the uvicorn CLI (the container and `make serve`), uvicorn keeps its own handlers, so its lines bypass structlog and carry no correlation ID.

Every log entry routed through structlog within a request includes a correlation ID that threads through all LLM calls, tool executions, and status events for that request. The middleware reuses an inbound `x-request-id` or `x-correlation-id` header when present, otherwise generates a UUID7 (time-ordered), and returns the ID as `x-request-id`. Filter by correlation ID to trace a single request through the entire system. Each graph run also gets a separate, server-generated `thread_id`, logged on its `graph invoke` line, so a reused client header can never alias checkpointer state.

**Checkpoints end with the request.** Both graphs write their state to an in-process `MemorySaver` under that `thread_id`, and `GraphRun` (`golem/api/graph_run.py`) deletes the thread once the request is over and its final state has been read: after an answer, a failure, a timeout or a client disconnect, streamed or not. The graph runs in a task of its own. When the request ends, `GraphRun` cancels that task if it is still going, waits for every task the run started, LangGraph's own background writes included, and then deletes the thread. This happens in the background, so it never delays or changes the reply; a delete that fails is logged as `checkpoint delete failed` with the thread id. A streamed run is stopped when its client disconnects. A blocking run is not, because the server does not cancel the request, so it finishes first and its thread is deleted then.

### Health Monitor and Status Page

A background `HealthMonitor` probes every backend and external tool at startup (that first round is awaited before Golem serves requests) and then every `health_interval` seconds. A down component is recorded, never fatal: Golem starts and serves with any backend or tool unreachable.

**Backend probes.** Every strategy starts with liveness (`GET /health` on the server root); a failure reads `dead`. The `llama-server` and `vllm` strategies then read the server's Prometheus `/metrics` to classify occupancy as `idle`, `busy`, or `unknown` and, across two samples, whether a busy backend is making token progress. llama-server must be launched with `--metrics`, or it reads `unknown`. The `openai-generic` strategy is liveness only and reads `unknown` when alive. None of these requests runs inference. A backend that stays busy with no decode progress for 60 seconds counts as stalled.

**Availability for placement.** A backend may receive research calls once it has been probed, as long as its last state is not `dead` and no request-path mark-down is active; `unknown` counts as available, since slot accounting bounds concurrency. The admission layer marks a backend down when a call fails with a transport error other than a timeout, or when a timed-out or stalled call's fresh probe finds it dead or stalled. The next probe that does not read `dead`, periodic or on demand, clears the mark, so a backend marked down while busy and stalled is placeable again within one `health_interval` if it is still alive.

**Tools.** An external tool is probed with a liveness request to its `health_path`. A tool cached as unavailable is re-probed once at invoke time, and a per-call failure marks it unavailable, so live traffic keeps its health fresh.

`GET /health` returns 200 always (it is a liveness endpoint, and the container's health check) with a per-component map and an `ok`/`degraded` status: `degraded` when any backend is unprobed, dead, or marked down. Tool health never flips it. `GET /` renders the same data as a human status page, auto-refreshing at half the probe interval: per backend, its occupancy, running and waiting requests, token progress or stall, decode throughput, and server-specific readings (llama-server MTP acceptance and peak sequence length; vLLM KV-cache use and capacity, queue time, and preemptions), with a warning when a supervisor backend has requests waiting, since a queue there means the backend was sent more concurrent calls than it serves. The page also shows the loaded configuration: the file it came from and when that file last changed, each backend's settings checked against what its server reports (model, context length, slots, vision), the topologies, and the remaining settings.

### Status Streaming

Status events stream to the user in real time as reasoning text: each is one SSE chunk whose delta carries `reasoning_content`, which Open WebUI shows in a collapsible block. The answer, an interim report and a failure text are sent as `content`. The status text of an illustrative research run (each entry ends with a blank line, left out here):

```
**[Supervisor]** Planned 3 subtask(s).
**[Supervisor]** Dispatching 3 researcher(s) for round 1.
*[thinking]* Researching the subtask...
**[Researcher:US policy]** web_search({"query": "US AI regulation 2025"})
**[Researcher:US policy]** web_search -> success
**[Researcher:US policy]** fetch_webpage({"url": "https://..."})
**[Researcher:US policy]** fetch_webpage -> success
**[Supervisor]** Round 1 complete: 3 finding(s), 2 ok, 1 partial.
**[Supervisor]** Writing the research report.
```

Each line names its agent: `golem` for Quick, `Supervisor`, and `Researcher:<label>` for each worker, where the label is the short title the supervisor gave the subtask. Thinking lines (`*[thinking]*`) are the exception: they carry no agent label, so the reasoning of parallel workers interleaves unattributed. With `stream_thinking` on, Quick shows the model's reasoning after each turn and Research shows each worker's reasoning after each loop turn; the supervisor's reasoning is never shown, and its long calls show heartbeat lines instead. Reasoning comes from the server's split reasoning field or, with `reasoning_format: deepseek`, from `<think>` blocks, and each LLM call's reasoning arrives as one status line after the call returns, not token by token.

After the graph finishes, the final answer arrives as one `content` chunk; token-level answer streaming is planned. A client that ignores `reasoning_content` shows nothing until then, or until the interim report. The interim report is an event of its own type (`interim_report`) on the same custom stream, sent in a fixed frame (`agent/research/interim.py`): a first line that says what it is, the text, an end line and a rule. A status line identical to the previous visible one, such as a repeated heartbeat, is sent as an SSE keepalive comment rather than another visible line. Status text is angle-bracket escaped, and reasoning tags in the answer are neutralized, so neither can open a reasoning block in Open WebUI that swallows the rest of the stream.

A client sends the stored `content` back on the next turn. `final_answer_text` (`golem/api/streaming.py`) takes the answer out again for every topology. It drops an interim report with its frame, and the status block an older chat holds in front of its answer: status used to be sent as content, divided from the answer by a `---` separator. A turn that never answered is dropped. User and system turns are never changed.

### Error Replies

Every error reply Golem writes has the OpenAI error body, `{"error": {"message", "type", "param", "code"}}`, and carries `x-request-id` (and `x-golem-trace-id` when the request is traced). Starlette's own replies for an unknown path (404) and a wrong method (405) keep their `{"detail": ...}` body.

**Requests Golem cannot run.** The route raises `ModelNotFoundError` (404, `model_not_found`) or `InvalidRequestError` (400, `invalid_request`: no usable messages, message content that is neither a string nor a list of parts, an unsupported builder). A body that fails validation is answered 400 `invalid_request` with up to three `field: problem` pairs; the request input is never echoed. An unexpected exception is answered 500 `internal_error` by a handler that adds the ids itself, because that reply is sent by Starlette's outermost error layer, outside Golem's two middlewares, and the exception is still re-raised so the server logs it.

**Runs that fail.** `golem/api/failures.py` maps the exception that ended a run to one of six public kinds. Timeout and stall are checked first, since they subclass `LLMClientError` and carry no status:

| Kind (`code`) | From | Status when not streamed |
|---|---|---|
| `context_length_exceeded` | `LLMClientError` with backend status 400 whose body holds a known context-length marker | 400 |
| `backend_timeout` | `LLMTimeoutError`, `LLMStallError` | 504 |
| `backend_rejected` | `LLMClientError` with another backend status 400 to 499 | 502 |
| `backend_error` | `LLMClientError` with backend status 500 or above, or none | 502 |
| `backend_unavailable` | `BackendsExhaustedError`, `DeadlineExceededError`, `httpx.RequestError` | 503 |
| `internal_error` | anything else | 500 |

The context-length test is a case-insensitive substring match on the backend's error body, which `LLMClientError` carries as `response_body` (cut at 500 characters, so it is not parsed as JSON). One marker is known, vLLM's `maximum context length`; a llama-server overflow is `backend_rejected` until its text has been captured.

No backend text reaches a caller. Each kind has two fixed texts in that module, a JSON `message` and a chat text, filled in with at most the upstream status and the request id. The exception message and the backend body stay in the logs and the trace.

- **Not streamed.** The route catches only the expected failure types (`LLMClientError`, `BackendsExhaustedError`, `DeadlineExceededError`, `httpx.RequestError`), logs one `run failed` line (kind, exception type, backend, upstream status, traceback) and returns the JSON error with the kind's status. Any other exception is a bug and takes the unexpected-error path, so it is `internal_error` only by way of the 500 handler.
- **Streamed.** The 200 and the headers are sent before the graph runs, so the stream handler catches every exception (a sanctioned broad except: a stream must always end cleanly), logs it, and sends the kind's chat text in place of the answer, as `content` and through the same sanitization as an answer, followed by a blank line and `Reference: <correlation id>`. The usage chunk (when requested) and `[DONE]` follow, and nothing is re-raised. A client disconnect is not a failure and is handled as before.

Both paths record the exception on the root span and set `golem.failure.kind` and, when known, `golem.failure.upstream_status`.

Research contains most backend failures before they reach this layer (see Supervisor resilience): those runs return an ordinary 200 answer with a fallback text or a modelless report, and their root span ends OK.

### Token Usage Reporting

Each response reports what the request consumed, in the OpenAI `usage` shape (`prompt_tokens`, `completion_tokens`, `total_tokens`). A streaming request gets it only when it asks for `stream_options.include_usage`: the stream then ends with one extra chunk carrying an empty `choices` array and the usage object, sent after the final answer and before `data: [DONE]`. A blocking response always carries `usage`. In Open WebUI (as of 0.13.5, the version tested), the per-model Usage capability is what sends `include_usage`, so for streamed replies that checkbox decides whether a Golem model's replies carry usage; a model whose Stream Chat Response parameter is off gets the blocking path and always carries it. Golem's content chunks still carry only `choices`, so openai-python's `.stream()` helper, which keeps only chunks marked `object: "chat.completion.chunk"`, sees just the usage chunk and returns a completion with empty `choices`; plain iteration over `create(stream=True)` gets both the content and the usage.

The figures are the sum over every successful backend call the request made: every ReAct turn for Quick; for Research, every supervisor call (decompose, assess, synthesize and their repair calls), the interim report call, every worker loop turn, and the worker finalize and salvage calls that the per-agent budgets deliberately leave uncounted. `total_tokens` is always `prompt_tokens + completion_tokens`. Four consequences follow:

- **The numbers are not the conversation's size.** Each call re-sends its own growing context, so `prompt_tokens` counts tokens presented to the backends, once per call, and a research run's total is many times the size of its chat. With prefix caching on the backends, much of that is cache hits, so it is not compute either. Open WebUI reads the latest reply's `prompt_tokens + completion_tokens` as the chat's size for its context counter and for context compaction, so the counter shows the inflated sum for Golem models.
- **With Open WebUI context compaction on, reported usage breaks research continuation.** Compaction triggers on that same figure, and one research run can exceed the default 80,000-token threshold by itself. On the next turn Open WebUI then summarizes away the earlier messages. For the common case (a limit-stopped first report, then "continue") that includes the report carrying the continuation marker, so Golem finds no marker and starts a fresh run on the literal follow-up text. Compaction is a global Open WebUI switch (off by default), and a per-model threshold cannot exempt a model unless the global token cap is raised. So either keep compaction off, or leave the Usage capability off on Golem Research (Open WebUI then estimates the chat's size from its text, as it did before Golem reported usage). Separately, if compaction is on for other models, point its Context Compaction Model at a non-Golem model; otherwise compaction asks the chat model itself to write the summary, which for Golem Research is a full research run.
- **Reported usage exceeds the budget tallies.** The budgets are per-agent control signals that keep only `total_tokens` and never roll up (see Why budget tracking?), so they are not a per-request figure. Usage is collected separately and does not change budget enforcement.
- **It is a lower bound.** A call that times out, stalls or fails over before the backend returns contributes nothing, because no usage is observable for it, and a backend that omits usage counts as zero.

Collection happens at one point: `LLMClient._parse_response`, which both paths of `LLMClient.chat` go through (the plain POST and the stall-bounded stream used for supervisor calls), records each call's usage into a request-scoped tally (`golem.llm.usage`) before parsing the reply, so a reply that fails to parse still counts. Every production LLM call goes through `chat`. The raw-line `LLMClient.chat_stream`, which has no callers today, does not record usage, so a future caller (for example answer streaming) must record it itself. The tally lives in a `ContextVar` installed once per request by the API layer (inside the SSE generator for streaming, around `ainvoke` for blocking). LangGraph and `asyncio` copy the context into every node, gathered worker and heartbeat task, and the copy holds the same tally object, so the whole run records into one place. Every graph run also logs one `request usage` line (with the correlation id and the thread id of its `graph invoke` line), including runs a client disconnect cut short, so per-request usage is visible server-side whatever the client asked for.

### Tracing

Golem can export an OpenTelemetry trace of a chat request over OTLP/HTTP to a trace store (Phoenix in the reference deployment), using the OpenInference attribute conventions so the store renders LLM calls, tool calls and agents natively. Tracing is optional: with no endpoint configured nothing is traced, and an untraced request builds no span and no attribute payload. Settings, the per-request rules, the status page switch and the privacy note are in [configuration.md](configuration.md#tracing).

One trace covers one request:

```
golem.<topology>                 AGENT  root, opened by TracingMiddleware
  quick.agent                    CHAIN  one per agent node execution
    llm.chat                     LLM
  quick.tools                    CHAIN  one per tools node execution
    tool.<name>                  TOOL   one per requested call
  research.decompose             CHAIN
    admission.chat               CHAIN  one per AdmissionRouter.chat call
      llm.chat                   LLM    one per attempt
  research.run_round             CHAIN  one per round
    research.worker              AGENT  one per subtask
      worker.agent               CHAIN  one per loop turn
        admission.chat
          llm.chat
      worker.tools               CHAIN
        tool.<name>              TOOL
      worker.finalize            CHAIN  absent without sources or when the draft is accepted
        admission.chat                  phase finalize, then finalize_salvage
          llm.chat
  research.assess                CHAIN  no child when a hard guard stops the run
    admission.chat                      phases decide, decide_repair; interim after round 1
      llm.chat
  research.synthesize            CHAIN
    admission.chat                      phases synthesis, citation_repair
      llm.chat
  research.finalize_direct       CHAIN
```

Quick has no admission span because it calls its backend's client directly.

**Where spans open.** `TracingMiddleware` decides once per request whether it is traced and owns the root span, so the span covers the whole response, a streamed body included. Each graph node's span opens inside its builder closure. The `llm.chat` span opens inside `LLMClient`, the only place the as-sent payload exists, so it records the request actually sent (model, sampling parameters, messages, tools) and the reply (output message, reasoning, finish reason, token counts; time to first event, token and content on the streaming path, and the partial text of a stalled stream). Thinking sent back is only counted there (`golem.llm.thinking_sent.messages`, `golem.llm.thinking_sent.chars`), since the span of the step that produced it holds the text. `AdmissionRouter.chat` records placement: candidates, attempts, slot wait, and events for each slot acquired, failover, timeout classification, mark-down and exhaustion. `execute_tools` opens one `tool.<name>` span per call, shared by both topologies; a call to a tool name that does not exist gets a span named `tool.unknown`, with the requested name in `tool.name`.

**How context reaches the seams.** The tracing module (`golem/tracing/`) keeps one context variable holding the active trace, the current span and a set of labels. LangGraph and `asyncio` copy the context into every node, gathered worker, heartbeat task and tool thread, so a span opened in `run_worker` is the parent of everything that worker awaits, with no signature changes. Labels are set by the callers that know them and appear under fixed keys (`golem.round.number`, `golem.subtask.id`, `golem.subtask.label`, `golem.phase`) on every span opened beneath, which is how an LLM span three layers down says which subtask and which phase (worker turn, finalize, salvage, decide, repair, interim, synthesis) it served.

**Span status.** A span ends OK when its block exits normally with no status set, and ERROR when an exception leaves it; a cancellation leaves it unset. A tool span whose tool reports failure ends ERROR, described by the first 200 characters of the tool's error text, with no exception event; its parents and the root are unaffected, so a research run with failed fetches still has an OK root. The root span ends ERROR when an exception passes the middleware, when the response status is 400 or above, or when the stream handler swallowed a failure; a failed run's root also carries `golem.failure.kind` (see Error Replies). A root marked `golem.client_disconnected` is left unset.

**Research diagnostics.** `research.worker` records how its finding was made (`golem.worker.finalize.path`: `draft_accepted`, `ran` or, with neither a page nor a picture, `no_sources`) and how many source numbers its content carries (`golem.finding.refs`), with the markers from which something had to be dropped, an unknown number or other text (`golem.finding.refs_unknown`). It also counts the pictures the worker opened and could not open (`golem.finding.pictures.opened`, `golem.finding.pictures.failed`). `research.decompose` records whether the planner was shown a previous exchange (`golem.follow_up`) and, when it was, the length of the earlier answer (`golem.previous_answer.chars`). `research.assess` records the wall clock left on entry and the dispatch floor in force (`golem.assess.seconds_remaining`, `golem.assess.dispatch_floor_seconds`), whichever guard fires. `worker.finalize` records what the transcript trim removed (`golem.finalize.transcript.*`: message and character totals, dropped counts, the limit, and whether the kept transcript ends on a tool call). `research.synthesize` records the report outcome, the number of synthesis attempts and how many pages the user named that nobody opened (`golem.synthesis.outcome`, `golem.synthesis.attempts`, `golem.report.named_unopened`), and the root span carries the outcome as `golem.report.outcome`. A thinking budget, when sent, appears in the `llm.chat` span's invocation parameters as `reasoning_budget_tokens` and `reasoning_budget_message`.

**Two projects.** The runtime switch on the status page traces ordinary traffic into one project; a request carrying `x-golem-trace: 1` is traced into a separate eval project whatever the switch says, and a blocking forced request also returns a run summary block. Open WebUI background tasks (title, tags, follow-ups) are never traced.

**Cost and failure isolation.** Finished spans are queued in memory (bounded) and exported in small batches on a background thread, so a slow or unreachable trace store never slows or fails a request; failed batches are counted on the status page. Any attribute longer than `max_attribute_chars` is cut and flagged on its span. Shutdown flushes what is queued within a fixed bound.

---

## Roadmap

### M1: Walking Skeleton (delivered)
ReAct topology end-to-end. Config, LLM client, tool registry, status streaming, FastAPI layer. Two example tools (datetime, calculator). Open WebUI integration.

### M1.5: Containerization, Research Tools, Health Substrate (delivered)
Docker image and compose deployment. The `research`-tagged external tools `web_search` (SearXNG) and `fetch_webpage` (Browserless + trafilatura), backed by an `ExternalTool` base with an availability gate and soft-failure messages. The health package (`HealthStatus`, `HealthCheckable`, shared HTTP probe, `HealthMonitor`), backends conformed to it, and a `/health` endpoint plus a human status page that read the monitor.

### M2: Research Topology (delivered as v0.2.0)
Bounded supervisor/worker research graph: decompose, parallel worker dispatch, assess over bounded rounds, graceful synthesize-on-stop. The slot-and-health-aware `AdmissionRouter` (per-call placement, deadline-bounded slot waits, failover, timeout and stall classification, degraded supervisor floor) for concurrency across and within backends. Server-type-aware health probes (occupancy, token progress, stall detection) and a status page that checks each backend's config against what its server reports. The worker finalize phase with its thinking-off salvage retry, and supervisor resilience (stall-bounded streaming, contained step failures, a modelless synthesis fallback). URL provenance enforcement and fetched-page rejection, source capture from `fetch_webpage`, inline `[n]` citations grounded in a fixed numbered set with a deterministic integrity guard (cited sources only), gap surfacing, and human-gated continuation across a limit boundary. golem.md hot reload (Research). Per-request token usage reporting. CI running `make check` on every pull request.

### M2.5: Tracing (delivered as v0.2.1)
OpenTelemetry tracing to Phoenix over OTLP/HTTP, with OpenInference attribute conventions: one trace per chat request, with a span for every graph node, research worker, admission decision, LLM call and tool call. A runtime switch on the status page for ordinary traffic and a per-request header that forces a trace into a separate eval project, with a run summary on forced blocking responses. Background batch export that never slows or fails a request, a per-attribute size cap, and export health on the status page. Span status on every span, with failed tool calls marked on their own span. Clear replies for failed requests: one OpenAI-shaped error body for every error reply, a classified JSON error for a run that fails when not streamed, a fixed message with a reference id in the stream when it is, and a tool name the model invents answered as a failed tool result.

### M3: Collaborative Topology (planned)
Persona library and registry. Collaborative organizer. Turn-based multi-agent deliberation. Dynamic persona selection.

### M4: Memory and Polish (planned)
Long-term memory store (SQLite or Redis). Conversation persistence (a durable checkpointer in place of the in-process `MemorySaver`). Compaction and pinning, a raw-findings store with a separate citation pass over richer findings. Error recovery and retry logic. Documentation.

### Future
- Final-answer token-level streaming for the research report (planned)
- Self-escalation (ReAct agent recognizes when to invoke a more complex topology)
- Planning tools (explicit plan creation and tracking in agent state)
- MCP connectors and additional tools (file I/O, Home Assistant)
- Human-in-the-loop approval for high-impact tool calls
