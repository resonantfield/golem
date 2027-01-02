# Configuration reference

Golem reads its settings from one YAML file, `golem.yaml`, and any of them can be overridden by a `GOLEM_`-prefixed environment variable. This page covers how the file is found, merged and validated, every setting with its type, default and effect, and the other environment variables Golem reads. For how the topologies, the admission layer, budgets and health monitoring behave at run time, see [architecture.md](architecture.md). [golem.yaml.example](../golem.yaml.example) is a commented starting file, and the [examples](#examples) at the end are complete files that load as written.

- [Loading](#loading)
- [Entry points and the server block](#entry-points-and-the-server-block)
- [Precedence and GOLEM_ overrides](#precedence-and-golem_-overrides)
- [Validation](#validation)
- [Top-level settings](#top-level-settings)
- [backends](#backends)
- [topologies](#topologies)
- [Quick (react) limits](#quick-react-limits)
- [Research limits](#research-limits)
- [Logging](#logging)
- [Health monitor](#health-monitor)
- [Tracing](#tracing)
- [Tools](#tools)
- [golem.md project context](#golemmd-project-context)
- [Today's date](#todays-date)
- [Settings with no effect](#settings-with-no-effect)
- [Values that are not configurable](#values-that-are-not-configurable)
- [Environment variables](#environment-variables)
- [Examples](#examples)

## Loading

- **Location.** Golem always reads `golem.yaml` from the working directory of the process. No environment variable or command-line flag points it at another file. In the container the working directory is `/app`, and [compose.yaml](../compose.yaml) mounts `./golem.yaml` at `/app/golem.yaml` read-only.
- **Read at startup only.** The file is read when Golem starts (`python -m golem` reads it once for logging and the server block, and the app reads it again as it starts) and never reloaded. Restart Golem after editing it.
- **Missing file.** A missing file, or one whose top level is not a mapping, counts as empty. Startup then fails because `backends` and `topologies` are required, unless `GOLEM_BACKENDS` and `GOLEM_TOPOLOGIES` supply them.
- **Shown on the status page.** The status page (`GET /`) shows the file's resolved path, its modification time ("file not found" when it is absent) and when it was loaded, followed by every loaded setting, defaults included. Anyone who can reach the page can read the backend URLs. No setting in `golem.yaml` is a credential (there is no backend API-key setting); the one credential Golem uses, the Browserless token, comes from the environment.

## Entry points and the server block

| Entry point | Reads `golem.yaml` from | `server.host` / `server.port` |
|---|---|---|
| `uv run python -m golem` | the directory you run it in | used |
| The container image (`CMD uvicorn golem.api.app:create_app --factory --host 0.0.0.0 --port 8100`) | `/app/golem.yaml` | ignored; binds `0.0.0.0:8100` |
| `make serve` (uvicorn with `--reload`) | the repository root | ignored; binds `0.0.0.0:8100` |

The image's `HEALTHCHECK` and the port mapping in `compose.yaml` also use port 8100. `make serve` reloads only when a Python file changes, so an edit to `golem.yaml` still needs a manual restart.

## Precedence and GOLEM_ overrides

Values resolve in this order, highest first:

1. `GOLEM_`-prefixed environment variables.
2. `golem.yaml`.
3. The built-in defaults listed on this page.

The two sources are merged deeply, not section by section.

- **Names.** The variable is `GOLEM_` plus the top-level field name, matched case-insensitively. The top-level scalar settings are `GOLEM_LOG_LEVEL`, `GOLEM_LOG_FORMAT`, `GOLEM_LOG_THIRD_PARTY_LEVEL`, `GOLEM_HEALTH_INTERVAL`, `GOLEM_HEALTH_TIMEOUT`, `GOLEM_PROJECT_CONTEXT_FILE` and `GOLEM_PERSONAS_DIR`.
- **Nested sections need JSON.** There is no nested delimiter, so a variable such as `GOLEM_SERVER__PORT` is silently ignored. To override part of `backends`, `topologies`, `server` or `observability`, or the `tools_manifest` list, set `GOLEM_BACKENDS`, `GOLEM_TOPOLOGIES`, `GOLEM_SERVER`, `GOLEM_OBSERVABILITY` or `GOLEM_TOOLS_MANIFEST` to a JSON value. A JSON object merges into the YAML value key by key, so it needs only the keys you change. A JSON list replaces the YAML list. A value that is not valid JSON stops startup with a pydantic-settings `SettingsError`.
- **Unknown variables.** `GOLEM_` variables that match no setting are ignored.
- **`.env` files.** Golem itself never reads a `.env` file. In the container, compose's `env_file: .env` places the file's lines in the container environment, so `GOLEM_` lines in `.env` do apply there. For a local `python -m golem` run, export them in the shell.
- **`GOLEM_PROJECT_CONTEXT_FILE` cannot be set to `null`.** The variable is always read as a path. An empty value becomes `.`, a directory: a Quick topology then fails at startup with `IsADirectoryError`, and a research topology fails the same way on every request. The value `null` becomes a file named `null`, which normally does not exist, so no context is used. To turn the feature off, use `project_context_file: null` in `golem.yaml`.

Example, with [Example 2](#example-2-quick-and-research-reference-layout) as `golem.yaml`:

```bash
GOLEM_TOPOLOGIES='{"research": {"limits": {"max_rounds": 2}}}' \
GOLEM_SERVER='{"port": 9000}' \
GOLEM_LOG_LEVEL=DEBUG \
uv run python -m golem
```

This changes only the research topology's `max_rounds`: the rest of its `limits` block and the whole `quick` topology keep their YAML values. `python -m golem` listens on port 9000 and keeps the YAML host `0.0.0.0`, and the root log level becomes `DEBUG`. Setting `GOLEM_SERVER__PORT=9000` instead would leave the port at 8100. Likewise `GOLEM_BACKENDS='{"worker-llm": {"slots": 8}}'` changes that backend's `slots` and keeps its other fields.

## Validation

Golem checks the configuration in two places, and a failed check in either stops startup.

**When the file is loaded:**

- Unknown top-level keys are rejected (`extra_forbidden`).
- Unknown keys are also rejected inside both `limits` shapes, `limits.supervisor`, `limits.worker`, `limits.finalize`, `limits.synthesis` and `limits.decision`.
- In `limits.synthesis` and `limits.decision` every value must be positive, and `thinking_budget_tokens`, when set, must be below `max_tokens`.
- A backend that sets `supports_thinking_budget` must have `server_type: llama-server`. Otherwise: `Backend 'worker-llm' sets supports_thinking_budget but its server_type is 'vllm'. The thinking budget is only supported with server_type 'llama-server'.`
- Unknown keys inside `backends.<name>`, `topologies.<name>` and `server` are silently ignored. A misspelling such as `slot: 8` loads and leaves `slots` at its default, so check the status page to confirm what was loaded.
- Required fields with no default: `backends` and `topologies` at the top level; `url`, `model_name`, `capabilities` and `server_type` for each backend; `display_name`, `builder` and `role_backends` for each topology; and, for research limits, `supervisor`, `worker`, `max_workers`, `max_rounds`, `max_wall_clock_seconds` and `max_call_retries`, with all three fields of each role budget.
- A missing or unrecognized `server_type` raises a `ConfigurationError` naming the backend, for example: `Backend(s) ['worker-llm'] must set 'server_type' to one of: 'llama-server', 'vllm', 'openai-generic'.`
- Every backend named in any topology's `role_backends` (each entry of a worker list included, and in topologies with an unsupported builder too) must exist in `backends`. Otherwise: `Topology 'research' role 'worker' references unknown backend 'ghost'. Known backends: ['supervisor-llm', 'worker-llm']`.
- `log_format` must be `auto`, `json` or `console`.
- `timezone` must be a known IANA name, spelled with its exact capitals. Otherwise: `timezone 'Mars/Base' is not a known IANA timezone name. Use a name such as 'UTC' or 'America/New_York'.`
- `limits` takes one of two shapes (see [Quick limits](#quick-react-limits) and [Research limits](#research-limits)). Golem tries the research shape first and the flat Quick shape second. A research block that is missing a required field or carries an unknown key therefore fails here, because neither shape fits; an omitted block becomes the flat Quick defaults. For a Quick block, the error message also lists why the research shape did not fit.

Nothing else is range- or format-checked: `slots: 0`, `max_rounds: -1` and a malformed `url` all load. `log_level` and `log_third_party_level` accept any string and fall back to `INFO` and `WARNING` for names they do not recognize. `display_name` values are not checked for uniqueness.

**When the graphs are built at startup:**

- A `react` topology needs `role_backends.default`. If it is missing, startup fails with a bare `KeyError: 'default'`. A list instead of one name, or nested research limits, raises a `ConfigurationError`.
- A `research` topology needs research limits: an omitted or flat-shaped `limits` block raises `ConfigurationError: Topology 'research' uses the 'research' builder but its limits are not the nested research shape (ResearchLimits).` It also needs `supervisor` and `worker` roles; a missing one fails with a bare `KeyError`.
- A topology with any other `builder` is logged and skipped. It is still listed by `GET /v1/models`, and requests to it get HTTP 400.
- Every `tools_manifest` entry must import and name a `BaseTool` subclass, or startup raises a `ConfigurationError`.

## Top-level settings

| Setting | Type | Default | Effect |
|---|---|---|---|
| `backends` | map of name to backend | required | The LLM servers Golem calls. See [backends](#backends). |
| `topologies` | map of name to topology | required | The models Golem serves. See [topologies](#topologies). |
| `tools_manifest` | list of strings | `[]` | Tool classes to register. See [Tools](#tools). |
| `project_context_file` | path or `null` | `golem.md` | Project context added to system prompts. See [golem.md](#golemmd-project-context). |
| `timezone` | IANA name | `UTC` | The timezone whose date Golem states in its system prompts. Set it to where the users are: with `UTC`, an evening request in New York is told tomorrow's date. See [Today's date](#todays-date). |
| `log_level` | string | `INFO` | Root log level. See [Logging](#logging). |
| `log_format` | `auto`, `json` or `console` | `auto` | Log renderer. See [Logging](#logging). |
| `log_third_party_level` | string | `WARNING` | Level for the HTTP client and access loggers. See [Logging](#logging). |
| `health_interval` | float, seconds | `30.0` | Time between health probe rounds. See [Health monitor](#health-monitor). |
| `health_timeout` | float, seconds | `5.0` | Timeout per health probe. See [Health monitor](#health-monitor). |
| `server.host` | string | `0.0.0.0` | Bind address for `python -m golem` only. See [Entry points](#entry-points-and-the-server-block). |
| `server.port` | int | `8100` | Port for `python -m golem` only. |
| `observability.tracing` | section | tracing off | OpenTelemetry trace export. See [Tracing](#tracing). |
| `personas_dir` | path | `personas` | Placeholder with no function. See [Settings with no effect](#settings-with-no-effect). |

## backends

Each key under `backends` is a free label that topologies use to refer to the backend. Every backend gets a client and a health probe at startup whether or not a topology uses it, and any backend the monitor finds down marks `/health` as `degraded`.

| Field | Type | Default | Effect |
|---|---|---|---|
| `url` | string | required | The server's OpenAI-compatible base URL, normally ending in `/v1`. Chat calls go to `{url}/chat/completions`; health probes use the same URL with a trailing `/v1` removed. |
| `model_name` | string | required | Sent as `model` in every chat request. The status page flags a mismatch with the model the server reports. |
| `server_type` | `llama-server`, `vllm` or `openai-generic` | required | Selects the health-probe strategy (below). It does not change the request format. |
| `capabilities` | list of strings | required | Only `vision` has an effect. Images are sent to a backend only when it is listed; otherwise each one is replaced by `[image not shown: this model cannot see images]`. It also decides who is offered `view_image` (see [Tools](#tools)), and the status page shows it beside the vision support a llama-server reports. Request routing does not use the tags. |
| `slots` | int | `1` | Concurrent research LLM calls Golem places on this backend (below). |
| `llm_request_timeout_seconds` | float | `900.0` | HTTP timeout for chat calls (below). |
| `reasoning_format` | string or `null` | `null` | `deepseek` moves inline `<think>...</think>` text out of the message content into the reasoning. Any other value, or `null`, leaves content as the server returned it. Reasoning the server returns in a separate field (`reasoning` or `reasoning_content`) is read either way. |
| `supports_structured_output` | bool | `false` | When true, a request that carries a JSON schema also sends it as vLLM's `structured_outputs` field. Only the research worker's finalize call carries one. Golem sends no other structured-output form, so enable this only for vLLM. When false the schema is not sent and the reply goes through a tolerant parser. |
| `thinking_off_kwargs` | map | `{enable_thinking: false}` | Sent as `chat_template_kwargs` only on the research worker's finalize salvage retry, using the values of whichever backend serves that call. `{}` sends nothing, so the retry runs with the backend's default thinking behavior. |
| `supports_thinking_budget` | bool | `false` | When true, a research supervisor call that has a thinking budget configured (`limits.synthesis.thinking_budget_tokens`, `limits.decision.thinking_budget_tokens`) sends it as llama.cpp's `reasoning_budget_tokens` and `reasoning_budget_message` request fields. Thinking stays on; the cap only bounds it. Allowed only with `server_type: llama-server`. When false the budget is not sent, and startup logs one warning if a budget is configured for a topology whose supervisor backend lacks the flag. |
| `max_context_tokens` | int | `8192` | The status page compares it with the context size the server reports. On a research `worker` backend it also decides when a worker is reminded to wrap up: after a call whose prompt filled more than 75 percent of the smallest value among the worker backends. Set it on every worker backend, or the low default makes that reminder come early. Golem does not truncate prompts by it. |
| `max_images_per_request` | int | `4` | Most images one request to this backend carries, at least 1. The newest are kept and each older one is replaced by `[image no longer shown]`. Set it to the server's own limit if that is lower. No effect without `vision`. |
| `keep_thinking` | bool | `true` | Quick and the research worker loop send the model's thinking from the earlier steps of the same request back to this backend, in a field of its own (`reasoning` or `reasoning_content`, whichever the server used last). Later steps can build on it, at the price of longer prompts. The supervisor steps, finalize and the interim report never send it. |
| `mtp_enabled` | bool | `false` | Placeholder with no function. |
| `max_predict_tokens` | int | `4096` | Placeholder with no function; never sent. |

**`server_type`.** Every strategy first checks liveness with `GET {base}/health`, where `{base}` is `url` without its trailing `/v1`. A failure reads as dead, and research never places a call on a dead backend.

- `llama-server` then reads `/metrics` for occupancy and token progress, and `/props` and `/slots` for the status page. Start llama-server with `--metrics`; without it occupancy reads as unknown, which still counts as available.
- `vllm` then reads `/metrics`, and `/version` and `/v1/models` for the status page.
- `openai-generic` checks liveness only. A server that does not answer `GET {base}/health` with a 2xx status reads as dead.

**`slots`.** A slot is one in-flight research LLM call, held only for that call and released between calls. Use `1` for a llama-server running MTP (`--parallel 1`), and the number of requests the server runs at once for a batching server such as vLLM. The status page checks the value against llama-server's reported slot count and vLLM's KV-cache concurrency ceiling. Only research calls take slots:

- Each research topology sizes its own per-backend pool from this value. If one backend serves both research roles, they share its slots.
- Quick calls go straight to their backend without taking a slot. On a backend that serves Quick and research workers, real concurrency can therefore exceed `slots`, and the server queues what it cannot run.
- A value below 1 loads, but research can never place a call on that backend.

**`llm_request_timeout_seconds`.** The httpx timeout, applied separately to connect, read, write and pool. Quick calls and research worker calls are not streamed, so for them the read timeout bounds a whole generation. Research supervisor calls stream with no read timeout and are bounded by [`supervisor_stall_timeout_seconds`](#research-limits) instead; for them this value covers only connect, write and pool. In research a timeout uses one attempt under `max_call_retries`; in Quick it ends the request with an error.

## topologies

Each key under `topologies` names a topology. A request's `model` may be the key or the topology's `display_name`.

| Field | Type | Default | Effect |
|---|---|---|---|
| `display_name` | string | required | The model id `GET /v1/models` lists, so the name Open WebUI shows and sends. Requests match topology keys first, then display names; a name matching neither gets HTTP 404 (`model_not_found`). Renaming it changes the model id clients have stored. |
| `builder` | string | required | `react` builds the Quick graph, `research` the research graph. Other values: see [Validation](#validation). |
| `stream_thinking` | bool | `true` | Whether reasoning is streamed as status lines. `react` streams the model's reasoning on every turn. `research` streams each worker's reasoning on every loop turn; the supervisor's reasoning is never streamed, whatever this is set to (decompose, assess and synthesis show status lines instead). |
| `role_backends` | map of role to backend name or list | required | Which backend serves each role (below). |
| `limits` | mapping | flat Quick defaults | Per-request budget. `react` uses the [flat shape](#quick-react-limits), `research` the [nested shape](#research-limits). |

**`role_backends`.**

- `default` (react, required): one backend name. Quick calls it directly: it takes no slot, does not consult the health monitor and has no failover, so a down backend fails the request.
- `supervisor` (research, required): the only backend for decompose, assess and synthesis calls, repair retries included. It is also where worker calls go when no worker backend is available. A list loads, but only its first entry is used; there is no supervisor failover.
- `worker` (research, required): one name or a list in priority order; a single name is turned into a one-element list. Each worker call goes to the first listed backend that the health monitor reports available and that has a free slot, waiting (bounded by the run's deadline) while none has one. When no listed backend is available, worker calls fall back to the supervisor backend and share its slots. An empty list sends every worker call there.
- Any other role name must still name an existing backend, but nothing reads it.

## Quick (react) limits

The flat `limits` shape. Omitting the block gives these defaults.

| Field | Type | Default | Effect |
|---|---|---|---|
| `max_llm_calls` | int | `10` | Checked before each LLM call. When reached, the loop ends with the fixed reply "I have reached the maximum number of LLM calls for this request." and a budget warning status line. |
| `max_tool_calls` | int | `20` | Checked before each batch of tool calls, so the batch that crosses it runs in full. After that, each requested call returns "Tool call budget exhausted." to the model. A `fetch_webpage` call refused before any network request (a URL the model produced rather than found) is not counted. |
| `max_total_tokens` | int | `50000` | Prompt plus completion tokens summed over the request's LLM calls. Each call re-sends the growing conversation, so this fills faster than the conversation grows. It is checked before each call, so the last call can overshoot it. When reached, the loop ends with a fixed "maximum token budget" reply. |
| `max_wall_clock_seconds` | int | `120` | Placeholder with no function: Quick sets no deadline. |

A Quick request is therefore bounded only by these call budgets and each call's `llm_request_timeout_seconds`.

## Research limits

The nested `limits` shape. The supervisor and each worker have their own budgets, and nothing rolls up between them.

| Field | Type | Default | Effect |
|---|---|---|---|
| `supervisor.max_llm_calls` | int | required | Counts every supervisor call, repairs included, but is checked only before each assess step. When spent, the run goes to synthesis as a limit stop, and the report ends with an offer to continue. Decompose and synthesis always run, so a run can end above it. |
| `supervisor.max_tool_calls` | int | required | Required, but not read: the supervisor has no tools. Set it to `0`. |
| `supervisor.max_total_tokens` | int | required | Tokens summed over the supervisor's calls, checked together with `supervisor.max_llm_calls`. |
| `worker.max_llm_calls` | int | required | Per worker: the cap on research-loop turns, checked after each round of tool calls. A reminder to wrap up is added when one call remains. The finalize call and its retries are not counted. It also sizes the worker's LangGraph recursion limit (2 x value + 3). |
| `worker.max_tool_calls` | int | required | Per worker. A turn whose batch of tool calls would cross it is not run; the worker moves on to finalize. |
| `worker.max_total_tokens` | int | required | Per worker: tokens summed over its loop turns, checked between steps. A reminder to wrap up is added when fewer than 12000 remain, or less than twice what the previous turn used, or when the previous turn's prompt filled more than 75 percent of the smallest `max_context_tokens` among the worker backends. |
| `max_workers` | int | required | Subtasks per round. The limit is stated in the decompose and assess prompts, and a longer plan is trimmed to it with a warning. All of a round's subtasks start at once and the admission layer throttles their calls to free slots, so this is not derived from `slots`. |
| `max_rounds` | int | required | When the completed rounds reach it, the run goes to synthesis as a limit stop. It also sizes the run's LangGraph recursion limit (2 x value + 5). |
| `max_wall_clock_seconds` | int | required | Sets the run's deadline when the request starts it. The deadline bounds slot waits and ends worker loops between turns, and at each assess step it sends the run to synthesis as a limit stop once it has passed or fewer than 120 seconds remain. Calls already running are not interrupted, and synthesis is exempt (it has its own 120-second slot wait), so the response can arrive after the deadline. |
| `max_call_retries` | int | required | Total attempts one research LLM call gets, the first included, before it fails with `BackendsExhaustedError`. An unreachable backend (marked down, then the next candidate tried), a call timeout and a stream stall each use one attempt; after a timeout or stall a fresh probe decides whether that backend is marked down or may be retried. `2` means one retry; `0` and `1` both mean a single attempt. HTTP error responses are not retried. |
| `supervisor_stall_timeout_seconds` | float | `90.0` | Every supervisor call streams, synthesis included. A call is aborted after this many seconds without a new streamed line, and the abort uses one attempt under `max_call_retries`. A call that keeps producing output never trips it. Worker calls do not stream and ignore it. |
| `worker_turn_max_tokens` | int | `8192` | `max_tokens` sent on every worker loop turn. The finalize call uses `finalize.max_tokens` instead. |
| `finalize` | mapping | all defaults below | Settings for each worker's finalize call. |
| `synthesis` | mapping | all defaults below | Caps for the synthesis call. |
| `decision` | mapping | all defaults below | Caps for the decompose and assess calls. |
| `clarify` | bool | `true` | Whether the supervisor may ask the user one question instead of planning, when the query cannot be planned well without the answer. It never asks on a continuation or twice in a row. Applies to blocking requests too, so turn it off for a client that cannot reply. |
| `interim_report` | bool | `true` | Whether a streamed run sends a short interim report after the first round, written by the worker model while the supervisor assesses the findings. The run waits for it at most 60 seconds after that assessment. Blocking requests never get one. |

A worker's own last message becomes its result when it is complete and already follows the JSON shape. Otherwise the worker ends with a finalize call: one call without tools that turns its research transcript into the structured result. `limits.finalize`:

| Field | Type | Default | Effect |
|---|---|---|---|
| `max_tokens` | int | `8192` | Completion cap for each finalize call, the salvage retry included. Reasoning tokens count against it. |
| `temperature` | float | `0.7` | Sampling temperature for finalize calls. Worker loop turns use a fixed 0.7. |
| `top_p` | float | `0.95` | Sent on finalize calls only. |
| `top_k` | int | `20` | Sent on finalize calls only. |
| `presence_penalty` | float | `1.0` | Sent on finalize calls only. |
| `content_floor_chars` | int | `400` | A result whose content is shorter than this is classed as a stub (so is one ending in a colon or a bullet opener, whatever its length). |
| `salvage_retry` | bool | `true` | When the first attempt produced no answer text, did not follow the JSON shape, or is a stub, make exactly one more finalize call with thinking off, sending the serving backend's `thinking_off_kwargs`. |
| `accept_valid_draft` | bool | `true` | Use the worker's last message as its result, without a finalize call, when it was not cut off, is JSON of the right shape (bare or in a code fence) and is not a stub by `content_floor_chars`. `false` always makes the finalize call. |
| `transcript_max_chars` | int | `48000` | Characters of the worker's transcript sent to a finalize call; must be positive. Over it, whole turns (a model message with its tool results) that do not fit are left out, the newest considered first; the subtask is always kept, and the newest turn is kept with its longest tool results shortened. Each picture that is sent, at most four, takes 20000 characters from the limit; picture data itself does not count. The default suits a 32K-token context window and has room for two pictures; raise it for a larger one, at about 4 characters per token. |

The synthesis call writes the report. `limits.synthesis`:

| Field | Type | Default | Effect |
|---|---|---|---|
| `max_tokens` | int | `16384` | Completion cap for a synthesis call and for its citation repair call. It covers thinking plus the report. A report that reaches it is trimmed to its last complete sentence or list item and gets a notice above it (see below). |
| `thinking_budget_tokens` | int or `null` | `null` | Cap on the thinking alone. When the model reaches it, the backend closes the reasoning and the model starts the report. Must be below `max_tokens`. Sent only when the supervisor backend sets `supports_thinking_budget`; `null` sends no separate cap. |

The supervisor's decision calls are decompose and assess. `limits.decision`:

| Field | Type | Default | Effect |
|---|---|---|---|
| `max_tokens` | int | `8192` | Completion cap for the first decompose or assess call, thinking included. The JSON repair call keeps a fixed cap of 3072. |
| `thinking_budget_tokens` | int or `null` | `null` | Cap on the thinking alone, as for synthesis. The JSON repair call sends the same budget limited to half of its own cap (1536). |

**What happens to a synthesis reply.** Every reply is checked before it is used:

| Reply | Handling |
|---|---|
| No report text (thinking used the whole cap) | Counts as a failed attempt. Synthesis retries once, then returns the report compiled from the findings. |
| Report text, and the backend stopped at `max_tokens` | Kept. It is trimmed to its last complete sentence or list item, unresolved citation markers are stripped without a repair call, and this notice is put above it: `> **Note:** This report reached its length limit and ends early. Some findings are missing from it.` No continuation offer is appended, even after a limit stop, because a continued run would restart from the cut report. |
| Anything else with text | Used as the report. An unresolved citation gets one repair call; a repair reply that is empty, cut off, or shorter than 80 percent of the original (both measured without citation markers) is discarded and the markers are stripped from the original. |

The result is recorded as the run's report outcome (`complete`, `truncated` or `modelless`): in the `golem` block of a forced blocking response as `report_outcome`, on the root span as `golem.report.outcome`, and on the `research.synthesize` span as `golem.synthesis.outcome` with `golem.synthesis.attempts`. A research run that answers directly has no report outcome.

## Logging

| Setting | Type | Default | Effect |
|---|---|---|---|
| `log_level` | string | `INFO` | The root logging level, so it applies to Golem and to every library logger without a level of its own. Case-insensitive; an unrecognized name falls back to `INFO`. `httpx`, `httpcore`, `uvicorn.access`, `opentelemetry`, `requests` and `urllib3` follow `log_third_party_level` instead, and the `trafilatura`, `htmldate`, `justext` and `courlan` loggers (page extraction for `fetch_webpage`) are pinned to `ERROR`. |
| `log_format` | `auto`, `json` or `console` | `auto` | `json` writes one JSON object per line; a logged exception's traceback is rendered as text under the `exception` key. `console` writes colourised human-readable lines. `auto` picks `console` when `log_level` is `DEBUG` and `json` otherwise. |
| `log_third_party_level` | string | `WARNING` | Level for `httpx`, `httpcore` and `uvicorn.access`, and for `opentelemetry`, `requests` and `urllib3` (the trace exporter and its HTTP stack; a failed export batch is logged at `WARNING` or above). Case-insensitive; an unrecognized name falls back to `WARNING`. At `INFO`, httpx logs one line per outgoing request (backend calls, health probes and tool calls) and uvicorn logs incoming requests. `DEBUG` adds httpcore's connection-level lines. |

Golem's root log handler, which httpx's lines reach, replaces the query string of any URL httpx logs with `?<redacted>`. The Browserless token (sent as a `token` query parameter on each `fetch_webpage` call and each Browserless health probe) and the text of `web_search` queries therefore do not appear in httpx's request lines at `INFO` or `DEBUG`, and httpcore's `DEBUG` lines carry no query strings. Golem's own log lines are separate from this setting: `web_search` logs the query text at `WARNING` when a search comes back empty with engines unresponsive, and `fetch_webpage` logs page URLs, for example of pages it refuses or rejects.

Under the uvicorn command line (the container `CMD` and `make serve`), uvicorn's own startup, access and error lines keep uvicorn's plain-text format and bypass the renderer above. `python -m golem` starts uvicorn without its logging config, so those lines go through the same renderer as the rest.

## Health monitor

| Setting | Type | Default | Effect |
|---|---|---|---|
| `health_interval` | float, seconds | `30.0` | Time between probe rounds over every backend and external tool. The first round runs at startup, before Golem serves requests. The status page refreshes at half this interval (in whole seconds, at least 2). A backend marked down after a failed research call returns to placement after the next probe round that does not find it dead, so this also bounds how long such a backend sits out. |
| `health_timeout` | float, seconds | `5.0` | Timeout for each probe in a round, and for the fresh probe the research admission layer runs after a call times out or stalls. A tool's own re-probe when it is called while marked unavailable uses a fixed 5 seconds. |

## Tracing

Golem can export OpenTelemetry traces of chat requests over OTLP/HTTP to a trace store such as [Phoenix](https://github.com/Arize-ai/phoenix). A trace holds one root span per request and, beneath it, a span for every graph node, research worker, admission decision, LLM call and tool call (the tree is in [architecture.md](architecture.md#tracing)). Tracing is off unless an endpoint is configured, and an untraced request builds no span and no attribute payload.

```yaml
observability:
  tracing:
    enabled: false
    endpoint: "http://phoenix:6006/v1/traces"
    api_key_env: "PHOENIX_API_KEY"
    project: "golem"
    eval_project: "golem-evals"
    max_attribute_chars: 262144
```

| Setting | Type | Default | Effect |
|---|---|---|---|
| `observability.tracing.enabled` | bool | `false` | The startup position of the runtime switch (see below). `true` with no `endpoint` stops startup with a `ConfigurationError` naming both keys. |
| `observability.tracing.endpoint` | string or `null` | `null` | The full OTLP/HTTP traces URL, for example `http://phoenix:6006/v1/traces`. It must start with `http://` or `https://`. With no endpoint, tracing is not configured: nothing is traced, no exporter or thread is created, and the status page hides the switch. |
| `observability.tracing.api_key_env` | string | `PHOENIX_API_KEY` | The NAME of the environment variable that holds the bearer token, never the token itself. When the variable is set and non-blank, every export and endpoint check sends `Authorization: Bearer <token>`; otherwise no auth header is sent. The variable is read once, at startup. |
| `observability.tracing.project` | string | `golem` | The trace store project that ad hoc traces (the runtime switch) go to. |
| `observability.tracing.eval_project` | string | `golem-evals` | The project that forced traces (the `x-golem-trace` header) go to. |
| `observability.tracing.max_attribute_chars` | int, at least 1024 | `262144` | The size cap on any one span attribute. A longer value is cut to this many characters and ends with a marker stating how much was kept; the span then carries `golem.truncation.count`, the number of values cut on it. |
| `observability.tracing.export.max_queue_size` | int, at least 16 | `512` | Finished spans held in memory per project while they wait to be exported. When the trace store is unreachable and the queue is full, new spans are dropped, which bounds memory. |
| `observability.tracing.export.max_batch_size` | int, at least 1 | `16` | Spans per export request. Kept small because one span can carry hundreds of kilobytes. It must not exceed `max_queue_size`: a larger value is rejected when the config is loaded, with an error naming both settings, whether or not an endpoint is set. |
| `observability.tracing.export.schedule_delay_ms` | int, at least 100 | `2000` | How often the background exporter sends what is queued. |
| `observability.tracing.export.timeout_seconds` | float, above 0 | `10.0` | Timeout for one export request, retries included. |

Unknown keys anywhere under `observability` are rejected at load. The section can be overridden like any nested section: `GOLEM_OBSERVABILITY='{"tracing": {"enabled": true}}'` merges into the YAML block and keeps its other keys.

**Which requests are traced.** The decision is made once, when a request arrives, and the first matching rule wins:

1. Only `POST /v1/chat/completions` is ever traced. `/health`, the status page and `/v1/models` never are.
2. With no endpoint configured, nothing is traced.
3. A request carrying a non-blank `x-openwebui-task` header (Open WebUI's title, tag and follow-up generation) is never traced, even when forced.
4. A request carrying `x-golem-trace: 1` or `x-golem-trace: true` is traced into `eval_project`, whatever the switch says. This is the per-request opt-in for an eval harness.
5. With the runtime switch on, the request is traced into `project`.
6. Otherwise it is not traced.

A traced response carries the trace id in an `x-golem-trace-id` header, error replies included (a 4xx, a failed run, and the 500 for an unexpected failure), and every log line of the request carries it as `trace_id`. When Open WebUI sends `x-openwebui-chat-id`, it becomes the trace's session id, so the turns of one chat group together. The decision and its reason are logged at `DEBUG` as `trace decision`.

**Span status and failures.** Each span ends with a status: OK when its work finished, ERROR when an exception left it, unset when it was cancelled. A tool that reports failure marks only its own span ERROR. The root span is ERROR when the reply status is 400 or above or the run failed, and a failed run's root carries `golem.failure.kind` (one of `context_length_exceeded`, `backend_timeout`, `backend_rejected`, `backend_error`, `backend_unavailable`, `internal_error`) and, when the model server answered, `golem.failure.upstream_status`. A streamed run that fails still shows `http.response.status_code` 200, since the status was sent before the run started; filter on the status or on `golem.failure.kind`, not on the HTTP code. The error replies themselves are described in [architecture.md](architecture.md#error-replies).

**The runtime switch.** The status page (`GET /`) has a Tracing section with the switch, the endpoint, the two projects, whether the API key variable is set (never its value), the result of the last endpoint check, and export counters per project. The switch posts to `POST /tracing/on` or `POST /tracing/off`, which answer with a redirect back to the page (or `409` when no endpoint is configured). It takes effect for the next request, is kept in process memory only, and returns to `enabled` on restart. Like the rest of Golem, the two routes have no authentication.

**The endpoint check.** At startup, and each time the switch is turned on, Golem posts an empty OTLP body to the endpoint and records the outcome: `ok` (a 2xx answer), `auth` (401 or 403), `error` (any other status), `timeout` or `unreachable`. The check never blocks startup or a request. An export that fails is counted on the status page and logged by the exporter; it never fails or slows the request that produced the spans, because export runs on a background thread.

**The run summary.** A forced request (`x-golem-trace`) that is non-streaming gets one extra top-level field, `golem`, in its response: the trace id, the topology, the duration, how the run ended (`direct`, `rounds`, `stop_reason`, `stopped_on_limit`, `report_outcome`, `findings` by status; the research-only values are `null` for Quick) and the summed usage and call counts. No other response carries the field, so Open WebUI never receives it.

```bash
curl -s http://localhost:8100/v1/chat/completions \
  -H 'content-type: application/json' -H 'x-golem-trace: 1' \
  -d '{"model": "Golem Quick", "messages": [{"role": "user", "content": "What is 6 times 7?"}]}'
```

**Privacy.** A trace holds the full content of the request it describes: every message sent to a backend, including the client's system prompt and Open WebUI Memory text, every model reply and its reasoning, tool arguments and the pages tools returned. Image data is replaced by a placeholder. Treat the trace store as holding everything the chats hold, and note that Golem's own logs deliberately avoid most of this content while traces do not.

**Deploy order.** A Golem image from before this feature rejects a `golem.yaml` that has an `observability` block, since unknown top-level keys stop startup. Deploy the new image first with the existing `golem.yaml` and confirm it starts, then add the block and restart. To roll back, remove the block before starting the old image. In the container, put the token in `.env` as `PHOENIX_API_KEY` (compose passes `.env` into the container) and make sure the Golem service shares a Docker network with the trace store.

## Tools

`tools_manifest` lists tool classes as `module.ClassName`. Each is created with no arguments and registered at startup; with the default `[]` no topology has tools. Quick binds every registered tool, research workers bind only the tools tagged `research`, and the research supervisor binds none. Tags come from each tool class, not from the manifest. Tools that call an external service are also health-probed by the monitor; a down or unconfigured one stays registered and returns a short failure message when called.

| Manifest entry | Tag | Configured by |
|---|---|---|
| `golem.tools.datetime_tool.DatetimeTool` | `utility` | nothing |
| `golem.tools.calculator.CalculatorTool` | `utility`, `research` | nothing |
| `golem.tools.web_search.WebSearchTool` | `research` | `SEARXNG_URL` |
| `golem.tools.fetch_webpage.FetchWebpageTool` | `research` | `BROWSERLESS_URL`, `BROWSERLESS_TOKEN` |
| `golem.tools.view_image.ViewImageTool` | `research` | nothing |

`view_image` shows the model one picture from a web page or, in Research, one the user attached. With `left`, `top`, `right` and `bottom` (0 to 100) it shows one region, cut from the original and enlarged. Quick is offered it only when its backend lists `vision`, and research workers only when at least one configured `worker` backend does. It downloads a picture from the web itself, not through Browserless, so the Golem host needs outbound HTTP and HTTPS access. It connects directly, to an address it has checked to be public, and ignores proxy environment variables.

`web_search` requests results with `format=json`, so the SearXNG instance must allow JSON output. A search with `category: science` also sends `categories=science`, which needs at least one science engine enabled in SearXNG. Golem runs one such search at a time, because SearXNG suspends the science engines quickly under load. To write your own tool, see "Adding tools" in the [README](../README.md).

## golem.md project context

`project_context_file` names a Markdown file whose text is placed ahead of the system prompts. The path is relative to the working directory, not to `golem.yaml`. An absent or empty file means no extra context and no error; `null` turns the feature off.

- **Quick** reads the file once, when its graph is built at startup, and adds it to its system prompt. Edits need a restart.
- **Research** checks the file's modification time on every request and re-reads it when it changed. The text goes into the decompose, assess and synthesis prompts and into the system prompt of every worker's research loop; the worker finalize call uses its own prompt without it. Edits take effect on the next research request.
- Changing the configured path itself needs a restart in both cases.
- In the container the default path is `/app/golem.md`. `compose.yaml` does not mount one, so no context is used unless you add a mount there; the reference deployment runs without one.

## Today's date

Every system prompt Golem sends states the date, for example `Today's date is Thursday, 24 December 2026.`, in the timezone set by `timezone`. It has no clock time. The line comes after the golem.md text and before the role instructions, in Quick and in every Research call (decompose, assess, synthesis, the worker loop and worker finalize).

Golem computes it once per request, so a research run that passes midnight keeps one date, and a server that runs for weeks never states an old one. The `get_current_datetime` tool is separate: Quick can still call it for a clock time or another timezone.

## Settings with no effect

These settings load, and the status page lists them with their values (defaults included), but nothing else reads them. The first three are kept out of `golem.yaml.example`. Quick's `max_wall_clock_seconds` is in it, marked as not enforced, and `supervisor.max_tool_calls` has to be present because the schema requires it.

| Setting | Shown on the status page in | Notes |
|---|---|---|
| `backends.<name>.mtp_enabled` | the backend's settings line | Placeholder. The MTP figures on the status page come from llama-server's own metrics, not from this flag. |
| `backends.<name>.max_predict_tokens` | the backend's settings line | Placeholder; never sent to the backend. Research generation caps come from `worker_turn_max_tokens`, `finalize.max_tokens`, `synthesis.max_tokens`, `decision.max_tokens` and a fixed repair cap. Quick sends no `max_tokens`, so the server's own limit applies. |
| `personas_dir` | the settings table | Placeholder reserved for the planned collaborative topology. |
| `topologies.<name>.limits.max_wall_clock_seconds` (Quick) | the topology's settings line | Placeholder; Quick sets no deadline. Research enforces its own `max_wall_clock_seconds`. |
| `topologies.<name>.limits.supervisor.max_tool_calls` (research) | the topology's settings line | Required by the schema but not read, because the supervisor has no tools. |

Of a backend's `capabilities`, only `vision` has an effect; every other tag is ignored.

## Values that are not configurable

These values are fixed in code; no setting changes them.

| Value | Fixed at |
|---|---|
| Supervisor repair generation cap | 3072 tokens for a decompose or assess repair. The other supervisor caps are `limits.decision.max_tokens` and `limits.synthesis.max_tokens`. |
| Interim report generation cap, and how long the run waits for it after assess | 4096 tokens, 60 seconds |
| Supervisor sampling temperature | 0.7, and 0.0 for repair calls |
| Remaining wall clock below which assess stops starting rounds | 120 seconds |
| Slot wait for synthesis, which is deadline-exempt | 120 seconds |
| Worker wrap-up reminder | when one LLM call remains, or fewer tokens than the larger of 12000 and twice what the previous turn used, or after a prompt over 75 percent of the smallest worker `max_context_tokens` |
| Transport attempts per finalize call | 2 |
| Backend stall detection | busy with no token progress for 60 seconds |
| Tool request timeouts | `web_search` 15 seconds, `fetch_webpage` 30 seconds, `view_image` 20 seconds in total and 5 seconds to connect to each address of a host |
| `view_image` limits | 5 redirects, 10 MB, 50 million pixels, at least 100 pixels on each side; the picture is sent with its longer side at most 1536 pixels. An attached picture may have 2560 pixels and has no minimum |
| A region shown by `view_image` | at least 64 pixels on each side, or up to the picture's edge; enlarged to 1280 pixels on the longer side, at most 4 times |
| Picture files one worker or Quick request keeps in memory | the newest 4 |
| Pictures processed at the same time, per process | 2 |
| Characters a picture takes from `transcript_max_chars` | 20000, for at most 4 pictures |
| Pictures `fetch_webpage` lists below a page | 20, where `view_image` is offered |
| Addresses one fetched page allows `fetch_webpage` and `view_image` to open | 2000, pictures first |
| Previous exchange shown to the Research planner | 4000 characters of the question, 120000 of the answer |
| Concurrent calls per tool, per process | 3 for `web_search`, 3 for `fetch_webpage` |
| Wait for a tool concurrency permit | 60 seconds |
| Texts of the error replies and of a failed stream | constants in `golem/api/failures.py` |
| Backend error text recognized as a context overflow | `maximum context length` (vLLM), matched case-insensitively |
| Backend error body kept for logs and classification | the first 500 characters |

## Environment variables

**Read by Golem:**

| Variable | Default | Purpose |
|---|---|---|
| `GOLEM_*` | unset | Overrides for any setting on this page. See [Precedence and GOLEM_ overrides](#precedence-and-golem_-overrides). |
| `SEARXNG_URL` | unset in code; `http://searxng:8080` in `compose.yaml` | SearXNG base URL for `web_search` and its health probe. Unset means the tool reports "not configured". |
| `BROWSERLESS_URL` | unset in code; `http://browserless:3000` in `compose.yaml` | Browserless base URL for `fetch_webpage` and its health probe. Unset means the tool reports "not configured". |
| `BROWSERLESS_TOKEN` | unset (no token sent) | Browserless token, sent as the `token` query parameter on each fetch and health probe. In the container it comes from `.env` through compose's `env_file`. |
| `PHOENIX_API_KEY` (or the variable named by `observability.tracing.api_key_env`) | unset (no auth header sent) | Bearer token for the trace endpoint. Read once at startup. See [Tracing](#tracing). |

The three tool variables are read once, when the tools are created at startup, so a change needs a restart. In the container, `compose.yaml` supplies the two URL defaults, which assume SearXNG and Browserless run as `searxng` and `browserless` on the same Docker network; override them in `.env`. For a local run, export all three yourself, since Golem reads no `.env` file.

**Read by libraries Golem uses:**

| Variable | Effect |
|---|---|
| `WEB_CONCURRENCY` | uvicorn starts this many worker processes when it is set, because neither entry point passes a worker count. Leave it unset: Golem expects a single process, since its checkpointer, health monitor and research slot pools are all per process. |
| `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR` | Honored by httpx for backend calls, health probes and tool calls. |

## Examples

Both files load with Golem's config loader as written. Backend names, URLs and model ids are placeholders. Inside the container, `localhost` is the container itself, so use each server's network address.

### Example 1: Quick only

One batching vLLM server serving the Quick topology. `slots` is left out because only research calls use it.

```yaml
backends:
  worker-llm:
    url: "http://worker-host:8000/v1"
    model_name: "your-worker-model-id"
    capabilities: [text, vision, reasoning]
    server_type: vllm
    max_context_tokens: 32768
    reasoning_format: null   # vLLM's reasoning parser returns reasoning in its own field

topologies:
  quick:
    display_name: "Golem Quick"
    builder: "react"
    stream_thinking: false
    role_backends:
      default: "worker-llm"
    limits:
      max_llm_calls: 50
      max_tool_calls: 80
      max_total_tokens: 1000000
      max_wall_clock_seconds: 300   # not enforced for Quick

tools_manifest:
  - "golem.tools.datetime_tool.DatetimeTool"
  - "golem.tools.calculator.CalculatorTool"
  - "golem.tools.web_search.WebSearchTool"
  - "golem.tools.fetch_webpage.FetchWebpageTool"
  - "golem.tools.view_image.ViewImageTool"
```

### Example 2: Quick and Research (reference layout)

The layout of the reference deployment: the research supervisor alone on a single-slot llama-server, and Quick plus the research workers on one multi-slot vLLM server. Keeping Quick off the supervisor backend matters because Quick takes no slot: on a single-slot supervisor it would queue behind supervisor calls, or they behind it, without the admission layer knowing. The optional research limits and the top-level logging, health and server settings are written out at their defaults.

```yaml
backends:
  supervisor-llm:
    # Research supervisor only: a single-slot llama-server (MTP runs with --parallel 1).
    url: "http://supervisor-host:8080/v1"
    model_name: "your-supervisor-model-id"
    capabilities: [text, vision, reasoning]
    server_type: llama-server     # launch llama-server with --metrics
    max_context_tokens: 131072
    reasoning_format: "deepseek"
    slots: 1
    llm_request_timeout_seconds: 900.0

  worker-llm:
    # Research workers and Quick: a batching vLLM server.
    url: "http://worker-host:8000/v1"
    model_name: "your-worker-model-id"
    capabilities: [text, vision, reasoning]
    server_type: vllm
    supports_structured_output: true
    max_context_tokens: 32768
    reasoning_format: null   # vLLM's reasoning parser returns reasoning in its own field
    slots: 4
    thinking_off_kwargs: {enable_thinking: false}

topologies:
  quick:
    display_name: "Golem Quick"
    builder: "react"
    stream_thinking: false
    role_backends:
      default: "worker-llm"
    limits:
      max_llm_calls: 50
      max_tool_calls: 80
      max_total_tokens: 1000000
      max_wall_clock_seconds: 300   # not enforced for Quick

  research:
    display_name: "Golem Research"
    builder: "research"
    stream_thinking: true
    role_backends:
      supervisor: "supervisor-llm"
      worker: ["worker-llm"]
    limits:
      supervisor: {max_llm_calls: 20, max_tool_calls: 0, max_total_tokens: 120000}
      worker: {max_llm_calls: 100, max_tool_calls: 160, max_total_tokens: 5000000}
      max_workers: 9
      max_rounds: 4
      max_wall_clock_seconds: 600
      max_call_retries: 2
      supervisor_stall_timeout_seconds: 90.0
      worker_turn_max_tokens: 8192
      finalize:
        max_tokens: 8192
        temperature: 0.7
        top_p: 0.95
        top_k: 20
        presence_penalty: 1.0
        content_floor_chars: 400
        salvage_retry: true
        accept_valid_draft: true
        transcript_max_chars: 48000
      synthesis:
        max_tokens: 16384
        thinking_budget_tokens: null
      decision:
        max_tokens: 8192
        thinking_budget_tokens: null
      clarify: true
      interim_report: true

tools_manifest:
  - "golem.tools.datetime_tool.DatetimeTool"
  - "golem.tools.calculator.CalculatorTool"
  - "golem.tools.web_search.WebSearchTool"
  - "golem.tools.fetch_webpage.FetchWebpageTool"
  - "golem.tools.view_image.ViewImageTool"

project_context_file: "golem.md"
timezone: "UTC"
log_level: "INFO"
log_format: "auto"
log_third_party_level: "WARNING"
health_interval: 30.0
health_timeout: 5.0
server:
  host: "0.0.0.0"
  port: 8100
```
