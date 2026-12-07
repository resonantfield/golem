# vllm-worker: supervised vLLM worker backend for Golem

Host-side tooling that serves a Golem worker model with vLLM on one dedicated NVIDIA GPU, as a
systemd **user** service. It is not part of the Golem container image.

- **Isolation:** the worker GPU is pinned by UUID, and launch refuses a GPU that drives a display
  or is already in use (display-server contexts such as KWin's are ignored).
- **Supervision:** systemd restarts on exit, and a watchdog timer restarts on hangs, where
  `Restart=` alone cannot help.
- **Versions side by side:** each vLLM version gets its own hash-locked venv. Upgrades go
  install, try, promote, with one-step rollback.
- **Evidence:** every `try` runs a smoke gate (and optionally a benchmark) and keeps the results.

Reference deployment and measurements:
[`docs/benchmarks/2026-11-01-qwen38-27b-rtx3090.md`](../../docs/benchmarks/2026-11-01-qwen38-27b-rtx3090.md)
(Qwen3.8-27B W4A16 on an RTX 3090: fp8 KV, 4 slots, 280 W power limit).

## Layout

```
serving/vllm-worker/                  this directory (run from a checkout, or copy it to the GPU host)
  bin/      lib.sh launch-worker.sh post-stop.sh watchdog.sh vllm-env.sh
            fetch-model.sh bench-worker.sh install-units.sh
  tools/    smoke.py bench_metrics.py summarize_bench.py   (stdlib only, run with python -I)
  patches/  vllm/*.py                                      (managed, self-verifying source patches)
  config/   worker.env.example qwen38-27b-worker.yaml      (templates)
  systemd/  *.in                                           (rendered by install-units.sh)
  tests/

$VLLM_HOME (default ~/Docker/vLLM)
  venvs/vllm-<ver>/   current -> venvs/...   previous -> venvs/...
  locks/vllm-<ver>.txt   evidence/vllm-<ver>/<utc>_<variant>/   models/
~/.config/golem-vllm/worker.env               GPU UUID, ports, paths, watchdog knobs
~/.config/golem-vllm/qwen38-27b-worker.yaml   vllm serve --config (engine flags only)
~/.local/log/vllm/qwen38-27b-worker/          per-launch UTC logs, latest.log, try/, watchdog/
```

The units point at the directory `install-units.sh` was run from; re-run it if you move this
directory.

## Quick start

```bash
bin/install-units.sh                  # picks the display_active=Disabled GPU by UUID, renders units
bin/vllm-env.sh latest                # newest vLLM on PyPI
bin/vllm-env.sh install <ver>         # hash-locked venv, CUDA init check on the worker GPU, patches
bin/fetch-model.sh                    # pins the model repo commit, shows the quant layout, downloads
bin/vllm-env.sh try <ver> --bench quick --bench-observe
bin/vllm-env.sh promote <ver>
systemctl --user enable --now golem-vllm-worker.service
```

`try` stops the production service (if running), boots the candidate as a transient unit on
`TRY_PORT` (8010) so Golem cannot reach it, runs the smoke gate and optional benchmark, saves
everything under `evidence/`, then stops it and restores production. Variants:

```bash
bin/vllm-env.sh try <ver> --variant bf16kv --extra-args "--kv-cache-dtype auto" --bench quick
bin/vllm-env.sh try <ver> --variant diag --bench quick --bench-shapes "short loop" --bench-concurrency "1 2 4" --bench-observe
```

`promote` refuses a version without a passing smoke run unless `--force`.

## Host prerequisites (not automated)

- **Power limit and cooling.** The reference RTX 3090 throttles to 480 to 900 MHz within about a
  minute of sustained load without both a power limit and adequate airflow; see the benchmark
  report. `sudo nvidia-smi -i <index> -pl 280` sets the limit until reboot.
- **Login-only service.** No linger: the worker runs while you have a session (`install-units.sh`
  warns if linger is enabled). The user manager also stays up for SSH sessions.
- **Firewall.** `HOST=0.0.0.0` exposes an unauthenticated OpenAI-compatible API on `PORT` (8000);
  allow it only from the Golem host.

## Configuration

`~/.config/golem-vllm/qwen38-27b-worker.yaml` holds engine flags (`vllm serve --config`; keys are
CLI flags without dashes). Defaults come from the reference measurements:

| Key | Default | Why |
|---|---|---|
| `max-model-len` | 32768 | Golem worker envelope (8192-token write-up cap) |
| `gpu-memory-utilization` | 0.92 | 0.96 OOMed during 8K-token prefill steps: vLLM's activation profile underestimates this hybrid model by ~1 GiB |
| `kv-cache-dtype` | fp8 | 1.75x the KV pool of BF16, slightly faster decode |
| `max-num-seqs` | 4 | measured safe concurrency; a 5th request queues instead of preempting |
| `max-num-batched-tokens` | 8192 | chunked prefill size; lowering it reduces activation peaks (untested) |
| `limit-mm-per-prompt` | image 0, video 0 | as benchmarked: image and video input off, which frees the encoder budget. The reference deployment later enabled image input on this backend, which also serves Golem's Quick topology; the benchmark's KV pool and slot figures were measured with it off |
| `reasoning-parser` / `tool-call-parser` | qwen3 / qwen3_coder | verified by the smoke gate |

`worker.env` holds host settings: paths, GPU UUID, ports, model repo and revision, MTP toggle,
watchdog thresholds and an optional `NOTIFY_CMD`.

## Local vLLM patches

`patches/vllm/*.py` are small, self-verifying source patches that `vllm-env.sh install` applies to
every new venv (`vllm-env.sh patch <ver>` applies them to an existing one). Each locates its edit
with `ast`, never by line number, keeps a `.golem-orig` backup, and exits 0 (applied or already
applied), 3 (obsolete: upstream fixed it, delete the patch) or 2 (code changed shape: install
fails, review by hand). Applied patches are recorded in `<venv>/.golem-patches`, shown by
`vllm-env.sh list`, and logged in every launch's evidence block.

| Patch | Why | Upstream |
|---|---|---|
| `0001-qwen3_5-embed-quant-config` | `Qwen3_5Model` builds `embed_tokens` without `quant_config`/`prefix`, so int8 compressed-tensors embeddings never reach `CompressedTensorsEmbeddingWNA16Int` and fail to load. Adds both kwargs; unquantized embeddings are unaffected. | vllm-project/vllm issue #54304, PR #62636 |

As of the 2026-11-01 benchmark report, MTP on the reference checkpoint also needed HyperQwen's
draft-vocab patch, which is not included here, so `--mtp` was expected to fail on it.

## Smoke gate

Required: `/health`; the served model with `max_model_len` 32768; chat with thinking on; chat with
`chat_template_kwargs.enable_thinking=false` returning no reasoning (Golem's finalize retry path);
a tool call parsed by `qwen3_coder`; JSON-schema structured output with thinking on (the engine
feature behind Golem's finalize path; this check sends the schema as `response_format`, while
Golem sends vLLM's `structured_outputs` parameter). Recorded: the reasoning field name
(`reasoning` vs `reasoning_content`; the Golem client reads either), vLLM version, KV pool size.
Raw request/response pairs are kept in `evidence/.../raw/`.

## Benchmark

`bin/bench-worker.sh` sweeps concurrency with `vllm bench serve` against a running endpoint.
Shapes approximate Golem worker traffic: `loop` 12K/1.5K, `writeup` 22K/6K, `ceiling` 24.5K/8K
tokens in/out (shared 3000-token prefix), plus `short` 512/512 for diagnosing batching. Each shape
climbs until its first preemption. `summary.md` recommends `slots` = the highest `writeup` level
with zero preemptions, every request completed, stream >= `MIN_STREAM_TPS` (15) and TTFT p95 <=
`MAX_TTFT_P95_S` (45 s). The TTFT criterion is pessimistic for `writeup` (random tokens after a
3000-token shared prefix, so little prefix reuse); judge it with the KV and preemption columns.

Levels above the server's `max-num-seqs` measure queueing, not capacity: to sweep higher, add
`--extra-args "--max-num-seqs 12"` to the `try`.

If the server dies mid-run, completed levels are still summarized and `try` prints the engine's
root-cause traceback and the unit's exit status.

`--bench-observe` adds per-level GPU and CPU capture (`nvidia-smi dmon`, clock-limit reasons,
temperature, fan, power limit, per-thread CPU of EngineCore and the API server) and an observation
table: the instrument that separates GPU throttling, CPU-bound engine loops and kernel limits.

## Service behavior

- `Type=exec`: `launch-worker.sh` execs `vllm serve`, so vLLM is the main PID.
- `Restart=on-failure` after 15 s; 4 starts in 15 min, then it stays failed (visible).
- Stop: SIGTERM to the whole cgroup (API server, EngineCore, tee), SIGKILL after 45 s.
  `post-stop.sh` logs the exit reason and whether VRAM was released; a process left in state D is
  stuck in the driver and only a reboot frees it.
- Watchdog (timer, every 60 s, only while the service is active): a strike when the instance is not
  READY 15 min after start, `/health` or `/metrics` stops answering, requests are queued or running
  but no prompt or generation tokens moved since the last check, or an idle 1-token probe fails.
  3 consecutive strikes: evidence to `LOG_DIR/watchdog/<utc>/`, then restart. Busy-and-progressing
  never probes, so long research runs and benchmarks cannot trip it.

## Upgrading

```bash
bin/vllm-env.sh latest
bin/vllm-env.sh install <ver>
bin/vllm-env.sh try <ver> --bench quick --bench-observe    # compare evidence/vllm-*/*/bench/summary.md
bin/vllm-env.sh promote <ver>                              # restarts the service on the new venv
bin/vllm-env.sh rollback                                   # if anything regresses
bin/vllm-env.sh prune                                      # keeps current, previous, newest other
```

A flag renamed in a new vLLM release fails in `try`, never in production. Upgrades never happen
automatically.

## Day-to-day

```bash
bin/vllm-env.sh status
journalctl --user -u golem-vllm-worker -f        # or: tail -F ~/.local/log/vllm/qwen38-27b-worker/latest.log
journalctl --user -u golem-vllm-watchdog --since today
systemctl --user stop golem-vllm-worker          # the watchdog leaves a stopped service alone
```

## Golem side (golem.yaml)

```yaml
backends:
  <worker-backend-name>:
    url: "http://<gpu-host>:8000/v1"
    model_name: "qwen3.8-27b-uncensored"
    capabilities: [text, reasoning]    # add vision if you enable image input
    server_type: vllm
    supports_structured_output: true   # worker finalize sends its JSON-schema constraint
    max_context_tokens: 32768
    reasoning_format: null
    slots: 4                           # = max-num-seqs
```

Everything else that calls this endpoint shares the same `max-num-seqs` slots without being
counted in the research admission layer's `slots`: clients outside Golem (for example Open WebUI)
and, when Quick is mapped to this backend as in the reference deployment, Golem's Quick topology,
which calls its backend directly. Requests beyond `max-num-seqs` queue in vLLM.

## Tests

`tests/test_tools.py` covers the Prometheus parser and deltas, the slot recommendation, KV figure
selection, clock-reason decoding and reasoning-field detection. All bash passes `shellcheck -x`.
