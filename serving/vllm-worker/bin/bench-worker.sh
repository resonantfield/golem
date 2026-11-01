#!/usr/bin/env bash
# bench-worker.sh: concurrency sweep against a running worker endpoint.
#
# Request shapes approximate Golem research workers at the 32768 envelope (no run logs
# were available to derive them, so these are estimates):
#   loop     ~12K prompt / 1.5K completion   mid ReAct loop turn
#   writeup  ~22K prompt / 6K completion     free write-up at the end of a worker
#   ceiling  24.5K prompt / 8K completion    worst case: prompt ceiling + 8192 write-up cap
#   short    512 prompt / 512 completion     diagnostic: batch scaling without context or
#                                            prefill cost (not used for the slot recommendation)
# loop/writeup/ceiling share a 3000-token prefix (system prompt + tool schemas) so prefix
# caching behaves like real workers; short has none. Each concurrency level runs (concurrency x multiplier)
# requests; a shape stops climbing at the first level with preemptions (KV pool exhausted)
# or failures. The summary recommends a Golem `slots` value.
#
# usage: bench-worker.sh [--profile quick|full] [--base-url URL] [--venv DIR] [--out DIR]
#                        [--shapes "loop writeup"] [--concurrency "1 2 4"] [--observe]
# --observe records, per level, `nvidia-smi dmon` on the worker GPU (<tag>.dmon.txt), the
# driver's clock-limit reasons, temperature, fan speed and power limit (<tag>.reasons.csv), and
# per-thread CPU of the vLLM EngineCore and API server processes (<tag>.cpu.json); the
# summary then adds an observation table (GPU SM %, memory-bandwidth %, power, CPU).
# Thresholds (env): MIN_STREAM_TPS (default 15), MAX_TTFT_P95_S (default 45)
set -Eeuo pipefail
LOG_TAG=bench
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

need curl python3
load_env
profile=quick base_url="" out="" shapes="" conc="" observe=${BENCH_OBSERVE:-0}
while (($#)); do
  case $1 in
    --profile) profile=${2:?}; shift 2 ;;
    --base-url) base_url=${2:?}; shift 2 ;;
    --venv) VENV=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --shapes) shapes=${2:?}; shift 2 ;;
    --concurrency) conc=${2:?}; shift 2 ;;
    --observe) observe=1; shift ;;
    *) die "unknown option: $1" ;;
  esac
done
resolve_venv
base_url=${base_url:-http://127.0.0.1:$PORT}
case $profile in
  quick) shapes=${shapes:-loop writeup} conc=${conc:-1 2 4 6 8} mult=2 ;;
  full) shapes=${shapes:-loop writeup ceiling} conc=${conc:-1 2 3 4 6 8 10 12} mult=3 ;;
  *) die "--profile must be quick or full" ;;
esac
out=${out:-$VLLM_HOME/evidence/bench-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p -- "$out"

shared_prefix=${BENCH_PREFIX_LEN:-3000}
declare -A IN=([loop]=12000 [writeup]=22000 [ceiling]=24500 [short]=512)
declare -A OUTL=([loop]=1500 [writeup]=6000 [ceiling]=8000 [short]=512)
declare -A RR=([loop]=0.3 [writeup]=0.1 [ceiling]=0 [short]=0)
declare -A PFX=([loop]=$shared_prefix [writeup]=$shared_prefix [ceiling]=$shared_prefix [short]=0)

max_len=$(curl -fsS -m 10 "$base_url/v1/models" | python3 -I -c \
  'import json,sys; print(json.load(sys.stdin)["data"][0].get("max_model_len", 0))') ||
  die "endpoint not answering: $base_url"
for s in $shapes; do
  [[ -v IN[$s] ]] || die "unknown shape: $s"
  worst=$(awk -v p="${PFX[$s]}" -v i="${IN[$s]}" -v o="${OUTL[$s]}" -v r="${RR[$s]}" \
    'BEGIN { printf "%d", p + (i - p) * (1 + r) + o * (1 + r) }')
  ((worst <= max_len)) || die "shape $s can reach $worst tokens > max_model_len $max_len"
done

# The benchmark client never needs a GPU, and tokenizes from the local model directory.
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TZ=UTC
METRICS=("$VPY" -I "$GOLEM_VLLM_ROOT/tools/bench_metrics.py")

bench_once() { # bench_once TAG INPUT_RANDOM OUTPUT RANGE PROMPTS CONCURRENCY PREFIX
  "$VLLM_BIN" bench serve --backend vllm --base-url "$base_url" --endpoint /v1/completions \
    --model "$SERVED_MODEL_NAME" --tokenizer "$MODEL_DIR" \
    --dataset-name random --random-prefix-len "$7" \
    --random-input-len "$2" --random-output-len "$3" --random-range-ratio "$4" \
    --num-prompts "$5" --max-concurrency "$6" --request-rate inf --ignore-eos --seed 42 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$out" --result-filename "$1.json" --disable-tqdm \
    >"$out/$1.stdout.log" 2>&1
}

engine_pid="" api_pid="" gpu_idx=""
if ((observe)); then
  engine_pid=$(pgrep -u "$(id -un)" -f 'VLLM::EngineCore' | head -n1 || true)
  [[ -n $engine_pid ]] || die "--observe: no VLLM::EngineCore process found"
  api_pid=$(ps -o ppid= -p "$engine_pid" | tr -d ' ')
  gpu_idx=$(gpu_row_for_uuid "$GPU_UUID" | cut -d'|' -f1)
  [[ -n $gpu_idx ]] || die "--observe: GPU $GPU_UUID not found"
  # Drivers >= 535 call these clocks_event_reasons; older ones clocks_throttle_reasons.
  reason_field=clocks_event_reasons.active
  if ! nvidia-smi -i "$gpu_idx" --query-gpu="$reason_field" --format=csv,noheader >/dev/null 2>&1; then
    reason_field=clocks_throttle_reasons.active
  fi
  log "observing GPU $gpu_idx, EngineCore pid $engine_pid, API server pid $api_pid ($reason_field)"
fi

# observe_start TAG / observe_stop: background recorders around one benchmark level.
obs_pids=()
observe_start() {
  ((observe)) || return 0
  nvidia-smi dmon -i "$gpu_idx" -s pucm -d 2 >"$out/$1.dmon.txt" 2>&1 &
  obs_pids=($!)
  nvidia-smi -i "$gpu_idx" -lms 2000 --format=csv,noheader,nounits \
    --query-gpu=temperature.gpu,power.draw,power.limit,clocks.sm,"$reason_field",fan.speed >"$out/$1.reasons.csv" 2>&1 &
  obs_pids+=($!)
  "${METRICS[@]}" cpu-sample "$out/$1.cpu.json" "$engine_pid" "$api_pid" --labels engine api --interval 2 &
  obs_pids+=($!)
}
observe_stop() {
  local p
  for p in "${obs_pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
  for p in "${obs_pids[@]}"; do wait "$p" 2>/dev/null || true; done
  obs_pids=()
}

log "endpoint=$base_url model=$SERVED_MODEL_NAME max_model_len=$max_len profile=$profile observe=$observe"
log "shapes=[$shapes] concurrency=[$conc] prompts_per_level=concurrency*$mult out=$out"
log "warmup"
bench_once warmup 512 32 0 2 1 0 || die "warmup failed; see $out/warmup.stdout.log"
rm -f -- "$out/warmup.json"

server_down=0
for shape in $shapes; do
  for c in $conc; do
    tag=${shape}_c$c
    n=$((c * mult))
    if ! "${METRICS[@]}" snapshot "$base_url" "$out/$tag.before.prom"; then
      server_down=1
      break 2
    fi
    "${METRICS[@]}" sample "$base_url" "$out/$tag.sample.json" --interval 2 &
    sampler=$!
    observe_start "$tag"
    rc=0
    t0=$SECONDS
    bench_once "$tag" "$((IN[$shape] - PFX[$shape]))" "${OUTL[$shape]}" "${RR[$shape]}" "$n" "$c" "${PFX[$shape]}" || rc=$?
    kill -TERM "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    observe_stop
    if ! "${METRICS[@]}" snapshot "$base_url" "$out/$tag.after.prom"; then
      log "server stopped answering during $tag (${n} requests at concurrency $c, $((SECONDS - t0))s in)"
      rm -f -- "$out/$tag.json"
      server_down=1
      break 2
    fi
    "${METRICS[@]}" delta "$out/$tag.before.prom" "$out/$tag.after.prom" "$out/$tag.metrics.json"
    preempt=$("$VPY" -I -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["counters"].get("vllm:num_preemptions_total", 0)))' "$out/$tag.metrics.json")
    log "$tag: rc=$rc ${n} requests in $((SECONDS - t0))s preemptions=$preempt"
    if ((rc != 0)); then
      log "benchmark client failed at $tag; see $out/$tag.stdout.log"
      break
    fi
    if ((preempt > 0)); then
      log "KV pool exhausted for '$shape' at concurrency $c; not climbing further"
      break
    fi
  done
done

# Summarize whatever completed, even if the server died part way.
if compgen -G "$out/*_c*.json" >/dev/null; then
  "$VPY" -I "$GOLEM_VLLM_ROOT/tools/summarize_bench.py" --dir "$out" \
    --min-stream-tps "${MIN_STREAM_TPS:-15}" --max-ttft-p95-s "${MAX_TTFT_P95_S:-45}" || true
fi
((server_down == 0)) || die "vLLM server stopped answering during the benchmark; summary above covers completed levels"
