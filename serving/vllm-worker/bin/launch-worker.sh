#!/usr/bin/env bash
# launch-worker.sh: foreground launcher for the Golem vLLM worker.
#
# Runs as golem-vllm-worker.service (Type=exec) or as the transient unit created by
# `vllm-env.sh try`. It validates the dedicated GPU, writes a startup evidence block,
# starts a readiness waiter, then execs `vllm serve` so vLLM becomes the main PID.
#
# There is deliberately no cleanup trap: after exec the shell is gone, and lifecycle
# belongs to systemd. KillMode=control-group reaps vLLM, its EngineCore child, tee and
# the readiness waiter together, with SIGKILL after TimeoutStopSec.
#
# Settings come from worker.env (see config/worker.env.example). Per-run overrides:
#   VENV             venv to run (default: $VLLM_HOME/current)
#   INSTANCE         prod | try (log subdirectory and READY marker name)
#   VARIANT          free-form tag added to the log file name
#   MTP              1 to enable MTP speculative decoding with MTP_SPEC_CONFIG
#   VLLM_EXTRA_ARGS  extra vllm serve args, whitespace-split (no spaces inside one arg)
set -Eeuo pipefail
LOG_TAG=launch
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

need nvidia-smi curl tee sha256sum
load_env
INSTANCE=${INSTANCE:-prod}
VARIANT=${VARIANT:-}
[[ $INSTANCE =~ ^[a-z0-9-]+$ ]] || die "bad INSTANCE: $INSTANCE"
[[ -z $VARIANT || $VARIANT =~ ^[A-Za-z0-9._-]+$ ]] || die "bad VARIANT: $VARIANT"

resolve_venv
[[ -f $MODEL_DIR/config.json ]] || die "model not found at $MODEL_DIR (run bin/fetch-model.sh)"
[[ -r $VLLM_CONFIG ]] || die "vLLM config not readable: $VLLM_CONFIG"

export TZ=UTC PYTHONUNBUFFERED=1
# Weights are served from a local directory; never reach the Hub at serve time.
export HF_HUB_OFFLINE=1

# Package metadata, not `import vllm`: the import logs INFO lines to stdout.
vllm_version=$("$VPY" -I -c 'from importlib.metadata import version; print(version("vllm"))') ||
  die "vllm is not installed in $VENV"

log_dir=$(instance_log_dir "$INSTANCE")
mkdir -p -- "$log_dir" "$STATE_DIR"
LOGFILE=$log_dir/$(date -u +%Y%m%dT%H%M%SZ)_vllm-${vllm_version}${VARIANT:+_$VARIANT}.log
ln -sfn -- "$(basename -- "$LOGFILE")" "$log_dir/latest.log"
prune_logs "$log_dir" "${LOG_KEEP:-0}"

mtp_default='{"method":"mtp","num_speculative_tokens":2}'
args=(serve "$MODEL_DIR"
  --config "$VLLM_CONFIG"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --port "$PORT")
if [[ ${MTP:-0} == 1 ]]; then
  args+=(--speculative-config "${MTP_SPEC_CONFIG:-$mtp_default}")
fi
if [[ -n ${VLLM_EXTRA_ARGS:-} ]]; then
  read -r -a extra <<<"$VLLM_EXTRA_ARGS"
  args+=("${extra[@]}")
fi

# Everything from here goes to the per-launch log file and to stdout (the journal).
# tee ignores INT/TERM so it keeps draining vLLM's shutdown output; it exits on EOF.
exec > >(
  trap '' INT TERM
  exec tee -a -- "$LOGFILE"
) 2>&1

evidence() { printf '%s [evidence] %s\n' "$(ts)" "$*"; }

preflight_gpu

evidence "instance=$INSTANCE variant=${VARIANT:-none} host=$(hostname) user=$(id -un)"
evidence "venv=$VENV vllm=$vllm_version patches=[$(tr '\n' ' ' 2>/dev/null <"$VENV/.golem-patches" | sed 's/ $//')]"
evidence "torch=$("$VPY" -I -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda)' 2>/dev/null || echo unknown)"
evidence "driver kmd=$(driver_kmd_version) cuda_umd=$(driver_cuda_version)"
evidence "gpu index=$GPU_INDEX uuid=$GPU_UUID name=$GPU_NAME total_mib=$GPU_MEM_TOTAL_MIB" \
  "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
evidence "model_dir=$MODEL_DIR revision=$(cat -- "$MODEL_DIR/.golem-revision" 2>/dev/null || echo unknown)"
evidence "config=$VLLM_CONFIG sha256=$(sha256sum -- "$VLLM_CONFIG" | cut -d' ' -f1)"
sed 's/^/    | /' -- "$VLLM_CONFIG"
evidence "argv=$(printf '%q ' "$VLLM_BIN" "${args[@]}")"
evidence "mem_available_kb_before=$(mem_available_kb) gpu_used_mib_before=$(gpu_used_mib "$GPU_UUID")"
evidence "logfile=$LOGFILE"

# ready_waiter PID: poll /health until vLLM answers, then write the READY marker that the
# watchdog uses to tell "still loading" from "hung". Exits as soon as it has reported.
ready_waiter() {
  local pid=$1 marker=$STATE_DIR/$INSTANCE.ready t0=$SECONDS
  rm -f -- "$marker"
  while kill -0 "$pid" 2>/dev/null; do
    if curl -fs -m 5 -o /dev/null "http://127.0.0.1:$PORT/health"; then
      printf '%s %s\n' "$pid" "$(ts)" >"$marker"
      evidence "READY after $((SECONDS - t0))s pid=$pid port=$PORT"
      evidence "mem_available_kb_after=$(mem_available_kb) gpu_used_mib_after=$(gpu_used_mib "$GPU_UUID")"
      grep -E 'GPU KV cache size|Maximum concurrency for' -- "$LOGFILE" | tail -n 2 | sed 's/^/    | /' || true
      return 0
    fi
    sleep 5
  done
  evidence "main pid $pid exited before READY"
}

ready_waiter "$$" &
# Our own VLLM_* settings are not vLLM's; keep them out of its environment (vLLM warns
# about every unknown VLLM_* variable).
unset VLLM_HOME VLLM_CONFIG VLLM_PYTHON_VERSION VLLM_EXTRA_ARGS
exec "$VLLM_BIN" "${args[@]}"
