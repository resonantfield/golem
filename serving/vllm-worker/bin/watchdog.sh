#!/usr/bin/env bash
# watchdog.sh: liveness check for golem-vllm-worker.service, run by its timer.
#
# systemd's Restart=on-failure only fires when vLLM exits. A wedged engine is the other
# failure mode: the process stays up but stops making progress. One strike is recorded
# per check when:
#   - the instance never became READY within WATCHDOG_STARTUP_GRACE_S, or
#   - /health or /metrics does not answer within WATCHDOG_HTTP_TIMEOUT_S, or
#   - requests are running or waiting, yet neither the prompt nor the generation token
#     counter moved since the previous check (stalled engine), or
#   - the server is idle and a 1-token completion does not finish in WATCHDOG_PROBE_TIMEOUT_S.
# Busy and advancing is healthy without probing, so benchmarks and long research runs
# never trip it. WATCHDOG_STRIKES consecutive strikes restart the service.
#
# The watchdog only acts on an *active* service: a manual stop, a `vllm-env.sh try`
# session, or a unit that hit its start limit are all left alone.
set -Eeuo pipefail
LOG_TAG=watchdog
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

need curl systemctl awk
load_env
[[ ${WATCHDOG_ENABLED:-1} == 1 ]] || exit 0

strikes_max=${WATCHDOG_STRIKES:-3}
grace=${WATCHDOG_STARTUP_GRACE_S:-900}
http_t=${WATCHDOG_HTTP_TIMEOUT_S:-10}
probe_t=${WATCHDOG_PROBE_TIMEOUT_S:-60}
base=http://127.0.0.1:$PORT
state=$STATE_DIR/watchdog.state
marker=$STATE_DIR/prod.ready
mkdir -p -- "$STATE_DIR"

if [[ $(systemctl --user is-active "$SERVICE_NAME" 2>/dev/null || true) != active ]]; then
  rm -f -- "$state"
  exit 0
fi

strikes=0 prev_prompt=NA prev_gen=NA
if [[ -r $state ]]; then read -r strikes prev_prompt prev_gen <"$state" || true; fi
prompt=NA gen=NA reason="" metrics=""

# metric_sum NAME: sum of a metric across label sets, integer, or NA if absent.
metric_sum() {
  awk -v m="$1" '
    $1 == m || index($1, m "{") == 1 { s += $NF; f = 1 }
    END { if (f) printf "%.0f\n", s; else print "NA" }' <<<"$metrics"
}

main_pid=$(systemctl --user show -p MainPID --value "$SERVICE_NAME")
if [[ ! -r $marker || $(cut -d' ' -f1 <"$marker") != "$main_pid" ]]; then
  entered=$(systemctl --user show -p ActiveEnterTimestamp --value "$SERVICE_NAME")
  age=$(($(date +%s) - $(date -d "$entered" +%s)))
  if ((age < grace)); then exit 0; fi # still loading
  reason="not READY ${age}s after start (grace ${grace}s)"
elif ! metrics=$(curl -fsS -m "$http_t" "$base/metrics"); then
  reason="/metrics did not answer within ${http_t}s"
elif ! curl -fsS -m "$http_t" -o /dev/null "$base/health"; then
  reason="/health failed"
else
  running=$(metric_sum vllm:num_requests_running)
  waiting=$(metric_sum vllm:num_requests_waiting)
  prompt=$(metric_sum vllm:prompt_tokens_total)
  gen=$(metric_sum vllm:generation_tokens_total)
  if [[ $running == NA || $waiting == NA || $prompt == NA || $gen == NA ]]; then
    log "WARNING: expected vLLM metrics missing (renamed in this vLLM version?); probing instead"
    running=0 waiting=0
  fi
  if ((running + waiting > 0)); then
    if [[ $prev_gen != NA && $gen == "$prev_gen" && $prompt == "$prev_prompt" ]]; then
      reason="stalled: running=$running waiting=$waiting, no token progress since last check"
    fi
  else
    body=$(printf '{"model":"%s","prompt":"ping","max_tokens":1,"temperature":0}' "$SERVED_MODEL_NAME")
    if ! curl -fsS -m "$probe_t" -o /dev/null -H 'Content-Type: application/json' \
      -d "$body" "$base/v1/completions"; then
      reason="idle probe (1-token completion) failed within ${probe_t}s"
    fi
  fi
fi

if [[ -z $reason ]]; then
  if ((strikes > 0)); then log "recovered after $strikes strike(s)"; fi
  strikes=0
else
  strikes=$((strikes + 1))
  log "strike $strikes/$strikes_max: $reason"
fi

if ((strikes >= strikes_max)); then
  evdir=$LOG_DIR/watchdog/$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p -- "$evdir"
  printf '%s\n' "$reason" >"$evdir/reason.txt"
  if [[ -n $metrics ]]; then printf '%s\n' "$metrics" >"$evdir/metrics.prom"; fi
  nvidia-smi >"$evdir/nvidia-smi.txt" 2>&1 || true
  systemctl --user status --no-pager "$SERVICE_NAME" >"$evdir/status.txt" 2>&1 || true
  log "restarting $SERVICE_NAME after $strikes strikes (evidence: $evdir)"
  notify "golem-vllm watchdog restarted the worker: $reason"
  systemctl --user restart --no-block "$SERVICE_NAME"
  strikes=0 prompt=NA gen=NA
fi

printf '%s %s %s\n' "$strikes" "$prompt" "$gen" >"$state"
