#!/usr/bin/env bash
# post-stop.sh: ExecStopPost for the worker; also called by `vllm-env.sh try` cleanup.
#
# Records why the instance stopped and whether VRAM on the dedicated GPU was released.
# Always exits 0: a failing ExecStopPost would only obscure the real exit reason.
set -uo pipefail
LOG_TAG=post-stop
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

load_env
INSTANCE=${INSTANCE:-prod}
logfile=$(instance_log_dir "$INSTANCE")/latest.log

out() {
  local msg
  msg="$(ts) [post-stop] $*"
  printf '%s\n' "$msg" >&2
  if [[ -e $logfile ]]; then printf '%s\n' "$msg" >>"$logfile"; fi
}

rm -f -- "$STATE_DIR/$INSTANCE.ready"
out "instance=$INSTANCE service_result=${SERVICE_RESULT:-n/a} exit_code=${EXIT_CODE:-n/a} exit_status=${EXIT_STATUS:-n/a}"

abnormal=0
case ${SERVICE_RESULT:-success} in
  success) ;;
  *) abnormal=1 ;;
esac

pids=""
for ((waited = 0; waited <= ${POST_STOP_WAIT_S:-30}; waited += 3)); do
  pids=$(gpu_blocking_pids "$GPU_UUID" | tr '\n' ' ')
  if [[ -z ${pids// /} ]]; then
    out "GPU released after ${waited}s: used_mib=$(gpu_used_mib "$GPU_UUID")"
    if ((abnormal)); then notify "golem-vllm $INSTANCE stopped abnormally (${SERVICE_RESULT:-?})"; fi
    exit 0
  fi
  sleep 3
done

out "WARNING: GPU $GPU_UUID still has compute processes after stop: [${pids% }]"
stuck=0
for p in $pids; do
  line=$(ps -o pid=,stat=,etimes=,cmd= -p "$p" 2>/dev/null || echo "$p (not visible to this user)")
  out "    $line"
  if [[ $(ps -o stat= -p "$p" 2>/dev/null) == D* ]]; then stuck=1; fi
done
if ((stuck)); then
  out "A process in state D is stuck in the NVIDIA driver; only a reboot reclaims that VRAM."
else
  out "Not stuck in the driver; if a leftover vLLM process, kill it (kill -9 PID) to free the GPU."
fi
notify "golem-vllm $INSTANCE stopped but GPU $GPU_UUID still has compute processes"
exit 0
