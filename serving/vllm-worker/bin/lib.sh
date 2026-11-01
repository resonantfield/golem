# shellcheck shell=bash
# lib.sh: shared helpers for the golem-vllm scripts. Source this file; do not execute it.
#
# Conventions: all timestamps UTC, all log lines to stderr, fatal errors via die().
# Globals defined here are consumed by the scripts that source this file.
# shellcheck disable=SC2034

GOLEM_VLLM_ROOT="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)"
GOLEM_VLLM_ENV="${GOLEM_VLLM_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/golem-vllm/worker.env}"
SERVICE_NAME="golem-vllm-worker.service"
TRY_UNIT="golem-vllm-try.service"
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp/golem-vllm-$UID}/golem-vllm"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { printf '%s [%s] %s\n' "$(ts)" "${LOG_TAG:-golem-vllm}" "$*" >&2; }
die() {
  log "ERROR: $*"
  exit 1
}

# need CMD...: fail early with a clear message if a dependency is missing.
need() {
  local c
  for c in "$@"; do
    command -v "$c" >/dev/null 2>&1 || die "missing required command: $c"
  done
}

# load_env: read KEY=VALUE lines from GOLEM_VLLM_ENV (no shell evaluation). Variables already present
# in the environment win, which is how `vllm-env.sh try` overrides PORT, VENV, etc.
load_env() {
  local file=$GOLEM_VLLM_ENV line key val n=0
  local kv_re='^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$'
  local skip_re='^[[:space:]]*(#.*)?$'
  local sq_re="^'(.*)'$" dq_re='^"(.*)"$'
  [[ -r $file ]] || die "env file not readable: $file (run bin/install-units.sh first)"
  while IFS= read -r line || [[ -n $line ]]; do
    n=$((n + 1))
    [[ $line =~ $skip_re ]] && continue
    [[ $line =~ $kv_re ]] || die "$file:$n: expected KEY=VALUE"
    key=${BASH_REMATCH[1]}
    val=${BASH_REMATCH[2]}
    if [[ $val =~ $sq_re || $val =~ $dq_re ]]; then
      val=${BASH_REMATCH[1]}
    fi
    if [[ ! -v $key ]]; then
      export "$key=$val"
    fi
  done <"$file"
  local req
  for req in VLLM_HOME MODEL_DIR SERVED_MODEL_NAME GPU_UUID HOST PORT VLLM_CONFIG LOG_DIR; do
    [[ -n ${!req:-} ]] || die "$file: $req is not set"
  done
}

# resolve_venv: set VENV (resolved), VPY and VLLM_BIN. VENV defaults to $VLLM_HOME/current.
resolve_venv() {
  VENV=${VENV:-$VLLM_HOME/current}
  [[ -e $VENV ]] || die "venv not found: $VENV (vllm-env.sh install <ver> && vllm-env.sh promote <ver>)"
  VENV=$(readlink -f -- "$VENV")
  [[ ! -e $VENV/.golem-incomplete ]] || die "venv install did not finish: $VENV"
  VPY=$VENV/bin/python
  VLLM_BIN=$VENV/bin/vllm
  [[ -x $VPY && -x $VLLM_BIN ]] || die "not a vLLM venv: $VENV"
}

# gpu_query: one line per GPU, fields: index|uuid|name|display_active|memory.used|memory.total
gpu_query() {
  nvidia-smi --query-gpu=index,uuid,name,display_active,memory.used,memory.total \
    --format=csv,noheader,nounits | sed 's/, /|/g'
}

gpu_row_for_uuid() { gpu_query | awk -F'|' -v u="$1" '$2 == u'; }

gpu_used_mib() { gpu_row_for_uuid "$1" | cut -d'|' -f5; }

# gpu_compute_pids UUID: PIDs holding a CUDA context on that GPU.
gpu_compute_pids() {
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits 2>/dev/null |
    sed 's/, /|/g' | awk -F'|' -v u="$1" '$1 == u {print $2}'
}

# Display servers on Wayland (kwin_wayland, Xwayland, gnome-shell) open every GPU and hold
# a tiny context on the non-display one too. They are not ours and never block a launch.
GPU_IGNORE_PROCS_DEFAULT="kwin_wayland Xwayland Xorg gnome-shell plasmashell sddm-greeter"

# pid_comm PID: process name, or empty if not visible.
pid_comm() { cat "/proc/$1/comm" 2>/dev/null || true; }

# gpu_blocking_pids UUID: compute PIDs on that GPU, minus GPU_IGNORE_PROCS.
gpu_blocking_pids() {
  local p comm ignore=" ${GPU_IGNORE_PROCS:-$GPU_IGNORE_PROCS_DEFAULT} "
  for p in $(gpu_compute_pids "$1"); do
    comm=$(pid_comm "$p")
    if [[ -n $comm && $ignore == *" $comm "* ]]; then continue; fi
    printf '%s\n' "$p"
  done
}

# describe_pids PID...: "pid(comm)" list for log lines.
describe_pids() {
  local p out=""
  for p in "$@"; do out+="$p($(pid_comm "$p")) "; done
  printf '%s' "${out% }"
}

# preflight_gpu: the GPU identified by GPU_UUID must exist, must not drive a display, and
# must be free of other compute processes (GPU_IGNORE_PROCS excepted) and nearly empty;
# waits up to GPU_FREE_WAIT_S for a previous instance to release it.
# Exports CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<index>. The UUID is the
# identity; the index is derived on every start because nvidia-smi indices are PCI bus
# order, which CUDA only matches when CUDA_DEVICE_ORDER=PCI_BUS_ID.
preflight_gpu() {
  local row idx name disp used total waited=0 pids ignored
  row=$(gpu_row_for_uuid "$GPU_UUID")
  [[ -n $row ]] || die "GPU $GPU_UUID not found; nvidia-smi sees: $(gpu_query | cut -d'|' -f1-3 | tr '\n' ' ')"
  IFS='|' read -r idx _ name disp used total <<<"$row"
  [[ $disp == Disabled ]] || die "GPU $idx ($GPU_UUID) has display_active=$disp; refusing to serve on a display GPU"
  # shellcheck disable=SC2046
  ignored=$(describe_pids $(gpu_compute_pids "$GPU_UUID"))
  if [[ -n $ignored ]]; then log "compute processes already on GPU $idx: $ignored (GPU_IGNORE_PROCS never block)"; fi
  while :; do
    pids=$(gpu_blocking_pids "$GPU_UUID" | tr '\n' ' ')
    used=$(gpu_used_mib "$GPU_UUID")
    if [[ -z ${pids// /} ]] && ((used < ${GPU_FREE_MIB:-1024})); then
      break
    fi
    # shellcheck disable=SC2086
    ((waited < ${GPU_FREE_WAIT_S:-90})) ||
      die "GPU $idx still busy after ${waited}s: used=${used}MiB (limit ${GPU_FREE_MIB:-1024}) blocking=[$(describe_pids $pids)]"
    # shellcheck disable=SC2086
    log "waiting for GPU $idx to be released: used=${used}MiB blocking=[$(describe_pids $pids)]"
    sleep 5
    waited=$((waited + 5))
  done
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES=$idx
  GPU_INDEX=$idx
  GPU_NAME=$name
  GPU_MEM_TOTAL_MIB=$total
}

# driver_cuda_version / driver_kmd_version: informational only. Drivers >= ~615 renamed
# "CUDA Version" to "CUDA UMD Version" and "Driver Version" to "KMD Version" and mark the
# old fields deprecated, so try the new names first, then the legacy numeric fields.
_smi_field() { # _smi_field LABEL...: first numeric value of LABEL in `nvidia-smi --version`
  local out label v
  out=$(nvidia-smi --version 2>/dev/null || true)
  for label in "$@"; do
    v=$(sed -n "s/^${label} *: *\([0-9][0-9.]*\).*/\1/Ip" <<<"$out" | head -n1)
    if [[ -n $v ]]; then
      printf '%s' "$v"
      return 0
    fi
  done
  return 1
}
driver_cuda_version() {
  _smi_field 'CUDA UMD version' 'CUDA version' ||
    nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9.]*\).*/\2/p' | head -n1 |
    grep . || echo unknown
}
driver_kmd_version() {
  _smi_field 'KMD version' 'DRIVER version' || echo unknown
}

mem_available_kb() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }

# instance_log_dir INSTANCE: prod logs live in LOG_DIR, others in LOG_DIR/<instance>.
instance_log_dir() {
  if [[ $1 == prod ]]; then printf '%s' "$LOG_DIR"; else printf '%s/%s' "$LOG_DIR" "$1"; fi
}

# prune_logs DIR KEEP: keep the newest KEEP launch logs (0 means keep everything).
prune_logs() {
  local dir=$1 keep=$2 f
  ((keep > 0)) || return 0
  find "$dir" -maxdepth 1 -type f -name '*_vllm-*.log' -printf '%f\n' | sort -r |
    tail -n +"$((keep + 1))" | while IFS= read -r f; do rm -f -- "${dir:?}/$f"; done
}

# notify MESSAGE: optional hook. NOTIFY_CMD is a path to an executable, never evaluated.
notify() {
  [[ -n ${NOTIFY_CMD:-} ]] || return 0
  if [[ -x $NOTIFY_CMD ]]; then
    "$NOTIFY_CMD" "$1" || log "WARNING: NOTIFY_CMD failed"
  else
    log "WARNING: NOTIFY_CMD is not executable: $NOTIFY_CMD"
  fi
}
