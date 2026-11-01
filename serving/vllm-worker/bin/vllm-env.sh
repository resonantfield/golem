#!/usr/bin/env bash
# vllm-env.sh: side-by-side vLLM versions for the Golem worker.
#
# Layout under $VLLM_HOME:
#   venvs/vllm-<ver>/    one venv per version, never modified after install
#   current -> venvs/... what golem-vllm-worker.service runs
#   previous -> venvs/.. one-step rollback target
#   locks/vllm-<ver>.txt hash-locked requirements used for the install
#   evidence/vllm-<ver>/<utc>_<variant>/  smoke + bench results from `try`
#
# Upgrade flow: latest -> install <ver> -> try <ver> [--bench] -> promote <ver> (-> rollback)
set -Eeuo pipefail
LOG_TAG=vllm-env
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

usage() {
  cat <<'EOF'
usage: vllm-env.sh <command> [args]

  latest                       newest vLLM on PyPI vs current and installed versions
  list                         installed versions, current/previous markers, evidence
  status                       links, service state, running version, GPU
  install <ver>                create venvs/vllm-<ver> from a hash-locked lock file, then
                               apply local patches (patches/vllm/*.py)
  patch <ver>                  (re)apply local patches to an installed venv; idempotent
  try <ver> [options]          stop prod, boot <ver> on TRY_PORT, smoke test, optional bench,
                               then restore prod. Options:
      --variant NAME           evidence/log tag (default: base)
      --extra-args "ARGS"      extra vllm serve args, e.g. "--kv-cache-dtype fp8"
      --mtp | --no-mtp         force MTP speculative decoding on/off
      --bench quick|full       run bench-worker.sh after a passing smoke test
      --bench-shapes "A B"     override shapes (loop writeup ceiling short)
      --bench-concurrency "N.." override concurrency levels
      --bench-observe          also record GPU (nvidia-smi dmon) and per-thread CPU per level
      --keep-running           leave the try instance up (prod stays stopped)
  promote <ver> [--force]      make <ver> current (needs passing smoke evidence)
  rollback                     swap current and previous
  prune [--keep N] [-y]        delete venvs other than current, previous and N newest (default 1)
EOF
}

load_env
VENVS=$VLLM_HOME/venvs
LOCKS=$VLLM_HOME/locks
EVID=$VLLM_HOME/evidence
CURRENT=$VLLM_HOME/current
PREVIOUS=$VLLM_HOME/previous
PYTHON_VERSION=${VLLM_PYTHON_VERSION:-3.12}
TRY_PORT=${TRY_PORT:-8010}

valid_ver() {
  [[ $1 =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?((a|b|rc)[0-9]+)?(\.post[0-9]+)?$ ]] || die "not a vLLM release version: $1"
}
venv_dir() { printf '%s/vllm-%s' "$VENVS" "$1"; }
# require_installed VER: die with the specific reason if VER cannot be used.
require_installed() {
  local d reason
  d=$(venv_dir "$1")
  [[ -d $d ]] || die "vllm $1 is not installed (vllm-env.sh install $1)"
  if [[ -e $d/.golem-incomplete ]]; then
    reason=$(cat -- "$d/.golem-incomplete" 2>/dev/null)
    die "vllm $1 install did not finish (stopped at: ${reason:-unknown step}); rerun: vllm-env.sh install $1"
  fi
  [[ -x $d/bin/vllm ]] || die "$d has no bin/vllm; rerun: vllm-env.sh install $1"
}
link_ver() {
  local t
  t=$(readlink -- "$1" 2>/dev/null) || return 1
  printf '%s' "${t##*/vllm-}"
}
swap_link() {
  local link=$1 target=$2 tmp="$1.tmp.$$"
  ln -sfn -- "$target" "$tmp"
  mv -Tf -- "$tmp" "$link"
}
restart_if_active() {
  if systemctl --user is-active --quiet "$SERVICE_NAME"; then
    log "restarting $SERVICE_NAME"
    systemctl --user restart "$SERVICE_NAME"
  else
    log "$SERVICE_NAME is not running; start it with: systemctl --user start $SERVICE_NAME"
  fi
}

# apply_patches VENV: run every patches/vllm/*.py against the venv's site-packages.
# Exit 0 applied or already applied, 3 obsolete (upstream fixed it), anything else fails.
# Writes VENV/.golem-patches ("<name> applied|obsolete" per line) for evidence.
PATCH_DIR=$GOLEM_VLLM_ROOT/patches/vllm
apply_patches() {
  local venv=$1 site p name rc status=""
  site=$("$venv/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  shopt -s nullglob
  for p in "$PATCH_DIR"/*.py; do
    name=$(basename -- "${p%.py}")
    rc=0
    "$venv/bin/python" -I "$p" --site-packages "$site" --apply || rc=$?
    case $rc in
      0) status+="$name applied"$'\n' ;;
      3)
        status+="$name obsolete"$'\n'
        log "NOTE: $name is fixed upstream in this vLLM; delete $p once no installed version needs it"
        ;;
      *) die "patch $name cannot be applied to $venv (rc=$rc); review it against this vLLM release" ;;
    esac
  done
  printf '%s' "$status" >"$venv/.golem-patches"
}

# newest_passing_smoke VER: path of the newest evidence dir whose smoke.json passed.
newest_passing_smoke() {
  python3 -I - "$EVID/vllm-$1" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
hits = []
for f in sorted(root.glob("*/smoke.json")):
    try:
        if json.loads(f.read_text()).get("passed") is True:
            hits.append(f.parent)
    except (OSError, ValueError):
        continue
if not hits:
    sys.exit(1)
print(hits[-1])
PY
}

# try_failure_report EPOCH: show the root cause of an early exit. vLLM's API server only
# re-raises "Engine core initialization failed"; the real exception is the *first*
# traceback in the launch log (from the EngineCore process), plus any ERROR lines.
try_failure_report() {
  local logf
  logf=$(readlink -f -- "$(instance_log_dir try)/latest.log" 2>/dev/null || true)
  if [[ -n $logf && -r $logf ]]; then
    log "ERROR lines from $logf:"
    grep -E ' ERROR | ERROR\]|^ERROR' -- "$logf" | head -n 20 >&2 || true
    log "root-cause traceback (first in the log, last 30 lines):"
    awk '/Traceback \(most recent call last\)/ {n++} n == 1' "$logf" | tail -n 30 >&2 || true
  else
    log "no launch log; last journal lines:"
    journalctl --user -u "$TRY_UNIT" --since "@$1" -n 30 --no-pager -o cat >&2 || true
  fi
  log "unit exit status (an OOM kill shows as signal 9/KILL):"
  journalctl --user -u "$TRY_UNIT" --since "@$1" --no-pager -o cat 2>/dev/null |
    grep -E "Main process exited|Failed with result|oom" | tail -n 3 >&2 || true
}

cmd_latest() {
  need python3
  python3 -I - "$(link_ver "$CURRENT" || true)" "$VENVS" <<'PY'
import json, sys, urllib.request
from pathlib import Path
with urllib.request.urlopen("https://pypi.org/pypi/vllm/json", timeout=20) as resp:
    data = json.load(resp)
latest = data["info"]["version"]
files = data["releases"].get(latest, [])
uploaded = min((f["upload_time_iso_8601"] for f in files), default="?")
yanked = any(f.get("yanked") for f in files)
current = sys.argv[1] or "none"
installed = sorted(p.name.removeprefix("vllm-") for p in Path(sys.argv[2]).glob("vllm-*"))
print(f"latest on PyPI: {latest}  (uploaded {uploaded}{', YANKED' if yanked else ''})")
print(f"current:        {current}")
print(f"installed:      {', '.join(installed) or 'none'}")
if latest != current and latest not in installed:
    print(f"next: vllm-env.sh install {latest} && vllm-env.sh try {latest} --bench quick")
PY
}

cmd_list() {
  local cur prev d v marks ev
  cur=$(link_ver "$CURRENT" || true)
  prev=$(link_ver "$PREVIOUS" || true)
  shopt -s nullglob
  for d in "$VENVS"/vllm-*/; do
    d=${d%/}
    v=${d##*/vllm-}
    marks=""
    [[ $v == "$cur" ]] && marks+=" [current]"
    [[ $v == "$prev" ]] && marks+=" [previous]"
    [[ -e $d/.golem-incomplete ]] && marks+=" [INCOMPLETE]"
    ev=$(newest_passing_smoke "$v" 2>/dev/null || echo "no passing smoke")
    printf '%-14s%s\n    evidence: %s\n    patches:  %s\n' "$v" "$marks" "$ev" \
      "$(tr '\n' ' ' 2>/dev/null <"$d/.golem-patches" || echo none)"
  done
}

cmd_status() {
  local running
  printf 'current:  %s\nprevious: %s\n' "$(link_ver "$CURRENT" || echo none)" "$(link_ver "$PREVIOUS" || echo none)"
  printf 'service:  %s (%s)\n' "$(systemctl --user is-active "$SERVICE_NAME" 2>/dev/null || true)" \
    "$(systemctl --user is-enabled "$SERVICE_NAME" 2>/dev/null || true)"
  printf 'try unit: %s\n' "$(systemctl --user is-active "$TRY_UNIT" 2>/dev/null || true)"
  printf 'watchdog: %s\n' "$(systemctl --user is-active golem-vllm-watchdog.timer 2>/dev/null || true)"
  running=$(curl -fsS -m 5 "http://127.0.0.1:$PORT/version" 2>/dev/null || echo "not answering on :$PORT")
  printf 'running:  %s\n' "$running"
  printf 'gpu:      %s\n' "$(gpu_row_for_uuid "$GPU_UUID" | tr '|' ' ')"
}

cmd_install() {
  local ver=${1:-} dest lock in versions vv tv tc drv reason
  [[ -n $ver ]] || die "usage: vllm-env.sh install <ver>"
  valid_ver "$ver"
  need uv nvidia-smi
  dest=$(venv_dir "$ver")
  if [[ -e $dest/.golem-incomplete ]]; then
    reason=$(cat -- "$dest/.golem-incomplete" 2>/dev/null || true)
    log "removing unfinished install from a previous attempt (stopped at: ${reason:-unknown step})"
    rm -rf -- "$dest"
  fi
  [[ ! -e $dest ]] || die "already installed: $dest (vllm-env.sh prune, or rm -rf it, to reinstall)"
  mkdir -p -- "$VENVS" "$LOCKS"
  in=$LOCKS/vllm-$ver.in
  lock=$LOCKS/vllm-$ver.txt

  # The marker holds the current step, so a failure says where it stopped. uv's cache
  # makes a rerun after a failure cheap (no re-download).
  step() {
    printf '%s\n' "$1" >"$dest/.golem-incomplete"
    log "$1"
  }
  log "creating $dest (Python $PYTHON_VERSION)"
  uv venv --python "$PYTHON_VERSION" "$dest"
  step "creating venv"

  # The bench extra pulls the client deps for `vllm bench serve`; uv only warns if a
  # release has no such extra. Hashes are generated from PyPI and enforced on install.
  printf 'vllm[bench]==%s\n' "$ver" >"$in"
  step "resolving and hash-locking -> $lock"
  uv pip compile --python "$dest/bin/python" --generate-hashes --quiet --output-file "$lock" "$in"
  step "installing from lock (hashes required)"
  uv pip sync --python "$dest/bin/python" --require-hashes "$lock"

  # `import vllm` logs INFO lines to stdout, so tag the line we want and filter for it.
  step "import check"
  versions=$("$dest/bin/python" -I -c \
    'import vllm, torch; print("GOLEM_VERSIONS", vllm.__version__, torch.__version__, torch.version.cuda)' \
    2>"$dest/.golem-import.log" | sed -n 's/^GOLEM_VERSIONS //p') || true
  read -r vv tv tc <<<"$versions"
  [[ -n ${vv:-} ]] || die "importing vllm/torch failed; see $dest/.golem-import.log"
  [[ $vv == "$ver" ]] || die "installed vllm reports $vv, expected $ver"
  # The authoritative check: torch must initialize CUDA on the dedicated GPU. Version
  # strings from nvidia-smi are recorded for evidence only (their labels change by driver).
  step "applying local patches"
  apply_patches "$dest"

  step "CUDA init check on the worker GPU"
  local idx dev
  idx=$(gpu_row_for_uuid "$GPU_UUID" | cut -d'|' -f1)
  [[ -n $idx ]] || die "GPU $GPU_UUID from worker.env not found by nvidia-smi"
  dev=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$idx "$dest/bin/python" -I -c \
    'import torch; torch.cuda.init(); print("GOLEM_CUDA", torch.cuda.get_device_name(0))' \
    2>>"$dest/.golem-import.log" | sed -n 's/^GOLEM_CUDA //p') || true
  drv=$(driver_cuda_version)
  [[ -n $dev ]] || die "torch $tv (CUDA $tc) cannot initialize CUDA on GPU $idx (driver CUDA $drv); see $dest/.golem-import.log"
  log "CUDA OK on GPU $idx ($dev): torch CUDA $tc, driver CUDA $drv, KMD $(driver_kmd_version)"
  step "vllm --version"
  "$dest/bin/vllm" --version >/dev/null 2>&1 || die "vllm --version failed in $dest"

  "$dest/bin/python" -I - "$dest/.golem-meta.json" "$ver" "$tv" "$tc" "$drv" "$(driver_kmd_version)" "$dev" "$lock" <<'PY'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
out, ver, torch_v, torch_cuda, driver_cuda, kmd, device, lock = sys.argv[1:9]
Path(out).write_text(json.dumps({
    "vllm": ver, "torch": torch_v, "torch_cuda": torch_cuda,
    "driver_cuda_umd": driver_cuda, "driver_kmd": kmd, "cuda_init_device": device,
    "python": sys.version.split()[0],
    "lock": lock, "lock_sha256": hashlib.sha256(Path(lock).read_bytes()).hexdigest(),
    "installed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}, indent=2) + "\n")
PY
  rm -f -- "$dest/.golem-incomplete"
  log "installed vllm $ver (torch $tv, CUDA $tc, driver CUDA $drv)"
  log "next: vllm-env.sh try $ver --bench quick"
}

cmd_patch() {
  local ver=${1:-}
  [[ -n $ver ]] || die "usage: vllm-env.sh patch <ver>"
  valid_ver "$ver"
  require_installed "$ver"
  apply_patches "$(venv_dir "$ver")"
  log "patches for $ver: $(tr '\n' ' ' <"$(venv_dir "$ver")/.golem-patches")"
  if systemctl --user is-active --quiet "$SERVICE_NAME" && [[ $(link_ver "$CURRENT" || true) == "$ver" ]]; then
    log "$ver is running; restart to load the patched code: systemctl --user restart $SERVICE_NAME"
  fi
}

cmd_try() {
  local ver=${1:-}
  [[ -n $ver ]] || die "usage: vllm-env.sh try <ver> [options]"
  shift
  valid_ver "$ver"
  require_installed "$ver"
  need systemd-run curl python3

  # Globals, not locals: try_cleanup runs from the EXIT trap after this function returns.
  TRY_KEEP_RUNNING=0 TRY_PROD_WAS_ACTIVE=0 TRY_EVID=""
  local variant=base extra="" mtp="" bench="" bench_shapes="" bench_conc="" bench_observe=0
  while (($#)); do
    case $1 in
      --variant) variant=${2:?}; shift 2 ;;
      --extra-args) extra=${2?}; shift 2 ;;
      --mtp) mtp=1; shift ;;
      --no-mtp) mtp=0; shift ;;
      --bench) bench=${2:?}; shift 2 ;;
      --bench-shapes) bench_shapes=${2:?}; shift 2 ;;
      --bench-concurrency) bench_conc=${2:?}; shift 2 ;;
      --bench-observe) bench_observe=1; shift ;;
      --keep-running) TRY_KEEP_RUNNING=1; shift ;;
      *) die "unknown try option: $1" ;;
    esac
  done
  [[ $variant =~ ^[A-Za-z0-9._-]+$ ]] || die "bad --variant: $variant"
  [[ -z $bench || $bench == quick || $bench == full ]] || die "--bench must be quick or full"
  ! systemctl --user is-active --quiet "$TRY_UNIT" || die "a try instance is already running ($TRY_UNIT)"

  local venv evid smoke_rc=0 bench_rc=0
  venv=$(venv_dir "$ver")
  evid=$EVID/vllm-$ver/$(date -u +%Y%m%dT%H%M%SZ)_$variant
  TRY_EVID=$evid
  mkdir -p -- "$evid"

  try_cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if ((TRY_KEEP_RUNNING == 0)); then
      if systemctl --user is-active --quiet "$TRY_UNIT"; then
        log "stopping try instance"
        systemctl --user stop "$TRY_UNIT" || true
      fi
      INSTANCE=try "$GOLEM_VLLM_ROOT/bin/post-stop.sh" || true
      cp -L -- "$(instance_log_dir try)/latest.log" "$TRY_EVID/server.log" 2>/dev/null || true
      if ((TRY_PROD_WAS_ACTIVE)); then
        log "restarting production service"
        systemctl --user start "$SERVICE_NAME" || log "WARNING: could not restart $SERVICE_NAME"
      fi
    else
      log "try instance left running on :$TRY_PORT; stop with: systemctl --user stop $TRY_UNIT"
    fi
    exit "$rc"
  }
  trap try_cleanup EXIT INT TERM

  if systemctl --user is-active --quiet "$SERVICE_NAME"; then
    TRY_PROD_WAS_ACTIVE=1
    log "stopping production service for the try run"
    systemctl --user stop "$SERVICE_NAME"
  fi

  local -a envs=(
    --setenv=GOLEM_VLLM_ENV="$GOLEM_VLLM_ENV"
    --setenv=VENV="$venv"
    --setenv=INSTANCE=try
    --setenv=PORT="$TRY_PORT"
    --setenv=VARIANT="$variant"
  )
  if [[ -n $mtp ]]; then envs+=(--setenv=MTP="$mtp"); fi
  if [[ -n $extra ]]; then envs+=(--setenv=VLLM_EXTRA_ARGS="$extra"); fi
  systemctl --user reset-failed "$TRY_UNIT" 2>/dev/null || true

  local try_started
  try_started=$(date +%s)
  log "starting vllm $ver as $TRY_UNIT on :$TRY_PORT (variant=$variant mtp=${mtp:-env} extra=${extra:-none})"
  systemd-run --user --quiet --collect --unit="${TRY_UNIT%.service}" \
    --property=KillMode=control-group --property=TimeoutStopSec=45 --property=SendSIGKILL=yes \
    "${envs[@]}" -- "$GOLEM_VLLM_ROOT/bin/launch-worker.sh"

  local timeout=${TRY_READY_TIMEOUT_S:-1200} deadline
  deadline=$((SECONDS + timeout))
  log "waiting for READY (up to ${timeout}s); follow with: tail -F $(instance_log_dir try)/latest.log"
  until curl -fs -m 5 -o /dev/null "http://127.0.0.1:$TRY_PORT/health"; do
    if ! systemctl --user is-active --quiet "$TRY_UNIT"; then
      log "try instance exited before READY"
      try_failure_report "$try_started"
      die "try instance exited before READY; full log: $(instance_log_dir try)/latest.log"
    fi
    ((SECONDS < deadline)) || die "try instance not READY after ${timeout}s"
    sleep 5
  done
  log "READY; running smoke test"

  "$venv/bin/python" -I "$GOLEM_VLLM_ROOT/tools/smoke.py" \
    --base-url "http://127.0.0.1:$TRY_PORT" --model "$SERVED_MODEL_NAME" \
    --expect-max-model-len "${EXPECT_MAX_MODEL_LEN:-32768}" \
    --server-log "$(instance_log_dir try)/latest.log" --out-dir "$evid" || smoke_rc=$?

  if [[ -n $bench ]]; then
    if ((smoke_rc == 0)); then
      local -a bargs=(--venv "$venv" --profile "$bench" --out "$evid/bench")
      if [[ -n $bench_shapes ]]; then bargs+=(--shapes "$bench_shapes"); fi
      if [[ -n $bench_conc ]]; then bargs+=(--concurrency "$bench_conc"); fi
      if ((bench_observe)); then bargs+=(--observe); fi
      PORT=$TRY_PORT "$GOLEM_VLLM_ROOT/bin/bench-worker.sh" "${bargs[@]}" || bench_rc=$?
      if ((bench_rc != 0)) && ! systemctl --user is-active --quiet "$TRY_UNIT"; then
        log "the try instance exited during the benchmark"
        try_failure_report "$try_started"
      fi
    else
      log "smoke test failed; skipping benchmark"
    fi
  fi

  python3 -I - "$evid/meta.json" "$ver" "$variant" "${mtp:-env}" "$extra" "$smoke_rc" "$bench" "$bench_rc" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
out, ver, variant, mtp, extra, smoke_rc, bench, bench_rc = sys.argv[1:9]
Path(out).write_text(json.dumps({
    "vllm": ver, "variant": variant, "mtp": mtp, "extra_args": extra,
    "smoke_rc": int(smoke_rc), "bench_profile": bench or None,
    "bench_rc": int(bench_rc) if bench else None,
    "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}, indent=2) + "\n")
PY
  log "evidence: $evid"
  ((smoke_rc == 0)) || die "smoke test failed (see $evid/smoke.json)"
  ((bench_rc == 0)) || die "benchmark failed (see $evid/bench)"
  log "try passed; promote with: vllm-env.sh promote $ver"
}

cmd_promote() {
  local ver=${1:-} force=0 ev cur
  [[ -n $ver ]] || die "usage: vllm-env.sh promote <ver> [--force]"
  if [[ ${2:-} == --force ]]; then force=1; fi
  valid_ver "$ver"
  require_installed "$ver"
  if ! ev=$(newest_passing_smoke "$ver"); then
    ((force)) || die "no passing smoke evidence for $ver; run: vllm-env.sh try $ver (or pass --force)"
    ev="forced"
  fi
  cur=$(readlink -- "$CURRENT" 2>/dev/null || true)
  [[ $cur != "venvs/vllm-$ver" ]] || die "$ver is already current"
  if [[ -n $cur ]]; then swap_link "$PREVIOUS" "$cur"; fi
  swap_link "$CURRENT" "venvs/vllm-$ver"
  mkdir -p -- "$EVID"
  printf '%s promote %s previous=%s evidence=%s\n' "$(ts)" "$ver" "${cur##*/vllm-}" "$ev" >>"$EVID/promotions.log"
  log "current -> $ver (previous -> ${cur##*/vllm-})"
  restart_if_active
}

cmd_rollback() {
  local cur prev
  cur=$(readlink -- "$CURRENT" 2>/dev/null) || die "no current link"
  prev=$(readlink -- "$PREVIOUS" 2>/dev/null) || die "no previous link to roll back to"
  [[ -x $VLLM_HOME/$prev/bin/vllm ]] || die "previous venv is missing: $VLLM_HOME/$prev"
  swap_link "$CURRENT" "$prev"
  swap_link "$PREVIOUS" "$cur"
  mkdir -p -- "$EVID"
  printf '%s rollback current=%s previous=%s\n' "$(ts)" "${prev##*/vllm-}" "${cur##*/vllm-}" >>"$EVID/promotions.log"
  log "current -> ${prev##*/vllm-} (previous -> ${cur##*/vllm-})"
  restart_if_active
}

cmd_prune() {
  local keep=1 yes=0 cur prev v
  while (($#)); do
    case $1 in
      --keep) keep=${2:?}; shift 2 ;;
      -y) yes=1; shift ;;
      *) die "unknown prune option: $1" ;;
    esac
  done
  cur=$(link_ver "$CURRENT" || true)
  prev=$(link_ver "$PREVIOUS" || true)
  local -a others=() doomed=()
  shopt -s nullglob
  for v in "$VENVS"/vllm-*/; do
    v=${v%/}
    v=${v##*/vllm-}
    if [[ -e $(venv_dir "$v")/.golem-incomplete ]]; then
      doomed+=("$v")
    elif [[ $v != "$cur" && $v != "$prev" ]]; then
      others+=("$v")
    fi
  done
  if ((${#others[@]})); then mapfile -t others < <(printf '%s\n' "${others[@]}" | sort -V); fi
  if ((${#others[@]} > keep)); then
    doomed+=("${others[@]:0:${#others[@]}-keep}")
  fi
  ((${#doomed[@]})) || {
    log "nothing to prune"
    return 0
  }
  log "will delete: ${doomed[*]} (keeping current=$cur previous=$prev and $keep newest other)"
  if ((!yes)); then
    read -r -p "proceed? [y/N] " ans
    [[ $ans == [yY] ]] || die "aborted"
  fi
  for v in "${doomed[@]}"; do
    rm -rf -- "$(venv_dir "$v")"
    log "deleted vllm-$v (lock file and evidence kept)"
  done
}

cmd=${1:-}
shift || true
case $cmd in
  latest) cmd_latest "$@" ;;
  list) cmd_list "$@" ;;
  status) cmd_status "$@" ;;
  install) cmd_install "$@" ;;
  patch) cmd_patch "$@" ;;
  try) cmd_try "$@" ;;
  promote) cmd_promote "$@" ;;
  rollback) cmd_rollback "$@" ;;
  prune) cmd_prune "$@" ;;
  -h | --help | help | "") usage ;;
  *)
    usage
    die "unknown command: $cmd"
    ;;
esac
