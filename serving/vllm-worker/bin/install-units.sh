#!/usr/bin/env bash
# install-units.sh: one-time setup of config and systemd user units.
#
#   - Picks the dedicated GPU by UUID (the single GPU with display_active=Disabled,
#     or --gpu-uuid) and writes ~/.config/golem-vllm/worker.env from the template.
#   - Copies the vLLM serve profile to ~/.config/golem-vllm/ (kept if already present).
#   - Renders the units into ~/.config/systemd/user/ and enables the watchdog timer.
#   - With --enable, the worker starts with your login session (WantedBy=default.target).
#     No linger: nothing runs before you log in, and it stops when your last session ends.
#
# usage: install-units.sh [--gpu-uuid UUID] [--enable] [--start] [--force-config]
set -Eeuo pipefail
LOG_TAG=install
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

need nvidia-smi systemctl curl sed
uuid="" enable=0 start=0 force=0
while (($#)); do
  case $1 in
    --gpu-uuid) uuid=${2:?}; shift 2 ;;
    --enable) enable=1; shift ;;
    --start) start=1; shift ;;
    --force-config) force=1; shift ;;
    *) die "unknown option: $1" ;;
  esac
done

cfg_dir=${XDG_CONFIG_HOME:-$HOME/.config}/golem-vllm
unit_dir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
env_file=$cfg_dir/worker.env
profile=$cfg_dir/qwen38-27b-worker.yaml
mkdir -p -- "$cfg_dir" "$unit_dir"
chmod +x -- "$GOLEM_VLLM_ROOT"/bin/*.sh

log "GPUs (index|uuid|name|display_active|used MiB|total MiB):"
gpu_query | sed 's/^/    /' >&2
if [[ -z $uuid ]]; then
  mapfile -t cands < <(gpu_query | awk -F'|' '$4 == "Disabled" {print $2}')
  ((${#cands[@]} == 1)) || die "found ${#cands[@]} GPUs with display_active=Disabled; pass --gpu-uuid"
  uuid=${cands[0]}
fi
row=$(gpu_row_for_uuid "$uuid")
[[ -n $row ]] || die "no GPU with uuid $uuid"
[[ $(cut -d'|' -f4 <<<"$row") == Disabled ]] || die "GPU $uuid drives a display; pick the other one"
log "dedicated GPU: $(tr '|' ' ' <<<"$row")"

backup() { if [[ -e $1 ]]; then cp -- "$1" "$1.bak.$(date -u +%Y%m%dT%H%M%SZ)"; fi; }

if [[ ! -e $env_file || $force == 1 ]]; then
  backup "$env_file"
  sed -e "s|@HOME@|$HOME|g" -e "s|@GPU_UUID@|$uuid|g" \
    "$GOLEM_VLLM_ROOT/config/worker.env.example" >"$env_file"
  log "wrote $env_file"
else
  have=$(sed -n 's/^GPU_UUID=//p' "$env_file")
  [[ $have == "$uuid" ]] || log "WARNING: $env_file has GPU_UUID=$have (kept; use --force-config to rewrite)"
  log "kept existing $env_file"
fi
if [[ ! -e $profile || $force == 1 ]]; then
  backup "$profile"
  cp -- "$GOLEM_VLLM_ROOT/config/qwen38-27b-worker.yaml" "$profile"
  log "wrote $profile"
else
  log "kept existing $profile"
fi

for tpl in "$GOLEM_VLLM_ROOT"/systemd/*.in; do
  unit=$(basename -- "${tpl%.in}")
  sed -e "s|@ROOT@|$GOLEM_VLLM_ROOT|g" -e "s|@ENV_FILE@|$env_file|g" "$tpl" >"$unit_dir/$unit"
  log "installed $unit_dir/$unit"
done
systemctl --user daemon-reload
systemctl --user enable --now golem-vllm-watchdog.timer
if ((enable)); then systemctl --user enable "$SERVICE_NAME"; fi
if ((start)); then systemctl --user start "$SERVICE_NAME"; fi

if [[ $(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null || true) == yes ]]; then
  log "WARNING: linger is enabled for $(id -un), so user units start at boot without a login."
  log "         To keep the worker login-only: loginctl disable-linger $(id -un)"
fi

cat >&2 <<EOF

Next steps:
  1. $GOLEM_VLLM_ROOT/bin/vllm-env.sh install <ver>      (vllm-env.sh latest shows the newest)
  2. $GOLEM_VLLM_ROOT/bin/fetch-model.sh
  3. $GOLEM_VLLM_ROOT/bin/vllm-env.sh try <ver> --bench quick
  4. $GOLEM_VLLM_ROOT/bin/vllm-env.sh promote <ver>
  5. systemctl --user enable --now $SERVICE_NAME     (starts with every login from now on)
Logs: journalctl --user -u $SERVICE_NAME -f   and   \$LOG_DIR/latest.log
EOF
