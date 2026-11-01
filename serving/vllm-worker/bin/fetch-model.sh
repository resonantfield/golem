#!/usr/bin/env bash
# fetch-model.sh: download the worker checkpoint, pinned to a commit, into MODEL_DIR.
#
# 1. Resolves MODEL_REVISION (branch or sha) to a commit sha via the Hub API.
# 2. Downloads config files only and prints the quantization layout for review.
# 3. Downloads the rest into MODEL_DIR.partial, records repo@sha in .golem-revision,
#    then moves it into place. Nothing in the model directory is ever executed: vLLM's
#    default (trust-remote-code off) is never overridden and JSON is parsed with `python3 -I`.
#
# usage: fetch-model.sh [-y]   (-y skips the confirmation after the layout summary)
set -Eeuo pipefail
LOG_TAG=fetch
# shellcheck source=lib.sh
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lib.sh"

need hf python3
load_env
yes=0
[[ ${1:-} == -y ]] && yes=1
repo=${MODEL_REPO:?MODEL_REPO not set in worker.env}
rev=${MODEL_REVISION:-main}
export HF_XET_HIGH_PERFORMANCE=1

sha=$(python3 -I - "$repo" "$rev" <<'PY'
import json, os, sys, urllib.request
from pathlib import Path
repo, rev = sys.argv[1:3]
req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{rev}")
token = os.environ.get("HF_TOKEN")
token_file = Path.home() / ".cache/huggingface/token"
if not token and token_file.is_file():
    token = token_file.read_text().strip()
if token:
    req.add_header("Authorization", f"Bearer {token}")
with urllib.request.urlopen(req, timeout=30) as resp:
    print(json.load(resp)["sha"])
PY
) || die "could not resolve $repo@$rev"
log "resolved $repo@$rev -> $sha"

if [[ -f $MODEL_DIR/.golem-revision ]]; then
  have=$(cat -- "$MODEL_DIR/.golem-revision")
  if [[ $have == "$repo@$sha" ]]; then
    log "already present at $MODEL_DIR ($have)"
    exit 0
  fi
  die "$MODEL_DIR holds $have; move it aside before fetching $repo@$sha"
fi
[[ ! -e $MODEL_DIR ]] || die "$MODEL_DIR exists without .golem-revision; move it aside first"

stage=$MODEL_DIR.partial
mkdir -p -- "$stage"
hf download "$repo" --revision "$sha" --local-dir "$stage" \
  --include config.json --include quantization_config.json >/dev/null

python3 -I - "$stage" <<'PY'
import json, sys
from pathlib import Path
stage = Path(sys.argv[1])
cfg = json.loads((stage / "config.json").read_text())
q = cfg.get("quantization_config") or {}
qf = stage / "quantization_config.json"
if not q and qf.is_file():
    q = json.loads(qf.read_text())
print(f"architectures:  {cfg.get('architectures')}")
print(f"model_type:     {cfg.get('model_type')}")
print(f"quant_method:   {q.get('quant_method')}  format: {q.get('format')}")
for name, group in (q.get("config_groups") or {}).items():
    w = group.get("weights") or {}
    print(f"  {name}: targets={group.get('targets')} bits={w.get('num_bits')} "
          f"group_size={w.get('group_size')} symmetric={w.get('symmetric')}")
ignore = q.get("ignore") or []
visual = sum(1 for m in ignore if "visual" in m)
print(f"ignore: {len(ignore)} modules ({visual} vision, {len(ignore) - visual} other)")
tc = cfg.get("text_config") or cfg
print(f"max_position_embeddings: {tc.get('max_position_embeddings')}  "
      f"mtp_num_hidden_layers: {tc.get('mtp_num_hidden_layers')}")
if cfg.get("auto_map"):
    print("WARNING: config has auto_map (remote code); it will NOT be executed")
PY

if ((!yes)); then
  read -r -p "download the full checkpoint into $MODEL_DIR? [y/N] " ans
  [[ $ans == [yY] ]] || die "aborted (staging left at $stage)"
fi

log "downloading $repo@$sha (Xet high performance)"
hf download "$repo" --revision "$sha" --local-dir "$stage" >/dev/null
if find "$stage" -maxdepth 1 -name '*.py' | grep -q .; then
  log "NOTE: checkpoint ships .py files; they are never imported (trust-remote-code is off)"
fi
printf '%s@%s\n' "$repo" "$sha" >"$stage/.golem-revision"
mv -T -- "$stage" "$MODEL_DIR"
log "ready: $MODEL_DIR ($(du -sh -- "$MODEL_DIR" | cut -f1))"
