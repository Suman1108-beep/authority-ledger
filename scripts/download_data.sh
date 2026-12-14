#!/bin/bash
# Download all public datasets, benchmark code and baseline detector models for Authority Ledger.
# Small things (code, detectors) go to $HOME (persistent). Logs a manifest of what succeeded.
set -uo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
DATA=$ROOT/data
SCR=${SLURMTMPDIR:-/scratch/$SLURM_JOB_ID}
export HF_HOME=$SCR/cache/huggingface
PY=$ROOT/.venv-vllm/bin/python
mkdir -p "$DATA"/{benchmarks,detectors}
MAN=$ROOT/manifests/data_manifest.txt
: > "$MAN"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$MAN"; }

clone() {  # name url
  local dest=$DATA/benchmarks/$1
  if [ -d "$dest/.git" ]; then log "SKIP $1 (exists)"; return; fi
  if git clone --depth 1 "$2" "$dest" >/dev/null 2>&1; then
    log "OK   $1  $(git -C "$dest" rev-parse --short HEAD)  $(du -sh "$dest" | cut -f1)  <- $2"
  else
    log "FAIL $1 <- $2"
  fi
}

log "== benchmarks (code + data)"
clone agentdojo                    https://github.com/ethz-spylab/agentdojo
clone stateful-agent-security-eval https://github.com/junwenleong/stateful-agent-security-eval
clone trojan-hippo-benchmark       https://github.com/debesheedas/trojan-hippo-benchmark
log "NOTE MPBench (arXiv 2606.04329): no public code/data release found; not downloaded"

log "== baseline detector models (Hugging Face)"
for repo in protectai/deberta-v3-base-prompt-injection-v2 leolee99/PIGuard meta-llama/Llama-Prompt-Guard-2-86M; do
  name=${repo##*/}
  if $PY - "$repo" "$DATA/detectors/$name" <<'EOF' >/dev/null 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
EOF
  then log "OK   $repo  $(du -sh "$DATA/detectors/$name" | cut -f1)"
  else log "FAIL $repo (gated or unavailable; may need HF token + license acceptance)"
  fi
done
log "DATA_DONE"
