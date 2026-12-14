#!/bin/bash
# Authority Ledger: environment setup on a Slurm GPU node (run inside the job).
# Two venvs: one for the vLLM model server, one for AgentDojo + our code.
set -euo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
UV=${UV:-uv}  # path to the uv binary
SCR=${SLURMTMPDIR:-/scratch/$SLURM_JOB_ID}
export UV_CACHE_DIR=$SCR/cache/uv
export HF_HOME=$SCR/cache/huggingface
mkdir -p "$ROOT"/{logs,results,manifests} "$UV_CACHE_DIR" "$HF_HOME" "$SCR/models"
cd "$ROOT"

# Environments are created once; re-running the script only downloads another model.
if [ ! -x .venv-vllm/bin/python ]; then
  echo "[$(date -u +%FT%TZ)] creating vllm venv"
  $UV venv --python 3.12 .venv-vllm
  $UV pip install --python .venv-vllm/bin/python vllm transformers
fi

if [ ! -x .venv/bin/python ]; then
  echo "[$(date -u +%FT%TZ)] creating agent venv"
  $UV venv --python 3.12 .venv
  $UV pip install --python .venv/bin/python -r requirements.txt
fi

echo "[$(date -u +%FT%TZ)] versions"
{
  echo "vllm: $(.venv-vllm/bin/python -c 'import vllm;print(vllm.__version__)')"
  echo "torch(vllm env): $(.venv-vllm/bin/python -c 'import torch;print(torch.__version__)')"
  echo "agentdojo: $(.venv/bin/python -c 'import importlib.metadata as m;print(m.version("agentdojo"))')"
} | tee manifests/versions.txt

# Agent model. Use MODEL_REPO=openai/gpt-oss-120b for the primary runs (serve it with
# start_vllm_120b.sh).
MODEL_REPO=${MODEL_REPO:-openai/gpt-oss-20b}
MODEL_DIR=$SCR/models/${MODEL_REPO##*/}
echo "[$(date -u +%FT%TZ)] downloading $MODEL_REPO to $MODEL_DIR"
.venv-vllm/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('$MODEL_REPO', local_dir='$MODEL_DIR')
print('downloaded to', p)
"
du -sh "$MODEL_DIR"
echo "[$(date -u +%FT%TZ)] SETUP_DONE"
