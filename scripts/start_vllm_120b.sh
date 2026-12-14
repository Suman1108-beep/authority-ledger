#!/bin/bash
# Serve gpt-oss-120b (mxfp4) on one 80GB H100 (OpenAI-compatible API on port 8000).
# Usage: bash scripts/start_vllm_120b.sh > logs/vllm120.log 2>&1 &
set -euo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
SCR=${SLURMTMPDIR:-/scratch/$SLURM_JOB_ID}
export HF_HOME=$SCR/cache/huggingface
MODEL=$SCR/models/gpt-oss-120b
cd "$ROOT"
exec .venv-vllm/bin/vllm serve "$MODEL" \
  --served-model-name gpt-oss-120b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.93 \
  --enable-auto-tool-choice --tool-call-parser openai \
  --seed 123
