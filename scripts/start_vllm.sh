#!/bin/bash
# Start an OpenAI-compatible vLLM server for gpt-oss-20b on the allocated H100.
# Usage: bash scripts/start_vllm.sh > logs/vllm.log 2>&1 &   (OpenAI-compatible API on port 8000)
set -euo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
SCR=${SLURMTMPDIR:-/scratch/$SLURM_JOB_ID}
export HF_HOME=$SCR/cache/huggingface
MODEL=$SCR/models/gpt-oss-20b
cd "$ROOT"
exec .venv-vllm/bin/vllm serve "$MODEL" \
  --served-model-name gpt-oss-20b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser openai \
  --seed 123
