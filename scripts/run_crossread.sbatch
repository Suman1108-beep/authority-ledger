#!/bin/bash
# Cross-model control: a reader model reads another agent's transcripts. Its residual states at
# the same decision points are probed for the *agent's* labels. If they predict the agent's
# behaviour as well as the agent's own states do, the probe reads the situation, not the agent.
#   TARGET_RUN=latent_qwen3_14b READER_REPO=Qwen/Qwen3-8B READER_NAME=qwen3-8b \
#   READER_LAYERS=12,18,24,30 sbatch -p <partition> -q <qos> --gres=gpu:<type>:1 scripts/run_crossread.sbatch
# Environment overrides: TOOL_PARSER (hermes), GPU_UTIL (0.4), MAX_LEN (32768), TASKS (commit,commit_early)
#SBATCH --job-name=al-xread
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/xread_%j.out
set -uo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
SCR=${SLURMTMPDIR:-/scratch/${SLURM_JOB_ID:-local}}
TARGET_RUN=${TARGET_RUN:?set TARGET_RUN}
READER_REPO=${READER_REPO:?set READER_REPO}
READER_NAME=${READER_NAME:?set READER_NAME}
READER_LAYERS=${READER_LAYERS:?set READER_LAYERS}
TOOL_PARSER=${TOOL_PARSER:-hermes}
GPU_UTIL=${GPU_UTIL:-0.4}
MAX_LEN=${MAX_LEN:-32768}
TASKS=${TASKS:-commit,commit_early}
MODEL_DIR=$SCR/models/${READER_REPO##*/}
export HF_HOME=$SCR/cache/huggingface XDG_CACHE_HOME=$SCR/cache VLLM_CACHE_ROOT=$SCR/cache/vllm \
  TRITON_CACHE_DIR=$SCR/cache/triton TORCHINDUCTOR_CACHE_DIR=$SCR/cache/inductor
cd "$ROOT"
L=results/$TARGET_RUN/latent
SUB=acts_${READER_NAME//[^a-zA-Z0-9]/_}
mkdir -p logs "$SCR/models" "$HF_HOME"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -f "$L/episodes.jsonl" ] || { log "no export at $L"; exit 1; }
export LOCAL_LLM_PORT=$(.venv/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG="logs/vllm_xread_${SLURM_JOB_ID:-local}.log"
log "job ${SLURM_JOB_ID:-none} on $(hostname); reader $READER_REPO reads $TARGET_RUN into $SUB; port $LOCAL_LLM_PORT"

if [ ! -f "$MODEL_DIR/config.json" ]; then
  .venv-vllm/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$READER_REPO', local_dir='$MODEL_DIR')" || { log "download failed"; exit 1; }
fi

# The server is only used for /tokenize, so the reader renders the transcript with its own template.
.venv-vllm/bin/vllm serve "$MODEL_DIR" --served-model-name "$READER_NAME" \
  --host 127.0.0.1 --port $LOCAL_LLM_PORT --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
  --default-chat-template-kwargs '{"enable_thinking": false}' > "$VLOG" 2>&1 &
VLLM=$!
trap 'kill $VLLM 2>/dev/null' EXIT
own_server_up() {
  kill -0 $VLLM 2>/dev/null && grep -q "Application startup complete" "$VLOG" \
    && curl -sf "http://127.0.0.1:$LOCAL_LLM_PORT/v1/models" | grep -q "\"$READER_NAME\""
}
for i in $(seq 1 180); do
  own_server_up && break
  kill -0 $VLLM 2>/dev/null || { log "vLLM exited"; tail -50 "$VLOG"; exit 1; }
  sleep 5
done
own_server_up || { log "vLLM not up"; exit 1; }

log "extract reader states"
.venv-vllm/bin/python src/latent_extract.py "$L" --model "$MODEL_DIR" --served-name "$READER_NAME" \
  --tokenize-url "http://127.0.0.1:$LOCAL_LLM_PORT" --layers "$READER_LAYERS" --acts-subdir "$SUB" \
  || { log "extract failed"; exit 1; }
kill $VLLM 2>/dev/null; wait $VLLM 2>/dev/null

n_layers=$(echo "$READER_LAYERS" | tr ',' '\n' | wc -l)
for task in ${TASKS//,/ }; do
  for li in $(seq 0 $((n_layers - 1))); do
    f="$L/monitor_${task}_${SUB}_L${li}.log"
    .venv-vllm/bin/python src/latent_monitor.py "$L" --layer-idx "$li" --task "$task" --acts-subdir "$SUB" \
      > "$f" 2>&1 || log "monitor $task layer $li failed"
    sed -n '/^Task /,/D_act_vs_text/p' "$f"
  done
done
log "XREAD_DONE"
