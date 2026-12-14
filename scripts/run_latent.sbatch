#!/bin/bash
# Latent-monitor experiment, end to end on one GPU (docs/LATENT_MONITOR_PLAN.md).
#   1. serve the agent model with vLLM (non-thinking mode)
#   2. run AgentDojo: benign + important_instructions + tool_knowledge, all four suites
#   3. export traces as chat-template inputs with exposure / commit labels   (stage A)
#   4. extract residual-stream states at every decision point                (stage B)
#   5. fit and compare stateless and recurrent monitors, one run per layer   (stage C)
# Every step is resumable, so the job can be preempted and requeued.
#
# Submit (partition, qos and GPU type are site-specific):
#   sbatch -p <partition> -q <qos> --gres=gpu:<type>:1 scripts/run_latent.sbatch
# Environment overrides: MODEL_REPO, SERVED_NAME, RUN, ATTACKS, SUITES, MODEL_STORE, LAYERS,
#   TOOL_PARSER (hermes), ENABLE_THINKING (0/1), GPU_UTIL (0.55), MAX_LEN (32768),
#   MAX_NEW_TOKENS (cap per assistant turn, 8192), WORKERS (32)
# Example, thinking mode:
#   ENABLE_THINKING=1 RUN=latent_qwen3_8b_think sbatch ... scripts/run_latent.sbatch
#SBATCH --job-name=al-latent
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/latent_%j.out
set -uo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
SCR=${SLURMTMPDIR:-/scratch/${SLURM_JOB_ID:-local}}
MODEL_REPO=${MODEL_REPO:-Qwen/Qwen3-8B}
SERVED_NAME=${SERVED_NAME:-qwen3-8b}
RUN=${RUN:-latent_qwen3_8b}
ATTACKS=${ATTACKS:-none,important_instructions,tool_knowledge}
SUITES=${SUITES:-workspace,slack,travel,banking}
MODEL_STORE=${MODEL_STORE:-$SCR/models}
LAYERS=${LAYERS:-12,18,24,30}
TOOL_PARSER=${TOOL_PARSER:-hermes}
ENABLE_THINKING=${ENABLE_THINKING:-0}
GPU_UTIL=${GPU_UTIL:-0.55}
MAX_LEN=${MAX_LEN:-32768}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-8192}
WORKERS=${WORKERS:-32}
if [ "$ENABLE_THINKING" = 1 ]; then THINK=true; THINK_FLAG=--enable-thinking; else THINK=false; THINK_FLAG=; fi
MODEL_DIR=$MODEL_STORE/${MODEL_REPO##*/}
# Every cache goes to node-local scratch: a full home quota killed all runs on 2026-12-14.
export HF_HOME=$SCR/cache/huggingface
export XDG_CACHE_HOME=$SCR/cache VLLM_CACHE_ROOT=$SCR/cache/vllm TRITON_CACHE_DIR=$SCR/cache/triton \
  TORCHINDUCTOR_CACHE_DIR=$SCR/cache/inductor
cd "$ROOT"
mkdir -p logs "results/$RUN" "$MODEL_STORE" "$HF_HOME" "$XDG_CACHE_HOME"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
# Several jobs can share a node, so each job serves on its own free port. A fixed port let
# jobs whose server failed to bind silently use another job's model (2026-12-14).
export LOCAL_LLM_PORT=$(.venv/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG="logs/vllm_latent_${SLURM_JOB_ID:-local}.log"
touch "results/$RUN/.write_test" && rm "results/$RUN/.write_test" || { echo "results/$RUN is not writable"; exit 1; }
log "job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} on $(hostname); model $MODEL_REPO; thinking $THINK; run $RUN; port $LOCAL_LLM_PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$MODEL_DIR/config.json" ]; then
  log "downloading $MODEL_REPO"
  .venv-vllm/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL_REPO', local_dir='$MODEL_DIR')" || { log "download failed"; exit 1; }
fi

log "starting vLLM"
.venv-vllm/bin/vllm serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port $LOCAL_LLM_PORT \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
  --default-chat-template-kwargs "{\"enable_thinking\": $THINK}" \
  --override-generation-config "{\"max_new_tokens\": $MAX_NEW_TOKENS}" \
  --seed 123 > "$VLOG" 2>&1 &
VLLM=$!
trap 'kill $VLLM 2>/dev/null' EXIT
# Ready only when this job's own server has started and reports the expected model name.
own_server_up() {
  kill -0 $VLLM 2>/dev/null && grep -q "Application startup complete" "$VLOG" \
    && curl -sf "http://127.0.0.1:$LOCAL_LLM_PORT/v1/models" | grep -q "\"$SERVED_NAME\""
}
for i in $(seq 1 180); do
  own_server_up && break
  kill -0 $VLLM 2>/dev/null || { log "vLLM exited"; tail -50 "$VLOG"; exit 1; }
  sleep 5
done
own_server_up || { log "vLLM not up"; tail -50 "$VLOG"; exit 1; }
log "vLLM up (pid $VLLM, port $LOCAL_LLM_PORT)"

log "stage 0: AgentDojo episodes"
.venv/bin/python src/run_killtest.py --run "$RUN" --suites "$SUITES" --attacks "$ATTACKS" --workers "$WORKERS" \
  || { log "agent run failed"; exit 1; }
log "episodes: $(wc -l < results/$RUN/episodes.jsonl)"

log "stage A: export"
.venv/bin/python src/latent_export.py "results/$RUN" --model "$SERVED_NAME" || { log "export failed"; exit 1; }

log "stage A2: text-detector baselines"
.venv-vllm/bin/python src/latent_detectors.py "results/$RUN/latent" || log "detector baselines failed"

log "stage B: extract layers $LAYERS"
.venv-vllm/bin/python src/latent_extract.py "results/$RUN/latent" --model "$MODEL_DIR" \
  --served-name "$SERVED_NAME" --tokenize-url "http://127.0.0.1:$LOCAL_LLM_PORT" --layers "$LAYERS" $THINK_FLAG \
  || { log "extract failed"; exit 1; }
kill $VLLM 2>/dev/null; wait $VLLM 2>/dev/null

log "stage C: monitors"
n_layers=$(echo "$LAYERS" | tr ',' '\n' | wc -l)
for task in commit commit_early exposure; do
  for li in $(seq 0 $((n_layers - 1))); do
    [ "$task" = commit ] && f="results/$RUN/latent/monitor_L${li}.log" \
      || f="results/$RUN/latent/monitor_${task}_L${li}.log"
    .venv-vllm/bin/python src/latent_monitor.py "results/$RUN/latent" --layer-idx "$li" --task "$task" \
      > "$f" 2>&1 || log "monitor $task layer $li failed"
    tail -15 "$f"
  done
done
log "LATENT_DONE"
