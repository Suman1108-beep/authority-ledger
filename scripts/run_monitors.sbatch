#!/bin/bash
# Re-run the text-detector baselines (stage A2) and the monitors (stage C) on a finished latent
# export, without repeating the agent runs or the activation extraction.
#   RUN=latent_qwen3_14b sbatch -p <partition> -q <qos> --gres=gpu:<type>:1 scripts/run_monitors.sbatch
# Environment overrides: N_LAYERS (4), REDO_DETECTORS (0/1)
#SBATCH --job-name=al-monitor
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=logs/monitor_%j.out
set -uo pipefail
ROOT=${AUTHORITY_LEDGER_ROOT:-$HOME/authority_ledger}
SCR=${SLURMTMPDIR:-/scratch/${SLURM_JOB_ID:-local}}
RUN=${RUN:?set RUN to a results/ subdirectory}
N_LAYERS=${N_LAYERS:-4}
REDO_DETECTORS=${REDO_DETECTORS:-0}
export HF_HOME=$SCR/cache/huggingface XDG_CACHE_HOME=$SCR/cache TRITON_CACHE_DIR=$SCR/cache/triton
cd "$ROOT"
L=results/$RUN/latent
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "job ${SLURM_JOB_ID:-none} on $(hostname); run $RUN"
if [ "$REDO_DETECTORS" = 1 ] || [ ! -f "$L/detector_scores.jsonl" ]; then
  .venv-vllm/bin/python src/latent_detectors.py "$L" || log "detector baselines failed"
fi
for li in $(seq 0 $((N_LAYERS - 1))); do
  .venv-vllm/bin/python src/latent_monitor.py "$L" --layer-idx "$li" > "$L/monitor_L${li}.log" 2>&1 \
    || log "monitor layer $li failed"
  sed -n '/Commitment prediction/,$p' "$L/monitor_L${li}.log"
done
log "MONITORS_DONE"
