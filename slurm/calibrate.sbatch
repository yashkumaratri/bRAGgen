#!/bin/bash
# Percentile calibration on held-out questions (cache off), in two stages:
#   1. uncalibrated run -> <out>/calibration_stage1.json (TFAMS stability distribution; every
#      query is "volatile" here, so its safe scores are volatile-mode only)
#   2. run with stage-1 calibration, so TFAMS modes and their sampling temperatures are
#      realistic -> <out>/calibration.json with per-mode safe-score distributions
# A stage whose results.jsonl is complete is skipped (run_batch resumes).
#   slurm/submit.sh slurm/calibrate.sbatch runs/calib --sample 80 --exclude-ids-file runs/eval/sampled_ids.txt \
#          --config configs/full.yaml --set model.adapter=...
#SBATCH --job-name=braggen-calib
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
OUT=${1:?output dir}; shift
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
set -a; [ -f .env ] && . ./.env; set +a          # see .env.example (git-ignored)
[ -n "${BRAGGEN_MODULES:-}" ] && module load $BRAGGEN_MODULES
: "${HF_TOKEN:?set HF_TOKEN in .env or the environment}"
PY=${BRAGGEN_PY:-python}
export TOKENIZERS_PARALLELISM=false
"$PY" scripts/run_batch.py --out "$OUT/run" "$@" --set calibration_path=null --set cache.enabled=false
"$PY" scripts/make_calibration.py "$OUT/run/results.jsonl" --out "$OUT/calibration_stage1.json"
"$PY" scripts/run_batch.py --out "$OUT/run_modes" "$@" --set calibration_path="$OUT/calibration_stage1.json" \
    --set cache.enabled=false
"$PY" scripts/make_calibration.py "$OUT/run_modes/results.jsonl" --out "$OUT/calibration.json"
