#!/bin/bash
# Usage: slurm/submit.sh slurm/run_batch.sbatch <out_dir> [run_batch.py args...]
#   slurm/submit.sh slurm/run_batch.sbatch runs/llama3_full --config configs/full.yaml
#   slurm/submit.sh slurm/run_batch.sbatch runs/qwen_zs --config configs/ablation/zero_shot.yaml \
#          --config configs/models/qwen2.5-7b.yaml
# Re-submitting the same command resumes from results.jsonl.
#SBATCH --job-name=braggen
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
OUT=${1:?output dir}; shift
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
set -a; [ -f .env ] && . ./.env; set +a          # see .env.example (git-ignored)
[ -n "${BRAGGEN_MODULES:-}" ] && module load $BRAGGEN_MODULES
: "${HF_TOKEN:?set HF_TOKEN in .env or the environment}"
PY=${BRAGGEN_PY:-python}
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"$PY" scripts/run_batch.py --out "$OUT" "$@"
