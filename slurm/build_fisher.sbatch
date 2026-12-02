#!/bin/bash
# TFAMS offline calibration: PubMed snapshots (+ optional corpus prior) -> stability.pt
#   slurm/submit.sh slurm/build_fisher.sbatch configs/full.yaml runs/fisher [--set model.adapter=...]
#SBATCH --job-name=braggen-fisher
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
CFG=${1:-configs/full.yaml}; OUT=${2:-runs/fisher}; shift $(( $# < 2 ? $# : 2 ))   # extra args -> --set etc.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
set -a; [ -f .env ] && . ./.env; set +a          # see .env.example (git-ignored)
[ -n "${BRAGGEN_MODULES:-}" ] && module load $BRAGGEN_MODULES
: "${HF_TOKEN:?set HF_TOKEN in .env or the environment}"
PY=${BRAGGEN_PY:-python}
"$PY" scripts/build_fisher.py pubmed --config "$CFG" --csv data/questions.csv --buckets 4 --out "$OUT" "$@"
if compgen -G "reference/*.txt" > /dev/null; then
  "$PY" scripts/build_fisher.py corpus --config "$CFG" --files "reference/*.txt" --time 2019-01-01 --out "$OUT" "$@"
fi
"$PY" scripts/build_fisher.py stats --config "$CFG" --snapshots "$OUT" --out "$OUT/stability.pt" "$@"
