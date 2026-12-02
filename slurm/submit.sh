#!/bin/bash
# Submit a job with cluster settings taken from .env instead of hard-coded #SBATCH lines.
#   slurm/submit.sh slurm/run_batch.sbatch runs/llama3_paper --config configs/paper.yaml
# sbatch reads SBATCH_ACCOUNT, SBATCH_PARTITION, SBATCH_GRES, SBATCH_CONSTRAINT, SBATCH_QOS ...
# from the environment (see .env.example); arguments after the script go to the script.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
exec sbatch "$@"
