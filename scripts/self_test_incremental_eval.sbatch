#!/usr/bin/env bash
#SBATCH --job-name=jack-incremental
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/setup/jack-incremental-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/activate.sh rl
module load python/3.11.9
source scripts/start_sandbox.sh
trap stop_sandbox EXIT
start_sandbox
PYTHONPATH="$PROJECT_ROOT/scripts" "$PROJECT_ROOT/.venv-grpo/bin/python" -u \
    scripts/self_test_incremental_eval.py "$@"
