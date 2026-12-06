#!/usr/bin/env bash
# sbatch scripts/lfm_ult_mut2_rescore.sbatch --run-dir DIR --output-dir DIR
#SBATCH --job-name=jack-mut2-rescore
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/setup/jack-mut2-rescore-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
export PYTHONPATH="$PROJECT_ROOT/scripts" SANDBOX_MAX_TIMEOUT=120
cleanup() { stop_sandbox 2>/dev/null || true; }
trap cleanup EXIT
module load python/3.11.9
source scripts/start_sandbox.sh
start_sandbox
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/lfm_ult_mut2_rescore.py "$@"
