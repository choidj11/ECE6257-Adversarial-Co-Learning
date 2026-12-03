#!/usr/bin/env bash
# sbatch scripts/runtime_v3_smoke20.sbatch
# CPU-only 20-task plumbing check using real Sandbox Fusion and GT implementations.
#SBATCH --job-name=runtime-v3-smoke20
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/setup/runtime-v3-smoke20-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/activate.sh rl
module load python/3.11.9
source scripts/start_sandbox.sh
trap stop_sandbox EXIT
start_sandbox
"$PROJECT_ROOT/.venv-rl/bin/python" -u scripts/check_runtime_v3_cases.py
