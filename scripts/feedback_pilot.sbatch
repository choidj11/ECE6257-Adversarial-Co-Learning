#!/usr/bin/env bash
#SBATCH --job-name=a1-feedback-pilot
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/setup/feedback-pilot-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
environment=rl
if [[ "${PILOT_BACKEND:-vllm}" == transformers ]]; then
    environment=lfm
fi
source scripts/activate.sh "$environment"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=0
stage="${1:?Specify generate, score, or analyze}"
if [[ "$stage" != analyze ]]; then
    module load python/3.11.9
    source scripts/start_sandbox.sh
    trap stop_sandbox EXIT
    start_sandbox
fi
"$PROJECT_ROOT/.venv-$environment/bin/python" -u scripts/feedback_pilot.py "$@"
