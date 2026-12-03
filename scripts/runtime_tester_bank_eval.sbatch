#!/usr/bin/env bash
# sbatch scripts/runtime_tester_bank_eval.sbatch --coder artifacts/runtime-study-v3/code/coder-hf --output artifacts/runtime-study-v4/fixed-bank
#SBATCH --job-name=jack-tester-bank
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/setup/jack-tester-bank-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
python3 scripts/check_quota.py --min-free-gib 10 --min-free-files 20000
module load python/3.11.9
local=/tmp/jack-tester-bank-$USER-$SLURM_JOB_ID
mkdir -p "$local"/{tmp,triton,inductor,vllm,hf-modules}
export TMPDIR="$local/tmp" TRITON_CACHE_DIR="$local/triton" TORCHINDUCTOR_CACHE_DIR="$local/inductor" \
       VLLM_CACHE_ROOT="$local/vllm" HF_MODULES_CACHE="$local/hf-modules" \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PROJECT_ROOT/scripts"
cleanup() { stop_sandbox 2>/dev/null || true; rm -rf "$local"; }
trap cleanup EXIT
source scripts/start_sandbox.sh
start_sandbox
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/runtime_tester_bank_eval.py "$@"
