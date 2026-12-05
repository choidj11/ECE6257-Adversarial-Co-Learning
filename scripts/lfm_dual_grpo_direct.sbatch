#!/usr/bin/env bash
# One-step PACE smoke run using a project-local vLLM environment on Scratch.
# sbatch scripts/lfm_dual_grpo_direct.sbatch --output ... --train-file ... --problems 6 --rollout-n 8 --problems-per-step 6 --max-steps 1 --eval-every 0 --save-at none --tester-context runtime
#SBATCH --job-name=lfm-runtime-smoke
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/setup/lfm-runtime-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
python3 scripts/check_quota.py --min-free-gib "${A1_MIN_FREE_GIB:-10}" --min-free-files 20000
module load python/3.11.9
train_python="$PROJECT_ROOT/.venv-grpo/bin/python"
test -x "$train_python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
local=/tmp/lfm-runtime-$USER-$SLURM_JOB_ID
mkdir -p "$local"/{tmp,triton,inductor,vllm,hf-modules}
export TMPDIR="$local/tmp" TRITON_CACHE_DIR="$local/triton" TORCHINDUCTOR_CACHE_DIR="$local/inductor" \
       VLLM_CACHE_ROOT="$local/vllm" HF_MODULES_CACHE="$local/hf-modules" \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PROJECT_ROOT/scripts"
cleanup() { stop_sandbox 2>/dev/null || true; rm -rf "$local"; }
trap cleanup EXIT
source scripts/start_sandbox.sh
start_sandbox
date -u +"train start %FT%TZ"
"$train_python" -u scripts/lfm_dual_grpo_llm.py "$@"
date -u +"train end %FT%TZ"
