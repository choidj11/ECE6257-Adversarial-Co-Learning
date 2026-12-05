#!/usr/bin/env bash
# sbatch scripts/lfm_dual_grpo_llm.sbatch --output artifacts/lfm-dual-llm128 [--stop-after-step N] [...]
# Resumes automatically from the newest complete checkpoint under OUTPUT/ckpt.
#SBATCH --job-name=lfm-dual
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/setup/lfm-dual-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# One checkpoint ~41 GiB (coder + tester fp32 weights + AdamW moments); two are kept (half, last).
python3 scripts/check_quota.py --min-free-gib "${LFM_GRPO_MIN_FREE_GIB:-85}" --min-free-files 20000
# Keep job caches on node-local NVMe.
local=/tmp/lfm-gt-$USER-$SLURM_JOB_ID
mkdir -p "$local"/{tmp,triton,inductor,vllm,hf-modules}
export TMPDIR="$local/tmp" TRITON_CACHE_DIR="$local/triton" TORCHINDUCTOR_CACHE_DIR="$local/inductor" \
       VLLM_CACHE_ROOT="$local/vllm" HF_MODULES_CACHE="$local/hf-modules" \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PROJECT_ROOT/scripts"
cleanup() { stop_sandbox 2>/dev/null || true; rm -rf "$local"; }
trap cleanup EXIT
source scripts/lfm_grpo_runtime.sh
source scripts/start_sandbox.sh
start_sandbox
date -u +"train start %FT%TZ"
"$grpo_python" -u scripts/lfm_dual_grpo_llm.py "$@"
date -u +"train end %FT%TZ"
python3 scripts/check_quota.py --min-free-gib 0 --min-free-files 0 || true
