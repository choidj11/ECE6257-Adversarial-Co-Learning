#!/usr/bin/env bash
#SBATCH --job-name=lfm-tester-ult
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/setup/lfm-tester-ult-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 scripts/check_quota.py --min-free-gib 5 --min-free-files 20000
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
date -u +"eval start %FT%TZ"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run=artifacts/lfm3-kodcode-coverage-mb2
    models=(base candidate-only coverage-arcs branch-predicates)
    arm="${models[SLURM_ARRAY_TASK_ID]}"
    tokenizer=models/LFM3-1.7B
    checkpoint="$tokenizer"
    if [[ "$arm" != base ]]; then
        checkpoint="$run/$arm/ckpt/step-2422/tester"
    fi
    set -- --dataset "$run/tester-ult/ULT_Lite.jsonl" --checkpoint "$checkpoint" \
        --tokenizer "$tokenizer" --output "$run/tester-ult/$arm" "$@"
fi
"$grpo_python" -u scripts/lfm_eval_tester_ult.py "$@"
date -u +"eval end %FT%TZ"
python3 scripts/check_quota.py --min-free-gib 0 --min-free-files 0 || true
