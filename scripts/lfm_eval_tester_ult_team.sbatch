#!/usr/bin/env bash
# Run the exact tester evaluator copied from origin/lfm3-ast-runtime-feedback,
# first at K=2 and then extend its saved generations through K=5.
#SBATCH --job-name=jack-team-ult
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/setup/jack-team-ult-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
python3 scripts/check_quota.py --min-free-gib 5 --min-free-files 20000
local=/tmp/lfm-team-ult-$USER-$SLURM_JOB_ID
mkdir -p "$local"/{tmp,triton,inductor,vllm,hf-modules}
export TMPDIR="$local/tmp" TRITON_CACHE_DIR="$local/triton" TORCHINDUCTOR_CACHE_DIR="$local/inductor" \
       VLLM_CACHE_ROOT="$local/vllm" HF_MODULES_CACHE="$local/hf-modules" \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PROJECT_ROOT/scripts" \
       SANDBOX_MAX_TIMEOUT=120
cleanup() { stop_sandbox 2>/dev/null || true; rm -rf "$local"; }
trap cleanup EXIT
module load python/3.11.9
source scripts/start_sandbox.sh
start_sandbox
dataset=data/UnLeakedTestBench/ULT_Lite.jsonl
checkpoint=artifacts/lfm-dual-runtime-full-mb2/ckpt/step-1614/tester
tokenizer=models/LFM3-1.7B
output=artifacts/ult-team-protocol-runtime-2026-12-06
date -u +"team ULT start %FT%TZ"
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/team_ult_eval/lfm_eval_tester_ult.py \
    --dataset "$dataset" --checkpoint "$checkpoint" --tokenizer "$tokenizer" \
    --output "$output" --rounds 2
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/team_ult_eval/lfm_eval_tester_ult.py \
    --dataset "$dataset" --checkpoint "$checkpoint" --tokenizer "$tokenizer" \
    --output "$output" --rounds 5
date -u +"team ULT end %FT%TZ"
