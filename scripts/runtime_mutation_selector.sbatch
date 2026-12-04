#!/usr/bin/env bash
#SBATCH --job-name=jack-mutation-select
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/setup/jack-mutation-select-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
python3 scripts/check_quota.py --min-free-gib 5 --min-free-files 20000
module load python/3.11.9
local=/tmp/jack-mutation-select-$USER-$SLURM_JOB_ID
mkdir -p "$local"/{tmp,triton,inductor,vllm,hf-modules}
export TMPDIR="$local/tmp" TRITON_CACHE_DIR="$local/triton" TORCHINDUCTOR_CACHE_DIR="$local/inductor" \
       VLLM_CACHE_ROOT="$local/vllm" HF_MODULES_CACHE="$local/hf-modules" \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PROJECT_ROOT/scripts"
cleanup() { stop_sandbox 2>/dev/null || true; rm -rf "$local"; }
trap cleanup EXIT
source scripts/start_sandbox.sh
start_sandbox
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/runtime_mutation_selector.py "$@"
