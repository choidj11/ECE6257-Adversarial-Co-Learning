#!/usr/bin/env bash
# sbatch scripts/lfm_ult_mutk.sbatch --tester CHECKPOINT --output-dir DIR [--limit N]
#SBATCH --job-name=jack-runtime-mutk
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/setup/jack-runtime-mutk-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/env.sh
python3 scripts/check_quota.py --min-free-gib 5 --min-free-files 20000
local=/tmp/lfm-mutk-$USER-$SLURM_JOB_ID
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
date -u +"mutk eval start %FT%TZ"
"$PROJECT_ROOT/.venv-grpo/bin/python" -u scripts/lfm_ult_mutk.py "$@"
date -u +"mutk eval end %FT%TZ"
