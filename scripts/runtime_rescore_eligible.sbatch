#!/usr/bin/env bash
#SBATCH --job-name=jack-rescore-eligible
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/setup/jack-rescore-eligible-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
source scripts/activate.sh rl
module load python/3.11.9
source scripts/start_sandbox.sh
trap stop_sandbox EXIT
start_sandbox
export PYTHONPATH="$PROJECT_ROOT/scripts"
python="$PROJECT_ROOT/.venv-grpo/bin/python"
bank=artifacts/runtime-study-v4/fixed-bank
train=artifacts/study/train128_fast.parquet
"$python" -u scripts/runtime_bank_valid_attack.py --bank-dir "$bank" --train-file "$train" \
    --modes code runtime_adaptive runtime_mismatch --output "$bank/valid_attack_eligible.json"
for variant in self-test-16 self-test-16-v2 self-test-16-extend; do
    response=artifacts/runtime-study-v5/$variant
    "$python" -u scripts/runtime_bank_valid_attack.py --bank-dir "$bank" --train-file "$train" \
        --response-dir "$response" --modes revision execution \
        --output "$response/valid_attack_eligible.json"
done
response=artifacts/runtime-study-v5/self-test-16-extend
"$python" -u scripts/self_test_incremental_eval.py --bank-dir "$bank" --train-file "$train" \
    --response-dir "$response" --output "$response/incremental_attack_eligible.json"
