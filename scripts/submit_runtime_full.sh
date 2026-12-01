#!/usr/bin/env bash
# Submit the 1,614-step runtime run in two PACE jobs with automatic resume.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
train=artifacts/study/train_full.parquet
output=artifacts/lfm-dual-runtime-full
test -s "$train"
if [[ -e "$output" ]]; then
    printf 'Refusing to submit over existing output: %s\n' "$output" >&2
    exit 1
fi
python3 scripts/check_quota.py --min-free-gib 85 --min-free-files 20000
common=(
    --output "$output" --train-file "$train"
    --problems 9684 --rollout-n 8 --problems-per-step 6 --max-steps 1614
    --eval-every 100 --save-at 200,400,600,800,1000,1200,1400,1600,1614
    --keep 1 --tester-context runtime
)
first=$(sbatch --parsable --time=05:00:00 scripts/lfm_dual_grpo_direct.sbatch \
    "${common[@]}" --stop-after-step 800)
first=${first%%;*}
second=$(sbatch --parsable --time=05:00:00 --dependency="afterok:$first" \
    scripts/lfm_dual_grpo_direct.sbatch "${common[@]}")
printf 'First job: %s\nResume job: %s\nOutput: %s\n' "$first" "$second" "$output"
