#!/usr/bin/env bash
# Submit the 1,614-step code-only control run in short PACE jobs with automatic resume.
set -euo pipefail
export A1_LOW_SPACE_CKPT=1
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
train=artifacts/study/train_full.parquet
output=artifacts/lfm-dual-code-full-mb2
test -s "$train"
if [[ -e "$output" ]]; then
    printf 'Refusing to submit over existing output: %s\n' "$output" >&2
    exit 1
fi
python3 scripts/check_quota.py --min-free-gib 50 --min-free-files 20000
common=(
    --output "$output" --train-file "$train"
    --problems 9684 --rollout-n 8 --problems-per-step 6 --max-steps 1614
    --eval-every 100 --save-at 50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,1000,1050,1100,1150,1200,1250,1300,1350,1400,1450,1500,1550,1600,1614
    --keep 1 --tester-context code --micro-batch 2
)
previous=
for end in 200 400 600 800 1000 1200 1400 1600; do
    dependency=()
    if [[ -n "$previous" ]]; then dependency=(--dependency="afterok:$previous"); fi
    job=$(sbatch --parsable --time=05:00:00 "${dependency[@]}" \
        scripts/lfm_dual_grpo_direct.sbatch "${common[@]}" --stop-after-step "$end")
    previous=${job%%;*}
    printf 'Through step %s: %s\n' "$end" "$previous"
done
final=$(sbatch --parsable --time=05:00:00 --dependency="afterok:$previous" \
    scripts/lfm_dual_grpo_direct.sbatch "${common[@]}")
printf 'Final job: %s\nOutput: %s\n' "${final%%;*}" "$output"
