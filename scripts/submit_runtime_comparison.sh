#!/usr/bin/env bash
# Submit matched 128-problem experiments from the project root on PACE.
set -euo pipefail
train=artifacts/study/train128_fast.parquet
test -f "$train"
root=artifacts/runtime-study-v2
mkdir -p "$root"
common=(--train-file "$train" --problems 128 --rollout-n 8
        --problems-per-step 4 --max-steps 32 --micro-batch 8
        --max-completion-length 1024 --eval-every 32 --save-at none
        --save-final-coder)
submit() {
    local name="$1"; shift
    sbatch --parsable --cpus-per-task=8 --mem=180G --time=03:00:00 \
        --job-name="runtime-v2-${name}" \
        scripts/lfm_dual_grpo_direct.sbatch \
        --output "$root/$name" "${common[@]}" "$@"
}
printf 'none %s\n' "$(submit none --tester-context none)"
printf 'code %s\n' "$(submit code --tester-context code --tester-target-weight 0.5)"
printf 'compact %s\n' "$(submit compact --tester-context runtime_compact \
    --feedback-probes 2 --feedback-tokens 128 --tester-target-weight 0.5)"
