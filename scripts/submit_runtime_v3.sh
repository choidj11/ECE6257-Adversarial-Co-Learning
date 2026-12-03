#!/usr/bin/env bash
# Two matched 128-problem GRPO runs after the CPU and one-step smoke checks.
set -euo pipefail
train=artifacts/study/train128_fast.parquet
test -f "$train"
root=artifacts/runtime-study-v3
mkdir -p "$root"
common=(--train-file "$train" --problems 128 --rollout-n 8
        --problems-per-step 4 --max-steps 32 --micro-batch 8
        --max-completion-length 1024 --eval-every 32 --save-at none
        --save-final-coder --tester-target-weight 0.5)
submit() {
    local name="$1"; shift
    test ! -e "$root/$name/protocol.json"
    sbatch --parsable --cpus-per-task=8 --mem=180G --time=03:00:00 \
        --job-name="runtime-v3-${name}" \
        scripts/lfm_dual_grpo_direct.sbatch \
        --output "$root/$name" "${common[@]}" "$@"
}
printf 'code %s\n' "$(submit code --tester-context code)"
printf 'adaptive %s\n' "$(submit adaptive --tester-context runtime_adaptive \
    --feedback-probes 2 --feedback-tokens 128)"
