#!/usr/bin/env bash
set -euo pipefail

preflight="${1:?Usage: bash scripts/submit_lfm_kodcode_coverage.sh PREFLIGHT_JOB_ID [OUTPUT_DIR]}"
output="${2:-artifacts/lfm3-kodcode-coverage-full}"
train_file=Code-A1/code/rl/train_data/kodcode_hard_dual_model_training_data_mix.parquet
steps=2422
dependency="$preflight"

mkdir -p "$output"
manifest="$output/slurm-jobs.tsv"
if [[ -e "$manifest" ]]; then
    printf 'Refusing to overwrite existing job manifest %s\n' "$manifest" >&2
    exit 1
fi
printf 'arm\ttraining_job\tevaluation_job\n' > "$manifest"

for arm in candidate-only coverage-arcs branch-predicates; do
    train=$(sbatch --parsable --dependency="afterok:$dependency" --kill-on-invalid-dep=yes \
        --job-name="kodcode-$arm" --time=16:00:00 scripts/lfm_dual_grpo_llm.sbatch \
        --train-file "$train_file" --shuffle-training --problems 9688 --problems-per-step 4 \
        --max-steps "$steps" --micro-batch 2 \
        --save-at "50,$(seq -s, 100 100 2400),last" --keep 1 \
        --eval-every 0 --tester-feedback "$arm" --output "$output/$arm")
    train="${train%%;*}"
    # A vLLM teardown error can follow a successful save. The evaluator checks COMPLETE.
    eval_job=$(sbatch --parsable --dependency="afterok:$dependency,afterany:$train" --kill-on-invalid-dep=yes \
        --job-name="fullval-$arm" scripts/lfm_eval_full_val.sbatch \
        --checkpoint "$output/$arm/ckpt/step-$steps/coder" --label "$arm" --output-dir "$output/full-val")
    eval_job="${eval_job%%;*}"
    printf '%s\t%s\t%s\n' "$arm" "$train" "$eval_job" | tee -a "$manifest"
    dependency="$eval_job"
done
