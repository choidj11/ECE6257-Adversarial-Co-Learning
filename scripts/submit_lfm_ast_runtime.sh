#!/usr/bin/env bash
set -euo pipefail

root=artifacts/lfm3-kodcode-ast-runtime
arm=branch-predicates-runtime
output="$root/$arm"
train_file=Code-A1/code/rl/train_data/kodcode_hard_dual_model_training_data_mix.parquet
dataset=artifacts/lfm3-kodcode-coverage-mb2/tester-ult/ULT_Lite.jsonl
train=(--train-file "$train_file" --shuffle-training --problems 9688 --problems-per-step 4
       --max-steps 2422 --micro-batch 2 --eval-every 0 --tester-feedback "$arm")
test=(--dataset "$dataset" --checkpoint "$output/ckpt/step-2422/tester"
      --tokenizer models/LFM3-1.7B --output "$root/tester-ult")

test -r "$train_file"
test -r "$dataset"
test ! -e "$root/jobs.tsv"
mkdir -p "$root"
printf 'stage\tjob\n' > "$root/jobs.tsv"

submit() {
    local stage="$1" job
    shift
    job=$(sbatch --parsable "$@")
    job="${job%%;*}"
    printf '%s\t%s\n' "$stage" "$job" >> "$root/jobs.tsv"
    printf '%s\n' "$job"
}

preflight=$(submit preflight --job-name=ast-runtime-check --time=00:30:00 \
    --export=ALL,LFM_GRPO_MIN_FREE_GIB=5 scripts/lfm_dual_grpo_llm.sbatch \
    "${train[@]}" --stop-after-step 1 --save-at none --output "$root/preflight")
first=$(submit train-first --job-name=ast-runtime-first --time=16:00:00 \
    --dependency="afterok:$preflight" --kill-on-invalid-dep=yes \
    --export=ALL,LFM_GRPO_MIN_FREE_GIB=50 scripts/lfm_dual_grpo_llm.sbatch \
    "${train[@]}" --save-at 1211 --stop-after-step 1211 --output "$output")
last=$(submit train-final --job-name=ast-runtime-final --time=16:00:00 \
    --dependency="afterany:$first" --kill-on-invalid-dep=yes \
    --export=ALL,LFM_GRPO_MIN_FREE_GIB=20 scripts/lfm_dual_grpo_llm.sbatch \
    "${train[@]}" --save-at last --require-resume-step 1211 --final-weights-only --output "$output")

# Evaluators check the final COMPLETE marker, even when training exits during teardown.
coder=$(submit coder-val --job-name=ast-runtime-coder --dependency="afterany:$last" \
    scripts/lfm_eval_full_val.sbatch --checkpoint "$output/ckpt/step-2422/coder" \
    --label "$arm" --output-dir "$root/full-val")
tester_first=$(submit tester-k2 --job-name=ast-runtime-tester-k2 --dependency="afterany:$last" \
    scripts/lfm_eval_tester_ult.sbatch "${test[@]}" --rounds 2)
tester_last=$(submit tester-k5 --job-name=ast-runtime-tester-k5 --dependency="afterok:$tester_first" \
    --kill-on-invalid-dep=yes scripts/lfm_eval_tester_ult.sbatch "${test[@]}" --rounds 5)
submit report --job-name=ast-runtime-report --partition=ice-cpu --account=ece --qos=coe-ice \
    --cpus-per-task=1 --mem=2G --time=00:15:00 --output=artifacts/setup/lfm-ast-runtime-report-%j.log \
    --dependency="afterok:$coder:$tester_last" --kill-on-invalid-dep=yes \
    --wrap='python3 scripts/report_lfm_ast_runtime.py'
cat "$root/jobs.tsv"
