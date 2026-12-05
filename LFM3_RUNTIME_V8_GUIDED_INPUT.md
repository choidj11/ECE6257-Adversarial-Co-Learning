# Candidate-runtime-guided input pilot

This pilot tests whether candidate execution values can make input generation more useful than the existing four deterministic mutations. It is an input-generation diagnostic, **not** a coder pass@1/pass@8 or training result.

## Fixed comparison

- Bank: the v7 fixed coder bank, KodCode rows 16–95. Candidate selection remains as recorded in `results/runtime-v7/mutation_ceiling.json`: reference-test-failing candidates on the development side, first parseable candidates on the selection-held-out side. The latter rows are still in the earlier 128-question coder training file.
- Seed: first literal input from a provided test. Expected answers are never passed to either generator.
- Control: v7's four fixed input mutations. Seed-only: the new type-aware mutation policy with an empty runtime trace. Guided: the same new policy with candidate-only observed integers and sequence lengths. A common candidate execution of the seed supplies the trace to the guided arm. Each arm gets four distinct inputs per task. If the new policy produces fewer than four, it appends distinct control mutations. All arms use the same candidate code and scoring sandbox.
- Report separately: generated inputs, reference-runnable inputs, raw reference/candidate differences, tasks with differences, and sandbox failures. Review every raw difference against the task description before calling it a valid attack. Reference-runnable alone does not establish semantic validity.
- The generator conservatively keeps a positive list positive, retains sorted order and uniqueness when present in the seed, and avoids changing an integer equal to a list's length. These are heuristics, not complete task contracts.

## Reproduce on PACE

From Jack's separate checkout at `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo`:

```bash
mkdir -p artifacts/runtime-study-v8
sbatch scripts/runtime_guided_pilot.sbatch \
  --bank-dir artifacts/runtime-study-v7/coder-pool-16to95 \
  --train-file artifacts/study/train128_fast.parquet \
  --output artifacts/runtime-study-v8/guided_pilot.json
```

PACE jobs on 2026-12-05: `7564723` was the first two-arm draft and had unequal numbers of proposed inputs; `7564823` filled the guided budget to four; `7564880` added the seed-only ablation. The final analysis uses the three-arm job only. The raw result and per-input manual review are in [`results/runtime-v8/guided_pilot_three_arm.json`](results/runtime-v8/guided_pilot_three_arm.json) and [`results/runtime-v8/semantic_review.json`](results/runtime-v8/semantic_review.json).

## Three-arm result

Every arm used four input candidates per task. Candidate seed-trace collection and scoring both reported zero errors. The development split contained 8 tasks; the selection-held-out split contained 17. The latter is not an independent coder generalization benchmark because these questions belong to the earlier 128-question coder training file.

| Split | Arm | Reference-runnable / generated | Raw differences | Confirmed differences | Confirmed tasks |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Old control | 28/32 | 14 | 2 | 1/8 |
| Development | New rule, seed-only | 31/32 | 12 | 6 | 4/8 |
| Development | New rule + runtime | 31/32 | 12 | 6 | 4/8 |
| Selection-held-out | Old control | 67/68 | 10 | 7 | 3/17 |
| Selection-held-out | New rule, seed-only | 67/68 | 9 | 7 | 3/17 |
| Selection-held-out | New rule + runtime | 67/68 | 9 | 7 | 3/17 |

The new rule and runtime rule proposed different inputs on 3/8 development tasks and 4/17 selection-held-out tasks, but their scored outcomes and confirmed-hit counts were identical. The new rule's development gains therefore come from its mutation policy, such as changing different arguments and retaining sorted lists, **not from a demonstrated benefit of runtime values**. The selection-held-out confirmed-task count tied across all three arms. Do not claim improved pass@1 or pass@8, or launch long training based on this pilot.

The manual review counts only raw differences with an independently clear input contract and fault. Examples: task 4 requires two equal-length sorted arrays; the old control's mismatching-length inputs were rejected, while the new rule's equal-length inputs expose a missed pair. Task 18's threshold-equality behavior and task 63's `S == D` case are valid, but the seed-only arm found them too. Task 30's accepted input has two explicit legal box packings (6+4 and 5+3+2) while the candidate uses three trips. Raw differences from an ambiguous partition task, unspecified pair ordering, malformed permutation inputs, mismatched `n` and array length, and unsorted inputs were excluded or marked uncertain in the review file.

**Decision:** The current runtime-value feature does not show an incremental benefit beyond input-type-aware mutation on this bank. A future runtime-specific change needs a mechanism that differs from seed-only on meaningful cases, such as targeting a numeric comparison's observed gap rather than collecting every observed integer. It should first beat seed-only on a new, contract-checked bank before any training run.
