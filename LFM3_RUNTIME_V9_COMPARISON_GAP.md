# Executed comparison-gap input pilot

## Question and controls

Can values observed at a numeric comparison make test inputs more effective than the *same mutation policy* with no runtime values? Both arms use the same v7 coder bank, candidate selection, literal seed, four proposed inputs per task, sandbox scorer, and reference solution only for post-generation scoring. One seed execution of the candidate is shared for all arms. The `seed_only` arm reads no trace. The `gap_runtime` arm puts values at and around an actually executed numeric comparison ahead of the same fallback values. `control` is v7's older mutation policy; `guided` is v8's broader runtime-value policy. Only `seed_only` versus `gap_runtime` isolates the comparison-gap signal.

The bank has 8 development tasks and 17 selection-held-out tasks with four input options. The selection-held-out coder questions are still in the earlier 128-question coder training file, so this is a diagnostic rather than independent generalization evidence.

The first attempt used the profiler's first condition snapshot only (PACE `7565073`). The revised attempt records up to 64 distinct numeric comparison operand pairs across actual loop iterations, without executing candidate expressions or exposing reference outputs (PACE `7565120`). Its raw result is [`results/runtime-v8/comparison_gap_loop_values.json`](results/runtime-v8/comparison_gap_loop_values.json); a conservative per-input review is [`results/runtime-v8/semantic_review_gap.json`](results/runtime-v8/semantic_review_gap.json). All four arms proposed exactly four inputs per task, with zero trace or scoring errors. `gap_runtime` had an extracted target on 3/8 development and 2/17 selection-held-out tasks. It changed proposed inputs relative to `seed_only` on 3/8 and 1/17 tasks, respectively.

## Revised result

| Split | Arm | Reference-runnable / generated | Raw differences | Reviewed-valid difference inputs | Reviewed-valid tasks |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Old control | 28/32 | 14 | 2 | 1/8 |
| Development | New policy, no runtime | 31/32 | 12 | 6 | 4/8 |
| Development | New policy + broad runtime | 31/32 | 12 | 6 | 4/8 |
| Development | New policy + comparison gap | 31/32 | 12 | 7 | 3/8 |
| Selection-held-out | Old control | 67/68 | 10 | 7 | 3/17 |
| Selection-held-out | New policy, no runtime | 67/68 | 9 | 7 | 3/17 |
| Selection-held-out | New policy + broad runtime | 67/68 | 9 | 7 | 3/17 |
| Selection-held-out | New policy + comparison gap | 67/68 | 9 | 7 | 3/17 |

The comparison-gap arm gains one reviewed-valid *input* on the development split but loses the valid threshold-equality hit on task 18, so it attacks one fewer task. On the selection-held-out split, its only changed task (51) has no raw difference in either arm. There is no evidence of an incremental runtime benefit. The old-control versus new-policy development difference belongs to mutation policy, not runtime. The review rejects or marks uncertain raw differences with invalid permutations, unequal array lengths, mismatched `n`, inputs that cannot fit capacity, or ambiguous pair/partition specifications. A reference-runnable input is not automatically semantically valid.

## Decision for final training

Do not add comparison-gap input mutation to the final training recipe. Existing full-KodCode matched training (see `RUNTIME_CONTROL_STATUS.md`) gives code-only and runtime the same greedy pass@1 of 72.14% on the corrected 542-task validation; code-only is higher on sampled pass@1 (72.86% versus 71.26%) and pass@8 (83.95% versus 82.29%). The runtime small-bank pilots, including this one, do not reverse that decision. The selected final recipe is the validated code-only tester context with the existing grid-mean reward (`tester_target_weight=0`) and otherwise matched full-KodCode settings. This is a selection among observed runs, not a claim that runtime feedback can never help.
