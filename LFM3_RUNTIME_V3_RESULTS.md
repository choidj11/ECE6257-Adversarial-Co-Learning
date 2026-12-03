# Adaptive runtime feedback: matched 128-problem study

Code revision: `cebd2fd` on `jack/runtime-dual-grpo`. PACE outputs are under
`artifacts/runtime-study-v3/` in Jack's remote checkout.

## Change and protocol

The adaptive arm screens up to four deterministic probes on the shown coder
candidate, then retains two selected for candidate branch novelty and
exceptions. It formats a failure and a variable change from the same probe,
or a nearby branch state when there is no change. The clue has a 128-token
limit and excludes expected answers. Candidate selection and the 50/50
target/grid tester reward are identical to the code-only control. Both arms
start from the same LFM3-1.7B weights and use the same first 128 KodCode
problems, seed 42, 32 GRPO steps, four problems per step, eight rollouts,
micro-batch 8, and 1,024-token completion limit.

## Checks

Thirteen local tests passed. The real Sandbox Fusion check passed as PACE job
`7512216`: a chosen `IndexError` clue included the index, container length,
and a variable change from the same probe. A 20-task plumbing check using
reference implementations passed as job `7512217`: 20/20 nonempty clues,
14/20 with value changes, and zero collection errors. This check does not
measure model improvement or bug-finding, because it used reference code.
A one-step model smoke run passed as job `7512248` (exit code 0). Two of its
four candidate programs were not parseable, so only two yielded execution
feedback.

## Fixed 64-task development set

Both matched training runs reached step 32 and exported final coder weights.
The figures below come from each run's `eval/step-32.json`, with the corrected
in-process `check(candidate)` harness.

| Arm | Greedy pass@1 | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Code only | 38/64 (59.4%) | 63.1% | 51/64 (79.7%) |
| Code + adaptive runtime | 40/64 (62.5%) | 63.9% | 54/64 (84.4%) |

Paired tasks: adaptive alone solves 2 greedy tasks and 3 pass@8 tasks;
code alone solves none of those. This is a development-set signal, not a
validated gain. Training jobs: code `7512552`, adaptive `7512553`.

## Training diagnostics

The mean attack rate over 32 steps was 0.370 for code-only and 0.392 for
adaptive runtime. Mean valid tests per generated set were 6.76 and 6.78;
mean tester rewards were 0.292 and 0.294. In the adaptive arm's 128 problem
exposures, 20 had no parseable candidate, 4 had a selected exception, and 79
had a selected value change. Mean feedback length was 42.4 tokens. Adaptive
probe selection did not increase the observed exception count relative to the
prior compact-runtime study (7/128); the protocol differs, so this is a
descriptive comparison only.

## Independent validation on the other 478 tasks

The remaining 478 validation tasks were evaluated with the corrected
`scripts/lfm_eval_full_val.py --subset other478` harness. PACE jobs adaptive
`7512870` and code-only `7513085` both completed with exit code 0. Both arms
scored the same 478 task IDs, and the reference solution passed the harness
on the same 447/478 tasks. These figures are from each arm's `summary.json`;
`tasks.jsonl` contains 478 records per arm.

| Arm | Greedy pass@1, 1024 tokens | Sampled pass@1 | Pass@8 | Greedy pass@1, 4096 tokens |
| --- | ---: | ---: | ---: | ---: |
| Code only | 339/478 (70.92%) | 69.56% | 396/478 (82.85%) | 347/478 (72.59%) |
| Code + adaptive runtime | 337/478 (70.50%) | 70.08% | 396/478 (82.85%) | 338/478 (70.71%) |

Adaptive runtime loses two net greedy solves at 1,024 tokens: it alone solves
9 tasks, while code-only alone solves 11. Pass@8 is tied; each arm alone
solves four tasks. Sampled pass@1 is 0.52 percentage points higher for the
adaptive arm, while greedy pass@1 at 4,096 tokens is 1.88 points lower. The
64-task development-set advantage therefore did not reproduce as a consistent
improvement on the independent set.

On the 136 HumanEval+ tasks, greedy pass@1 is 71.32% for adaptive and 72.06%
for code-only. On the 342 MBPP+ tasks it is 70.18% and 70.47%. Pass@8 is
identical within both benchmarks: 86.03% for HumanEval+ and 81.58% for MBPP+.

The observed increase in training attack rate is a tester-side diagnostic,
not evidence that coder quality improved. More work is needed on the 20/128
unparseable candidate exposures and on probes that reach meaningful failures.
