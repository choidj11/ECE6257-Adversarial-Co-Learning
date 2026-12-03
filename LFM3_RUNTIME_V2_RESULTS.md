# Matched 128-problem runtime-feedback comparison

Code revision: `b4081b3` on `jack/runtime-dual-grpo`. PACE outputs:
`artifacts/runtime-study-v2/{none,code,compact}`.

## Protocol

All three runs start from the same LFM3-1.7B weights and use the same first 128
KodCode training problems, seed 42, 32 GRPO steps, four problems per step, eight
coder/tester samples per problem, micro-batch 8, and a 1,024-token completion
limit. The tester reward uses Code-A1's 8 x 8 code/test grid. The code and
compact-runtime arms additionally blend the grid mean with the reward on the
specific candidate shown to the tester (50/50). The no-context arm keeps the
grid-mean reward. Both context arms select the first parseable coder sample
that defines the requested function, falling back to the first sample.

The compact-runtime arm uses two fixed probes: the first provided probe and a
deterministically chosen boundary-input probe. Its feedback retains a failure
location and one value change, with a 128-token limit; expected answers are
withheld. The code arm uses the same candidate selection and reward but no
execution feedback, making it the direct runtime control.

## Fixed 64-task development set

This is the in-process corrected held-out evaluation (28 HumanEval+ and 36
MBPP+ tasks), using the same seed-2026 task list and executable test harness.
Every arm has the same step-0 score: greedy pass@1 31/64 (48.4%), sampled
pass@1 50.8%, pass@8 46/64 (71.9%).

| Arm | Step-32 greedy pass@1 | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| No context | 38/64 (59.4%) | 61.3% | 51/64 (79.7%) |
| Candidate code | 41/64 (64.1%) | 63.1% | 53/64 (82.8%) |
| Candidate code + compact runtime | 39/64 (60.9%) | 62.5% | 52/64 (81.3%) |

On this small development set, the compact-runtime arm does not beat the
matched code-only arm. One task changes the percentage by 1.56 points, so the
differences need confirmation on the remaining validation tasks.

## Training diagnostics (mean over 32 steps)

| Arm | Attack rate | Valid tests per test set | Tester reward | Tester clipped ratio | Feedback tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| No context | 0.351 | 5.7 | 0.269 | 0.234 | 0 |
| Candidate code | 0.384 | 7.0 | 0.312 | 0.218 | 0 |
| Code + compact runtime | 0.393 | 6.5 | 0.284 | 0.195 | 33.4 |

Runtime feedback collection failed for 20 of 128 problem exposures. Nineteen
exposures had no parseable sample defining the requested function. Value changes
were recorded in 66.4% of exposures and candidate exceptions in 5.5%.
The compact-runtime arm's average full context was 545.9 tokens, compared with
482.5 for code-only. These diagnostics describe the generated training signal;
they do not establish a coder-quality gain.

## Independent validation on the other 478 tasks

The three exported BF16 coder weights were evaluated with
`scripts/lfm_eval_full_val.py --subset other478`. This excludes the 64-task
development set. The evaluator executes `check(candidate)` and scores all 478
tasks in the denominator; 447/478 ground-truth solutions pass this same
harness. Greedy uses a 1,024-token limit; sampled pass@1 and pass@8 use eight
samples per task (temperature 0.7, top-p 0.95, 1,024-token limit).

| Arm | Greedy pass@1 | Sampled pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| No context | 332/478 (69.46%) | 69.95% | 397/478 (83.05%) |
| Candidate code | 336/478 (70.29%) | 69.48% | 396/478 (82.85%) |
| Candidate code + compact runtime | 338/478 (70.71%) | 70.24% | 396/478 (82.85%) |

Against the matched code-only arm, compact runtime adds two net greedy solves
out of 478 (14 tasks solved only by runtime versus 12 solved only by code).
Pass@8 is identical: each arm alone solves six tasks. The sampled pass@1
gain is 0.76 percentage points. These small differences, together with the
opposite greedy ordering on the 64-task development set, do not establish a
reliable coder improvement from runtime feedback.

On HumanEval+ (136 tasks), greedy pass@1 is 69.12%, 74.26%, and 71.32% for
none, code, and compact runtime respectively. On MBPP+ (342 tasks), the
corresponding scores are 69.59%, 68.71%, and 70.47%. The directions differ
by benchmark. These are descriptive subgroup results, not separately tuned
experiments.

PACE jobs `7500507`, `7500509`, and `7500538` completed with exit code 0.
Each output has 478 task records plus `summary.json` under
`artifacts/runtime-study-v2/eval-other478/{none,code,compact}` in the PACE
checkout. The final coder weights remain in the corresponding run directories
with `COMPLETE` markers.

## Interpretation and next experiment

The blended reward and compact failure/value feedback produced usable training
signals, but this comparison does not show a consistent pass@1 or pass@8
benefit over the code-only control. Runtime collection had no usable requested
function in 19/128 exposures and captured an exception in only 7/128; these
limit how often the tester receives a concrete failure clue. A focused next
experiment would improve parseable-candidate coverage and select probes that
reach failing branches, while keeping the same matched code-only control.
