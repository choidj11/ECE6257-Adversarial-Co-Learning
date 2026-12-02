# Runtime-feedback experiment and code-only control

## Corrected full validation (542 tasks)

| Model | Greedy pass@1 | Sampled pass@1 | pass@8 | Greedy 1024-token truncations |
|---|---:|---:|---:|---:|
| Tianyou full-data baseline, step 1614 | 73.43% | 72.42% | 82.47% | 2/542 |
| Jack runtime-feedback run, step 1614 | 72.14% | 71.26% | 82.29% | 165/542 |

The corrected harness executes check(candidate) for HumanEval+ and MBPP+. The earlier 64-task numbers used a harness that did not check correctness and should not be used for model comparison.

The runtime run trained on all 9,684 KodCode problems with seed 42, 1,614 steps, rollout n=8, six problems per step, microbatch 2, and tester context containing candidate code plus runtime feedback. The baseline and runtime runs are not an exact controlled comparison because their training settings also differ.

Among the 542 tasks, the runtime run wins 29 greedy tasks that the baseline misses, but loses 36 baseline successes. Raising the greedy output cap from 1,024 to 4,096 tokens does not change its 72.14% pass@1. Its truncations fall from 165 to 29. Of the 165 tasks truncated at 1,024 tokens, 69 pass even at that cap and 69 pass at 4,096. Truncation is a warning sign, not a sufficient explanation for the score gap.

Training logs show the coder mean output length rising from about 457 tokens in the first 200 steps to 955 in the last 214, while length termination rises from 11.4% to 79.7%. Coder reward rises from 0.710 to 0.821 over the same windows. The rising reward is not evidence of improved held-out correctness.

## Code-only control

Submitted on the same Jack branch with the same train file, seed, step count, rollout settings, microbatch, checkpoint schedule, and corrected 542-task evaluation. The only tester-context change is runtime to code. Training jobs: 7476024 through 7476032. Dependent full evaluation: 7476033. Results will be in artifacts/lfm-dual-code-full-mb2/eval-full-corrected after completion.

Scratch quota is 300 GiB with about 69 GiB free at submission. The code-only run uses a low-space mode that removes the preceding checkpoint before writing its replacement. If a job stops during that write, the control may need to restart. The completed runtime checkpoint remains untouched.
