# Small-bank mutation selection before full runtime training

## Why this bank

The previous 16-question fixed bank had only four selected candidates with failures on the provided reference tests, and the first E5 draft plus an equal-budget second pass already attacked all four. On 2026-12-03, a new bank was generated from fixed KodCode rows 16–95, disjoint from the old rows 0–15. The same v3 code-only coder checkpoint generated two samples per question (temperature 0.7, top-p 0.95, seed 2026, 1,024 output tokens). The 80 question IDs are unique. Forty-five of 160 coder samples stopped at the output length limit.

The first 48 new rows were reserved for **development candidate selection**. Reference tests selected the more failure-prone parseable sample there, with a maximum of 16 faulty tasks (13 were available). The remaining 32 rows were reserved for **selection-held-out checking**: the first parseable coder sample was used without looking at its reference-test outcome. Both ranges are part of the earlier 128-question coder training file; the latter is independent of this candidate-selection step, **not** an independent coder generalization benchmark.

## Candidate and mutation gates

Of the 80 new tasks, 64 had at least one parseable coder sample. At least one of the two samples failed a provided reference test on 28 tasks. The fixed development split contained 13 such tasks. Literal test inputs could be extracted from the provided test modules for eight of those 13. In the selection-held-out range, 26 tasks had a parseable candidate and 20 had a literal seed input.

For each seed, a deterministic generator changed one argument to make at most four new calls. The reference answer was not included in tester prompts. This gate executed each call on both the reference and selected candidate; a raw difference requires the reference to return normally and the candidate to return a different value or raise. Raw differences occurred on five development tasks and eight selection-held-out tasks. The exact candidate records and mutation outcomes are in [`results/runtime-v7/`](results/runtime-v7/).

Reference-runnable does not imply valid under the task specification. **Before the selection-model outputs were available**, all 13 tasks with raw differences were reviewed against their descriptions and signatures. Some mutations broke sorted-array requirements, changed array length without updating `n`, or fell under contradictory task wording. The conservative [locked review](results/runtime-v7/mutation-hit-review.json) accepts differences on only two development tasks and five selection-held-out tasks. The upcoming four-choice model comparison includes only records with four distinct mutations: eight development tasks and 17 selection-held-out tasks, of which respectively two and three have an accepted difference available. This small valid ceiling limits statistical power.

## Matched selector result

Pending PACE job `7524643`. Both arms see the same four mutated inputs and make one deterministic LFM3 choice per task. The runtime arm also sees bounded candidate-only execution observations for those four inputs; the control does not. Candidate probes are collected once for both arms and never reveal reference outputs. Compare valid choices, reference-runnable choices, raw differences, and differences accepted by the locked semantic review separately for development and selection-held-out tasks. These are tester-selection diagnostics, not coder pass@1/pass@8 or evidence of training gains.

PACE jobs: candidate generation `7524435`, candidate audit `7524438`, mutation ceiling `7524542`, selector `7524643`. Raw coder text and full logs remain on PACE in `artifacts/runtime-study-v7/`.
