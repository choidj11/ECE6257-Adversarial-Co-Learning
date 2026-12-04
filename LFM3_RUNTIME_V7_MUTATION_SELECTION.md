# Small-bank mutation selection before full runtime training

## Why this bank

The previous 16-question fixed bank had only four selected candidates with failures on the provided reference tests, and the first E5 draft plus an equal-budget second pass already attacked all four. On 2026-12-03, a new bank was generated from fixed KodCode rows 16–95, disjoint from the old rows 0–15. The same v3 code-only coder checkpoint generated two samples per question (temperature 0.7, top-p 0.95, seed 2026, 1,024 output tokens). The 80 question IDs are unique. Forty-five of 160 coder samples stopped at the output length limit.

The first 48 new rows were reserved for **development candidate selection**. Reference tests selected the more failure-prone parseable sample there, with a maximum of 16 faulty tasks (13 were available). The remaining 32 rows were reserved for **selection-held-out checking**: the first parseable coder sample was used without looking at its reference-test outcome. Both ranges are part of the earlier 128-question coder training file; the latter is independent of this candidate-selection step, **not** an independent coder generalization benchmark.

## Candidate and mutation gates

Of the 80 new tasks, 64 had at least one parseable coder sample. At least one of the two samples failed a provided reference test on 28 tasks. The fixed development split contained 13 such tasks. Literal test inputs could be extracted from the provided test modules for eight of those 13. In the selection-held-out range, 26 tasks had a parseable candidate and 20 had a literal seed input.

For each seed, a deterministic generator changed one argument to make at most four new calls. The reference answer was not included in tester prompts. This gate executed each call on both the reference and selected candidate; a raw difference requires the reference to return normally and the candidate to return a different value or raise. Raw differences occurred on five development tasks and eight selection-held-out tasks. The exact candidate records and mutation outcomes are in [`results/runtime-v7/`](results/runtime-v7/).

Reference-runnable does not imply valid under the task specification. **Before the selection-model outputs were available**, all 13 tasks with raw differences were reviewed against their descriptions and signatures. Some mutations broke sorted-array requirements, changed array length without updating `n`, or fell under contradictory task wording. The conservative [locked review](results/runtime-v7/mutation-hit-review.json) accepts differences on only two development tasks and five selection-held-out tasks. The upcoming four-choice model comparison includes only records with four distinct mutations: eight development tasks and 17 selection-held-out tasks, of which respectively two and three have an accepted difference available. This small valid ceiling limits statistical power.

## Matched selector result

Both arms see the same four mutated inputs and make one deterministic LFM3 choice per task. The runtime arm also sees bounded candidate-only execution observations for those four inputs; the control does not. Candidate probes are collected once for both arms and never reveal reference outputs. There were 25 records with four options, 25/25 nonempty clues, zero feedback collection errors, and a mean clue length of 76.72 tokens.

The first unconstrained one-letter run (PACE job `7524643`) was dominated by a format failure: with a 16-token output limit, LFM3 usually started an explanation such as “We need to choose...” without issuing A–D. On development tasks, the control returned 0/8 valid choices and runtime 3/8; on selection-held-out tasks, 1/17 and 4/17. Runtime selected two raw discriminating inputs on development tasks 4 and 30, but both tasks' options had already been rejected by the locked semantic review. Neither arm selected a valid reviewed difference on either split. The exact outputs are in [`selection-unconstrained.json`](results/runtime-v7/selection-unconstrained.json). This run cannot establish a runtime benefit.

A second run used the same bank, options, prompts, candidate traces, and model checkpoint, with vLLM guided decoding restricted to `A`, `B`, `C`, or `D` (PACE job `7525445`). This repaired the mechanical output-format problem; it is a revised protocol, not an independent replication. All 25 choices in each arm had valid A–D output.

| Split | Tasks with four options | Arm | Reference-runnable choices | Raw reference–candidate differences | Differences accepted by locked review |
| --- | ---: | --- | ---: | ---: | ---: |
| Development | 8 | No runtime clue | 7 | 5 | **2** (tasks 25, 43) |
| Development | 8 | Candidate runtime clue | 7 | 4 | **1** (task 43) |
| Selection-held-out | 17 | No runtime clue | 16 | 1 | **1** (task 68) |
| Selection-held-out | 17 | Candidate runtime clue | 16 | 1 | **1** (task 68) |

The raw development hits include invalid or ambiguous inputs identified before this selector run: task 4 violates equal-length sorted arrays, task 30 mismatches `n` and the number of weights, and task 2's description mentions a parameter absent from its signature. The two arms chose the same option on 4/8 development tasks and 14/17 selection-held-out tasks. Exact responses and per-task scores: [`selection-constrained.json`](results/runtime-v7/selection-constrained.json).

**Decision:** No measured runtime-feedback advantage survived the equal-budget, constrained-output comparison. The development arm was one accepted hit worse, and the selection-held-out arms tied. The sample has only two development and three selection-held-out tasks with a reviewed valid difference among the four options, so it is underpowered for subtle effects. Do not start a large coder–tester training run on this selector. A next small diagnostic would need a wider pool of valid, discriminating input mutations and a contract checker that rejects malformed candidate inputs *before* prompting the tester. It should also compare against ordinary independent resampling under the same model and execution budgets. The present results are tester-selection diagnostics, not coder pass@1/pass@8 or evidence of training gains.

PACE jobs: candidate generation `7524435`, candidate audit `7524438`, mutation ceiling `7524542`, unconstrained selector `7524643`, constrained selector `7525445` (all completed). Raw coder text and full logs remain on PACE in `artifacts/runtime-study-v7/`.
