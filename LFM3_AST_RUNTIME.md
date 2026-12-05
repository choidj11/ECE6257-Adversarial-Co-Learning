# LFM3 dual GRPO with AST coverage and runtime values

This experiment tests whether combining two signals helps the tester write more useful assertions during LFM3 co-training. AST labels identify a missed branch direction. Runtime observations show what the selected candidate did on the same probes. The primary comparison is with the existing AST-only arm. Candidate-only and raw arcs are additional matched references. [Coverage results](LFM3_DUAL_COVERAGE.md)

Training and both validations are complete. [Final results and per-task records](LFM3_AST_RUNTIME_RESULTS.md)

## Tester prompt

The trainer selects the first parseable candidate defining the requested function from the eight coder rollouts. It runs the first two available KodCode reference tests for that problem against the candidate in Sandbox Fusion. The combined arm uses [Jack’s runtime profiler](scripts/profile_runtime_probe.py), taken from [commit 7e59f77](https://github.com/choidj11/ECE6257-Adversarial-Co-Learning/commit/7e59f77fce01c855a4056ccbe0f8bc3f2876b1dd). It collects both arcs and runtime observations from those executions.

The prompt contains candidate code, covered and missed arcs, and AST labels for confidently mapped missed directions. Its runtime section prioritizes an exception and a value change from the same probe, then nearby branch state when no change is available. A candidate return is the fallback when there is no exception, branch state, or value change. The observations carry candidate line numbers and probe indices. Reference expected answers, assertion verdicts, and test source are withheld.

The full feedback budget is 384 tokens. Runtime observations use up to one third, with a ceiling of 128 tokens. The AST formatter uses the remaining space. The full tester prompt must still fit the training context. Logs record the number of prompts with visible AST labels or runtime observations and the number of collection errors. The combined profiler reconstructs executed arcs while collecting values, so there can be trace differences relative to the earlier AST collector.

## Training and validation

| Setting | Protocol |
|---|---|
| Training | Base LFM3-1.7B for both policies. One epoch over the same 9,688 KodCode rows in seed-42 order, 2,422 steps, four problems per step, and eight outputs per policy per problem. |
| GRPO | Micro-batch 2, up to 1,024 completion tokens, same Code-A1 reward and Mistake Book as the coverage runs. |
| Coder validation | Corrected 542-task HumanEval+/MBPP+ harness. Greedy pass@1 at 1K and 4K, sampled pass@1 and pass@8, and truncations. |
| Tester validation | Same pinned 200-function ULT Lite split and prompt as the earlier tester comparison. Both policies are frozen for evaluation. The tester generates assertions over five greedy queries, using its previous outputs as context for later queries. Evaluation reports Mut@1, Mut@2, Mut@5, and functions with a reference-valid assertion. Metrics use the common successfully scored tasks and up to four deterministic AST mutants per function. |

The existing tester references are untrained LFM3 and the three final checkpoints from our coverage runs. Tianyou’s plain-dual tester checkpoint was unavailable. Jack’s runtime-only runs used a different training schedule. This experiment can measure the incremental effect of adding runtime observations to AST coverage under our schedule. Establishing an interaction between the two signals would also require a runtime-only arm with this schedule and repeated training seeds.

## Checkpoints and job flow

A one-step H200 preflight gates training. Training is split at step 1,211 to fit the cluster wall-clock limit. The first allocation saves both policies, optimizer state, RNG state, and the Mistake Book. The second requires that complete checkpoint and continues to step 2,422. To fit Scratch quota, it saves both final policy weights and keeps the full midpoint checkpoint for recovery. Coder and tester validation read the final checkpoint and verify its completion marker.

The jobs write to `artifacts/lfm3-kodcode-ast-runtime/`. The submission manifest records job IDs in `jobs.tsv`. The final CPU job writes `LFM3_AST_RUNTIME_RESULTS.md` after both validators finish. Existing per-task control records stay in `artifacts/lfm3-kodcode-coverage-mb2/tester-ult/`.

| Stage | Slurm job |
|---|---:|
| One-step H200 preflight | 7556849 |
| Training through step 1,211 | 7556850 |
| Resume through step 2,422 | 7556851 |
| Full coder validation | 7556852 |
| Tester validation through query 2 | 7556853 |
| Tester validation through query 5 | 7556854 |
| Markdown comparison | 7556855 |

Preflight `7556849` completed one optimizer step on an H200. All four problems had a parseable candidate and a visible runtime observation, three had a visible AST label, and collection reported zero errors. Peak PyTorch allocation was 68.47 GiB. Slurm started the first training segment on Dec. 4 at 7:59 p.m. EST.

## Reproduction

Use the existing shared GRPO runtime, Sandbox Fusion setup, and benchmark files. For tester validation, use `datasets/ULT_Lite.jsonl` from UnLeakedTestBench commit `d992b2d95ff0bececa90bfccd1ea683a3a2bea18` at `artifacts/lfm3-kodcode-coverage-mb2/tester-ult/ULT_Lite.jsonl`.

```bash
bash scripts/submit_lfm_ast_runtime.sh
```

The local synthetic probe check verified covered and missed arcs, a labeled condition, runtime state, budget trimming, and exclusion of the expected answer. The GPU preflight covers the normal trainer entry point.
