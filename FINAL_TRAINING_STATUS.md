# Final full-KodCode training: launch record

Launched on PACE on 2026-12-05 using training source commit `5b8f5cc`. The latest branch also contains the later verification script. This file records the launch, not final scores.

## Decision

The matched 542-task full-data control had identical greedy pass@1 for code-only and runtime feedback (72.14%). Code-only had higher sampled pass@1 (72.86% vs 71.26%) and pass@8 (83.95% vs 82.29%). The comparison-gap pilot also found no reviewed-valid *task* gain from runtime over the same input-selection policy without runtime values. Thus this final run uses code-only tester context, grid-mean tester reward (`tester_target_weight=0`), and otherwise matched 9,684-problem settings. This is a selection based on observed runs; it does not establish that runtime feedback never helps.

The pilot used one shared candidate seed execution and four proposed inputs per task in every arm. The old control and the new input-selection policy are separate comparisons; any difference between them is attributable to the selection policy, not runtime. See `LFM3_RUNTIME_V9_COMPARISON_GAP.md` and its raw and semantic-review JSON files.

## Jobs and files

PACE repository: `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo`

Output: `artifacts/final-code-full-2026-12-05`

| Stage | Slurm job | Dependency |
| --- | ---: | --- |
| Train through step 800 | 7565641 | Running at launch |
| Resume through step 1614 | 7565642 | After job 7565641 succeeds |
| Corrected 542-task evaluation | 7565703 | After job 7565642 succeeds |
| Final artifact verification | 7565860 | After job 7565703 succeeds |

Training uses seed 42, 1,614 steps, rollout n=8, six problems/step, micro-batch 2, learning rate 1e-6, beta 0.001, 1,024 output tokens, and evaluations every 100 steps and at the end. The first job saves a complete checkpoint at step 800. The second job resumes from it, removes it before writing step 1614, and leaves exactly one complete checkpoint in the final run. No stage/best/final copies are retained concurrently.

The output directory contains `run_manifest.json` (exact command, source commit, model/data/source SHA-256 and job IDs), `package_versions.json`, `protocol.json`, `metrics.jsonl`, `eval/`, and the Slurm logs in `artifacts/setup/`. On successful completion it will also contain `ckpt/step-1614/`, `eval-full-corrected/final/summary.json`, `FINAL_RUN_VERIFICATION.json`, and `FINAL_RUN_REPORT.md`. The final verifier checks the one-checkpoint rule, all 1,614 steps, logs, hashes, and corrected evaluation task count before marking the run passed.

## Space verification

Scratch quota is 300 GiB. Before launch, free space was 50.22 GiB according to `scripts/check_quota.py`; the training job independently passed its 43 GiB preflight. An additional verified archive move subsequently gave at least 51.53 GiB free. The local archive paths are `/Users/jackli/Documents/ChatGPT/ECE 6257/runtime-feedback/archive-v2-v3` and `/Users/jackli/Documents/ChatGPT/ECE 6257/runtime-feedback/archive-early-runs`. The five old model exports (70 files, 18.63 GiB logical size) and three early run directories (54 files, 19.37 GiB logical size) were copied and compared file-by-file with SHA-256 before their Scratch copies were removed. `MANIFEST.json`, `MANIFEST-first2.json`, and `MANIFEST-third.json` retain checksums. Rebuildable package caches were cleared separately. Historical complete checkpoints were left untouched.

As of the launch check, the first training job had completed 10 steps with no saved checkpoint yet. Final accuracy and verification remain pending until the dependent jobs finish.
