# Final full-KodCode run: completed and verified

The final LFM3-1.7B code-only tester run finished on PACE on 2026-12-05. Training source commit: `5b8f5ccdc0cab759055d2f105627850c88c5167d`. Slurm jobs `7565641` (through step 800), `7565642` (resume through step 1614), corrected 542-task evaluation `7565703`, and artifact verification `7565860` all completed with exit code 0. The verifier reports `passed: true` for every listed check. The two training jobs recorded all steps 1–1614 without gaps or duplicates, with `resume_from` steps 0 and 800.

## Why this recipe

The earlier matched 542-task code-only versus runtime-context comparison had identical greedy pass@1 (72.14%). Code-only was higher on sampled pass@1 (72.86% versus 71.26%) and pass@8 (83.95% versus 82.29%). The comparison-gap input pilot used the same candidate-selection rule and four input proposals per task for its runtime and no-runtime arms; its reviewed-valid attacked-task counts were 3/8 versus 4/8 in development and 3/17 versus 3/17 in selection-held-out. Raw program differences were recorded separately from spec-valid differences. The revised selection rule's effect cannot be attributed to runtime. Therefore the selected final recipe used code-only tester context, grid-mean tester reward (`tester_target_weight=0`), and the previously validated full-data settings. See `LFM3_RUNTIME_V9_COMPARISON_GAP.md` and its raw and semantic-review JSON files. These observations do not prove runtime feedback can never help.

## Final corrected evaluation

The corrected harness executed the tests and `check(candidate)` on all 542 validation tasks (164 HumanEval+, 378 MBPP+). It generated one greedy output and eight sampled outputs per task for pass@1/pass@8. The final run obtained:

| Metric | Final code-only run | Prior code-only run | Prior runtime run |
| --- | ---: | ---: | ---: |
| Greedy pass@1 | 75.83% (411/542) | 72.14% (391/542) | 72.14% (391/542) |
| Sampled pass@1 | 73.73% | 72.86% | 71.26% |
| pass@8 | 83.58% (453/542) | 83.95% (455/542) | 82.29% (446/542) |

The final versus prior code-only run gained 35 greedy tasks and lost 15, a net +20/542 (+3.69 percentage points), while pass@8 lost a net 2/542 (−0.37 points). These are *separate training runs with the same selected recipe*; their difference includes run variability and does not isolate a runtime effect. The matched prior code-only versus runtime comparison remains the relevant runtime-context ablation. `scripts/compare_corrected_542.py` rejects mismatched task IDs and saves the paired counts in `eval-full-corrected/paired_comparison.json`. The in-training 64-task evaluations were process monitors, not the reported full benchmark.

## Config, logs, metrics, and checkpoint

PACE repository: `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo`.

Output directory: `artifacts/final-code-full-2026-12-05/` under that repository.

The only retained complete checkpoint is `artifacts/final-code-full-2026-12-05/ckpt/step-1614/` (38.683 GiB, `COMPLETE` contains `1614`). The step-800 checkpoint was removed before the final save; a directory listing and the verifier both confirmed exactly one checkpoint. Scratch had 45.07 GiB free after completion.

The output directory contains `run_manifest.json` (exact command, source commit, seed, model/data/source SHA-256, and job IDs), `protocol.json`, `package_versions.json`, `metrics.jsonl`, `samples_step1.json`, per-step `eval/`, corrected `eval-full-corrected/final/{summary.json,tasks.jsonl}`, `eval-full-corrected/paired_comparison.json`, `FINAL_RUN_VERIFICATION.json`, and `FINAL_RUN_REPORT.md`. Slurm logs are `artifacts/setup/lfm-runtime-smoke-{7565641,7565642}.log`, `lfm-evalfull-7565703.log`, and `verify-final-7565860.log`.

Small reviewable copies of the final summary, all 542 task records, paired comparison, verification, manifest, and report are tracked under `report/jack-final-code-full-corrected/step1614/` on Jack's branch.

The training configuration was seed 42, all 9,684 KodCode problems, 1,614 steps, rollout n=8, six problems per step, micro-batch 2, learning rate 1e-6, beta 0.001, 1,024 output tokens, and internal evaluations every 100 steps and at the end. `run_manifest.json` records the exact arguments and 201 installed package versions are saved separately. The final verification checked all 1,614 metric steps, protocol, source file hashes, saved package versions, checkpoint contents/count, final internal evaluation, resume point, both training logs, evaluation log, and corrected 542-task result.

A local light backup of the config, metrics, logs, task-level evaluation and verification (34 files, 117.6 MiB, with SHA-256 manifest) is at `/Users/jackli/Documents/ChatGPT/ECE 6257/runtime-feedback/final-run-backup-2026-12-05/`. The 38.683 GiB checkpoint remains only on PACE; the local backup does not include another checkpoint.

## Storage actions

Before training, five older model exports (70 files) and three early run directories (54 files) were copied to local archives and compared file-by-file with SHA-256 before their Scratch copies were removed. Archive manifests are under `/Users/jackli/Documents/ChatGPT/ECE 6257/runtime-feedback/archive-v2-v3/` and `/Users/jackli/Documents/ChatGPT/ECE 6257/runtime-feedback/archive-early-runs/`. Rebuildable package caches and an unrelated downloadable OLMo 7B Hugging Face cache were cleared to make space. Historical complete checkpoints were left untouched.
