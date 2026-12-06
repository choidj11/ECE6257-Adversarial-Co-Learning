# Jack runtime evaluation (December 6, 2026)

## Values for the December 5 meeting table

| System | Greedy pass@1 | Sampled pass@1 | Pass@8 | mut@1* | mut@5* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime LFM3, one attempt | 72.14% | 71.26% | 82.29% | **8.38%** | **9.88%** |
| Runtime LFM3, two attempts | **74.54%** | **74.84%** | **84.69%** | N/A | N/A |

The one-attempt coder results above are from the corrected 542-task evaluation at `report/jack-runtime-full-corrected/step1614/summary.json`. The two-attempt results below come from an independent 542-task evaluation with tester-generated tests. The sampled first-turn score in that two-attempt run was 71.22%; the slight difference from the one-attempt run is sampling variation.

`*` **Adapted ULT Lite mutation score, not the official UnLeakedTestBench/Cosmic-Ray score.** The project did not have a shared mut@1/mut@5 evaluation script. We used the fixed 200-function ULT Lite subset, five sequential queries with at most one assertion per query, and the repository's deterministic maximum-four AST mutants per function. The score is the mean per-task fraction of mutants killed. Both systems received the same dataset, prompt, generation settings, round seeds, mutation method, and time limit. One task timed out for both systems and counts as zero in the 200-task macro average. These numbers should only be placed alongside other systems evaluated with this same script and protocol.

## Matched code-only comparison

| Evaluation | Runtime | Code-only | Runtime minus code-only |
| --- | ---: | ---: | ---: |
| Two-attempt greedy pass@1 (542 tasks) | 74.54% | 77.12% | -2.58 pp |
| Two-attempt sampled pass@1 (8 samples) | 74.84% | 77.61% | -2.77 pp |
| Two-attempt pass@8 | 84.69% | 87.82% | -3.14 pp |
| Adapted ULT Lite mut@1 (200 tasks) | 8.38% | 7.50% | +0.88 pp |
| Adapted ULT Lite mut@5 (200 tasks) | 9.88% | 9.13% | +0.75 pp |

The two-attempt procedure uses one greedy plus eight sampled first-turn coder outputs per task, eight tester test sets per task, and a 4,096-token second-turn limit. A second attempt is made when valid tester tests flag a candidate. Both runs used the same evaluator and 542 tasks. The runtime model improved over its own first-turn results (greedy 72.14% to 74.54%; sampled 71.22% to 74.84%; pass@8 82.29% to 84.69%) but finished below the matched code-only model. The paired task bootstrap 95% intervals for runtime minus code-only were [-5.54, +0.37] pp, [-4.68, -0.92] pp, and [-5.35, -1.11] pp respectively. One pair of trained checkpoints cannot isolate runtime feedback from all training variation.

For the adapted mutation score, the paired task bootstrap 95% intervals for runtime minus code-only were [-2.21, +4.04] pp at one query and [-2.38, +3.92] pp at five queries. These include zero, so the observed positive differences are inconclusive. Valid assertions were 49/199 and 230/995 for runtime, versus 39/199 and 192/995 for code-only, at one and five queries. Task `10167` timed out at the 120-second sandbox limit in both runs. At five queries, 148/200 runtime tasks and 168/200 code-only tasks repeated the same test in all five rounds; low test diversity limits this measure.

## Reproduction and evidence

- PACE project: `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo`.
- Models: `artifacts/lfm-dual-runtime-full-mb2/ckpt/step-1614/{coder,tester}` and `artifacts/lfm-dual-code-full-mb2/ckpt/step-1614/{coder,tester}`.
- Two-attempt jobs: runtime `7586387`, code-only `7586492`; both completed with exit code 0. Source: `scripts/lfm_eval_feedback.py` and `scripts/lfm_eval_feedback.sbatch`. Results: `report/jack-two-turn-2026-12-06/{runtime,code-control}/{summary.json,records.jsonl}` and `paired_comparison.json`. Each run contains 542 tasks and 4,878 candidate records.
- Adapted mutation jobs: runtime `7586501`, code-only `7586502`; both completed with exit code 0. Source: `scripts/lfm_ult_mutk.py`, `scripts/lfm_ult_mutk.sbatch`, `scripts/ult_measure.py`, and `scripts/study_evaluation.py`. Results: `report/jack-ult-mutk-2026-12-06/{runtime-v3,code-control-v3}/{summary.json,task_scores.jsonl,generations.jsonl}` and `paired_comparison_v3.json`. Each run contains 200 task records and 1,000 generated responses.
- Slurm stdout and resource-use logs for all four jobs are saved in `report/jack-dec6-job-logs/`.
- ULT Lite dataset SHA-256: `76e023e49b3659f224ab64af56cee783212eff50ac405008976a72c37f02724c`. Sampling: temperature 0.7, top-p 0.95, maximum 1,024 tokens per query, independent fixed seeds 2027 through 2031. Earlier v2 mutation runs reused randomness between rounds and are retained as pilot records; **use only v3 values above**.

To recompute paired comparisons from saved records:

```bash
python scripts/compare_two_turn.py --runtime report/jack-two-turn-2026-12-06/runtime --code report/jack-two-turn-2026-12-06/code-control --output report/jack-two-turn-2026-12-06/paired_comparison.json
python scripts/compare_ult_mutk.py --runtime report/jack-ult-mutk-2026-12-06/runtime-v3 --code report/jack-ult-mutk-2026-12-06/code-control-v3 --output report/jack-ult-mutk-2026-12-06/paired_comparison_v3.json
```
