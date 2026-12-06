# Jack runtime evaluation (December 6, 2026)

## Values for the December 5 meeting table

| System | Greedy pass@1 | Sampled pass@1 | Pass@8 | mut@1 | mut@2 | mut@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Runtime LFM3, one attempt | 72.14% | 71.26% | 82.29% | **16.54%** | **17.18%** | **17.18%** |
| Runtime LFM3, two attempts (failing-test feedback, same-run blind comparison) | **74.54%** | **74.91%** | **84.87%** | N/A | N/A | N/A |

The one-attempt coder results above agree with the corrected 542-task evaluation at `report/jack-runtime-full-corrected/step1614/summary.json`. The displayed two-attempt scores are from the newer single run containing both blind and failing-test feedback conditions. It used the same 542 first-turn tasks and tester decisions for both conditions. The earlier standalone failing-test run scored 74.54% / 74.84% / 84.69%; slight sampled differences are generation variation across runs. **The mutation values in this top table use the team's tester protocol**, described below, and supersede the adapted one-assertion values for the meeting table.

## Tester mutation score using the team's table protocol

| Tester | Mut@1 | Mut@2 | Mut@5 | Functions with ≥1 valid assertion (@1 / @2 / @5) | Valid / submitted assertions (@5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jack Runtime GRPO tester | 16.54% | 17.18% | 17.18% | 73 / 76 / 76 | 1,545 / 7,502 |

This uses the exact evaluator and profiler source from `origin/lfm3-ast-runtime-feedback`: five greedy queries, up to eight top-level assertions per response, previous outputs shown before later queries, the pinned 200-function ULT Lite dataset, and up to four deterministic AST mutants per function. The untrained LFM3 row in the teammate screenshot (10.33% / 18.96% / 21.39%) matches the published team summary, confirming the source protocol. Their common scored set contains 196 functions. Jack's response caused one additional 30-second measurement timeout on task `6182` at all three query prefixes, so Jack's values above are the per-function mean over the **195 successfully scored functions shared with that set**. The 195-function row is close in protocol but not a strictly identical denominator to the teammates' published 196-function rows. The timeout and all individual measurements remain in the saved records. These are bounded ULT Lite AST mutation scores, not official Cosmic-Ray ULT scores.

## Same-run two-attempt comparison (542 tasks)

| Metric | Attempt 1 | Attempt 2: blind retry | Attempt 2: failing-test feedback | Feedback minus blind |
| --- | ---: | ---: | ---: | ---: |
| Greedy pass@1 | 72.14% | 73.06% | 74.54% | +1.48 pp |
| Sampled pass@1 (8 samples) | 71.26% | 72.60% | 74.91% | +2.31 pp |
| Pass@8 | 82.29% | 83.39% | 84.87% | +1.48 pp |

Blind retry was triggered by the same tester flags but did not show failing tests to the coder. This is a *within-checkpoint, same-first-turn* comparison of feedback content. The paired task bootstrap 95% intervals for feedback minus blind were [+0.37, +2.77] pp, [+1.45, +3.16] pp, and [+0.37, +2.77] pp respectively. The failing-test prompt fit the 2,048-token budget for 966 retries; the shorter blind prompt allowed 981 retries. For equal retry count, the 15 blind-only retries were reverted to their first-turn outcomes in the comparison. This did not change any of the three aggregate blind scores. Scores are based on one seeded run, so repeated runs would help assess stability.

The earlier adapted ULT Lite diagnostic below used **one sampled assertion per query**, which differs from the team's tester protocol. It is retained for the code-only ablation and should not be placed in the team table. Both systems in that diagnostic received the same dataset, prompt, generation settings, round seeds, mutation method, and time limit. One task timed out for both systems and counted as zero in the 200-task macro average.

## Earlier independent code-only comparison

| Evaluation | Runtime | Code-only | Runtime minus code-only |
| --- | ---: | ---: | ---: |
| Two-attempt greedy pass@1 (542 tasks) | 74.54% | 77.12% | -2.58 pp |
| Two-attempt sampled pass@1 (8 samples) | 74.84% | 77.61% | -2.77 pp |
| Two-attempt pass@8 | 84.69% | 87.82% | -3.14 pp |
| Adapted ULT Lite mut@1 (200 tasks) | 8.38% | 7.50% | +0.88 pp |
| Adapted ULT Lite mut@2 (200 tasks) | 8.67% | 8.25% | +0.42 pp |
| Adapted ULT Lite mut@5 (200 tasks) | 9.88% | 9.13% | +0.75 pp |

The two-attempt procedure uses one greedy plus eight sampled first-turn coder outputs per task, eight tester test sets per task, and a 4,096-token second-turn limit. A second attempt is made when valid tester tests flag a candidate. Both runs used the same evaluator and 542 tasks. These values are from the earlier standalone failing-test runtime run and the code-only control, not from the newer single-run blind comparison above. The runtime model improved over its own first-turn results (greedy 72.14% to 74.54%; sampled 71.22% to 74.84%; pass@8 82.29% to 84.69%) but finished below the code-only model. The paired task bootstrap 95% intervals for runtime minus code-only were [-5.54, +0.37] pp, [-4.68, -0.92] pp, and [-5.35, -1.11] pp respectively. One pair of trained checkpoints cannot isolate runtime feedback from all training variation.

For the adapted mutation score, the paired task bootstrap 95% intervals for runtime minus code-only were [-2.21, +4.04] pp at one query, [-2.58, +3.42] pp at two queries, and [-2.38, +3.92] pp at five queries. These include zero, so the observed positive differences are inconclusive. Valid assertions were 49/199, 97/398, and 230/995 for runtime, versus 39/199, 80/398, and 192/995 for code-only, at one, two, and five queries. Runtime functions with at least one valid assertion were 49 / 49 / 56 at one / two / five queries. Task `10167` timed out at the 120-second sandbox limit in both runs. At five queries, 148/200 runtime tasks and 168/200 code-only tasks repeated the same test in all five rounds; low test diversity limits this measure.

## Reproduction and evidence

- PACE project: `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo`.
- Models: `artifacts/lfm-dual-runtime-full-mb2/ckpt/step-1614/{coder,tester}` and `artifacts/lfm-dual-code-full-mb2/ckpt/step-1614/{coder,tester}`.
- Two-attempt jobs: runtime `7586387`, code-only `7586492`; both completed with exit code 0. Source: `scripts/lfm_eval_feedback.py` and `scripts/lfm_eval_feedback.sbatch`. Results: `report/jack-two-turn-2026-12-06/{runtime,code-control}/{summary.json,records.jsonl}` and `paired_comparison.json`. Each run contains 542 tasks and 4,878 candidate records.
- Same-run blind and failing-test job: `7593614`, completed with exit code 0. Results: `report/jack-two-turn-2026-12-06/runtime-matched-both/{summary.json,records.jsonl,feedback_vs_blind.json}`. It contains 542 tasks and 9,756 records across two conditions. A previous independent blind-only run `7593259` is retained at `report/jack-two-turn-2026-12-06/runtime-blind/` as an audit record; first-turn results differed for three candidates across two tasks, so use the same-run comparison above for feedback attribution.
- Team-protocol tester job: `7594330`, completed with exit code 0 on an H100. Original evaluator, profiler, and measurement source are saved under `scripts/team_ult_eval/`; the job wrapper is `scripts/lfm_eval_tester_ult_team.sbatch`. Results and all 200 per-task records at queries 1, 2, and 5 are in `report/jack-team-ult-2026-12-06/runtime/`; the matched summary is `summary-matched.json`, computed with `scripts/summarize_team_ult.py` and `team_reference_summary.json`. Task `6182` timed out at 30 seconds in all three prefixes. The initial queued H200 job `7594292` was cancelled before starting and did not generate results.
- Adapted mutation jobs: runtime `7586501`, code-only `7586502`; both completed with exit code 0. Source: `scripts/lfm_ult_mutk.py`, `scripts/lfm_ult_mutk.sbatch`, `scripts/ult_measure.py`, and `scripts/study_evaluation.py`. Results: `report/jack-ult-mutk-2026-12-06/{runtime-v3,code-control-v3}/{summary.json,task_scores.jsonl,generations.jsonl}` and `paired_comparison_v3.json`. Each run contains 200 task records and 1,000 generated responses.
- Mut@2 rescoring jobs: runtime `7593263`, code-only `7593264`; both completed with exit code 0. They reused the first two queries from the v3 saved generations. Source: `scripts/lfm_ult_mut2_rescore.py` and `.sbatch`. Results: `report/jack-ult-mutk-2026-12-06/{runtime-mut2,code-control-mut2}/{summary.json,task_scores.jsonl}` and `paired_comparison_mut2.json`.
- Slurm stdout and resource-use logs for all eight evaluation and rescoring jobs are saved in `report/jack-dec6-job-logs/`.
- ULT Lite dataset SHA-256: `76e023e49b3659f224ab64af56cee783212eff50ac405008976a72c37f02724c`. The earlier adapted diagnostic sampled at temperature 0.7, top-p 0.95, maximum 1,024 tokens per query, with independent fixed seeds 2027 through 2031. Earlier v2 mutation runs reused randomness between rounds and are retained as pilot records; use v3 only for that adapted diagnostic. **For the team table, use the greedy team-protocol results above.**

To recompute paired comparisons from saved records:

```bash
python scripts/compare_two_turn.py --runtime report/jack-two-turn-2026-12-06/runtime --code report/jack-two-turn-2026-12-06/code-control --output report/jack-two-turn-2026-12-06/paired_comparison.json
python scripts/compare_runtime_retry.py --feedback report/jack-two-turn-2026-12-06/runtime-matched-both --blind report/jack-two-turn-2026-12-06/runtime-matched-both --output report/jack-two-turn-2026-12-06/runtime-matched-both/feedback_vs_blind.json
python scripts/compare_ult_mutk.py --runtime report/jack-ult-mutk-2026-12-06/runtime-v3 --code report/jack-ult-mutk-2026-12-06/code-control-v3 --output report/jack-ult-mutk-2026-12-06/paired_comparison_v3.json
python scripts/compare_ult_mutk.py --runtime report/jack-ult-mutk-2026-12-06/runtime-mut2 --code report/jack-ult-mutk-2026-12-06/code-control-mut2 --rounds 2 --output report/jack-ult-mutk-2026-12-06/paired_comparison_mut2.json
python scripts/summarize_team_ult.py --run report/jack-team-ult-2026-12-06/runtime --reference-summary report/jack-team-ult-2026-12-06/team_reference_summary.json
```
