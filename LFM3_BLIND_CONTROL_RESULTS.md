# LFM3-1.7B blind-feedback training control

Date: 2026-12-04 to 2026-12-05.
Follow-up to `LFM3_DUAL_FEEDBACK_RESULTS.md` and `LFM3_FEEDBACK_MATCHED_RESULTS.md`.

Question: the dual + feedback run trains the coder on about 75% more samples per step, all of them second turns. Does its better use of test feedback come from the test information it was trained on, or just from training extra second turns? The blind control repeats that run exactly. The only change is the second-turn message, which shows no tests:

> Your code may contain bugs. Review it against the question and fix any mistakes. Output the complete corrected function in one ```python ... ``` code block.

The same codes are chosen (valid turn-1 code that fails valid tester tests), with the same number of samples and the same reward.

## Summary

1. **Single-turn: all four trained coders are tied.** The blind coder scores 73.4% greedy and 84.3% pass@8, against 72.9–73.8% and 82.5–83.9% for the others.
2. **About 40% of the feedback coder's advantage comes from training extra second turns, and about 60% from the test information.** On identical flagged code with the same test feedback, average fix rates are 19.7% for plain dual, 29.4% for blind and 42.2% for dual + feedback. Blind is 7–13 pp above plain dual and 11–15 pp below dual + feedback on every pool, and all those CIs exclude 0. Coder-only (26.8%) is close to blind.
3. **The blind coder breaks correct code less often than the feedback coder**: 7.6–10.0% against 13.3–25.4%, about the same as coder-only.
4. **With its own code and the test feedback, the blind coder ends at 77.0% sampled pass@1.** Plain dual reaches 75.4% and dual + feedback 79.3%. For the blind coder, feedback beats one fresh sample (+2.4 pp [1.2, 3.7]) but does no better than the best of 2 or 4 fresh samples picked by the tester.
5. During training the blind second turn gains much less reward over turn 1: +0.08 to +0.16, against +0.37 to +0.45 when tests are shown.

## Training

`artifacts/lfm-dual-feedback-blind`, W&B `lfm3-dual-feedback-blind`. The command is that of the dual + feedback run, plus `--feedback-mode blind`. Job 7546911 ran steps 1–1400 (14 h 39 min). `scripts/slurm_stop_after_last_ckpt.py` cancelled it right after the step-1400 checkpoint: the step-1600 checkpoint needed 2.74 h and only 1.35 h were left. Job 7546912 resumed at step 1400 and finished in 3 h 6 min. No steps were trained twice.

Step-range means; feedback-turn length is the median of per-step medians:

| Steps | Blind: turn-2 length p50 | Blind: turn-2 reward gain | Tests: turn-2 length p50 | Tests: turn-2 reward gain | Coder reward (blind / tests) |
|---|---|---|---|---|---|
| 1-10 | 338 | -0.00 | 4096 | -0.24 | 0.39 / 0.38 |
| 51-200 | 316 | +0.07 | 356 | +0.10 | 0.77 / 0.76 |
| 401-600 | 430 | +0.08 | 506 | +0.37 | 0.82 / 0.85 |
| 801-1000 | 516 | +0.15 | 780 | +0.41 | 0.86 / 0.87 |
| 1401-1614 | 1074 | +0.14 | 813 | +0.45 | 0.88 / 0.88 |

In-process eval (greedy / sampled / pass@8) at step 1614: blind 72.5 / 72.2 / 84.3, tests 74.7 / 73.4 / 83.6. The best blind checkpoint is step 600 (greedy 74.4%).

## Single-turn eval (job 7570489, 542 tasks, step 1614)

| Coder | Greedy@1024 | Greedy@4096 | Sampled pass@1 | pass@8 |
|---|---|---|---|---|
| Plain dual | 73.4% | 73.1% | 72.4% | 82.5% |
| Coder-only | 72.9% | 73.6% | 73.8% | 83.4% |
| Dual + feedback | 73.8% | 74.0% | 73.7% | 83.9% |
| Dual + blind feedback | 73.4% | 73.6% | 71.8% | 84.3% |

## Same flagged code for every fixer (job 7571334)

The setup is that of `LFM3_FEEDBACK_MATCHED_RESULTS.md`, with four coders and the plain dual tester. Each pool's feedback prompts show failing tests and are built once. Every fixer answers the same prompts.

Fix rate / break rate:

| Pool (wrong / right flagged) | Plain dual | Coder-only | Dual + feedback | Blind |
|---|---|---|---|---|
| Plain dual (792 / 110) | 19.1 / 4.5 | 29.7 / 10.0 | **42.4** / 14.5 | 31.7 / 10.0 |
| Coder-only (697 / 118) | 18.4 / 5.1 | 24.5 / 10.2 | **41.8** / 25.4 | 27.5 / 10.2 |
| Dual + feedback (715 / 119) | 20.3 / 9.2 | 26.0 / 10.1 | **42.5** / 17.6 | 27.7 / 7.6 |
| Blind (846 / 120) | 21.0 / 4.2 | 26.8 / 10.8 | **42.1** / 13.3 | 30.6 / 10.0 |
| Mean fix rate | 19.7 | 26.8 | 42.2 | 29.4 |

Paired difference in fix rate (pp, 95% bootstrap CI over tasks):

| Pool | Blind − plain dual | Blind − coder-only | Blind − dual + feedback |
|---|---|---|---|
| Plain dual | +12.6 [8.1, 17.3] | +2.0 [-1.9, 6.1] | -10.7 [-15.8, -6.0] |
| Coder-only | +9.2 [5.3, 13.6] | +3.0 [-0.9, 6.8] | -14.2 [-20.6, -7.9] |
| Dual + feedback | +7.4 [3.2, 11.8] | +1.7 [-2.4, 5.8] | -14.8 [-20.7, -9.8] |
| Blind | +9.6 [5.9, 13.5] | +3.8 [0.7, 7.0] | -11.5 [-15.6, -7.3] |

Turn-2 median length: plain dual 205–268 tokens, coder-only 335–348, blind 394–436, dual + feedback 644–686. The share cut off at 4096 tokens is 7.8–9.7% for blind and 5.6–8.1% for dual + feedback.

The rows for plain dual, coder-only and dual + feedback reproduce job 7544897 within about 1.5 pp (for example dual + feedback on its own pool: 42.5% here, 41.9% there).

## Own code: feedback vs compute-matched resampling

Sampled pass@1 after flagged codes are replaced (turn-1 code for the rest):

| Condition | Plain dual | Coder-only | Dual + feedback | Blind |
|---|---|---|---|---|
| Turn 1 | 72.4 | 73.9 | 73.6 | 71.8 |
| feedback | 75.4 | 77.3 | **79.3** | 77.0 |
| feedback+select | 75.5 | 77.3 | **79.4** | 77.1 |
| resample-1 | 75.4 | 75.3 | 76.3 | 74.5 |
| resample-2+select | 76.1 | 76.4 | 77.7 | 76.1 |
| resample-4+select | 77.1 | 77.6 | 78.2 | 77.4 |

Feedback minus each condition (pp, 95% CI):

| Condition | Plain dual | Coder-only | Dual + feedback | Blind |
|---|---|---|---|---|
| resample-1 | -0.0 [-1.2, 1.0] | +1.8 [0.8, 2.8] | +3.1 [1.8, 4.5] | +2.4 [1.2, 3.7] |
| resample-2+select | -0.7 [-1.9, 0.4] | +0.7 [-0.3, 1.9] | +1.7 [0.3, 3.0] | +0.8 [-0.4, 2.0] |
| resample-4+select | -1.6 [-2.9, -0.4] | -0.5 [-1.6, 0.7] | +1.2 [-0.2, 2.6] | -0.5 [-1.5, 0.7] |

Greedy final with feedback: 76.8 / 75.5 / **81.7** / 78.4%. pass@8 with feedback: 85.4 / 85.4 / **87.8** / 86.5%. `feedback+select` again lowers break rates (blind 10.0% → 4.2%, dual + feedback 17.6% → 10.9%) with almost no change in fix rate. The plain dual, coder-only and dual + feedback numbers repeat `LFM3_FEEDBACK_MATCHED_RESULTS.md` within 0.2 pp of sampled pass@1.

## Reading the results

- The confound named in `LFM3_DUAL_FEEDBACK_RESULTS.md` is real but partial. Training extra revision turns without tests raises the fix rate from about 20% to about 29%, about as much as training on GT tests alone (27%). Training on the failing tests raises it to 42%. The test information accounts for most of the gain, 12.8 of 22.5 pp on average, and that part is significant on every pool.
- Only the feedback-trained coder clearly beats spending the same compute on resampling. Blind training gives some revision skill, but not enough to beat best-of-2 resampling.
- The higher break rate of the feedback coder also comes from training on tests: the blind coder breaks correct code no more than coder-only does. Being trained to act on failing tests makes the coder act on them even when they are wrong.

## Eval script change

`scripts/lfm_eval_feedback_matched.py` now generates the tester's test sets in a child process that exits before the coder engines load. A tester engine kept alive next to the coders grew to 46–54 GiB, far over its share of the GPU, and caused the OOMs of jobs 7544423 and 7570490. The coders now get 0.72 / (number of coders) of the GPU each.

## Files

| Path | Content |
|---|---|
| `artifacts/lfm-dual-feedback-blind/` | Run: metrics, evals, `ckpt/step-1614` (full), `ckpt/best` (step 600) |
| `artifacts/lfm-dual-feedback-blind/eval-full/final-step1614/` | Single-turn eval |
| `artifacts/eval-feedback-matched-blind/` | Four-coder matched eval (`summary.json`, `cross.jsonl`, `self.jsonl`, `turn1.jsonl`) |
| `report/lfm3-blind-control/` | Copies of both summaries |

```bash
B=artifacts/lfm-dual-feedback-blind/ckpt/step-1614
sbatch scripts/lfm_eval_full_val.sbatch --label final-step1614 --output-dir artifacts/lfm-dual-feedback-blind/eval-full \
  --checkpoint $B/coder
D=artifacts/lfm-dual-llm-full/ckpt/step-1614; F=artifacts/lfm-dual-feedback-full/ckpt/step-1614
C=artifacts/lfm-coder-only-gt/ckpt/step-1614
sbatch --time=04:00:00 scripts/lfm_eval_feedback_matched.sbatch --coder dual=$D/coder --coder co=$C/coder \
  --coder fb=$F/coder --coder blind=$B/coder --tester $D/tester --output-dir artifacts/eval-feedback-matched-blind
```
