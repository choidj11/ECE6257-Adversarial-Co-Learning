# LFM3-1.7B: dual training with tester feedback, and a coder-only baseline

Date: 2026-12-01 to 2026-12-02.

Question: plain RL gives the coder one number per sample (the share of tests it passed). The failing tests, their expected values and what the code actually returned are thrown away. If the coder is shown the tester's failing tests and trained to fix its code, does it learn more? And how much does the tester matter at all, compared with training the coder alone on the ground-truth (GT) tests?

All scores are on the full Code-A1 validation set with the corrected harness (542 tasks: HumanEval+ 164, MBPP+ 378; see `LFM3_FULL_VAL_EVAL.md`). GT solutions pass 506 of the 542 tasks.

## Summary

| Model | What the coder is trained on | Single-turn sampled pass@1 | With one round of tester feedback at test time | Fix rate |
|---|---|---|---|---|
| Original LFM3 | – | 56.7% | – | – |
| Plain dual | Scalar reward from the tester's tests | 72.4% | 75.5% | 19.6% |
| Coder-only | Scalar reward from the GT tests | 73.8% | 77.1% | 24.3% |
| Dual + feedback | Plain dual + a second turn that shows the failing tests | 73.7% | **79.7%** | **43.8%** |

(Feedback columns: plain dual tester for all three coders. Fix rate is defined under Metrics.)

1. **Single-turn benchmark: all three trained models are tied.** Pairwise differences are within about ±1.5 pp and none is significant. Training on the tester's validated tests is as good as training on the GT tests.
2. **With tester feedback at test time, the feedback-trained coder is clearly better.** It fixes 43.8% of the wrong code the tester flags, against 19.6% (plain dual) and 24.3% (coder-only). After one feedback round its greedy pass@1 is 80.8%, against 76.6% for both other coders.
3. **The test information itself matters.** On the same flagged code, a generic "may contain bugs, fix it" message gives fix rates of only 6.9% / 8.5% / 22.6%.
4. **Cost: the feedback-trained coder trusts the feedback more.** When a correct turn-1 code is falsely flagged (about 3% of correct code), it breaks it 15% of the time, against 3.6% for the plain dual coder.
5. **The tester trained alongside the feedback coder got worse at catching wrong code** (recall 45.5% vs 58.7%), although its training was identical; the cause is not known.

## Experiments

All three runs use the same data and hyperparameters: 9684 KodCode problems, 6 per step, 8 rollouts per problem, 1614 steps (one epoch), lr 1e-6 cosine, KL beta 0.001 (k3), clip 0.2/0.28, fp32 master weights and AdamW, completion length 1024 tokens.

| Run | Coder reward | Coder sees | Tester | Output dir | W&B run | Wall time |
|---|---|---|---|---|---|---|
| Plain dual (`LFM3_DUAL_LLM_FULL_RESULTS.md`) | Share of the tester's valid tests passed | The question only | Trained (acg_llm) | `artifacts/lfm-dual-llm-full` | `lfm3-dual-llm-full` | – |
| Dual + feedback | Same, for both turns | Question; then, for failing code, its failing tests | Trained (acg_llm) | `artifacts/lfm-dual-feedback-full` | `lfm3-dual-feedback-r2` | ~19 h over 2 jobs |
| Coder-only | Share of GT tests passed (Code-A1 `acg_gt`) | The question only | None | `artifacts/lfm-coder-only-gt` | `lfm3-coder-only-gt` | 5 h 53 min |

### Plain dual

Per step: the coder writes 8 solutions and the tester 8 test sets per problem, independently. Tester tests are run on the KodCode GT solution; tests it fails are dropped and expected values are re-filled from its output. Each solution runs against each test set (8 x 8 grid).

- Coder reward: mean share of valid tester tests passed. The coder never sees a test, and no text passes between the models.
- Tester reward: 0.5 x share of its tests that are valid + 0.5 x share of coder solutions its tests catch. It is 0 when the coder's code is invalid (cannot even be defined), but invalid codes are left out of the tester's average. So this only matters when all 8 codes of a problem are invalid, and then the whole group has zero advantage.
- Code-A1's Mistake Book never replays anything in one epoch, because each problem is seen once.

### Feedback turn (`--feedback`)

Added to each step of plain dual:

1. Candidates: valid turn-1 codes that fail at least one valid tester test. Up to 12 per step (on average 9 after the first 200 steps).
2. Failing tests are deduplicated over the 8 test sets and ordered by how many sets contain them. For the first k = 8, the code is re-run in Bubblewrap to record what it returned or raised.
3. Prompt: the question, the previous code as an assistant turn, then

   ```
   Your code failed the following test cases:

   Test: assert f(...) == ...
   Expected: ...
   Got: returned ... / raised ...
   ...
   Fix the code so that it satisfies the question and passes these tests. Output the complete corrected function in one ```python ... ``` code block.
   ```

   Tests are dropped from the end until the prompt fits in 2048 tokens.
4. 4 samples per prompt, up to 4096 new tokens, rewarded with the same coder reward on the same 8 test sets. Each failing code is its own GRPO group.
5. Feedback samples and turn-1 samples go into the same coder optimizer step. This adds about 36 coder samples per step to the 48 turn-1 samples (+75%).

Before the run, `scripts/lfm_feedback_context_probe.py` measured lengths on 256 training problems (`artifacts/feedback-context-probe/`):

| Coder | Feedback prompt p50 / p99 | Turn-2 completion p50 | Turn-2 cut off at 4096 |
|---|---|---|---|
| Original LFM3 | 775 / 1600 tokens | 4096 | 66.9% |
| Plain dual, final | 852 / 1593 tokens | 299 | 0% |

Prompts are short; the risk was turn-2 length. The run therefore had a stop rule: cancel if the turn-2 median length over steps 151-200 is still 4096. It did not trigger (median 388 tokens, 1.2% cut off).

## Metrics

**Single-turn** (`scripts/lfm_eval_full_val.py`): the coder answers each task once, with no tester and no feedback. Greedy pass@1 at 1024 and 4096 tokens; 8 samples at T 0.7, top-p 0.95, 1024 tokens for sampled pass@1 and pass@8.

**Two-turn** (`scripts/lfm_eval_feedback.py`). Per task, the coder writes 9 codes (1 greedy + 8 samples), so 542 x 9 = 4878 codes per condition, each counted separately.

1. Turn 1 is the single-turn eval.
2. A tester writes 8 test sets (training prompt, T 0.7). They are validated and their expected values re-filled from the task's GT solution, as in training.
3. A turn-1 code that is valid and fails at least one valid tester test is **flagged**. It gets one more turn, up to 4096 tokens: greedy turn-1 codes get a greedy turn 2, sampled ones a sampled turn 2.
   - tests mode: the training feedback message (k = 8 failing tests).
   - blind mode: the same flagged codes, with "Your code may contain bugs. Review it against the question and fix any mistakes. Output the complete corrected function in one ```python ... ``` code block."
4. Codes that are not flagged keep their turn-1 answer. Everything is scored with the real benchmark tests, which neither model sees.

Each code falls into one of four cells:

| | Flagged (gets turn 2) | Not flagged (keeps turn 1) |
|---|---|---|
| Turn 1 wrong (real tests) | **fix rate** is measured here | missed by the tester |
| Turn 1 right (real tests) | false alarm; **break rate** is measured here | correctly passed |

- **Fix rate** = flagged wrong codes that pass after turn 2 / flagged wrong codes. Example: feedback coder with the plain dual tester, 313 / 714 = 43.8%.
- **Break rate** = flagged right codes that fail after turn 2 / flagged right codes. Same example: 18 / 120 = 15.0%.
- **Recall** = wrong codes flagged / all wrong codes. **False alarm** = right codes flagged / all right codes. These measure the tester.
- **Final** scores are pass@1 / pass@8 computed on turn-2 codes for flagged codes and turn-1 codes for the rest.

The denominators differ between coders, because each coder makes its own mistakes. Turn-1 accuracy is about the same for all three (73-75%), so the fix rates are roughly comparable. A stricter version would give all coders the same set of wrong codes; that is done in `LFM3_FEEDBACK_MATCHED_RESULTS.md`, and the ranking holds.

## Results

### Single-turn benchmark (step 1614)

| Model | Greedy@1024 | Greedy@4096 | Sampled pass@1 | pass@8 | Greedy cut off |
|---|---|---|---|---|---|
| Original LFM3 | 55.4% | 69.9% | 56.7% | 74.7% | 214 |
| Plain dual | 73.4% | 73.1% | 72.4% | 82.5% | 2 |
| Dual + feedback | 73.8% | 74.0% | 73.7% | 83.9% | 3 |
| Coder-only | 72.9% | 73.6% | 73.8% | 83.4% | 1 |

By benchmark (greedy@1024 / pass@8):

| Model | HumanEval+ | MBPP+ | 64-task subset |
|---|---|---|---|
| Original LFM3 | 37.8 / 65.2 | 63.0 / 78.8 | 51.6 / 70.3 |
| Plain dual | 73.2 / 86.6 | 73.5 / 80.7 | 62.5 / 75.0 |
| Dual + feedback | 79.3 / 87.8 | 71.4 / 82.3 | 62.5 / 76.6 |
| Coder-only | 77.4 / 90.9 | 70.9 / 80.2 | 70.3 / 81.2 |

Paired per-task bootstrap (95% CI, percentage points):

| Comparison | Sampled pass@1 | Greedy@1024 |
|---|---|---|
| Dual + feedback minus plain dual | +1.25 [-0.3, +2.8] | +0.4 [-2.6, +3.3] |
| Coder-only minus plain dual | +1.4 [-0.2, +3.1] | -0.6 [-3.3, +2.2] |
| Coder-only minus dual + feedback | +0.2 [-1.3, +1.6] | -0.9 [-3.7, +1.7] |

Results: `artifacts/lfm-dual-llm-full/eval-full/`, `artifacts/lfm-dual-feedback-full/eval-full/`, `artifacts/lfm-coder-only-gt/eval-full/`.

The best in-process checkpoint of both new runs is step 1000 (greedy 75.3% for both). The dual + feedback best checkpoint scores 75.1% / 73.5% / 83.4% (greedy / sampled / pass@8) in the standalone eval. "Best" is chosen on these same 542 tasks, so it is optimistic; comparisons use step 1614.

### Two-turn evaluation: all coders with the plain dual tester

| Coder | Greedy: turn 1 -> final | Sampled pass@1: turn 1 -> final | pass@8: turn 1 -> final | Fix rate, tests | Fix rate, blind | Break rate, tests | Turn-2 length p50 |
|---|---|---|---|---|---|---|---|
| Plain dual | 74.0 -> 76.6 | 72.4 -> 75.5 | 82.7 -> 85.2 | 19.6% (154/785) | 6.9% (55/795) | 3.6% (4/112) | 206 |
| Coder-only | 74.0 -> 76.6 | 73.8 -> 77.1 | 83.6 -> 85.6 | 24.3% (170/701) | 8.5% (60/709) | 8.6% (10/116) | 352 |
| Dual + feedback | 74.5 -> **80.8** | 73.7 -> **79.7** | 83.9 -> **87.8** | **43.8%** (313/714) | 22.6% (126/557)* | 15.0% (18/120) | 700 |

\* The blind condition uses each coder's own tester; for dual + feedback that is the feedback run's tester (its tests-mode fix rate with that tester is 40.6%).

By benchmark, fix / break rate (tests mode, plain dual tester):

| Coder | HumanEval+ | MBPP+ |
|---|---|---|
| Plain dual | 29.2% / 7.7% | 16.5% / 2.3% |
| Coder-only | 34.3% / 15.4% | 21.7% / 6.7% |
| Dual + feedback | 60.6% / 35.3% | 39.2% / 7.0% |

### Two-turn evaluation: coder x tester

| Coder | Tester | Greedy final | Sampled final | Fix rate | Break rate |
|---|---|---|---|---|---|
| Plain dual | plain dual | 76.6% | 75.5% | 19.6% | 3.6% |
| Plain dual | feedback run | 75.8% | 74.7% | 19.4% | 7.4% |
| Dual + feedback | plain dual | **80.8%** | **79.7%** | **43.8%** | 15.0% |
| Dual + feedback | feedback run | 78.8% | 77.8% | 40.6% | 14.5% |

Tester quality, measured on the turn-1 codes of each coder:

| Tester | Recall on plain dual coder | Recall on feedback coder | False alarm | Precision (feedback coder) |
|---|---|---|---|---|
| Plain dual | 58.7% | 55.8% | 3.2-3.3% | 85.6% |
| Feedback run | 45.5% | 42.7% | 3.4% | 81.5% |

Results: `artifacts/eval-feedback-full/` (plain dual and dual + feedback, 2 x 2), `artifacts/eval-feedback-coder-only/` (coder-only with the plain dual tester). Each has `summary.json` (also split by benchmark and the 64-task subset) and `records.jsonl` (one row per code and condition).

## Training curves

### Dual + feedback

Step-range means; turn-2 length is the median of per-step medians.

| Steps | Turn-2 length p50 | Turn-2 cut off | Feedback prompts / step | Turn-1 reward of fed-back codes | Turn-2 reward | Gain | Coder turn-1 length | Coder reward | Tester reward |
|---|---|---|---|---|---|---|---|---|---|
| 1-10 | 4096 | 58.7% | 6.6 | 0.54 | 0.30 | -0.24 | 648 | 0.38 | 0.20 |
| 11-50 | 381 | 13.4% | 10.9 | 0.54 | 0.61 | +0.07 | 534 | 0.60 | 0.37 |
| 51-200 | 356 | 3.1% | 11.7 | 0.63 | 0.73 | +0.10 | 399 | 0.76 | 0.44 |
| 201-400 | 386 | 2.0% | 10.3 | 0.56 | 0.78 | +0.21 | 369 | 0.82 | 0.46 |
| 401-600 | 506 | 1.1% | 7.8 | 0.46 | 0.83 | +0.37 | 396 | 0.85 | 0.47 |
| 601-800 | 833 | 9.8% | 8.0 | 0.42 | 0.78 | +0.36 | 383 | 0.85 | 0.46 |
| 801-1000 | 781 | 8.3% | 7.6 | 0.44 | 0.84 | +0.41 | 395 | 0.87 | 0.47 |
| 1001-1200 | 959 | 13.5% | 7.6 | 0.46 | 0.85 | +0.39 | 384 | 0.88 | 0.47 |
| 1201-1400 | 842 | 11.0% | 7.5 | 0.45 | 0.84 | +0.39 | 406 | 0.87 | 0.48 |
| 1401-1614 | 813 | 9.0% | 7.0 | 0.40 | 0.85 | +0.45 | 405 | 0.88 | 0.48 |

- Turn-2 length fell from 4096 to about 380 tokens within 50 steps, then grew back to 800-950 after step 600, with 9-13% cut off. Turn-1 length stayed near 400.
- The reward gain of the feedback turn grew from +0.07 to +0.45. The turn-1 reward of fed-back codes falls because, as the coder improves, the codes that still fail are the harder ones.

### In-process eval (all 542 tasks; greedy / sampled pass@1 / pass@8)

| Step | Dual + feedback | Coder-only |
|---|---|---|
| 0 | 56.8 / 56.9 / 74.7 | 57.9 / 56.8 / 74.9 |
| 200 | 69.6 / 70.6 / 84.3 | 70.1 / 70.1 / 82.5 |
| 400 | 72.7 / 73.4 / 84.3 | 71.2 / 72.6 / 82.3 |
| 600 | 73.4 / 72.7 / 83.8 | 69.9 / 70.3 / 81.7 |
| 800 | 75.6 / 74.4 / 84.3 | 73.2 / 72.6 / 83.4 |
| 1000 | 75.3 / 73.2 / 83.6 | 75.3 / 74.1 / 83.8 |
| 1200 | 74.2 / 73.5 / 84.7 | 73.6 / 73.5 / 83.9 |
| 1400 | 74.5 / 73.5 / 84.3 | 74.9 / 73.7 / 83.6 |
| 1600 | 74.9 / 73.8 / 84.3 | 74.0 / 73.7 / 83.9 |
| 1614 | 74.7 / 73.4 / 83.6 | 73.4 / 73.5 / 84.1 |

Both runs plateau after about step 800. The plain dual run's in-process evals used the old harness and are not comparable.

## Caveats

- Greedy decoding is not bit-exact across vLLM runs. The same coder-only checkpoint scores 74.0% greedy in the two-turn eval and 72.9% in the single-turn eval; the in-process and standalone evals of dual + feedback at step 1614 give 74.7% and 73.8%. Greedy differences of about 1 pp between separate runs are noise.
- The feedback run trains on about 75% more coder samples per step. A control with the same extra turn but no test information (`--feedback-mode blind`) was run afterwards (`LFM3_BLIND_CONTROL_RESULTS.md`): on identical flagged code it reaches a 29.4% fix rate, against 19.7% for plain dual and 42.2% for dual + feedback, so the test information accounts for about 60% of the gain.
- Fix rates of different coders are measured on different sets of wrong code (see Metrics).
- The coder-only reward uses the GT tests directly, a stronger and cleaner signal than the dual coder's tester tests.

## Run log

- Dual + feedback: job 7448454 ran steps 1-807 and was cancelled right after the step-807 checkpoint. At ~40 s/step the 16 h limit would have stopped it near step 1350, and a resume would have redone about 540 steps. Job 7457559 resumed on a node whose H200 was thermally throttled (86 C, SM clock 585 of 1980 MHz, training 3x slower) and was cancelled after 19 steps. Job 7458144 resumed from step 807 elsewhere and finished in 9 h 22 min. W&B: `lfm3-dual-feedback-r2` is the clean run. `lfm3-dual-feedback-full` has a shifted x-axis, and `lfm3-dual-feedback` contains the 19 abandoned steps.
- Coder-only: job 7470828, 5 h 53 min, 9-12 s/step.
- Single-turn evals: jobs 7458145 (dual + feedback, step 1614), 7458146 (dual + feedback, best), 7472505 (coder-only). Two-turn evals: 7470209 (dual and dual + feedback, 28 min), 7472506 (coder-only, 12 min).
- Checkpoints, saved every 200 steps since the resume, keeping the newest full checkpoint plus the best-eval weights:
  - dual + feedback: `ckpt/step-1614` (weights only; the optimizer was deleted) and `ckpt/best` (step 1000);
  - coder-only: `ckpt/step-1614` (with optimizer) and `ckpt/best` (step 1000).

## Files

| Path | Content |
|---|---|
| `scripts/lfm_dual_grpo_llm.py` | Training: `--feedback`, `--feedback-mode {tests,blind}`, `--no-tester`, `--save-every`, `--keep-best` |
| `scripts/lfm_feedback_context_probe.py` | Context length probe |
| `scripts/lfm_eval_full_val.py` | Single-turn 542-task eval |
| `scripts/lfm_eval_feedback.py`, `.sbatch` | Two-turn eval with tester feedback |
| `report/lfm3-dual-feedback/` | Copies of the eval outputs: `single-turn/<model>/{summary,tasks}` and `two-turn/<run>/summary.json` (per-code records stay in `artifacts/`) |
| `scripts/publish_lfm_dual_wandb.py` | W&B upload. `--follow JOBIDS` keeps the run live; the W&B step equals the training step, and steps redone after a resume are dropped |

## Reproduce

```bash
# dual + feedback training (resumes automatically from the newest complete checkpoint in --output)
MIN_FREE_GIB=85 sbatch --time=16:00:00 scripts/lfm_dual_grpo_llm.sbatch --output artifacts/lfm-dual-feedback-full \
  --train-file artifacts/study/train_full.parquet --problems 9684 --problems-per-step 6 --max-steps 1614 \
  --rollout-n 8 --lr 1e-6 --beta 0.001 --max-completion-length 1024 --save-at half,last --save-every 200 \
  --keep 1 --keep-best greedy_pass_at_1 --eval-every 200 --feedback --max-model-len 8192
# coder-only training: same command with --output artifacts/lfm-coder-only-gt, --no-tester instead of
# --feedback, and without --max-model-len
# single-turn eval
sbatch scripts/lfm_eval_full_val.sbatch --label final-step1614 --output-dir artifacts/lfm-dual-feedback-full/eval-full \
  --checkpoint artifacts/lfm-dual-feedback-full/ckpt/step-1614/coder
# two-turn eval
D=artifacts/lfm-dual-llm-full/ckpt/step-1614; F=artifacts/lfm-dual-feedback-full/ckpt/step-1614
C=artifacts/lfm-coder-only-gt/ckpt/step-1614
sbatch scripts/lfm_eval_feedback.sbatch --model dual=$D/coder,$D/tester --model fb=$F/coder,$F/tester \
  --output-dir artifacts/eval-feedback-full
sbatch scripts/lfm_eval_feedback.sbatch --model co=$C/coder,$D/tester --output-dir artifacts/eval-feedback-coder-only
```
