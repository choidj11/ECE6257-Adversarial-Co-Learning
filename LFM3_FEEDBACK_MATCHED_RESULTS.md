# LFM3-1.7B feedback eval: same wrong code for every coder, and compute-matched resampling

Date: 2026-12-04. Job 7544897 (49 min 50 s, 1x H200). Job 7544423 failed with a CUDA OOM: four vLLM engines at 0.22 of the GPU each, and one overran its share. The script now gives each engine 0.18.
Follow-up to `LFM3_DUAL_FEEDBACK_RESULTS.md`. Same 542 tasks, checkpoints (step 1614), harness and feedback format. One tester for everything: the plain dual tester.

Two open questions from that document:

- **A. Are the fix rates comparable?** Each coder used to be scored on its own wrong code. Here every coder fixes the same flagged code, with the same feedback prompt.
- **B. Does feedback beat spending the same compute on fresh samples?** The flagged code is replaced by fresh samples instead, picked with the tester's tests.

## Summary

1. **The feedback-trained coder is much better at using feedback. This holds on identical code.** Across the three code pools it fixes 40–44% of flagged wrong code, against 19–20% for the plain dual coder and 25–29% for the coder-only coder. Every pairwise gap has a 95% CI that excludes 0. It fixes other coders' code about as well as its own.
2. **It also breaks correct code more often.** On falsely flagged correct code, its break rate is 13.6–27.1%, against 3.7–9.3% for plain dual.
3. **The plain dual coder gains nothing from feedback.** A single fresh sample does just as well (sampled pass@1 75.5% vs 75.4%). Picking the best of 4 fresh samples beats feedback by 1.8 pp [0.6, 3.0].
4. **For the feedback-trained coder, feedback beats resampling.** It beats one fresh sample by 3.1 pp [1.8, 4.5] and the best of 2 (about 60% of feedback's output tokens) by 1.6 pp [0.3, 3.0]. Against the best of 4 (more output tokens than feedback), its lead of 1.05 pp is not significant [-0.3, 2.4].
5. **Selection cuts the break rate at almost no cost.** Keep the turn-2 code only if it passes at least as large a share of the tester's tests as turn 1. Break rates drop from 13.6% to 9.3% (feedback coder), 9.3% to 5.1% (coder-only) and 3.7% to 0.9% (plain dual). Fix rates fall by at most 0.4 pp. Few correct codes are flagged, so overall accuracy rises by under 0.1 pp.

## Method

`scripts/lfm_eval_feedback_matched.py`. Turn 1 and flagging work exactly as in `lfm_eval_feedback.py`. Each coder writes 1 greedy and 8 sampled codes per task (4878 codes). The plain dual tester writes 8 test sets per task, which are validated against the GT solution and have their expected values re-filled from it. A code is flagged if it is valid and fails at least one valid tester test.

**A. Cross.** Each coder's flagged codes form a pool. The feedback prompt is built once per code (question, the code as an assistant turn, up to 8 failing tests with expected and actual values). Every coder ("fixer") answers the same prompts. Greedy turn-1 codes get a greedy turn 2, sampled ones a sampled turn 2 (T 0.7). Each turn 2 has up to 4096 tokens. The diagonal (pool = fixer) repeats the earlier eval. The fix-rate CIs come from a paired bootstrap over tasks (2000 resamples).

**B. Self.** Each coder works on its own pool. Conditions:

| Condition | What replaces a flagged code |
|---|---|
| feedback | Its turn-2 answer to the failing tests (= the earlier eval) |
| resample-1 | One fresh answer to the plain question (T 0.7, 1024 tokens; also for greedy turn-1 codes) |
| feedback+select | Turn 2, if its share of tester tests passed is ≥ turn 1's; otherwise turn 1 |
| resample-m+select | Best of {turn 1, m fresh samples} by share of tester tests passed; ties go to the newer one |

"Tokens" counts generated tokens per flagged code. It does not count the longer prefill of the feedback prompt. Final scores use the real benchmark tests, which no model sees. The "feedback − this" CI is a paired bootstrap over tasks, given in pp of all codes.

## A. Same flagged code for every fixer

Fix rate (flagged wrong → right) / break rate (flagged right → wrong):

| Pool (wrong / right flagged) | Fixer: plain dual | Fixer: coder-only | Fixer: dual + feedback |
|---|---|---|---|
| Plain dual (797 / 109) | 19.1% / 3.7% | 29.2% / 9.2% | **43.8%** / 13.8% |
| Coder-only (697 / 118) | 18.9% / 6.8% | 24.5% / 9.3% | **40.2%** / 27.1% |
| Dual + feedback (716 / 118) | 20.1% / 9.3% | 25.1% / 8.5% | **41.9%** / 13.6% |

Paired difference in fix rate (pp, 95% CI):

| Pool | Feedback − plain dual | Feedback − coder-only | Coder-only − plain dual |
|---|---|---|---|
| Plain dual | +24.7 [19.0, 30.3] | +14.6 [10.2, 19.5] | +10.2 [7.2, 13.2] |
| Coder-only | +21.2 [14.5, 28.2] | +15.6 [10.1, 21.7] | +5.6 [2.2, 9.3] |
| Dual + feedback | +21.8 [15.6, 28.5] | +16.8 [11.8, 22.1] | +5.0 [1.6, 8.7] |

- The diagonal matches the earlier eval: 19.1 / 24.5 / 41.9% here, 19.6 / 24.3 / 43.8% there.
- The ranking is the same on every pool and on both benchmarks. On HumanEval+ the feedback coder fixes 56–59% and plain dual 28–32%. On MBPP+ the figures are 36–39% and 16–17%.
- Turn-2 median length: plain dual 206–266 tokens, coder-only 336–349, feedback coder 644–694 (5.6–7.0% cut off at 4096).
- The 27.1% break rate on the coder-only pool is 32 of 118 codes. On HumanEval+ it is 2/3, a tiny sample.

## B. Feedback vs compute-matched resampling

Sampled pass@1 after the flagged codes are replaced (all 4878 codes; turn 1 for codes not flagged):

| Condition | Plain dual | Coder-only | Dual + feedback | Output tokens per flagged code (dual / co / fb) |
|---|---|---|---|---|
| Turn 1 | 72.4% | 73.9% | 73.6% | – |
| feedback | 75.5% | 77.3% | **79.4%** | 303 / 458 / 1037 |
| feedback+select | 75.5% | 77.4% | **79.5%** | same |
| resample-1 | 75.4% | 75.3% | 76.2% | 273 / 355 / 302 |
| resample-1+select | 75.4% | 75.4% | 76.4% | 273 / 355 / 302 |
| resample-2+select | 76.2% | 76.3% | 77.7% | 554 / 680 / 614 |
| resample-4+select | **77.1%** | **77.6%** | 78.3% | 1119 / 1402 / 1229 |

Feedback minus each condition (pp of all codes, 95% CI):

| Condition | Plain dual | Coder-only | Dual + feedback |
|---|---|---|---|
| resample-1 | -0.1 [-1.2, +1.1] | +1.9 [+1.0, +2.9] | **+3.1 [+1.8, +4.5]** |
| resample-2+select | -0.8 [-2.0, +0.3] | +0.8 [-0.2, +2.0] | **+1.6 [+0.3, +3.0]** |
| resample-4+select | **-1.8 [-3.0, -0.6]** | -0.5 [-1.7, +0.7] | +1.05 [-0.3, +2.4] |

Fix / break rate on the flagged codes:

| Condition | Plain dual | Coder-only | Dual + feedback |
|---|---|---|---|
| feedback | 19.1 / 3.7 | 24.5 / 9.3 | 41.9 / 13.6 |
| feedback+select | 19.1 / **0.9** | 24.1 / **5.1** | 41.8 / **9.3** |
| resample-1 | 19.7 / 3.7 | 13.1 / 21.2 | 20.7 / 13.6 |
| resample-4+select | 29.6 / 1.8 | 27.7 / 6.8 | 33.5 / 5.9 |

Greedy (1 code per task): feedback 75.1 / 75.6 / **79.7%**; resample-4+select 77.9 / 77.7 / 79.2%. pass@8: feedback 85.6 / 85.6 / **87.6%**; resample-4+select 82.5 / 83.8 / 83.8%. Resampling barely moves pass@8. A fresh sample comes from the same distribution as the 8 already drawn, while feedback adds information.

## Reading the results

- The headline result of `LFM3_DUAL_FEEDBACK_RESULTS.md` holds once the code is fixed. The feedback-trained coder roughly doubles the fix rate of plain dual on identical code and identical feedback.
- Without feedback training, test feedback is not worth more than resampling. For plain dual it equals one fresh sample and loses to best-of-4. Using feedback is a skill that training creates; the information alone is not enough.
- With feedback training, it beats resampling at matched output tokens (best of 2: +1.6 pp). Against best of 4 it leads, but not significantly. Its clearer advantage is pass@8: 87.6% vs 83.8%.
- `feedback+select` is a free guard against false alarms. It should be the default at inference.
- The blind training control is still missing (feedback run trains on 75% more coder samples). Result A shows the gain is in using test feedback, not in single-turn skill. Whether extra turns without tests would also produce it is still open.

## Files

| Path | Content |
|---|---|
| `scripts/lfm_eval_feedback_matched.py`, `.sbatch` | The eval |
| `artifacts/eval-feedback-matched/` | `summary.json`, `cross.jsonl` (per flagged code × fixer), `self.jsonl` (per flagged code: tester shares, fresh samples), `turn1.jsonl` |
| `report/lfm3-feedback-matched/summary.json` | Copy of the summary |

```bash
D=artifacts/lfm-dual-llm-full/ckpt/step-1614; F=artifacts/lfm-dual-feedback-full/ckpt/step-1614
C=artifacts/lfm-coder-only-gt/ckpt/step-1614
sbatch scripts/lfm_eval_feedback_matched.sbatch --coder dual=$D/coder --coder co=$C/coder --coder fb=$F/coder \
  --tester $D/tester --output-dir artifacts/eval-feedback-matched
```
