# Two-pass tester feedback: fixed-bank diagnostic

## Question and setup

Can a frozen LFM3-1.7B tester write better tests after seeing candidate execution values for its own first-draft inputs? This is a tester-only diagnostic, **not** a training run or a coder pass@1/pass@8 result.

All three variants reused the same 32 first-draft test sets (two per question) from the E5 compact-runtime condition on the fixed 16-question KodCode bank. The selected candidate code and first drafts were held fixed. The second-pass control saw the question and draft information but no new execution clue; the execution arm additionally saw candidate observations from up to four first-draft assertions, capped at 128 tokens. The clue contained candidate returns, exceptions, or value changes, never reference outputs or assertion verdicts. There were 23 nonempty clues among 32 drafts and four feedback-collection errors. Both arms used the same frozen tester, temperature 0.7, top-p 0.95, seed 2026, and one second-pass sample per draft.

The strict scorer executed each parsed second-pass assertion against the reference solution and the same selected candidate. An attack counts only when it passes the reference and fails the candidate. There were no scoring sandbox failures. The counts below include repeated assertions, so the attack totals are not counts of distinct newly discovered bugs.

## Results

| Second-pass protocol | Output cap | Max prompt tokens | No execution clue: GT-valid attacks | Execution clue: GT-valid attacks | Attacked questions (control / execution) | Length stops (control / execution) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rewrite full draft, include candidate code | 1,024 | 2,089 | 28/214 (13.1%) | 23/219 (10.5%) | 4/16 / 4/16 | 11/32 / 9/32 |
| Rewrite full draft, omit candidate code | 1,024 | 1,387 | 24/161 (14.9%) | 9/114 (7.9%) | 4/16 / 2/16 | 13/32 / 19/32 |
| Keep first draft; append new assertions | 256 | 560 | 13/64 (20.3%) | 12/61 (19.7%) | 4/16 / 4/16 | 12/32 / 8/32 |

The first two protocols asked LFM3 to rewrite the entire suite. Inspection showed it sometimes generated function definitions or explanatory text instead of standalone assertions. The append-only protocol supplied the already-tested inputs and primed generation with `assert `; neither arm generated function definitions in its 32 saved responses. It kept the original first-draft assertions by design, although the table scores **only the newly generated second-pass assertions**.

The append-only protocol fixed much of the format problem, but execution feedback still did not beat its matched control: 12 versus 13 reference-valid attacks and the same four attacked questions. The control and execution arms had 80 and 77 parsed assertions respectively, of which 64 and 61 were reference-valid. The E5 first-round result was 48/178 valid attacks on the same fixed bank, but it used full first-round test suites; its numerator and denominator should not be directly compared with the second-pass-only table. No post-training coder improvement has been measured for this protocol.

## Decision and limits

These three single-seed, 16-question checks do not support a claim that self-test runtime feedback improves the frozen tester. We will not spend a full coder–tester training run on this version without a stronger matched diagnostic. The negative result is specific to this small bank, candidate selection, prompt format, and LFM3 checkpoint; it does not rule out iterative testing with a different model or feedback selection. A useful next diagnostic would score **unique new attacks beyond the retained first draft**, including overlap by question, then test whether exception-focused clues help on tasks where the first draft actually reaches an error.

PACE generation/scoring job pairs: `7514968`/`7515008`, `7519592`/`7519596`, and `7519877`/`7519906`. The exact summary files are in [`results/runtime-v5/`](results/runtime-v5/). Full model outputs remain on PACE under `artifacts/runtime-study-v5/`. The fixed-bank comparator and its scoring protocol are documented in [`LFM3_RUNTIME_V4_FIXED_BANK.md`](LFM3_RUNTIME_V4_FIXED_BANK.md).
