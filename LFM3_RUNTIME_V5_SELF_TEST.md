# Two-pass tester feedback: fixed-bank diagnostic

## Question and setup

Can a frozen LFM3-1.7B tester write better tests after seeing candidate execution values for its own first-draft inputs? This is a tester-only diagnostic, **not** a training run or a coder pass@1/pass@8 result.

All three variants reused the same 32 first-draft test sets (two per question) from the E5 compact-runtime condition on the fixed 16-question KodCode bank. The selected candidate code and first drafts were held fixed. The second-pass control saw the question and draft information but no new execution clue; the execution arm additionally saw candidate observations from up to four first-draft assertions, capped at 128 tokens. The clue contained candidate returns, exceptions, or value changes, never reference outputs or assertion verdicts. There were 23 nonempty clues among 32 drafts and four feedback-collection errors. Both arms used the same frozen tester, temperature 0.7, top-p 0.95, seed 2026, and one second-pass sample per draft.

The corrected strict scorer excluded questions 2 and 10 because their selected coder candidates were not parseable. It executed each parsed second-pass assertion for the remaining 14 questions against the reference solution and the same selected candidate. An attack counts only when it passes the reference and fails the candidate. There were no scoring sandbox failures. The counts below include repeated assertions, so the attack totals are not counts of distinct newly discovered bugs. Earlier saved `valid_attack.json` files included the two unavailable candidates and are superseded by `valid_attack_eligible.json`.

## Results

| Second-pass protocol | Output cap | Max prompt tokens | No execution clue: GT-valid attacks | Execution clue: GT-valid attacks | Attacked questions (control / execution) | Length stops (control / execution) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rewrite full draft, include candidate code | 1,024 | 2,089 | 19/205 (9.3%) | 14/210 (6.7%) | 3/14 / 3/14 | 11/32 / 9/32 |
| Rewrite full draft, omit candidate code | 1,024 | 1,387 | 24/161 (14.9%) | 9/114 (7.9%) | 4/14 / 2/14 | 13/32 / 19/32 |
| Keep first draft; append new assertions | 256 | 560 | 9/60 (15.0%) | 8/57 (14.0%) | 2/14 / 2/14 | 12/32 / 8/32 |

The first two protocols asked LFM3 to rewrite the entire suite. Inspection showed it sometimes generated function definitions or explanatory text instead of standalone assertions. The append-only protocol supplied the already-tested inputs and primed generation with `assert `; neither arm generated function definitions in its 32 saved responses. It kept the original first-draft assertions by design, although the table scores **only the newly generated second-pass assertions**.

The append-only protocol fixed much of the format problem, but execution feedback still did not beat its matched control: 8 versus 9 reference-valid attacks and the same two attacked questions. The control and execution arms had 75 and 72 parsed assertions respectively, of which 60 and 57 were reference-valid. The corrected E5 first-round result was 19/149 valid attacks on the same eligible fixed bank, but it used full first-round test suites; its numerator and denominator should not be directly compared with the second-pass-only table. No post-training coder improvement has been measured for this protocol.

### New attacks after keeping the first draft

We then combined each eligible task's two original drafts with its two append-only responses, normalized and removed identical assertions within the task, and rescored the distinct assertions. Both arms share the same 162 distinct first-round assertions. Of those, 13 were reference-valid attacks, covering three questions. The control added 18 distinct assertions, including two new valid attacks; the execution arm added 16, also including two new valid attacks. Each arm newly attacked question index 0 and reached four attacked questions among 14 eligible candidates. Thus the extra pass added some useful tests, but the execution clue added no measured advantage over the matched extra pass. The corrected 19 first-round attacks included repeated assertions; the deduplicated count is 13. The exact per-arm task IDs and counts are in [`incremental_attack_eligible.json`](results/runtime-v5/self-test-16-extend/incremental_attack_eligible.json). PACE incremental scorer jobs: original `7520101`, corrected `7521297`.

## Decision and limits

These three single-seed, 16-question checks do not support a claim that self-test runtime feedback improves the frozen tester. We will not spend a full coder–tester training run on this version without a stronger matched diagnostic. The negative result is specific to this small bank, candidate selection, prompt format, and LFM3 checkpoint; it does not rule out iterative testing with a different model or feedback selection. A possible next diagnostic is to focus on the subset where the first draft actually reaches an exception, then compare short exception clues against the same append-only control.

PACE generation/scoring job pairs: `7514968`/`7515008`, `7519592`/`7519596`, and `7519877`/`7519906`; eligible-candidate rescoring job `7521297`. The corrected summary files are in [`results/runtime-v5/`](results/runtime-v5/). Full model outputs remain on PACE under `artifacts/runtime-study-v5/`. The fixed-bank comparator and its scoring protocol are documented in [`LFM3_RUNTIME_V4_FIXED_BANK.md`](LFM3_RUNTIME_V4_FIXED_BANK.md).
