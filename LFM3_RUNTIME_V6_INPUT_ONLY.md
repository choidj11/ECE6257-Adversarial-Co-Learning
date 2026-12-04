# Runtime-guided input selection: 16-question diagnostic

## Question and protocol

Does the frozen LFM3-1.7B tester use candidate-only execution values to propose better **new inputs**, when it no longer has to write expected answers? This is a tester-only fixed-bank diagnostic, not coder–tester training or a pass@1/pass@8 measurement.

The experiment reused the 16 KodCode questions, selected coder candidates, and 32 E5 first-draft test sets from the v4/v5 fixed bank. Both arms saw the question, function signature, and up to eight already tried first-draft inputs. The runtime arm additionally saw up to 128 tokens of candidate execution observations on the first four first-draft assertions; the control saw no new execution clue. Both generated at most two new function calls per draft with one frozen LFM3 sample, temperature 0.7, top-p 0.95, seed 2026, and a 160-token completion cap. The longest prompt was 569 tokens. Runtime clues were nonempty for 23/32 drafts; collection failed for four drafts.

Only literal-only calls to the target function were parsed. Inputs already present in that draft were removed. A separate sandbox ran each new input on the KodCode reference and the same selected candidate; it never sent reference outputs to the tester. Two of the 16 selected candidates were unavailable and were excluded from the comparison. A reference-runnable input means only that the reference returned without an exception; it does **not** prove that the input satisfies the task's semantic constraints.

## Results

| Metric | No new execution clue | Candidate runtime clue |
| --- | ---: | ---: |
| Parsed literal calls | 46 | 46 |
| New calls after removing draft inputs | 31 | 34 |
| New calls runnable on reference, with available candidate | 16 | 20 |
| Reference–candidate output differences | 0 | 1 |
| Differences passing manual input-validity review | 0 | 0 |

The sole raw difference was on `Leetcode_34042_C`, `maxEvents(events)`, for `events=[[5,1]]`. Here the event's start day exceeds its end day. The reference implementation iterates over days from start through end and therefore finds none; the selected candidate counts the interval as an event. This reversed interval is not a valid event interval, so the raw difference is not evidence of a useful bug-finding test. The stored `input_score.json` intentionally preserves the raw reference-runnable count and the flagged case; the manual validity judgment is documented here rather than silently changing the machine result.

The runtime arm yielded four more reference-runnable new calls, but this single-seed, 16-question check produced **no verified discriminating input in either arm**. We therefore have no basis to claim a runtime-value improvement or launch long coder–tester training for this version. This also exposes an oracle problem: checking only whether an input runs on a reference program is weaker than checking whether it is permitted by the problem specification. The local task description for this example states only that the function returns the maximum number of events; it omits interval constraints that would have rejected the reversed interval before scoring.

### Contract-screened, equal-budget comparison

We added a conservative validity screen for all 16 fixed tasks and reran the **saved outputs**, with no new model calls. It binds arguments to the recorded function declaration, checks stated basic types and matrix shape, and rejects reversed event intervals. For file sizes and task durations it also requires nonnegative integers. The screen does not infer unspecified numeric limits or prove full semantic validity. The control is independent second-pass resampling with the same first-draft context, 32 prompts, two-input cap, 160-token completion cap, model, seed, and candidate bank as the runtime arm; only the candidate execution clue differs.

| After screening | No execution clue | Runtime clue |
| --- | ---: | ---: |
| Parsed literal calls | 46 | 46 |
| New calls after removing draft inputs | 31 | 34 |
| Passed conservative input contract | 21 | 22 |
| Also runnable on reference, with available candidate | 16 | 18 |
| Reference–candidate differences | **0** | **0** |

The control lost nine calls to missing/wrong arguments and one to matrix shape. The runtime arm lost eight to arguments, two to matrix shape, one to the reversed event interval, and one to grid shape. Two tasks still had no available selected candidate. The screened scorer completed with zero sandbox failures (PACE job `7521031`). Its exact counts and rejection reasons are in [`input_score_contract.json`](results/runtime-v6/input_score_contract.json).

### Deterministic repair of missing arguments

As a cheap format repair, we filled **only absent parameters** from an already-seen, contract-valid call in the same first draft. The model's supplied arguments were never changed, and neither GT answers nor candidate outputs were used for repair. We applied the identical rule to both saved arms, with no new generation calls. The control repaired eight calls; the runtime arm repaired seven. After deduplication and contract screening, GT-runnable inputs with an available candidate rose from 16 to 21 for control and from 18 to 22 for runtime. Both arms still found **zero** reference–candidate differences. Exact output: [`input_score_repaired.json`](results/runtime-v6/input_score_repaired.json), PACE job `7521206`.

## Reproduction and next decision

Generation job `7520676` and all scoring jobs (`7520678`, `7521031`, `7521206`) completed. Exact summaries are in [`results/runtime-v6/`](results/runtime-v6/); full generated inputs remain on PACE under `artifacts/runtime-study-v6/input-only-16/`. The matched small experiment does not justify scaling this prompt. Argument repair improves input validity but not bug discovery on this bank. A next attempt needs a harder bank or an input proposal that reaches candidate faults under a fixed execution budget; it must pass a validity/attack gate before any long training.
