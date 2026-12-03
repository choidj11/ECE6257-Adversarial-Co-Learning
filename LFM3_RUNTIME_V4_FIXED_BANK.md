# Runtime feedback E6: fixed-candidate tester check

## Question and protocol

Does showing the tester a candidate's actual return value on a failed probe assertion help it write more valid, bug-finding tests than code alone or the existing compact runtime feedback (E5)? E6 shows the probe input, actual candidate return, an `assertion_failed` marker, and one nearby value change when available. It does not show the reference return value. **The failure marker is derived from a KodCode GT assertion, so E6 still uses an oracle signal.** This is a research limitation, even though the expected value is withheld.

PACE jobs: real Sandbox Fusion smoke `7514163` (completed), fixed-bank generation and Code-A1 scoring `7514240` (completed), strict GT-valid attack scoring `7514494` (completed). The first fixed-bank submission `7514172` failed before model generation because its default training data path did not exist; the successful rerun explicitly used `artifacts/study/train128_fast.parquet`.

The fixed bank used the first 16 questions from the same seed-42 128-question KodCode training file as the v3 32-step comparison. It sampled two coder outputs per question from the v3 code-only coder at temperature 0.7, top-p 0.95, seed 2026, and selected the first parseable output. The same selected code was shown in all three tester conditions. The frozen base LFM3-1.7B tester produced two test sets per question per condition at temperature 0.7, top-p 0.95, seed 2026, maximum 1024 tokens. E5 and E6 screened up to four GT probes and selected two. This is a **tester-only diagnostic**, not a coder training or pass@1/pass@8 result.

## Results

| Tester context | Parsed assertions | GT-valid assertions | GT-valid attacks on selected code | Attacked questions / 16 | Unique GT-valid assertions / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code only | 225 | 162 | 30 / 162 (18.5%) | 5 | 8.56 |
| Code + E5 compact runtime | 224 | 178 | 48 / 178 (27.0%) | 5 | 9.19 |
| Code + E6 failed-assertion clue | 200 | 145 | 35 / 145 (24.1%) | 4 | 7.00 |

The strict scorer ran every parsed assertion once against the GT implementation and once against the same selected candidate in Sandbox Fusion. An attack counts only if the original assertion passes GT and fails the candidate. All 96 test-set executions returned a score (zero sandbox failures). The earlier Code-A1 grid's unfiltered candidate-failure count was higher for E6, but it included assertions that were not GT-valid; it must not be described as an effective attack improvement. The Code-A1 validity totals differ slightly from the strict scorer because the Code-A1 implementation also penalizes duplicate tests.

E6 exposed a failed-assertion clue on 3/16 questions. Two of 16 questions had no parseable coder candidate in either sampled output; both were classified as unclosed code fences. Inspection of the saved raw outputs shows that these are incomplete generations, not just missing fence delimiters. Stripping the opening fence makes the text syntactically parseable, but both tasks' functions end in unfinished comments or a loop with no return on the ordinary path (the AST return nodes are only early exits). Treating them as recovered runnable solutions would mislabel incomplete code. Those two questions caused feedback collection errors in E5 and E6. The earlier v3 128-exposure run had 20/128 no-parseable cases, but those saved logs do not contain enough per-response data to assign reasons to all 20. The 2/16 diagnosis applies only to this new bank.

A separate 2048-token generation pilot on just these two questions (PACE job `7514614`) produced four outputs: two stopped at the 2048-token limit, two stopped naturally, and only one of four was recognized as parseable target code by the existing Code-A1 extractor. One question gained a parseable sample; the other did not. The pilot uses fresh sampling, so it does not show that a particular 1024-token output would have become complete if continued. It shows that raising the limit alone does not reliably fix the missing-candidate problem. Exact records: [`results/runtime-v4/coder-length-2048.json`](results/runtime-v4/coder-length-2048.json).

## Decision

E6 did not beat E5 on this matched 16-question tester check: it produced fewer GT-valid tests, fewer unique valid tests, and fewer valid attacks. A 32-step coder+tester E6 training run and 478-question coder evaluation are **not justified yet**. This small sample is a screening result, not proof that E6 is worse in general. The next iteration should address verbose, incomplete coder outputs and code-block extraction under a matched budget across arms; do not silently strip fences. Separately, test a revised clue that helps the tester infer the correct expected value from the specification without revealing the GT answer. Keep E5 as the current runtime comparator.

Exact machine-readable results: [`results/runtime-v4/fixed-bank-summary.json`](results/runtime-v4/fixed-bank-summary.json) and [`results/runtime-v4/valid-attack.json`](results/runtime-v4/valid-attack.json). The full generated bank and tester texts remain in PACE `artifacts/runtime-study-v4/fixed-bank/` and are not committed.
