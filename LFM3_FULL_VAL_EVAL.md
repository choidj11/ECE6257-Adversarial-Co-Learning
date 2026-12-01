# LFM3-1.7B on the full Code-A1 validation set, with a corrected harness

Date: 2026-11-30. Jobs 7443569 (base, 7 min 57 s) and 7443570 (final, 9 min 8 s), 1x H100 each.
Model evaluated: the coder from the full-KodCode dual `acg_llm` run (`LFM3_DUAL_LLM_FULL_RESULTS.md`), checkpoint `artifacts/lfm-dual-llm-full/ckpt/step-1614/coder`, compared with the original LFM3-1.7B.

## Summary

- The old held-out harness never ran the tests (details below). Earlier held-out numbers measure whether the model writes complete, parseable code that defines the function, not whether the code is correct.
- With the tests actually run, on all 542 tasks, training takes greedy pass@1 at 1024 tokens from **55.4% to 73.4%** and pass@8 from **74.7% to 82.5%**.
- Most of the greedy gain at 1024 tokens comes from the model no longer being cut off. With a 4096-token budget the base already reaches 69.9%, against 73.1% for the trained model.

## Harness bug and fix

The 64-task protocol (`scripts/lfm_eval_vllm.py`, and the in-process eval in `scripts/lfm_dual_grpo_llm.py` that reuses it) builds this program:

```python
program = model_code + "\n\ncandidate = <function_name>\n" + row["test"]
```

In both HumanEval+ and MBPP+, `row["test"]` defines helpers and a `def check(...)` function that holds every test input and assertion. Nothing calls `check`. The program only runs imports and definitions, so it exits 0 whenever the model code parses, defines the expected function name, and has no failing top-level code.

The base model is verbose: at 1024 tokens, 214 of 542 greedy outputs are cut off, which leaves broken or missing code, and those count as failures. Training shortened outputs from about 690 to about 300 tokens, so almost every output became complete code and "passed". Run with the same bug, the evaluation in this document gives the trained model 98.3% (HumanEval+ 97.0%).

Changes in `scripts/lfm_eval_full_val.py`:

| Change | Reason |
|---|---|
| Append `check(candidate)` after the tests | Run the tests. Code-A1's `code/rl/reward.py` does the same (`code + f"\ncheck({entry_point})"`). |
| Prepend `function_declaration` to HumanEval+ `GT_code` when it holds only the body (140 of 164 tasks) | Needed only to measure the GT ceiling. It does not affect model scores. |
| Program-size limit 128 KB → 4 MB (new `max_bytes` argument of `isolated_run`, default unchanged) | 22 tasks have test files larger than 128 KB. They were rejected as `source_too_large`. |
| Per-program timeout 5 s → 20 s | Once the tests run, HumanEval+ tasks execute hundreds of inputs. |
| All 542 tasks; extra greedy run at 4096 tokens | Scope: the 64-task set is too small, and the 1024-token budget mixes truncation with correctness. |

Training rewards are not affected. The KodCode reward appends `assert` statements to the code (`isolated_run(code + "\n" + t)`), so those tests do run.

## Setup

| | |
|---|---|
| Tasks | `Code-A1/code/rl/val_data/validation_data_mix.parquet`: 542 tasks, HumanEval+ 164 and MBPP+ 378. The 64-task held-out set is the first 64 after a `random.Random(2026)` shuffle: 28 HumanEval+ and 36 MBPP+. |
| Prompt | Chat template with `enable_thinking=False`, the same as the 64-task protocol. |
| Decoding | vLLM bf16, seed 2026. Greedy at 1024 tokens and at 4096 tokens. 8 samples at T 0.7, top-p 0.95, 1024 tokens. |
| Sandbox | Bubblewrap, no network, 2 GB address space, 4 MB program limit, 20 s timeout. |
| GT ceiling | 506 / 542 (93.4%): HumanEval+ 130 / 164, MBPP+ 376 / 378. |

The 36 tasks whose GT solution fails are listed below. Their cause has not been investigated. Scores in this document use all 542 tasks as the denominator.

## Results

### All 542 tasks

| | base | final (step 1614) |
|---|---:|---:|
| greedy pass@1, 1024 tokens | 55.4% | **73.4%** |
| greedy pass@1, 4096 tokens | 69.9% | **73.1%** |
| sampled pass@1 (8 samples) | 56.7% | **72.4%** |
| pass@8 | 74.7% | **82.5%** |
| greedy cut off, 1024 / 4096 tokens | 214 / 63 | 2 / 0 |

### By benchmark

| | base | final |
|---|---:|---:|
| **HumanEval+ (164)** greedy@1024 | 37.8% | 73.2% |
| greedy@4096 | 71.3% | 71.3% |
| sampled pass@1 | 39.2% | 73.6% |
| pass@8 | 65.2% | 86.6% |
| cut off @1024 | 120 | 0 |
| **MBPP+ (378)** greedy@1024 | 63.0% | 73.5% |
| greedy@4096 | 69.3% | 73.8% |
| sampled pass@1 | 64.3% | 71.9% |
| pass@8 | 78.8% | 80.7% |
| cut off @1024 | 94 | 2 |

### The 64-task held-out subset

| | base | final | earlier in-process report (old harness) |
|---|---:|---:|---:|
| greedy pass@1, 1024 tokens | 51.6% | 62.5% | 59.4% → 92.2% |
| greedy pass@1, 4096 tokens | 70.3% | 60.9% | — |
| sampled pass@1 | 47.5% | 60.7% | 61.9% → 93.2% |
| pass@8 | 70.3% | 75.0% | 81.2% → 93.8% |

On this subset the trained model scores below the base at 4096 tokens. With 64 tasks a few tasks move this by several points. The full-set numbers are the ones to use.

### Per task (final vs base)

- Sampled correct count (out of 8): up on 203 tasks, down on 49.
- Greedy at 1024 tokens: 114 tasks newly solved, 16 newly failed.

## Reading the results

1. Training helps, but far less than the old 59% → 92% suggested.
2. At 1024 tokens, most of the gain is truncation. HumanEval+ greedy is 71.3% for both models at 4096 tokens. The trained model writes about half as many tokens for the same greedy accuracy.
3. Sampling quality improved more than greedy: HumanEval+ sampled pass@1 39% → 74% and pass@8 65% → 87%. MBPP+ improved less (pass@8 78.8% → 80.7%).

## Effect on earlier documents

Every held-out number produced by the 64-task harness has the same bug: `LFM3_TRAINING_RESULTS.md`, `LFM3_GT_CODER_RESULTS.md`, `LFM3_DUAL_LLM_RESULTS.md`, `LFM3_DUAL_LLM_FULL_RESULTS.md`, and the `eval/*` series on W&B. Those numbers should be read as "complete, parseable output" rates. The "60/64 ceiling" in `LFM3_DUAL_LLM_FULL_RESULTS.md` came from the 128 KB limit and no longer applies. The earlier HumanEval / BigCodeBench / ULT Lite report (`LFM3_EVALUATION.md`) uses a different harness and is not covered here.

## GT solution fails (36 tasks)

HumanEval/6, 10, 12, 13, 14, 17, 25, 27, 32, 38, 39, 50, 64, 81, 82, 93, 94, 99, 104, 105, 108, 116, 118, 119, 122, 127, 133, 141, 143, 145, 149, 150, 153, 161; MBPP/255, 590.

## Files and reproduction

| | |
|---|---|
| Results (in git) | `report/lfm3-full-val/{base,final-step1614}/summary.json` and `tasks.jsonl` (per task; `in_held64` marks the 64-task subset) |
| Results (local) | `artifacts/lfm-dual-llm-full/eval-full/` |
| Old-harness run, kept for comparison | `artifacts/lfm-dual-llm-full/eval-full-nocheck/` |
| Logs | `artifacts/setup/lfm-evalfull-7443569.log`, `artifacts/setup/lfm-evalfull-7443570.log` |

```bash
sbatch scripts/lfm_eval_full_val.sbatch --label base --output-dir artifacts/lfm-dual-llm-full/eval-full
sbatch scripts/lfm_eval_full_val.sbatch --label final-step1614 --output-dir artifacts/lfm-dual-llm-full/eval-full \
       --checkpoint artifacts/lfm-dual-llm-full/ckpt/step-1614/coder
```
