# LFM3 AST coverage and runtime feedback results

See [the experiment protocol](LFM3_AST_RUNTIME.md) for training and evaluation details.

Completed all 2,422 optimizer steps. Across 9,688 training problems, 5,728 prompts displayed an AST label and 9,593 displayed runtime observations. The collector recorded 35 errors.

## Coder validation

| Coder | Greedy pass@1 (1K) | Greedy pass@1 (4K) | Sampled pass@1 | Pass@8 | Truncations (1K / 4K) |
|---|---:|---:|---:|---:|---:|
| Untrained LFM3 | 55.35% | 69.93% | 56.69% | 74.72% | 214 / 63 |
| Candidate only | 76.75% | 76.38% | 74.42% | 85.24% | 1 / 0 |
| Raw arcs | 73.99% | 74.17% | 73.18% | 84.13% | 118 / 60 |
| AST predicates | 73.43% | 73.43% | 73.02% | 83.76% | 0 / 0 |
| AST predicates + runtime values | 73.80% | 73.80% | 73.99% | 83.76% | 4 / 0 |

## Tester validation

All rows use the same 196 of 200 successfully scored functions.

| Tester | Mut@1 | Mut@2 | Mut@5 | Functions with a valid assertion by query 5 |
|---|---:|---:|---:|---:|
| Untrained LFM3 | 10.33% | 18.96% | 21.39% | 76/196 |
| Candidate only | 20.58% | 21.13% | 21.13% | 82/196 |
| Raw arcs | 19.77% | 19.77% | 19.77% | 76/196 |
| AST predicates | 19.86% | 19.98% | 19.98% | 83/196 |
| AST predicates + runtime values | 22.53% | 22.66% | 23.04% | 84/196 |

## Validation records

- Combined coder [summary](report/lfm3-ast-runtime/coder/summary.json) and [per-task outcomes](report/lfm3-ast-runtime/coder/tasks.jsonl). Baseline records are in [the full validation report](LFM3_FULL_VAL_EVAL.md) and [the coverage report](LFM3_DUAL_COVERAGE.md).
- Tester [summary](report/lfm3-ast-runtime/tester/summary.json) includes validity, mutation, and branch coverage at queries 1, 2, and 5 for all five testers. Assertion totals include repeats.
  - [Untrained LFM3 per-function outcomes](report/lfm3-ast-runtime/tester/base/tasks.jsonl)
  - [Candidate only per-function outcomes](report/lfm3-ast-runtime/tester/candidate-only/tasks.jsonl)
  - [Raw arcs per-function outcomes](report/lfm3-ast-runtime/tester/coverage-arcs/tasks.jsonl)
  - [AST predicates per-function outcomes](report/lfm3-ast-runtime/tester/branch-predicates/tasks.jsonl)
  - [AST predicates + runtime values per-function outcomes](report/lfm3-ast-runtime/tester/branch-predicates-runtime/tasks.jsonl)
