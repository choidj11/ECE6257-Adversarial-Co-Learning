# Runtime feedback experiment (Jack)

This branch starts from `tianyou-lfm3-dual-llm` and leaves its default
`--tester-context none` behavior intact. The other modes use the first
syntactically valid code among the existing coder samples for each problem as
a shared context for its eight tester rollouts. Rewards, optimizer, training
order, and the 8-by-8 evaluation grid are unchanged.

| Mode | Tester receives |
| --- | --- |
| `none` | Question and function signature (Tianyou baseline) |
| `code` | Baseline prompt plus one candidate code sample |
| `runtime` | `code` prompt plus bounded failure scenes and variable changes |

For `runtime`, the first two fixed KodCode GT tests are run on the candidate
inside Sandbox Fusion. Their source and expected answers are never put in the
tester prompt. The runtime summary is capped at 384 LFM3 tokenizer tokens.
Each step logs feedback collection time, token count, failures, exception rate,
variable-change rate, and how often the first coder sample was skipped or no
parseable code was found. Step 1 also saves two example tester contexts in
`samples_step1.json` for auditing. A failed collection is recorded; if all
collections fail in a batch, training stops.

## PACE smoke checks

From the project root on PACE, submit the CPU smoke check:

```bash
sbatch scripts/runtime_context_smoke.sbatch
```

Its log must show `"passed": true`, branch coverage 2/2, an `IndexError`
with input and index/length, a variable change, and feedback under 384 tokens.
The smoke check needs `.venv-rl`, a local LFM3 tokenizer, and Sandbox Fusion.
PACE CPU job 7449058 passed on 2026-12-01: branch coverage 2/2, an `IndexError`
with input/index/length, a variable changing from 0 to 2, and 186 feedback
tokens. An earlier check exposed a tracing conflict; `profile_probe.py` now
records observed arcs independently of the variable profiler.

The one-step GPU smoke used the first six rows of the checked-in KodCode
training parquet, without Qwen preprocessing. Its local file is
`artifacts/study/train_smoke.parquet` (SHA-256
`f972c292f239fee0c7afdd19ace5396efb16b226976344d9c7aeaa80c789dc27`).
It uses a project-local `.venv-grpo` on Scratch, not the packaged environment
required by the full-study batch script:

```bash
sbatch --time=01:00:00 scripts/lfm_dual_grpo_direct.sbatch \
  --output artifacts/lfm-dual-runtime-step1-selected \
  --train-file artifacts/study/train_smoke.parquet \
  --problems 6 --rollout-n 8 --problems-per-step 6 --max-steps 1 \
  --eval-every 0 --save-at none --tester-context runtime
```

GPU jobs 7449167 (first-sample selection) and 7449406 (first-parseable
selection) each completed step 1 with Slurm exit code 0. The first run had
4/6 feedback collection errors. The updated run selected a later coder sample
for 2/6 problems, had 3/6 collection errors (all three had no parseable coder
sample), and observed variable changes for 3/6. Its feedback averaged 107
tokens and 1.77 seconds per six-problem step; peak device memory was 83.47 GiB.
Both runs used 8 coder and 8 tester rollouts per problem, with no evaluation or
checkpoint. Reward differences between these independent stochastic runs are
not evidence of performance improvement.

Check `metrics.jsonl` and `samples_step1.json` before a full run. The high
no-code rate can dilute runtime feedback early in training and should be
tracked on the full dataset. Use a fresh output directory for each mode; the
protocol file prevents incompatible resume.

## Full comparison

Match Tianyou's full KodCode run: `train_full.parquet`, 9,684 problems,
6 problems/step, 8 rollouts, 1,614 steps, seed 42, 1,024 completion tokens,
lr 1e-6, KL coefficient 0.001, and held-out evaluation every 100 steps.
Change only `--tester-context` and the output directory. Run `runtime` first;
run the `code` control if resources allow, to separate the effect of candidate
code from the effect of execution values.

Compare tester validity and attack rate, coder/tester rewards and KL, feedback
cost and failure rate, and coder pass@1/pass@8. The 64-task held-out set is
nearly saturated and has a 60/64 harness ceiling; use Tianyou's corrected full
validation evaluation for the primary coder comparison.
