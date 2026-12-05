# LFM3-1.7B dual GRPO with branch coverage feedback

This experiment measures whether execution coverage in the tester prompt improves the trained coder on the 542-task Code-A1 validation set. It extends the full-KodCode [dual GRPO run](LFM3_DUAL_LLM_FULL_RESULTS.md) with three matched tester prompts and uses the [corrected validation harness](LFM3_FULL_VAL_EVAL.md) for final scoring.

## Tester prompts

| Arm | Tester input | Comparison |
|---|---|---|
| `candidate-only` | Problem, signature, and one fresh coder solution | Control for access to candidate source |
| `coverage-arcs` | Same prompt plus covered and missed line-to-line arcs from fixed probes | Measures the effect of adding execution coverage |
| `branch-predicates` | Same prompt and raw arcs plus source conditions and missed directions where the AST mapping is confident | Measures the effect of naming missed branches |

The batched trainer selects the first parseable rollout that defines the expected function for each problem. The tester group shares that candidate context. For the two coverage arms, the sandbox executes the first two KodCode reference tests as fixed probes. Their expected answers are withheld from the prompt. The formatter budgets up to 384 tokens and trims both variants against the larger rendered prompt so an identical trace produces the same raw arcs in both arms. Ambiguous branches retain their raw arcs. When no predicate label is visible, the two coverage formats are identical.

All three arms still score every coder rollout against every generated test set for that problem. They use the same Code-A1 `acg_llm` reward, optimizer, and Mistake Book. See [the coverage pilot](COVERAGE_FEEDBACK_PLAN.md) for trace collection and AST mapping details.

## Full KodCode setup

| Setting | Value |
|---|---|
| Starting weights | LFM3-1.7B for both policies |
| Training data | All 9,688 rows in the checked-in KodCode training parquet, shuffled once with seed 42 |
| Schedule | One epoch, 2,422 optimizer steps, four problems per step |
| Rollouts | Eight coder and eight tester completions per problem, up to 1,024 tokens each |
| Optimization | Batched vLLM generation, GRPO, fp32 AdamW with bf16 compute, cosine decay from `1e-6`, KL coefficient `0.001`, reward `alpha=0.5` |
| Micro-batch | Two completions per backward pass in the memory retry |
| Checkpoints | Step 50, every 100 steps, and at step 2,422. The trainer retains the latest completed checkpoint. |

The earlier full-KodCode black-box run used 9,684 rows after a prompt-length filter and six problems per step. Use the matched candidate-only arm as the control for this experiment.

## Corrected full validation

Each final coder is evaluated on the same 164 HumanEval+ and 378 MBPP+ tasks without coverage hints. The evaluator invokes `check(candidate)`, allows up to 4 MiB of program source, and sets a 20-second execution limit. It reports greedy pass@1 at 1,024 and 4,096 tokens, sampled pass@1, pass@8, and greedy truncations. It saves per-task outcomes for paired comparisons.

Use raw arcs versus candidate-only to measure the effect of providing coverage, and branch predicates versus raw arcs to measure the incremental effect of labeling branches. Read short-budget greedy scores alongside truncation counts and the 4,096-token results.

## Run history

The frozen-candidate pilot found 21 branch hits unique to the predicate arm, two unique to raw arcs, and five common hits among the 50 tasks with a visible target and paired measurements. Each arm found one bug in that comparison. The earlier Transformers trainer produced eight-step checkpoints for both coverage arms. The full runs use the batched GRPO trainer and start from base weights.

The first GPU preflight, `7471408`, reached an H200 and failed before training because the node-local runtime and fallback archive were both absent. Slurm canceled the dependent training jobs. The evaluation jobs also failed during environment setup.

The shared Scratch `.venv-grpo` passed H200 preflight `7472432` with PyTorch 2.14.0+cu130, Transformers 5.22.2, and vLLM 0.34.0. Candidate-only training then ran out of GPU memory during step 114 with a micro-batch of 16, before the first checkpoint. The retry reduced the micro-batch to two. Its one-step H200 preflight `7474147` completed with Slurm exit code `0:0`.

| Arm | Training | Full validation |
|---|---|---|
| Candidate only | `7474148` saved step 2,422 before a vLLM shutdown crash (Slurm exit code `134:0`). | `7474149` loaded the final checkpoint and scored all 542 tasks. |
| Raw coverage arcs | `7474150` saved step 2,422. | `7474151` scored all 542 tasks. |
| Branch predicates | `7474152` hit its 16-hour limit at step 2,139. Retry `7523823` resumed from step 2,100 and saved step 2,422 on Dec. 3 at 10:42 p.m. EST. | `7474153` exited because the final checkpoint was missing. Retry `7523832` scored all 542 tasks by 10:55 p.m. EST. |

The branch-predicate retry requested four hours and used a 50 GiB Scratch preflight minimum. The trainer kept one completed checkpoint and wrote each new checkpoint before pruning the previous one.

## Final validation results

All scores use the 542-task validation set and the final step-2,422 coder checkpoints.

| Arm | Greedy pass@1 (1,024 tokens) | Greedy pass@1 (4,096 tokens) | Sampled pass@1 | Pass@8 | Greedy truncations (1,024 / 4,096) | Per-task results |
|---|---:|---:|---:|---:|---:|---|
| [Candidate only](report/lfm3-dual-coverage/candidate-only/summary.json) | 76.75% | 76.38% | 74.42% | 85.24% | 1 / 0 | [Tasks](report/lfm3-dual-coverage/candidate-only/tasks.jsonl) |
| [Raw coverage arcs](report/lfm3-dual-coverage/coverage-arcs/summary.json) | 73.99% | 74.17% | 73.18% | 84.13% | 118 / 60 | [Tasks](report/lfm3-dual-coverage/coverage-arcs/tasks.jsonl) |
| [Branch predicates](report/lfm3-dual-coverage/branch-predicates/summary.json) | 73.43% | 73.43% | 73.02% | 83.76% | 0 / 0 | [Tasks](report/lfm3-dual-coverage/branch-predicates/tasks.jsonl) |

Candidate-only scored highest on all four metrics. At 4,096 tokens, candidate-only passed 414 tasks, raw arcs passed 402, and branch predicates passed 398. Branch predicates had zero greedy truncations at both token budgets, compared with 118 at 1,024 tokens and 60 at 4,096 tokens for raw arcs.

### Comparison with Tianyou’s baselines

The untrained coder and Tianyou’s full black-box dual run were evaluated on the same 542 tasks with the corrected harness.

| Reference model | Greedy pass@1 (1,024 tokens) | Greedy pass@1 (4,096 tokens) | Sampled pass@1 | Pass@8 |
|---|---:|---:|---:|---:|
| [Base LFM3-1.7B](report/lfm3-full-val/base/summary.json) | 55.35% | 69.93% | 56.69% | 74.72% |
| [Plain coder + tester, step 1,614](report/lfm3-full-val/final-step1614/summary.json) | 73.43% | 73.06% | 72.42% | 82.47% |

At 4,096 tokens, candidate-only passed 18 more tasks than plain dual, raw arcs passed six more, and branch predicates passed two more. The plain dual tester saw the problem and signature. Candidate-only also showed it a fresh coder solution. Plain dual trained on 9,684 filtered problems at six problems per step, while the matched coverage runs used 9,688 problems at four per step. The prompt and training differences both contribute to the comparison. [Plain dual setup](LFM3_DUAL_LLM_FULL_RESULTS.md)

Tianyou’s ground-truth coder-only run trained one policy on reference tests. It tied the short plain dual run at 54/64 greedy passes after 32 steps. That evaluation used the older harness, which could define the test function without calling it. The coder-only checkpoint has no corrected full-validation score in the repository. [Short-run comparison](LFM3_DUAL_LLM_RESULTS.md) · [Harness correction](LFM3_FULL_VAL_EVAL.md)

### Where AST labels helped

In the frozen-tester pilot, a fresh reference-valid assertion hit a named missed branch on 26/50 tasks with AST labels and 7/50 with raw arcs. These 50 tasks had a visible label and paired measurements. Each arm discovered one bug across the 152 pilot tasks. The pilot shows improved branch targeting, with too few bug discoveries to establish an improvement in fault detection. [Pilot results](COVERAGE_FEEDBACK_PLAN.md)

In the completed AST run, labels were visible on 5,622 of 9,688 training problems (58.0%). A label describes one rollout, while the tester reward averages over the problem’s valid coder rollouts and has no direct term for hitting that branch. The AST arm averaged 8.03 reference-valid assertions per generated test set and a logged attack rate of 15.33%. Raw arcs averaged 7.89 and 16.72%, respectively. These are descriptive averages over the 2,422 completed optimizer steps per arm, counting the final attempt for replayed steps. Each arm’s coder evolved during training, so the averages combine changes in coder and tester behavior. [Trainer and reward aggregation](scripts/lfm_dual_grpo_llm.py)

At 4,096 tokens, AST passed 34 validation tasks that raw arcs failed. Raw arcs passed 38 that AST failed. The paired difference was −0.74 percentage points (95% paired task-bootstrap interval −3.87 to +2.40 points, 20,000 resamples, seed 42). The interval measures task variation for these checkpoints. Each arm used one training seed. [AST per-task results](report/lfm3-dual-coverage/branch-predicates/tasks.jsonl) · [Raw-arcs per-task results](report/lfm3-dual-coverage/coverage-arcs/tasks.jsonl)

### Raw-arcs truncation follow-up

Of the 60 raw-arcs completions that reached 4,096 tokens, 38 passed and 22 failed. The original evaluator saved outcomes and truncation flags. Slurm job `7524149` regenerated the first 10 truncated failures in validation order using the final raw-arcs checkpoint and the original greedy decoding settings with a smaller batch. Six hit the token limit again, including one that passed. The four that stopped earlier all failed.

All six replayed completions that hit the limit had already closed their first Python block. The evaluator scored that block, and several completions continued with repeated code or alternate versions. For example, `MBPP/126` chose a greatest-common-divisor approach, but its first block defined a two-argument `sum` function and called it with one argument. The replay text is stored locally at `artifacts/lfm3-kodcode-coverage-mb2/full-val/coverage-arcs/regenerated-10.jsonl`.

## Files and reproduction

| File | Role |
|---|---|
| [lfm_dual_grpo_llm.py](scripts/lfm_dual_grpo_llm.py) | Batched trainer with tester feedback arms and seeded training order |
| [feedback_signals.py](scripts/feedback_signals.py) | AST branch labels and shared prompt budget |
| [lfm_eval_full_val.py](scripts/lfm_eval_full_val.py) | Corrected coder evaluator with final checkpoint checks |
| [setup_lfm_grpo.sh](scripts/setup_lfm_grpo.sh) | Builds the shared Scratch `.venv-grpo` runtime |
| [submit_lfm_kodcode_coverage.sh](scripts/submit_lfm_kodcode_coverage.sh) | Submits the three training and evaluation pairs behind a GPU preflight |

The memory retry writes to `artifacts/lfm3-kodcode-coverage-mb2/` and records job IDs in `slurm-jobs.tsv`. Training metrics stream to each arm's local `metrics.jsonl`, and evaluations write `full-val/<arm>/summary.json` and `tasks.jsonl`. This workflow records metrics locally.

Run `bash scripts/setup_lfm_grpo.sh` once to install the runtime on shared Scratch. Both launchers prefer `.venv-grpo/bin/python`. Set `LFM_GRPO_PYTHON` to the absolute path of another compatible shared interpreter if needed.

From the project root, submit a one-step preflight and queue the full runs in a fresh output directory.

```bash
output=artifacts/lfm3-kodcode-coverage-repeat
preflight=$(sbatch --parsable --time=00:30:00 scripts/lfm_dual_grpo_llm.sbatch \
  --train-file Code-A1/code/rl/train_data/kodcode_hard_dual_model_training_data_mix.parquet \
  --shuffle-training --problems 9688 --problems-per-step 4 --max-steps 2422 --micro-batch 2 \
  --eval-every 0 --stop-after-step 1 --save-at none \
  --tester-feedback branch-predicates --output "$output/preflight")
bash scripts/submit_lfm_kodcode_coverage.sh "${preflight%%;*}" "$output"
```
