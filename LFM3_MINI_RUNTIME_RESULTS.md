# LFM3 128-problem quick comparison (2026-12-03)

Both arms start from the same LFM3-1.7B weights and train on the first 128 rows of the seed-42 shuffled KodCode train_full.parquet: 4 problems/step, 8 rollouts, 32 steps (one epoch), 1024-token completions, lr 1e-6, beta 0.001. The only tester-context change is none (Tianyou baseline) versus runtime (candidate code plus bounded execution feedback). The baseline used micro-batch 16; runtime used micro-batch 8 after a micro-batch-16 attempt ran out of GPU memory at step 2. Both completed on one H200 without saving checkpoints.

In-process evaluation used the fixed seed-2026 held-out 64 HumanEval+/MBPP+ tasks at steps 0, 8, 16, 24, and 32. The harness was corrected to call check(candidate), permit 4 MiB programs, and use a 20-second execution timeout (commit 5893b08). All figures below use the corrected harness.

| Step | Baseline greedy pass@1 | Runtime greedy pass@1 | Baseline pass@8 | Runtime pass@8 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 48.44% (31/64) | 48.44% (31/64) | 71.88% (46/64) | 71.88% (46/64) |
| 8 | 62.50% (40/64) | 65.62% (42/64) | 81.25% (52/64) | 81.25% (52/64) |
| 16 | 60.94% (39/64) | 60.94% (39/64) | 82.81% (53/64) | 73.44% (47/64) |
| 24 | 64.06% (41/64) | 60.94% (39/64) | 81.25% (52/64) | 79.69% (51/64) |
| 32 | 62.50% (40/64) | 59.38% (38/64) | 78.12% (50/64) | 76.56% (49/64) |

At step 32, sampled pass@1 was 63.09% for baseline and 59.38% for runtime. Runtime is lower by 3.12 percentage points on greedy pass@1 and 1.56 points on pass@8. Mean training tester reward was 0.283 versus 0.297 (runtime higher); coder reward was 0.448 versus 0.447. Runtime feedback collection failed for 15 of 128 problem exposures (11.7%); successful or attempted feedback averaged 154.5 tokens per step's problem average. These training rewards do not establish held-out improvement.

Jobs: baseline 7498646 (COMPLETED, 21:54); runtime 7498834 (COMPLETED, 20:15). Local PACE outputs: artifacts/mini-none-128/metrics.jsonl and artifacts/mini-runtime-128-mb8/metrics.jsonl. The failed runtime micro-batch-16 attempt was job 7498647.

Interpretation: This is one seed and a 64-task development set. Runtime mode adds both candidate code and execution feedback, so a code-only arm is needed to isolate execution feedback. The two completed arms also used different micro-batch sizes for memory. No checkpoints were retained; the 478 other validation tasks were not evaluated for these mini-trained models. The step-8 lead does not persist to step 32.
