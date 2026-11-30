# AST-Annotated Coverage Feedback Pilot

## Research question

Does labeling a missed branch with its source condition and direction help a tester find more bugs than seeing the same raw coverage arcs? Start with frozen HumanEval candidates and one fixed tester checkpoint. This measures the immediate effect of the prompt. A later co-training ablation would answer whether that effect transfers to learned coder or tester performance.

## Comparison

| Arm | Tester input |
| --- | --- |
| `coverage-arcs` | Candidate source and the existing `coverage.py` feedback, including covered and missing line-to-line arcs. |
| `branch-predicates` | Identical source and coverage fields, plus AST labels on missing arcs that can be mapped confidently. |
| `standard` | Candidate source and the standard tester prompt, with no coverage feedback. Use this secondary baseline to estimate the overall value of providing coverage. |

Use both coverage arms. They share the same collector, candidate, and two fixed probes for each task. Freeze the tester checkpoint, decoding, assertion limit, and output cap. Apply a common 384-token feedback cap and keep the same raw arcs in both coverage prompts for each task. Record the actual token counts and how many labels survive trimming. The annotated arm can use more input tokens within the cap, so the comparison estimates the practical effect of adding labels under a shared cap. The pilot's probe-input and probe-outcome arms answer a separate question and can be run independently of the primary comparison.

## What the helper does

`missed_predicates(code, covered, missing)` in [feedback_signals.py](scripts/feedback_signals.py#L44) interprets coverage after the sandbox has run. It parses the exact measured candidate source, finds single-line `if` conditions, and looks for two outgoing destinations among the covered and missing arcs. It identifies the true destination from the first statement in the body. For an explicit `else`, it checks the false destination against the first statement in that suite. Without an `else`, it takes the other destination. It emits labels only for arcs present in the missing list.

For example, if line 2 is `if x < 0:` and its body starts on line 3, a missing arc `[2, 3]` becomes `{"arc":[2,3],"condition":"x < 0","missed_direction":true}`. The coverage collector establishes that the jump was missed. The helper adds the condition and direction. When mapping is ambiguous or parsing fails, the raw arc remains available. This borrows CoverUp's idea of mapping measured coverage gaps back to source. Our prompt also explicitly labels the direction when the mapping supports it. [CoverUp source mapping](https://github.com/plasma-umass/coverup/blob/main/src/coverup/segment.py)

## Where the pilot fits

The earlier Qwen co-training runs used [feedback_trainer.py](scripts/feedback_trainer.py) to pass probe feedback into the tester's training prompt. The pilot reuses the probe collector and runs with saved coder outputs and a frozen tester checkpoint. An eventual training experiment would need to route the new feedback format through the trainer.

1. **Select candidates.** `feedback_pilot.py generate` reads saved HumanEval coder outputs, extracts one candidate per task, and picks two eligible literal-input assertions from the task's fixed tests as probes.
2. **Collect one trace per candidate.** The pilot calls `collect_batch()` in [execution_feedback.py](scripts/execution_feedback.py). The sandbox runs the two probes through [profile_probe.py](scripts/profile_probe.py) and returns covered and missing candidate arcs along with probe outcomes or a collection error. Both coverage arms share this trace.
3. **Build prompts and generate assertions.** After the planned wiring, `feedback_pilot.py` will call `missed_predicates()` from `feedback_signals.py` to annotate the trace and call `format_pilot_feedback()` to construct each arm's feedback. The raw arm gets line pairs and the annotated arm gets the same pairs plus labels where available. The pilot passes the problem, candidate source, and each arm's feedback to the frozen tester and saves the responses.
4. **Score generated tests.** `feedback_pilot.py score` uses `assertion_call()` from `feedback_signals.py` to parse and normalize literal calls so it can compare generated inputs with the fixed probes. It runs each accepted assertion against the reference and runs reference-valid assertions against the candidate. A candidate failure on a fresh input counts as a bug discovery. The planned coverage check will also record whether those fresh assertions hit the prompt's target arcs.
5. **Compare the same tasks.** `feedback_pilot.py analyze` checks that every selected task has a score for each active arm, aggregates metrics, and computes paired differences and bootstrap intervals. These results describe tester behavior at inference with fixed weights.

## Code changes

| File and function | Change |
| --- | --- |
| [feedback_signals.py](scripts/feedback_signals.py#L44) · `missed_predicates()` | Extend single-line `if` mapping to simple single-line `while` headers. Match the body entry and the normal false-condition exit to observed destinations. Include the statement type so labels distinguish a missing `if` direction, loop entry, and normal loop exit. Leave ambiguous arcs unlabeled. |
| [feedback_pilot.py](scripts/feedback_pilot.py#L86) · `generate()` | After `collect_batch()`, attach labels to the trace. Use an empty label list when collection fails and retain the failure status. Replace the older training formatter call with `format_pilot_feedback(..., max_tokens=384)`. Preserve identical raw arcs within each prompt pair and save the target arcs whose labels survive trimming. If the run includes probe arms, populate normalized probe calls and their matching outcomes. |
| [feedback_pilot.py](scripts/feedback_pilot.py#L144) · `score()` | For the mechanism check, collect candidate coverage on fresh reference-valid assertions. Compare executed arcs against the same saved target set for both coverage arms. Keep collection failures distinguishable from successful measurements with no target hits. |
| [feedback_pilot.py](scripts/feedback_pilot.py#L172) · `analyze()` | Report paired bug-discovery results and target-hit rates, including how many tasks had a visible target label and how many target-hit measurements were available. |

### Checks before the full pilot

- Exercise `if ... else`, `if` fallthrough, `while` entry and normal exit, `while ... else`, an unmappable arc, and a failed trace. A `break` is separate from the condition becoming false. Treat `and` and `or` as one condition at this coverage granularity. Per-operand outcomes would require additional runtime instrumentation and are outside this pilot.
- Inspect a rendered prompt pair for identical raw arcs, labels only in the annotated arm, and no expected probe answers in either prompt. Run a small end-to-end smoke sample through generation, scoring, and analysis.

## Scoring and reporting

- **Primary outcome:** the fraction of candidates for which the tester finds at least one reference-valid assertion that fails on the candidate and uses an input distinct from the fixed probes. Compare the same tasks across arms and report the paired difference, discordant task counts, and a paired bootstrap interval.
- **Mechanism check:** among tasks with a target label visible in the prompt, measure whether a fresh reference-valid assertion exercises one of those same arcs. Use the same target set to score both arms. This distinguishes reaching a target from finding a fault there.
- **Diagnostics:** report label availability before and after trimming, reference-valid assertion counts, probe-input reuse, collection and scoring failures, and actual feedback tokens. Use all eligible paired tasks for the primary result and report the visible-label subset separately.
- **Evidence to retain:** frozen candidate and probe IDs, traces, rendered prompts, generations, scoring records, and analysis JSON. Record the model, settings, and task counts alongside the results.

## Status

Implemented in the pilot. A synthetic fixture passed generation, scoring, and analysis with controlled model responses and coverage traces. It verified that both prompts carry the same raw arcs and that the known bug and target arc are counted. The fixture does not measure model performance.

The HumanEval run uses the pinned base LFM3-1.7B as both the coder and the tester. The coder uses the published inference protocol. The tester uses Transformers with SDPA, greedy decoding, thinking disabled, and a 1,024-token output cap. The SandboxFusion client sends requests to the local Bubblewrap-backed runner.

After preparing the environments in [ENVIRONMENT.md](ENVIRONMENT.md), download only the required dataset and model and submit the dependent jobs:

```bash
source scripts/activate.sh lfm
uv pip install --python .venv-lfm/bin/python sandbox-fusion==0.3.7
python scripts/download_assets.py --human-eval-only
python scripts/download_lfm_model.py
coder_job=$(sbatch --parsable scripts/generate_lfm_evaluation.sbatch humaneval)
python scripts/submit_feedback_pilot.py \
  artifacts/lfm3-evaluation/humaneval/coder-generations.jsonl \
  models/LFM3-1.7B artifacts/lfm3-coverage-pilot \
  --backend transformers --after "${coder_job%%;*}"
```

## LFM3 pilot results

The coder produced 164 HumanEval outputs in job `7439944`. The pilot evaluated all 152 candidates eligible under the fixed-probe selection rules, with five tester responses per candidate across the five arms. Tester generation, Bubblewrap scoring, and paired analysis used jobs `7440087`, `7440088`, and `7440089`. The frozen generations and their SHA-256 are under `artifacts/lfm3-evaluation/humaneval/`. Pilot prompts, traces, scores, and job IDs are under `artifacts/lfm3-coverage-pilot/` and its adjacent job manifest.

| Metric | Raw arcs | AST-annotated arcs |
| --- | ---: | ---: |
| Candidates with a bug found on a fresh input | 1/152 | 1/152 |
| Candidates with a named branch hit on a fresh reference-valid input | 7/50 (14%) | 26/50 (52%) |
| Reference-valid assertions | 239 | 371 |
| Tester responses at the 1,024-token cap | 127/152 | 115/152 |
| Mean feedback tokens | 48.1 | 77.6 |

The target-hit comparison uses the 50 tasks with a visible target and measurements for both arms. There were 21 hits unique to the AST arm, two unique to raw arcs, five in both, and 22 in neither. Each coverage arm found a bug on a different task. The paired bug-discovery difference was 0 percentage points, with a 95% task-bootstrap interval of −1.97 to +1.97 points. The standard, probe-input, and probe-outcome arms each found a bug on one of 152 tasks. The pilot therefore observed more hits on named branches with AST labels and no increase in the primary bug-discovery count.

Labels were visible on 51 of 152 tasks. Initial coverage collection returned an error on 31 tasks, which remain in the main paired denominator. The small number of bug-discovery events, frequent response truncation, single tester checkpoint, and unequal actual prompt lengths limit what this pilot establishes about bug finding or co-training.

A separate official HumanEval harness audit (job `7440825`) found 115 passes, 31 syntax errors, three assertion failures, and three name errors among the 152 pilot candidates. Only two candidates in the 50-task branch-hit comparison failed the harness. On HumanEval/70, the annotated arm hit the named empty-list branch and got the expected value. Its bug discovery came from nonempty-list assertions that caught a missing return elsewhere.

## LFM3 co-training integration

The dual-policy trainer accepts `--feedback coverage-arcs` or `--feedback branch-predicates`. It runs the first two KodCode ground-truth tests as fixed probes on each fresh coder rollout and uses the same annotation and formatter as the pilot. The labels describe the candidate's execution and expected answers are withheld from the prompt. Both formats are checked against the existing tester input limit, with feedback shortened against the larger rendered prompt so both formats retain the same raw arcs for an identical trace and candidate. Training logs retain the actual feedback text, token count, trace, and collection failures for each rollout. Both arms use the existing LFM3 dual-policy reward, Mistake Book, and optimizer.

The full comparison starts both arms from the pinned LFM3 base checkpoint with the same training seed, data selection, and rollout budget. Use fresh output directories for the paired runs:

```bash
mkdir -p artifacts/lfm3-dual-baseline
for arm in coverage-arcs branch-predicates; do
  sbatch scripts/lfm3_dual_baseline.sbatch \
    --feedback "$arm" --seed 2026 --steps 128 --batch-size 4 \
    --problems 512 --samples 2 --max-tokens 1024 \
    --output "artifacts/lfm3-dual-coverage/$arm"
done
```

After training, submit the paired held-out evaluation:

```bash
mkdir -p artifacts/lfm3-dual-resumable
sbatch scripts/lfm3_dual_eval.sbatch \
  artifacts/lfm3-dual-coverage/coverage-arcs \
  artifacts/lfm3-dual-coverage/branch-predicates 128
```

The evaluation supplies the same prompts without coverage hints to both trained arms and saves `heldout.jsonl` and its summary in each arm directory. Compare held-out coder pass@1 and tester assertion validity. The pilot's target-hit result is a separate inference measurement.

### Co-training smoke results

Both coverage arms completed one live optimizer step on four KodCode problems with two samples per problem. The first smoke (jobs `7440898` and `7440899`) used a 512-token rollout cap and had one usable trace per arm. It showed no missing branch to annotate. The second smoke (jobs `7441307` and `7441308`) used seed 2026 and the historical 1,024-token cap. Each arm collected two usable traces out of eight. The annotated arm included a missing-branch label in one live tester prompt. Both runs recorded a coder gradient norm of 2.671875 and a tester gradient norm of zero. All eight tester rewards were zero in each arm, so this batch supplied no tester learning signal.

The formatter now also makes the two prompts identical when no label is visible. This final adjustment was checked locally after the live smoke jobs started. Smoke logs are under `artifacts/lfm3-dual-coverage-smoke*/`. The smoke jobs saved no weights. The 128-step comparison and held-out evaluation are unrun.
