# Final Code-A1 training verification

Status: PASS

Source commit: `5b8f5ccdc0cab759055d2f105627850c88c5167d`

Training steps: 1614/1614
Checkpoint: `/storage/ice1/1/5/jli3596/a1-jack/runtime-dual-grpo/artifacts/final-code-full-2026-12-05/ckpt/step-1614` (38.683 GiB; one retained)
Corrected validation: 542 tasks

- Greedy pass@1: 75.8303%
- Sampled pass@1: 73.7315%
- pass@8: 83.5793%

The runtime comparison-gap pilot found no incremental reviewed-valid task gain over the same input-selection rule without runtime values. This final run uses the selected code-only control.

See `run_manifest.json`, `package_versions.json`, `protocol.json`, `metrics.jsonl`, the two Slurm training logs, and `eval-full-corrected/final/summary.json` for reproduction and detailed results.
