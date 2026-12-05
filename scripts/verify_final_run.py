#!/usr/bin/env python3
"""Audit the completed one-checkpoint final run and corrected validation."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    repo = root.parent.parent
    checks = {}
    detail = {}
    manifest = json.loads((root / 'run_manifest.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    events = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    expected_steps = manifest['max_steps']
    steps = [item['step'] for item in events if item.get('event') == 'step']
    checks['all_training_steps'] = steps == list(range(1, expected_steps + 1))
    detail['recorded_step_count'] = len(steps)
    detail['last_step'] = steps[-1] if steps else None
    checks['protocol'] = (protocol['problems'] == manifest['dataset_rows'] and
                          protocol['tester_context'] == 'code' and
                          protocol['tester_target_weight'] == 0 and
                          protocol['max_steps'] == expected_steps)
    checks['source_files_match_manifest'] = all(
        (repo / name).is_file() and digest(repo / name) == expected
        for name, expected in manifest['file_sha256'].items())
    checks['package_versions_saved'] = bool(json.loads((root / 'package_versions.json').read_text()))

    checkpoint_dirs = sorted((root / 'ckpt').glob('step-*'))
    detail['checkpoint_dirs'] = [str(item) for item in checkpoint_dirs]
    checkpoint = root / 'ckpt' / f'step-{expected_steps}'
    checks['one_final_checkpoint'] = (checkpoint_dirs == [checkpoint] and
                                      (checkpoint / 'COMPLETE').read_text().strip() == str(expected_steps))
    required = [checkpoint / 'coder_optim.pt', checkpoint / 'tester_optim.pt',
                checkpoint / 'state.pt', checkpoint / 'mistake_book.json']
    checks['checkpoint_contents'] = (all(item.is_file() and item.stat().st_size > 0 for item in required)
                                      and all(list((checkpoint / name).glob('*.safetensors'))
                                              for name in ('coder', 'tester')))
    detail['checkpoint_bytes'] = sum(item.stat().st_size for item in checkpoint.rglob('*') if item.is_file())
    detail['checkpoint_gib'] = round(detail['checkpoint_bytes'] / 2**30, 3)

    evals = [item['step'] for item in events if item.get('event') == 'eval']
    checks['final_training_eval'] = expected_steps in evals
    detail['training_eval_steps'] = evals
    resumes = [item['step'] for item in events if item.get('event') == 'resume_from']
    checks['resumed_from_midpoint'] = resumes == [0, 800]
    detail['resume_steps'] = resumes

    logs = root.parent / 'setup'
    jobs = manifest['slurm_jobs']
    train_logs = [logs / f'lfm-runtime-smoke-{jobs[key]}.log'
                  for key in ('through_800', 'through_1614')]
    checks['training_logs'] = all(path.is_file() and 'train end ' in path.read_text(errors='replace')
                                  for path in train_logs)
    eval_log = logs / f'lfm-evalfull-{jobs["corrected_542_task_eval"]}.log'
    checks['evaluation_log'] = eval_log.is_file() and 'eval end ' in eval_log.read_text(errors='replace')

    evaluation_path = root / 'eval-full-corrected' / 'final' / 'summary.json'
    evaluation = json.loads(evaluation_path.read_text())
    metrics = evaluation['all']
    checks['corrected_full_evaluation'] = metrics['tasks'] == 542
    detail['corrected_full_metrics'] = metrics
    detail['training_output'] = str(root)
    detail['corrected_evaluation_summary'] = str(evaluation_path)
    result = {'passed': all(checks.values()), 'checks': checks, 'detail': detail,
              'source_commit': manifest['source_commit'], 'slurm_jobs': jobs}
    (root / 'FINAL_RUN_VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')
    report = [
        '# Final Code-A1 training verification', '',
        f"Status: {'PASS' if result['passed'] else 'FAIL'}", '',
        f"Source commit: `{manifest['source_commit']}`", '',
        f"Training steps: {len(steps)}/{expected_steps}",
        f"Checkpoint: `{checkpoint}` ({detail['checkpoint_gib']} GiB; one retained)",
        f"Corrected validation: {metrics['tasks']} tasks", '',
        f"- Greedy pass@1: {metrics['greedy_pass_at_1']:.4%}",
        f"- Sampled pass@1: {metrics['sampled_pass_at_1']:.4%}",
        f"- pass@8: {metrics['pass_at_8']:.4%}", '',
        'The runtime comparison-gap pilot found no incremental reviewed-valid task gain over the same input-selection rule without runtime values. This final run uses the selected code-only control.', '',
        'See `run_manifest.json`, `package_versions.json`, `protocol.json`, `metrics.jsonl`, the two Slurm training logs, and `eval-full-corrected/final/summary.json` for reproduction and detailed results.',
    ]
    (root / 'FINAL_RUN_REPORT.md').write_text('\n'.join(report) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
