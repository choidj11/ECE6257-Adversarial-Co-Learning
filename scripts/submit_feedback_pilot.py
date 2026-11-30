#!/usr/bin/env python3
"""Submit the pilot stages from the project root and record Slurm job IDs."""

import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--backend', choices=('vllm', 'transformers'), default='vllm')
    parser.add_argument('--after', type=int, help='Wait for this input-generation job to succeed.')
    args = parser.parse_args()
    for path in ([args.model] if args.after else [args.candidates, args.model]):
        if not path.exists():
            parser.error(f'Input does not exist: {path}')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if not Path('scripts/feedback_pilot.sbatch').is_file():
        parser.error('Run from the project root')
    Path('artifacts/setup').mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    jobs = {}
    manifest = args.output.with_name(args.output.name + '-jobs.json')
    with manifest.open('x') as file:
        for stage in ('generate', 'score', 'analyze'):
            flags = ['--partition=ice-cpu']
            inputs = [str(args.output)]
            if stage == 'generate':
                flags = ['--partition=coe-gpu', '--gres=gpu:1']
                if args.after:
                    flags.append(f'--dependency=afterok:{args.after}')
                inputs = [str(args.candidates), str(args.model), str(args.output),
                          '--backend', args.backend]
                if args.limit is not None:
                    inputs.extend(['--limit', str(args.limit)])
            elif stage == 'score':
                flags.append(f'--dependency=afterok:{jobs["generate"]}')
            else:
                flags.append(f'--dependency=afterok:{jobs["score"]}')
            result = subprocess.check_output(
                ['sbatch', '--parsable', f'--export=ALL,PILOT_BACKEND={args.backend}',
                 *flags, 'scripts/feedback_pilot.sbatch', stage, *inputs],
                text=True)
            jobs[stage] = result.strip().split(';', 1)[0]
            file.seek(0)
            json.dump(jobs, file, indent=2)
            file.write('\n')
            file.truncate()
            file.flush()
    print(json.dumps(jobs, indent=2))


if __name__ == '__main__':
    main()
