#!/usr/bin/env python3
"""Pair corrected 542-task evaluations without conflating run and context effects."""
import argparse
import json
from pathlib import Path


def read_tasks(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {row['task_id']: row for row in rows}
    if len(rows) != len(by_id) or len(rows) != 542:
        raise ValueError(f'{path}: expected 542 unique tasks, got {len(rows)} rows / {len(by_id)} IDs')
    for row in rows:
        if not 0 <= row['sampled_correct'] <= 8:
            raise ValueError(f'{path}: invalid sampled count for {row["task_id"]}')
    return by_id


def score(row, metric):
    if metric == 'greedy_pass_at_1':
        return int(row['greedy_pass'])
    if metric == 'sampled_pass_at_1':
        return row['sampled_correct'] / 8
    if metric == 'pass_at_8':
        return int(row['sampled_correct'] > 0)
    raise ValueError(metric)


def comparison(left, right, ids):
    out = {}
    for metric in ('greedy_pass_at_1', 'sampled_pass_at_1', 'pass_at_8'):
        a = [score(left[key], metric) for key in ids]
        b = [score(right[key], metric) for key in ids]
        out[metric] = {
            'left_pct': 100 * sum(a) / len(ids),
            'right_pct': 100 * sum(b) / len(ids),
            'left_minus_right_percentage_points': 100 * (sum(a) - sum(b)) / len(ids),
            'left_better_tasks': sum(x > y for x, y in zip(a, b)),
            'right_better_tasks': sum(x < y for x, y in zip(a, b)),
            'tied_tasks': sum(x == y for x, y in zip(a, b)),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--prior-code', type=Path, required=True)
    parser.add_argument('--prior-runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = {'final': read_tasks(args.final), 'prior_code': read_tasks(args.prior_code),
            'prior_runtime': read_tasks(args.prior_runtime)}
    ids = sorted(data['final'])
    if any(set(rows) != set(ids) for rows in data.values()):
        raise ValueError('Task IDs differ across runs; refusing an unpaired comparison')
    if any(len({data[name][key]['source'] for name in data}) != 1 for key in ids):
        raise ValueError('Benchmark labels differ across runs')
    subsets = {'all': ids}
    for source in sorted({data['final'][key]['source'] for key in ids}):
        subsets[source] = [key for key in ids if data['final'][key]['source'] == source]
    result = {'inputs': {name: str(path) for name, path in
                         (('final', args.final), ('prior_code', args.prior_code),
                          ('prior_runtime', args.prior_runtime))},
              'interpretation': {
                  'prior_code_vs_prior_runtime': 'Matched prior code-only versus runtime-context ablation.',
                  'final_vs_prior_code': 'Separate code-only training runs; differences include run variability and are not a runtime effect.',
                  'final_vs_prior_runtime': 'Descriptive cross-run comparison; do not attribute its difference solely to runtime.'},
              'subsets': {}}
    for label, subset in subsets.items():
        result['subsets'][label] = {'tasks': len(subset),
            'prior_code_vs_prior_runtime': comparison(data['prior_code'], data['prior_runtime'], subset),
            'final_vs_prior_code': comparison(data['final'], data['prior_code'], subset),
            'final_vs_prior_runtime': comparison(data['final'], data['prior_runtime'], subset),
            'gt_solvable_mismatches': [key for key in subset if len(
                {data[name][key]['gt_pass'] for name in data}) != 1]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['subsets']['all'], indent=2))


if __name__ == '__main__':
    main()
