#!/usr/bin/env python3
"""Run the paired prompt pilot using frozen HumanEval coder generations."""

import argparse
import ast
import json
from pathlib import Path
import random
from statistics import mean

from execution_feedback import collect_batch, collect_feedback
from feedback_signals import (
    COVERAGE_ARMS, PILOT_ARMS, annotate_coverage, assertion_call, format_pilot_feedback,
)
from study_evaluation import execute, extract_code, read_human_eval


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_jsonl(path, rows):
    with path.open('x') as output:
        for row in rows:
            output.write(json.dumps(row) + '\n')


def probes_for(task):
    tree = ast.parse(task['test'])
    check = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'check')
    probes = []
    for node in check.body:
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        call = node.test.left
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id != 'candidate':
            continue
        call.func.id = task['entry_point']
        probe = ast.unparse(node)
        # A standalone probe has no access to variables from check().
        if assertion_call(probe) and literal_expected(node.test):
            probes.append(probe)
    return list(dict.fromkeys(probes))[:2]


def literal_expected(comparison):
    if len(comparison.comparators) != 1:
        return False
    try:
        ast.literal_eval(comparison.comparators[0])
    except (TypeError, ValueError, SyntaxError):
        return False
    return True


def start_tester(model_path, backend):
    from transformers import AutoTokenizer

    use_transformers = backend == 'transformers'
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=use_transformers)
    if use_transformers:
        import torch
        from transformers import AutoModelForCausalLM

        tokenizer.padding_side = 'left'
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map='cuda').eval()
        eos_ids = model.generation_config.eos_token_id
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())

        def generate_batch(prompts):
            inputs = tokenizer(prompts, padding=True, return_tensors='pt',
                               add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            for tokens in outputs[:, inputs['input_ids'].shape[1]:].tolist():
                end = next((i for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
                text = tokenizer.decode(tokens[:end], skip_special_tokens=True)
                yield text.rsplit('</think>', 1)[-1].strip(), 'stop' if end < len(tokens) else 'length'
    else:
        from vllm import LLM, SamplingParams

        llm = LLM(model=str(model_path), dtype='bfloat16', max_model_len=8192,
                  max_num_seqs=8, enforce_eager=True, gpu_memory_utilization=0.35,
                  disable_log_stats=True, seed=42)
        sampling = SamplingParams(temperature=0, max_tokens=1024)

        def generate_batch(prompts):
            for output in llm.generate(prompts, sampling, use_tqdm=False):
                yield output.outputs[0].text, output.outputs[0].finish_reason
    return tokenizer, generate_batch


def generate(args):

    tasks = {row['task_id']: row for row in read_human_eval()}
    candidates = []
    seen = set()
    for row in read_jsonl(args.candidates):
        if row['benchmark'] != 'HumanEval':
            continue
        task_id = row['task_id']
        if task_id in seen:
            raise ValueError(f'Duplicate candidate for {task_id}')
        seen.add(task_id)
        task = tasks[task_id]
        probes = probes_for(task)
        code = extract_code(row.get('output', ''))
        if code and len({assertion_call(probe) for probe in probes}) == 2:
            candidates.append({'task_id': task_id, 'candidate': code,
                               'reference': task['prompt'] + task['canonical_solution'],
                               'entry_point': task['entry_point'],
                               'question': task['prompt'], 'probes': probes})
    candidates.sort(key=lambda row: row['task_id'])
    random.Random(42).shuffle(candidates)
    eligible = len(candidates)
    if args.limit:
        candidates = candidates[:args.limit]
    if not candidates:
        raise ValueError('No eligible HumanEval candidates')
    args.output.mkdir(parents=True, exist_ok=False)
    traces = collect_batch([row['candidate'] for row in candidates],
                           [row['probes'] for row in candidates])
    tokenizer, generate_batch = start_tester(args.model, args.backend)
    template_options = {'enable_thinking': False} if args.backend == 'transformers' else {}
    records = []
    frozen = []
    pending = []

    def flush_prompts():
        outputs = generate_batch([item['prompt'] for item in pending])
        for item, (output, reason) in zip(pending, outputs, strict=True):
            records.append({**item, 'output': output, 'finish_reason': reason})
        pending.clear()
        print(f'Generated prompts for {len(frozen)}/{len(candidates)} candidates', flush=True)

    for row, trace in zip(candidates, traces):
        trace = annotate_coverage(row['candidate'], trace)
        outcomes = trace.get('probe_outcomes', [])
        trace['probes'] = [
            {'call': assertion_call(probe),
             'outcome': outcomes[index] if index < len(outcomes) else 'unavailable'}
            for index, probe in enumerate(row['probes'])
        ]
        messages = [{'role': 'system', 'content': 'You are a helpful test case generation assistant.'},
                    {'role': 'user', 'content':
                     'Write up to 8 standalone Python assertions to detect bugs in the candidate. '
                     'Use the form assert function(literal_arguments) == literal_answer. '
                     'Output only assertions in one Python code block.\n\nQuestion:\n'
                     + row['question'] + '\n\nCandidate:\n' + row['candidate']}]
        batch = []
        targets = []
        for arm in PILOT_ARMS:
            feedback, tokens = format_pilot_feedback(trace, arm, tokenizer, max_tokens=384)
            if arm == 'branch-predicates' and feedback:
                targets = [label['arc'] for label in
                           json.loads(feedback.splitlines()[-1]).get('missed_predicates', [])]
            prompt = tokenizer.apply_chat_template(
                [messages[0], {**messages[1], 'content': messages[1]['content'] + feedback}],
                add_generation_prompt=True, tokenize=False, **template_options)
            batch.append({'task_id': row['task_id'], 'arm': arm, 'prompt': prompt,
                          'feedback_tokens': tokens})
        if any(len(tokenizer.encode(item['prompt'], add_special_tokens=False)) + 1024 > 8192
               for item in batch):
            continue
        frozen.append({**row, 'trace': trace, 'target_arcs': targets})
        pending.extend(batch)
        if args.backend == 'vllm' or len(pending) >= 30:
            flush_prompts()
    if pending:
        flush_prompts()
    if not frozen:
        raise ValueError('No candidates fit the context window across all five arms')
    write_jsonl(args.output / 'candidates.jsonl', frozen)
    write_jsonl(args.output / 'generations.jsonl', records)
    (args.output / 'manifest.json').write_text(json.dumps({
        'eligible': eligible, 'selected': len(candidates), 'evaluated': len(frozen),
        'coder_generations': str(args.candidates), 'tester_checkpoint': str(args.model),
        'backend': args.backend, 'seed': 42, 'temperature': 0, 'max_new_tokens': 1024}, indent=2) + '\n')


def verdict(source, assertion):
    # Separate assertion failures from sandbox failures and module setup errors.
    checked = source + '\ntry:\n    ' + assertion + (
        '\nexcept Exception:\n    print("__feedback_pilot_failed__")'
        '\nelse:\n    print("__feedback_pilot_passed__")\n')
    result = execute(checked, timeout=5)
    if result['passed']:
        last = result['stdout'].splitlines()[-1:]
        if last == ['__feedback_pilot_passed__']:
            return 'pass'
        if last == ['__feedback_pilot_failed__']:
            return 'fail'
    return 'unavailable'


def score(args):
    candidates = {row['task_id']: row for row in read_jsonl(args.output / 'candidates.jsonl')}
    records = []
    for row in read_jsonl(args.output / 'generations.jsonl'):
        task = candidates[row['task_id']]
        fixed_inputs = {assertion_call(probe) for probe in task['probes']}
        tests = []
        for line in extract_code(row['output']).splitlines():
            source = line.strip()
            call = assertion_call(source)
            if not call or not call.startswith(task['entry_point'] + '('):
                continue
            node = ast.parse(source).body[0]
            if not literal_expected(node.test):
                continue
            reference = verdict(task['reference'], source)
            candidate = verdict(task['candidate'], source) if reference == 'pass' else None
            tests.append({'assertion': source, 'reused': call in fixed_inputs,
                          'reference': reference, 'candidate': candidate})
            if len(tests) == 8:
                break
        targets = {tuple(arc) for arc in task['target_arcs']}
        target_hit = None
        if row['arm'] in COVERAGE_ARMS and targets:
            fresh = [test for test in tests if test['reference'] == 'pass' and not test['reused']]
            runnable = [test['assertion'] for test in fresh if test['candidate'] != 'unavailable']
            if not fresh:
                target_hit = False
            elif runnable:
                trace = collect_feedback(task['candidate'], runnable)
                if not trace.get('error'):
                    hit = bool(targets.intersection(map(tuple, trace['covered_arcs'])))
                    if hit or len(runnable) == len(fresh):
                        target_hit = hit
        records.append({'task_id': row['task_id'], 'arm': row['arm'], 'tests': tests,
                        'target_hit': target_hit,
                        'feedback_tokens': row['feedback_tokens'],
                        'found_bug': any(test['candidate'] == 'fail' and not test['reused']
                                         for test in tests)})
    write_jsonl(args.output / 'scores.jsonl', records)


def analyze(args):
    scores = read_jsonl(args.output / 'scores.jsonl')
    candidates = read_jsonl(args.output / 'candidates.jsonl')
    ids = [row['task_id'] for row in candidates]
    by_arm = {arm: {row['task_id']: row for row in scores if row['arm'] == arm}
              for arm in PILOT_ARMS}
    if len(scores) != len(ids) * len(PILOT_ARMS) or any(
            set(rows) != set(ids) for rows in by_arm.values()):
        raise ValueError('Incomplete paired scores')
    summary = {}
    for arm, rows in by_arm.items():
        tests = [test for row in rows.values() for test in row['tests']]
        target_hits = [row['target_hit'] for row in rows.values() if row['target_hit'] is not None]
        summary[arm] = {'bug_discovery_rate': mean(row['found_bug'] for row in rows.values()),
                        'target_hit_measurements': len(target_hits),
                        'target_hit_rate': mean(target_hits) if target_hits else None,
                        'assertions_scored': len(tests),
                        'valid_assertions': sum(test['reference'] == 'pass' for test in tests),
                        'reused_inputs': sum(test['reused'] for test in tests),
                        'candidate_verdict_unavailable': sum(
                            test['candidate'] == 'unavailable' for test in tests),
                        'mean_feedback_tokens': mean(row['feedback_tokens'] for row in rows.values())}
    comparisons = {}
    for control, treatment in [('probe-inputs', 'probe-outcomes'),
                               ('standard', 'coverage-arcs'),
                               ('coverage-arcs', 'branch-predicates')]:
        differences = [int(by_arm[treatment][key]['found_bug']) -
                       int(by_arm[control][key]['found_bug']) for key in ids]
        rng = random.Random(42)
        samples = sorted(mean(rng.choices(differences, k=len(ids))) for _ in range(2000))
        comparisons[treatment] = {'control': control, 'paired_difference': mean(differences),
                                  'control_only': differences.count(-1),
                                  'treatment_only': differences.count(1),
                                  'bootstrap_95': [samples[50], samples[1949]]}
    target_pairs = [
        (by_arm['coverage-arcs'][key]['target_hit'], by_arm['branch-predicates'][key]['target_hit'])
        for key in ids
    ]
    target_differences = [int(annotated) - int(raw) for raw, annotated in target_pairs
                          if raw is not None and annotated is not None]
    report = {'tasks': len(ids), 'arms': summary, 'comparisons': comparisons,
              'probe_collection_seconds': sum(row['trace']['execution_seconds'] for row in candidates),
              'tasks_with_failed_probe': sum(any(outcome != 'passed' for outcome in
                  row['trace'].get('probe_outcomes', [])) for row in candidates),
              'tasks_with_mapped_predicate': sum(bool(row['trace']['missed_predicates'])
                                                  for row in candidates),
              'tasks_with_visible_target': sum(bool(row['target_arcs']) for row in candidates),
              'paired_target_hit_measurements': len(target_differences),
              'paired_target_hit_difference': mean(target_differences) if target_differences else None}
    (args.output / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    generation = commands.add_parser('generate')
    generation.add_argument('candidates', type=Path)
    generation.add_argument('model', type=Path)
    generation.add_argument('--limit', type=int)
    generation.add_argument('--backend', choices=('vllm', 'transformers'), default='vllm')
    for stage in ('generate', 'score', 'analyze'):
        command = generation if stage == 'generate' else commands.add_parser(stage)
        command.add_argument('output', type=Path)
    args = parser.parse_args()
    {'generate': generate, 'score': score, 'analyze': analyze}[args.stage](args)


if __name__ == '__main__':
    main()
