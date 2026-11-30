"""Source-level identifiers for the probe and coverage comparisons."""

import ast
import json


PROBE_ARMS = ('probe-inputs', 'probe-outcomes')
COVERAGE_ARMS = ('coverage-arcs', 'branch-predicates')
PILOT_ARMS = ('standard', *PROBE_ARMS, *COVERAGE_ARMS)


def literal_call(expression):
    """Return a display call and a normalized identity for simple literal calls."""
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name):
        return None
    if any(keyword.arg is None for keyword in expression.keywords):
        return None
    try:
        args = [ast.literal_eval(arg) for arg in expression.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in expression.keywords}
    except (ValueError, TypeError, SyntaxError):
        return None
    values = [repr(value) for value in args]
    values.extend(f'{key}={value!r}' for key, value in sorted(kwargs.items()))
    return f'{expression.func.id}({", ".join(values)})'


def assertion_call(source):
    """Accept only a single equality assertion with a literal call on the left."""
    try:
        statements = ast.parse(source).body
    except SyntaxError:
        return None
    if len(statements) != 1 or not isinstance(statements[0], ast.Assert):
        return None
    comparison = statements[0].test
    if not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1:
        return None
    if isinstance(comparison.ops[0], ast.Eq):
        return literal_call(comparison.left)
    return None


def missed_predicates(code, covered, missing):
    """Label missing directions of single-line if and while conditions."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    missing = {tuple(arc) for arc in missing}
    observed = {tuple(arc) for arc in covered} | missing
    labels = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.If, ast.While)) or node.test.end_lineno != node.lineno:
            continue
        targets = {end for start, end in observed if start == node.lineno}
        true_target = node.body[0].lineno
        if len(targets) != 2 or true_target not in targets:
            continue
        false_target = next(iter(targets - {true_target}))
        if node.orelse and false_target != node.orelse[0].lineno:
            continue
        for direction, target in ((True, true_target), (False, false_target)):
            arc = (node.lineno, target)
            if arc in missing:
                labels.append({'arc': list(arc), 'condition': ast.unparse(node.test),
                               'statement': 'while' if isinstance(node, ast.While) else 'if',
                               'missed_direction': direction})
    return labels


def format_pilot_feedback(trace, arm, tokenizer, max_tokens):
    if arm == 'standard':
        return '', 0
    prefix = '\n\nExecution feedback from fixed probes (expected answers withheld):\n'
    if arm in PROBE_ARMS:
        records = [record for record in trace.get('probes', []) if record['call']]
        rich = {'probes': records}
        plain = {'probes': [{'call': record['call']} for record in records]}
        trim = [records]
    elif arm in COVERAGE_ARMS:
        covered = trace.get('covered_arcs', [])[:12]
        missing = trace.get('missing_arcs', [])[:12]
        labels = [label for label in trace.get('missed_predicates', [])
                  if label['arc'] in missing]
        plain = {'branch_total': trace.get('branch_total'),
                 'branch_covered': trace.get('branch_covered'),
                 'covered_arcs': covered, 'missing_arcs': missing}
        rich = {**plain, 'missed_predicates': labels}
        trim = [labels, covered, missing]
    else:
        raise ValueError(f'Unknown feedback arm: {arm}')

    def render(fields):
        if 'missed_predicates' in fields and not fields['missed_predicates']:
            fields = {key: value for key, value in fields.items() if key != 'missed_predicates'}
        if trace.get('error'):
            fields = {**fields, 'collection_error': trace['error']}
        return prefix + json.dumps(fields, separators=(',', ':'), ensure_ascii=True)

    while True:
        if arm in PROBE_ARMS:
            plain['probes'] = [{'call': record['call']} for record in records]
        rich_text = render(rich)
        plain_text = render(plain)
        rich_tokens = len(tokenizer.encode(rich_text, add_special_tokens=False))
        plain_tokens = len(tokenizer.encode(plain_text, add_special_tokens=False))
        if max(rich_tokens, plain_tokens) <= max_tokens:
            if arm in ('probe-outcomes', 'branch-predicates'):
                return rich_text, rich_tokens
            return plain_text, plain_tokens
        for values in trim:
            if values:
                values.pop()
                break
        else:
            return '', 0


def annotate_coverage(code, trace):
    """Attach source labels to a coverage trace for either prompt format."""
    labels = [] if trace.get('error') else missed_predicates(
        code, trace.get('covered_arcs', []), trace.get('missing_arcs', []))
    return {**trace, 'missed_predicates': labels}
