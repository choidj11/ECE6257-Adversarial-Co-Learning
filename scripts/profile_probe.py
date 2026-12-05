"""Embedded in an isolated execution request with SOURCE and TESTS supplied.

Coverage traces branch arcs; the independent profiler records bounded candidate
conditions, value changes, failures, and returns without exposing test frames.
"""
import ast
import coverage
import json
import math
from pathlib import Path
import sys


def limited_value(value, depth=0):
    kind = type(value)
    if kind in (str, int, float, bool, type(None)):
        if kind is float and not math.isfinite(value):
            return str(value)
        return value[:64] if kind is str else value
    if depth < 2 and kind in (list, tuple):
        return [limited_value(v, depth+1) for v in value[:6]]
    if depth < 2 and kind is dict:
        return {str(k)[:24]:limited_value(v, depth+1) for k,v in list(value.items())[:6]
                if type(k) in (str,int,float,bool)}
    return {'type':kind.__name__}


filename = str(Path('candidate.py').resolve())
Path(filename).write_text(SOURCE)
snapshots = []
changes = {}
comparisons = []
comparison_seen = set()
last_returns = {}
initial_args = {}
executed_arcs = set()
probe_arcs = {}
last_line = {}
probe_index = -1
source_lines = SOURCE.splitlines()
try:
    tree = ast.parse(SOURCE)
except SyntaxError:
    tree = ast.parse('')
conditions = {}
comparison_exprs = {}
subscripts = {}
for node in ast.walk(tree):
    if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.For)):
        test = node.iter if isinstance(node, ast.For) else node.test
        names = [n.id for n in ast.walk(test) if isinstance(n, ast.Name)]
        if isinstance(node, ast.For):
            names = [n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)] + names
        conditions[node.lineno] = ((ast.get_source_segment(SOURCE, test) or '')[:120],
                                   names)
        comparison_exprs.setdefault(node.lineno, []).extend(
            (part.left, right) for part in ast.walk(test)
            if isinstance(part, ast.Compare) for right in part.comparators)
    if isinstance(node, ast.Subscript):
        subscripts.setdefault(node.lineno, []).append(node)


def selected_locals(frame, names=None):
    values = frame.f_locals
    keys = [key for key in (names if names is not None else values)
            if key in values and not key.startswith('_')]
    return {key: limited_value(values[key]) for key in keys[:6]}


def names_on_line(line):
    try:
        node = ast.parse(line.strip())
    except SyntaxError:
        return []
    return list(dict.fromkeys(n.id for n in ast.walk(node) if isinstance(n, ast.Name)))


def index_context(frame):
    """Read simple name-based subscripts only; never execute candidate expressions."""
    def safe_index(node):
        if isinstance(node, ast.Name):
            value = frame.f_locals.get(node.id)
            return value if type(value) is int else None
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = safe_index(node.left), safe_index(node.right)
            if left is not None and right is not None:
                return left + right if isinstance(node.op, ast.Add) else left - right
        return None

    for node in subscripts.get(frame.f_lineno, []):
        if not isinstance(node.value, ast.Name):
            continue
        container = frame.f_locals.get(node.value.id)
        if type(container) not in (list, tuple, str, dict):
            continue
        entry = {'container': node.value.id, 'length': len(container)}
        index = safe_index(node.slice)
        if index is not None:
            entry['index'] = index
        return entry
    return {}


def track_changes(frame, line):
    """Keep first/last values and a change count, without storing a full trace."""
    for name in dict.fromkeys(conditions[line][1]):
        if name not in frame.f_locals or name.startswith('_'):
            continue
        key = (probe_index, frame.f_code.co_name, line, name)
        if key not in changes and len(changes) >= 24:
            changes.pop(next(iter(changes)))
        current = limited_value(frame.f_locals[name])
        if key not in changes:
            arg_count = frame.f_code.co_argcount + frame.f_code.co_kwonlyargcount
            changes[key] = {'kind': 'change', 'probe': probe_index,
                            'function': frame.f_code.co_name, 'line': line,
                            'condition': conditions[line][0],
                            'variable': name, 'first': current, 'last': current,
                            'changes': 0,
                            'argument': name in frame.f_code.co_varnames[:arg_count]}
        elif current != changes[key]['last']:
            changes[key]['last'] = current
            changes[key]['changes'] += 1


def safe_numeric(node, frame):
    """Read only simple values; never execute candidate expressions."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name):
        value = frame.f_locals.get(node.id)
        return value if type(value) in (int, float) else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
            node.func.id == 'len' and len(node.args) == 1 and
            isinstance(node.args[0], ast.Name)):
        value = frame.f_locals.get(node.args[0].id)
        return len(value) if type(value) in (list, tuple, str, dict) else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        seq = frame.f_locals.get(node.value.id)
        index = safe_numeric(node.slice, frame)
        if type(seq) in (list, tuple) and type(index) is int and -len(seq) <= index < len(seq):
            value = seq[index]
            return value if type(value) in (int, float) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = safe_numeric(node.left, frame), safe_numeric(node.right, frame)
        if left is not None and right is not None:
            return left + right if isinstance(node.op, ast.Add) else left - right
    return None


def track_comparisons(frame, line):
    for left, right in comparison_exprs.get(line, []):
        a, b = safe_numeric(left, frame), safe_numeric(right, frame)
        if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
            continue
        if abs(a) > 10000 or abs(b) > 10000:
            continue
        key = (probe_index, line, ast.dump(left), ast.dump(right), a, b)
        if key in comparison_seen or len(comparisons) >= 64:
            continue
        comparison_seen.add(key)
        comparisons.append({'probe': probe_index, 'line': line,
                            'left_arg': left.id if isinstance(left, ast.Name) else None,
                            'right_arg': right.id if isinstance(right, ast.Name) else None,
                            'left_value': a, 'right_value': b})


def observe(frame, event, value):
    if frame.f_code.co_filename != filename or frame.f_code.co_name == '<module>':
        return observe
    line = frame.f_lineno
    if event == 'call':
        last_line[frame] = -frame.f_code.co_firstlineno
        if len(initial_args) < 32:
            count = frame.f_code.co_argcount + frame.f_code.co_kwonlyargcount
            initial_args[frame] = selected_locals(frame, frame.f_code.co_varnames[:count])
    elif event == 'line':
        previous = last_line.get(frame)
        if previous is not None:
            executed_arcs.add((previous, line))
            probe_arcs.setdefault(probe_index, set()).add((previous, line))
        last_line[frame] = line
        if line in conditions:
            track_changes(frame, line)
            track_comparisons(frame, line)
            # The first visit still gives context for conditions without changing variables.
            if len(snapshots) < 12 and not any(
                    s.get('kind') == 'condition' and s['line'] == line
                    and s['function'] == frame.f_code.co_name for s in snapshots):
                snapshots.append({'kind': 'condition', 'probe': probe_index,
                                  'function': frame.f_code.co_name, 'line': line,
                                  'condition': conditions[line][0],
                                  'locals': selected_locals(frame, conditions[line][1])})
    elif event == 'exception':
        error = value[1]
        line_text = source_lines[line-1] if 1 <= line <= len(source_lines) else ''
        entry = {'kind': 'exception', 'probe': probe_index,
                 'function': frame.f_code.co_name,
                 'line': line, 'error': type(error).__name__,
                 'inputs': initial_args.get(frame, {}),
                 'locals': selected_locals(frame, names_on_line(line_text))}
        if isinstance(error, IndexError):
            entry.update(index_context(frame))
        elif isinstance(error, KeyError) and error.args:
            entry['missing_key'] = limited_value(error.args[0])
        if len(snapshots) >= 16:
            # A late failure is more useful than an earlier return or condition.
            victim = next((i for i in range(len(snapshots)-1, -1, -1)
                           if snapshots[i]['kind'] != 'exception'), None)
            if victim is not None:
                snapshots.pop(victim)
        if len(snapshots) < 16:
            snapshots.append(entry)
    elif event == 'return':
        entry = {'kind': 'return', 'probe': probe_index,
                 'function': frame.f_code.co_name,
                 'line': line, 'inputs': initial_args.get(frame, {}),
                 'locals': selected_locals(frame),
                 'return': limited_value(value)}
        if len(snapshots) < 16:
            snapshots.append(entry)
        if frame.f_code.co_name == globals().get('TARGET_FUNCTION'):
            last_returns[str(probe_index)] = entry
    if event == 'return':
        initial_args.pop(frame, None)
        previous = last_line.pop(frame, None)
        if previous is not None:
            executed_arcs.add((previous, -frame.f_code.co_firstlineno))
            probe_arcs.setdefault(probe_index, set()).add((previous, -frame.f_code.co_firstlineno))
    return observe


cov = coverage.Coverage(branch=True, data_file=None, config_file=False, include=[filename])
cov.start()
sys.settrace(observe)
outcomes=[]
for probe_index, test in enumerate(TESTS):
    initial_args.clear()
    namespace = {'__name__':'candidate'}
    try:
        exec(compile(SOURCE, filename, 'exec'), namespace)
        exec(compile(test, 'probe.py', 'exec'), namespace)
        outcomes.append('passed')
    except BaseException as error:
        outcomes.append(type(error).__name__)
sys.settrace(None)
cov.stop()
try:
    analysis = cov._analyze(filename)
    stats = analysis.branch_stats()
    branch_lines = set(stats)
    possible_arcs = set(analysis.arcs_executed) | set(analysis.arcs_missing())
    possible_branch_arcs = {arc for arc in possible_arcs if arc[0] in branch_lines}
    covered_branch_arcs = possible_branch_arcs & executed_arcs
    result = {'branch_total':sum(v[0] for v in stats.values()),
              'branch_covered':len(covered_branch_arcs),
              'covered_arcs':[list(a) for a in sorted(covered_branch_arcs)],
              'probe_arcs':{str(i):[list(a) for a in sorted(arcs & possible_branch_arcs)]
                            for i, arcs in probe_arcs.items()},
              'missing_arcs':[list(a) for a in sorted(possible_branch_arcs - covered_branch_arcs)],
              'line_total':len(analysis.statements),
              'line_covered':len({line for _, line in executed_arcs if line in analysis.statements}),
              'snapshots':snapshots,
              'last_returns':last_returns,
              'changes':[item for item in changes.values() if item['changes']],
              'comparisons':comparisons,
              'probe_outcomes':outcomes}
except Exception as error:
    result={'error':type(error).__name__,'snapshots':snapshots,
            'last_returns':last_returns,
            'changes':[item for item in changes.values() if item['changes']],
            'comparisons':comparisons,
            'probe_arcs':{str(i):[list(a) for a in sorted(arcs)]
                          for i, arcs in probe_arcs.items()},
            'probe_outcomes':outcomes}
print('__A1_FEEDBACK__'+json.dumps(result, allow_nan=False, default=str))
