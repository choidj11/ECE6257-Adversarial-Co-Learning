"""Extract candidate-only numeric comparison boundaries from executed lines."""
import ast


def _number(node, locals_):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name):
        value = locals_.get(node.id)
        return value if type(value) in (int, float) else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
            node.func.id == "len" and len(node.args) == 1 and
            isinstance(node.args[0], ast.Name)):
        value = locals_.get(node.args[0].id)
        return len(value) if isinstance(value, (list, tuple, str, dict)) else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        seq = locals_.get(node.value.id)
        index = _number(node.slice, locals_)
        if isinstance(seq, (list, tuple)) and type(index) is int and -len(seq) <= index < len(seq):
            value = seq[index]
            return value if type(value) in (int, float) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _number(node.left, locals_), _number(node.right, locals_)
        if left is not None and right is not None:
            return left + right if isinstance(node.op, ast.Add) else left - right
    return None


def comparison_gap_targets(trace, argument_names):
    """Map scalar argument positions to observed numeric equality/threshold probes.

    Only candidate-executed condition snapshots are used. No source expression is
    executed, and reference outputs do not enter this function.
    """
    targets = {}
    names = {name: index for index, name in enumerate(argument_names)}
    for entry in sorted(trace.get("comparisons", []),
                        key=lambda item: abs(item["left_value"] - item["right_value"])):
        for name_key, value_key in (("left_arg", "right_value"),
                                    ("right_arg", "left_value")):
            name = entry.get(name_key)
            other = entry.get(value_key)
            if name not in names or type(other) not in (int, float) or abs(other) > 10000:
                continue
            values = targets.setdefault(names[name], [])
            for v in (int(other), int(other) - 1, int(other) + 1):
                if abs(v) <= 10001 and v not in values:
                    values.append(v)
    for entry in trace.get("snapshots", []):
        if entry.get("kind") != "condition":
            continue
        locals_ = entry.get("locals", {})
        try:
            tree = ast.parse(entry.get("condition", ""), mode="eval")
        except (SyntaxError, ValueError, TypeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            for left, right in zip(operands, operands[1:]):
                a, b = _number(left, locals_), _number(right, locals_)
                if a is None or b is None or type(a) is bool or type(b) is bool:
                    continue
                for own, other in ((left, b), (right, a)):
                    if not isinstance(own, ast.Name) or own.id not in names:
                        continue
                    if type(locals_.get(own.id)) is not int or abs(other) > 10000:
                        continue
                    position = names[own.id]
                    values = targets.setdefault(position, [])
                    for v in (int(other), int(other) - 1, int(other) + 1):
                        if abs(v) <= 10001 and v not in values:
                            values.append(v)
    return targets
