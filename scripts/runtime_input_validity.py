"""Conservative, task-specific input contracts for the fixed 16-question diagnostic.

These checks cover arity, stated types/shapes, and the event interval invariant.
They do not establish full semantic validity for every possible input.
"""
import ast
import inspect


TASK_KINDS = {
    "Leetcode_13240_I": ("int_list", "int"),
    "Leetcode_6616_C": ("int_list", "int"),
    "Leetcode_10621_C": ("int_list", "int"),
    "Leetcode_12187_I": ("int_list", "int"),
    "Leetcode_3169_I": ("string", "int"),
    "Leetcode_29942_C": ("int_list", "int"),
    "Leetcode_3969_I": ("int_matrix", "int"),
    "Apps_467_C": ("nonnegative_int_list", "int"),
    "Leetcode_34042_C": ("events",),
    "Leetcode_38149_I": ("lowercase_string",),
    "Leetcode_34915_I": ("int_matrix",),
    "Apps_9707_C": ("string", "string"),
    "Leetcode_17873_I": ("int_list", "int"),
    "Leetcode_25430_I": ("nonnegative_int_list",),
    "Leetcode_30951_C": ("int_list",),
    "Leetcode_3441_C": ("int_list", "int"),
}


def is_int(value):
    return type(value) is int


def matches(value, kind):
    if kind == "int":
        return is_int(value)
    if kind == "string":
        return isinstance(value, str)
    if kind == "lowercase_string":
        return isinstance(value, str) and all("a" <= char <= "z" for char in value)
    if kind in ("int_list", "nonnegative_int_list"):
        return isinstance(value, list) and all(
            is_int(x) and (kind == "int_list" or x >= 0) for x in value)
    if kind == "int_matrix":
        return (isinstance(value, list) and len(value) > 0 and
                all(isinstance(row, list) and len(row) > 0 for row in value) and
                len({len(row) for row in value}) == 1 and
                all(is_int(x) for row in value for x in row))
    if kind == "events":
        return isinstance(value, list) and all(
            isinstance(event, list) and len(event) == 2 and
            is_int(event[0]) and is_int(event[1]) and event[0] <= event[1]
            for event in value)
    raise ValueError(f"unknown input kind: {kind}")


def signature_for(row):
    declaration = row["extra_info"]["function_declaration"]
    function = ast.parse(declaration + "\n    pass").body[0]
    if (function.args.posonlyargs or function.args.vararg or function.args.kwonlyargs or
            function.args.kwarg or function.args.defaults or function.args.kw_defaults):
        raise ValueError("unsupported signature")
    return inspect.Signature([
        inspect.Parameter(arg.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for arg in function.args.args])


def repair_missing_arguments(row, item, seen):
    """Fill only absent arguments from an already-seen valid call, never from GT answers."""
    try:
        signature = signature_for(row)
        partial = signature.bind_partial(*item["args"], **item["kwargs"])
    except (SyntaxError, TypeError, ValueError):
        return None
    if len(partial.arguments) == len(signature.parameters):
        return None
    for seed in seen:
        if not validate(row, seed)[0]:
            continue
        try:
            source = signature.bind(*seed["args"], **seed["kwargs"])
        except (TypeError, ValueError):
            continue
        values = [partial.arguments.get(name, source.arguments[name])
                  for name in signature.parameters]
        repaired = {"args": values, "kwargs": {}}
        if validate(row, repaired)[0]:
            return repaired
    return None


def validate(row, item):
    qid = row["extra_info"]["question_id"]
    kinds = TASK_KINDS.get(qid)
    if kinds is None:
        return False, "unreviewed_task"
    try:
        signature = signature_for(row)
        names = list(signature.parameters)
        if len(names) != len(kinds):
            return False, "unsupported_signature"
        bound = signature.bind(*item["args"], **item["kwargs"])
    except (SyntaxError, TypeError, ValueError):
        return False, "wrong_arguments"
    for name, kind in zip(names, kinds):
        if not matches(bound.arguments[name], kind):
            return False, f"invalid_{name}"
    return True, None
