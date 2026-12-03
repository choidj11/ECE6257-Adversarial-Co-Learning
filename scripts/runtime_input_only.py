"""Extract safe, literal-only inputs from LLM-generated function calls."""
import ast
import re


def json_safe(value):
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, list):
        return all(json_safe(part) for part in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and json_safe(part) for key, part in value.items())
    return False


def input_from_call(call, function_name):
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return None
    if call.func.id != function_name:
        return None
    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None
    if len(kwargs) != len(call.keywords):
        return None
    if not json_safe(args) or not json_safe(kwargs):
        return None
    return {"args": args, "kwargs": kwargs}


def input_key(item):
    return repr((item["args"], sorted(item["kwargs"].items())))


def calls_from_text(text, function_name, limit=None):
    match = re.search(r"```(?:python)?\s*\n(.*?)(?:\n```|\Z)", text, re.S)
    source = match.group(1) if match else text
    found, seen = [], set()
    for line in source.splitlines():
        try:
            tree = ast.parse(line.strip())
        except (SyntaxError, ValueError):
            continue
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
            continue
        item = input_from_call(tree.body[0].value, function_name)
        if item is None or input_key(item) in seen:
            continue
        found.append(item)
        seen.add(input_key(item))
        if limit is not None and len(found) >= limit:
            break
    return found


def inputs_from_assertions(assertions, function_name):
    found, seen = [], set()
    for statement in assertions:
        try:
            tree = ast.parse(statement)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            item = input_from_call(node, function_name)
            if item is not None and input_key(item) not in seen:
                found.append(item)
                seen.add(input_key(item))
    return found


def render_call(function_name, item):
    values = [repr(value) for value in item["args"]]
    values += [f"{key}={value!r}" for key, value in item["kwargs"].items()]
    return f"{function_name}({', '.join(values)})"
