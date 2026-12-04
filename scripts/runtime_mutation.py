"""Make bounded, single-argument test-input mutations from literal seed calls."""
import ast
import copy

from runtime_input_only import input_from_call, input_key


def literal_seeds(test_modules, function_name, limit=8):
    seeds, seen = [], set()
    for module in test_modules:
        try:
            tree = ast.parse(module)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            item = input_from_call(node, function_name)
            if item is None:
                continue
            key = input_key(item)
            if key in seen:
                continue
            seeds.append(item)
            seen.add(key)
            if len(seeds) >= limit:
                return seeds
    return seeds


def variants(value):
    if type(value) is int:
        return [value - 1, value + 1, 0, 1]
    if isinstance(value, str):
        return ["", value[:1], value[:-1], value + (value[-1:] or "a")]
    if isinstance(value, list):
        if not value:
            return [[0], [1]]
        result = [value[:-1], value[1:], value + value[-1:], list(reversed(value))]
        for index, part in enumerate(value[:2]):
            for alternative in variants(part)[:2]:
                new = copy.deepcopy(value)
                new[index] = alternative
                result.append(new)
        return result
    return []


def mutate_seed(seed, limit=4):
    """Change exactly one top-level argument; keep the function signature intact."""
    candidates, seen = [], {input_key(seed)}
    entries = [("args", index, value) for index, value in enumerate(seed["args"])]
    entries += [("kwargs", key, value) for key, value in seed["kwargs"].items()]
    for container, key, value in entries:
        for alternative in variants(value):
            item = copy.deepcopy(seed)
            item[container][key] = alternative
            fingerprint = input_key(item)
            if fingerprint in seen:
                continue
            candidates.append(item)
            seen.add(fingerprint)
            if len(candidates) >= limit:
                return candidates
    return candidates
