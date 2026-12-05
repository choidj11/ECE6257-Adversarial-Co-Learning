"""Generate bounded input mutations from candidate-only runtime observations.

The trace may suggest values to try, but never supplies a correct answer. These
mutations are hypotheses; task-specific semantic validity must be audited later.
"""
import copy

from runtime_input_only import input_key


def observed_integers(trace):
    """Read small scalar values and sequence lengths from the candidate trace."""
    values = []

    def visit(value):
        if type(value) is int and abs(value) <= 10000:
            values.append(value)
        elif isinstance(value, (list, tuple)):
            values.append(len(value))
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)

    for entry in trace.get("snapshots", []):
        for field in ("locals", "inputs"):
            visit(entry.get(field, {}))
        for field in ("length", "index"):
            visit(entry.get(field))
    for entry in trace.get("changes", []):
        visit(entry.get("first"))
        visit(entry.get("last"))
    return sorted(set(values))


def candidate_values(seed, trace):
    """Favor observed boundaries; use seed-adjacent values as a fallback."""
    observed = observed_integers(trace)
    values = []
    for number in observed:
        values.extend((number - 1, number, number + 1))
    values.extend((0, 1, -1))
    for value in seed["args"] + list(seed["kwargs"].values()):
        if type(value) is int:
            values.extend((value - 1, value + 1))
        elif isinstance(value, (list, str, tuple)):
            values.extend((len(value) - 1, len(value), len(value) + 1))
    return list(dict.fromkeys(v for v in values if abs(v) <= 10001))


def guided_mutations(seed, trace, limit=4, target_values=None):
    """Change one input while preserving its broad type and obvious seed invariants."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    candidates, seen = [], {input_key(seed)}
    values = candidate_values(seed, trace)
    target_values = target_values or {}
    raw_values = seed["args"] + list(seed["kwargs"].values())

    def make(container, key, replacement):
        item = copy.deepcopy(seed)
        item[container][key] = replacement
        return item

    entries = [("args", i, v) for i, v in enumerate(seed["args"])]
    entries += [("kwargs", k, v) for k, v in seed["kwargs"].items()]
    per_entry = []
    for container, key, original in entries:
        proposals = []
        if type(original) is int:
            if any(isinstance(v, list) and len(v) == original
                   for v in raw_values):
                per_entry.append(proposals)
                continue
            # A positive-only seed is weak evidence of a positive-only contract.
            # Keep negative candidates out until a task-specific contract says yes.
            ordered = list(dict.fromkeys(target_values.get(key, []) + values)) if container == "args" else values
            for value in ordered:
                if value != original and (original <= 0 or value > 0):
                    proposals.append(make(container, key, value))
        elif isinstance(original, list) and original and all(type(x) is int for x in original):
            ordered = list(dict.fromkeys(target_values.get(key, []) + values)) if container == "args" else values
            sorted_input = original == sorted(original)
            unique_input = len(set(original)) == len(original)
            length_linked = any(type(v) is int and v == len(original) for v in raw_values)
            for value in ordered:
                if value in original or (all(x > 0 for x in original) and value <= 0) or (
                        all(x >= 0 for x in original) and value < 0):
                    continue
                # A size parameter equal to len(list) may be a contract. Prefer
                # replacing an element, which keeps that relation intact.
                replacement = original[:-1] + [value]
                if sorted_input:
                    replacement = sorted(replacement)
                if not unique_input or len(set(replacement)) == len(replacement):
                    proposals.append(make(container, key, replacement))
                if not length_linked:
                    extended = sorted(original + [value]) if sorted_input else original + [value]
                    proposals.append(make(container, key, extended))
        elif isinstance(original, str):
            for value in (original[:1], original[:-1], original + original[-1:] if original else "a", ""):
                proposals.append(make(container, key, value))
        per_entry.append(proposals)
    for depth in range(max(map(len, per_entry), default=0)):
        for proposals in per_entry:
            if depth >= len(proposals):
                continue
            item = proposals[depth]
            fingerprint = input_key(item)
            if fingerprint not in seen:
                candidates.append(item)
                seen.add(fingerprint)
            if len(candidates) >= limit:
                return candidates
    return candidates
