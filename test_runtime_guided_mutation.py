"""Small checks for the candidate-runtime-guided input pilot."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

from runtime_guided_mutation import guided_mutations, observed_integers
from runtime_input_only import input_key


def test_observed_values_include_exception_boundary():
    trace = {"snapshots": [{"kind": "exception", "index": 5, "length": 5,
                            "locals": {"index": 5, "items": [1, 2, 3]}}]}
    assert observed_integers(trace) == [3, 5]


def test_mutations_preserve_linked_length_and_sorted_positive_input():
    seed = {"args": [[1, 2, 3], 3, 5], "kwargs": {}}
    trace = {"snapshots": [{"kind": "exception", "index": 5, "length": 5}]}
    proposals = guided_mutations(seed, trace, 4)
    assert len(proposals) == 4
    assert len({input_key(item) for item in proposals}) == 4
    for item in proposals:
        values, count, _ = item["args"]
        assert count == len(values) == 3
        assert values == sorted(values)
        assert all(value > 0 for value in values)


def test_guidance_uses_runtime_threshold():
    seed = {"args": [10], "kwargs": {}}
    trace = {"snapshots": [{"kind": "condition", "locals": {"threshold": 7}}]}
    values = {item["args"][0] for item in guided_mutations(seed, trace, 20)}
    assert 7 in values
    assert 8 in values
