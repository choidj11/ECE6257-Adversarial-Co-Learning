import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from self_test_runtime import format_self_test_feedback


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class FeedbackTest(unittest.TestCase):
    def test_candidate_values_without_assertion_verdict_or_expected_answer(self):
        trace = {"last_returns": {"0": {"function": "f", "line": 3,
                                      "inputs": {"x": 2}, "return": 3}},
                 "probe_outcomes": ["AssertionError"], "changes": [], "snapshots": []}
        clue, tokens = format_self_test_feedback(trace, Tokenizer())
        self.assertIn('"return":3', clue)
        self.assertIn('"x":2', clue)
        self.assertNotIn("AssertionError", clue)
        self.assertNotIn('"expected"', clue)
        self.assertGreater(tokens, 0)

    def test_error_gives_no_feedback_and_exception_is_prioritized(self):
        trace = {"probe_outcomes": ["passed", "IndexError"],
                 "last_returns": {"0": {"return": 3}},
                 "snapshots": [{"kind": "exception", "probe": 1, "error": "IndexError",
                                "inputs": {"x": []}, "index": 0, "length": 0}],
                 "changes": []}
        clue, _ = format_self_test_feedback(trace, Tokenizer(), max_tokens=80)
        self.assertIn("IndexError", clue)
        self.assertIn('"test_index":1', clue)
        self.assertEqual(format_self_test_feedback({"error": "SyntaxError"}, Tokenizer()), ("", 0))
