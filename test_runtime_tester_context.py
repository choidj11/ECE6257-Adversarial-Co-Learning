import sys
import ast
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from runtime_tester_context import (prepare_tester_contexts, select_probes,
                                    select_probe_pool, select_informative_probes,
                                    restrict_trace, candidate_parse_reason)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"GT_test": ["assert f(1) == 99", "assert f(2) == 88"]},
                     {"GT_test": ["assert g(3) == 77"]}]
        self.rollouts = ["first coder A", "second coder A", "first coder B", "second coder B"]

    def test_code_control_uses_first_sample_without_oracles(self):
        contexts, stats, selected = prepare_tester_contexts(
            self.rows, self.rollouts, 2, "code", lambda texts: (texts, {}), Tokenizer())
        self.assertIn("first coder A", contexts[0])
        self.assertNotIn("second coder A", contexts[0])
        self.assertIn("first coder B", contexts[1])
        self.assertNotIn("assert f(1)", contexts[0])
        self.assertEqual(stats["tester_context"], "code")
        self.assertEqual(stats["feedback_tokens_mean"], 0)
        self.assertEqual(selected, [0, 0])

    def test_runtime_collects_fixed_probes_without_sharing_expected_answers(self):
        seen = []

        def collect(codes, probes):
            seen.append((codes, probes))
            return [{"snapshots": [{"kind": "exception", "error": "IndexError"}]},
                    {"snapshots": []}]

        def format_one(trace, variant, tokenizer, limit):
            self.assertEqual((variant, limit), ("E2", 384))
            return "\nRuntime: " + str(len(trace["snapshots"])), 3

        contexts, stats, selected = prepare_tester_contexts(
            self.rows, self.rollouts, 2, "runtime", lambda texts: (texts, {}), Tokenizer(),
            collect_batch=collect, format_feedback=format_one)
        self.assertEqual(seen[0][0], ["first coder A", "first coder B"])
        self.assertEqual(seen[0][1], [self.rows[0]["GT_test"], self.rows[1]["GT_test"]])
        self.assertIn("Runtime: 1", contexts[0])
        self.assertNotIn("99", contexts[0])
        self.assertEqual(stats["feedback_tokens_mean"], 3)
        self.assertEqual(stats["feedback_collection_errors"], 0)

    def test_selects_first_parseable_code_without_using_test_results(self):
        rollouts = ["NotPython", "def f(x):\n    return x + 1",
                    "def g(:", "def g(x):\n    return x * 2"]
        seen = []

        def collect(codes, probes):
            seen.extend(codes)
            return [{"snapshots": [], "changes": []} for _ in codes]

        contexts, stats, selected = prepare_tester_contexts(
            self.rows, rollouts, 2, "runtime", lambda texts: (texts, {}), Tokenizer(),
            collect_batch=collect,
            format_feedback=lambda *args: ("", 0))
        self.assertEqual(seen, [rollouts[1], rollouts[3]])
        self.assertIn(rollouts[1], contexts[0])
        self.assertIn(rollouts[3], contexts[1])
        self.assertEqual(stats["feedback_candidate_nonfirst"], 2)
        self.assertEqual(stats["feedback_no_parseable_code"], 0)
        self.assertEqual(selected, [1, 1])

    def test_boundary_probe_and_named_function_selection(self):
        self.assertEqual(select_probes(["assert f(5) == 5", "assert f(7) == 7",
                                        "assert f(-1) == 0"], 2),
                         ["assert f(5) == 5", "assert f(-1) == 0"])
        rows = [{"GT_test": ["assert f(5) == 5"], "extra_info": {"function_name": "f"}}]
        contexts, _, selected = prepare_tester_contexts(
            rows, ["def g(x): return x", "def f(x): return x"], 2, "code",
            lambda texts: (texts, {}), Tokenizer())
        self.assertEqual(selected, [1])
        self.assertIn("def f", contexts[0])

    def test_adaptive_selection_ignores_oracle_outcomes_and_filters_feedback(self):
        trace = {"probe_arcs": {"0": [[1, 2]], "1": [[1, 2], [2, 3]],
                                "2": [[1, 4]], "3": [[1, 2]]},
                 "snapshots": [{"probe": 2, "kind": "exception", "error": "IndexError"},
                               {"probe": 1, "kind": "condition"}],
                 "changes": [{"probe": 2, "variable": "i", "changes": 1},
                             {"probe": 0, "variable": "j", "changes": 1}],
                 "probe_outcomes": ["passed", "AssertionError", "passed", "passed"]}
        selected = select_informative_probes(trace, 2, 4)
        self.assertEqual(selected, [2, 1])
        filtered = restrict_trace(trace, selected)
        self.assertEqual([x["probe"] for x in filtered["changes"]], [2])
        self.assertNotIn("probe_outcomes", filtered)
        trace["probe_outcomes"] = ["AssertionError"] * 4
        self.assertEqual(select_informative_probes(trace, 2, 4), selected)

    def test_adaptive_context_screens_four_but_displays_two(self):
        tests = ["assert f(1) == 1", "assert f(2) == 2",
                 "assert f(-1) == 0", "assert f(0) == 0", "assert f(20) == 20"]
        self.assertEqual(select_probe_pool(tests, 4),
                         [tests[0], tests[2], tests[3], tests[4]])
        seen = []

        def collect(codes, probes):
            seen.extend(probes)
            return [{"probe_arcs": {"0": [[1, 2]], "1": [[1, 3]],
                                    "2": [[1, 4]], "3": [[1, 2]]},
                     "snapshots": [{"kind": "exception", "probe": 2,
                                    "error": "IndexError"}], "changes": [],
                     "probe_outcomes": ["passed"] * 4}]

        def format_one(trace, variant, tokenizer, limit):
            self.assertEqual((variant, limit), ("E5", 128))
            self.assertEqual([s["probe"] for s in trace["snapshots"]], [2])
            self.assertNotIn("probe_outcomes", trace)
            return "clue", 1

        contexts, stats, _ = prepare_tester_contexts(
            [{"GT_test": tests}], ["def f(x): return x"], 1, "runtime_adaptive",
            lambda texts: (texts, {}), Tokenizer(), probes_per_problem=2,
            max_feedback_tokens=128, collect_batch=collect,
            format_feedback=format_one)
        self.assertEqual(len(seen[0]), 4)
        self.assertEqual(stats["feedback_probes_tried_mean"], 4)
        self.assertIn("clue", contexts[0])

    def test_mismatch_probe_preferred_and_expected_answer_filtered(self):
        trace = {"probe_arcs": {"0": [[1, 2]], "1": [[1, 3]],
                                "2": [[1, 4]], "3": [[1, 5]]},
                 "snapshots": [], "changes": [],
                 "last_returns": {"3": {"probe": 3, "return": 7}},
                 "probe_outcomes": ["passed", "passed", "passed", "AssertionError"]}
        chosen = select_informative_probes(trace, 2, 4, use_assertion_failures=True)
        self.assertEqual(chosen[0], 3)
        filtered = restrict_trace(trace, chosen, include_verdicts=True)
        self.assertEqual(filtered["probe_verdicts"], {"3": "assertion_failed"})
        self.assertNotIn("probe_outcomes", filtered)
        self.assertEqual(candidate_parse_reason("def f(:", "f"), "syntax_error")
        self.assertEqual(candidate_parse_reason("def g(): pass", "f"), "missing_target_function")
        self.assertEqual(candidate_parse_reason("def f(:", "f", "```python\ndef f(:"), "unclosed_fence")

    def test_targeted_reward_blends_with_same_grid(self):
        source = (Path(__file__).resolve().parent / "scripts/lfm_dual_grpo_llm.py").read_text()
        node = next(x for x in ast.parse(source).body
                    if isinstance(x, ast.FunctionDef) and x.name == "blended_tester_rewards")
        scope = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "reward_helper", "exec"), scope)
        reward, target, grid = scope["blended_tester_rewards"](
            [[0, 0], [1, 0.5]], [True, True], 2, 1, [1], 0.5)
        self.assertEqual(reward, [0.75, 0.375])
        self.assertEqual((target, grid), (0.75, 0.375))


if __name__ == "__main__":
    unittest.main()
