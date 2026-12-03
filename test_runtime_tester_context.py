import sys
import ast
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from runtime_tester_context import prepare_tester_contexts, select_probes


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
