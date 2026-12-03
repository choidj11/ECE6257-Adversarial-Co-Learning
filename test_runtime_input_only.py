import unittest

from scripts.runtime_input_only import calls_from_text, inputs_from_assertions, render_call


class InputOnlyTest(unittest.TestCase):
    def test_parses_literals_only(self):
        text = "```python\nf([1, 2], k=0)\nf(x)\nf([1, 2], k=0)\ng(4)\nf([])\n```"
        self.assertEqual(calls_from_text(text, "f"), [
            {"args": [[1, 2]], "kwargs": {"k": 0}},
            {"args": [[]], "kwargs": {}},
        ])

    def test_draft_inputs_and_render(self):
        items = inputs_from_assertions(["assert f(2) == 3", "assert 3 == f(2)",
                                        "assert f([]) == []"], "f")
        self.assertEqual([render_call("f", item) for item in items], ["f(2)", "f([])"])


if __name__ == "__main__":
    unittest.main()
