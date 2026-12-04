import unittest

from scripts.runtime_mutation import literal_seeds, mutate_seed


class RuntimeMutationTest(unittest.TestCase):
    def test_extracts_inputs_without_expected_answers(self):
        tests = ["def test():\n    assert f([1, 2], 3) == 99\n"]
        self.assertEqual(literal_seeds(tests, "f"),
                         [{"args": [[1, 2], 3], "kwargs": {}}])

    def test_mutates_only_one_argument(self):
        seed = {"args": [[1, 2], 3], "kwargs": {}}
        options = mutate_seed(seed)
        self.assertEqual(len(options), 4)
        self.assertTrue(all(option["args"][1] == 3 for option in options))
        self.assertTrue(all(option != seed for option in options))


if __name__ == "__main__":
    unittest.main()
