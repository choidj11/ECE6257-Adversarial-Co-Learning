import unittest

from scripts.runtime_input_validity import TASK_KINDS, repair_missing_arguments, validate


def row(qid, declaration):
    return {"extra_info": {"question_id": qid, "function_declaration": declaration}}


class InputValidityTest(unittest.TestCase):
    def test_all_fixed_tasks_have_profiles(self):
        self.assertEqual(len(TASK_KINDS), 16)

    def test_rejects_reversed_event_and_accepts_empty(self):
        task = row("Leetcode_34042_C", "def maxEvents(events):")
        self.assertFalse(validate(task, {"args": [], "kwargs": {"events": [[5, 1]]}})[0])
        self.assertTrue(validate(task, {"args": [[]], "kwargs": {}})[0])
        self.assertTrue(validate(task, {"args": [[[1, 5]]], "kwargs": {}})[0])

    def test_arity_and_matrix_shape(self):
        task = row("Leetcode_3969_I", "def num_submatrix_sum_target(mat, target):")
        self.assertFalse(validate(task, {"args": [[[1, 2], [3]]], "kwargs": {"target": 0}})[0])
        self.assertFalse(validate(task, {"args": [[]], "kwargs": {}})[0])
        self.assertTrue(validate(task, {"args": [[[1, 2], [3, 4]], 0], "kwargs": {}})[0])

    def test_repair_only_missing_argument_from_seen_call(self):
        task = row("Leetcode_6616_C", "def two_sum(nums, target):")
        seed = {"args": [[2, 7], 9], "kwargs": {}}
        self.assertEqual(repair_missing_arguments(task, {"args": [[]], "kwargs": {}}, [seed]),
                         {"args": [[], 9], "kwargs": {}})
        self.assertIsNone(repair_missing_arguments(task, {"args": [[1], 2], "kwargs": {}}, [seed]))
        self.assertIsNone(repair_missing_arguments(task, {"args": [[]], "kwargs": {}}, []))


if __name__ == "__main__":
    unittest.main()
