import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))


class FakeAnalysis:
    arcs_executed = []
    statements = set()
    executed = set()

    def branch_stats(self):
        return {}

    def arcs_missing(self):
        return []


class FakeCoverage:
    def __init__(self, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def _analyze(self, filename):
        return FakeAnalysis()


class FeedbackTest(unittest.TestCase):
    def test_branch_arcs_survive_profile_trace(self):
        class BranchAnalysis(FakeAnalysis):
            statements = {1, 2, 3, 4, 5}

            def branch_stats(self):
                return {3: (2, 0)}

            def arcs_missing(self):
                return [(3, 4), (3, 5)]

        class BranchCoverage(FakeCoverage):
            def _analyze(self, filename):
                return BranchAnalysis()

        fake = types.ModuleType('coverage')
        fake.Coverage = BranchCoverage
        source = ("def pick(items):\n"
                  "    i = 0\n"
                  "    while i < len(items):\n"
                  "        i += 1\n"
                  "    return items[i]\n")
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            old = os.getcwd()
            try:
                os.chdir(directory)
                with mock.patch.dict(sys.modules, {'coverage': fake}):
                    with contextlib.redirect_stdout(output):
                        exec((ROOT / 'scripts/profile_probe.py').read_text(),
                             {'SOURCE': source, 'TESTS': ['pick([1, 2])']})
            finally:
                os.chdir(old)
        report = json.loads(output.getvalue().split('__A1_FEEDBACK__')[-1])
        self.assertEqual((report['branch_covered'], report['branch_total']), (2, 2))
        self.assertEqual(report['covered_arcs'], [[3, 4], [3, 5]])

    def test_condition_and_index_error(self):
        fake = types.ModuleType('coverage')
        fake.Coverage = FakeCoverage
        source = ("def pick(items, i):\n"
                  "    if i >= 0:\n"
                  "        return items[i + 1]\n"
                  "    return None\n")
        scope = {'SOURCE': source, 'TESTS': ['pick([1, 2], 1)']}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            old = os.getcwd()
            try:
                os.chdir(directory)
                with mock.patch.dict(sys.modules, {'coverage': fake}):
                    with contextlib.redirect_stdout(output):
                        exec((ROOT / 'scripts/profile_probe.py').read_text(), scope)
            finally:
                os.chdir(old)
        report = json.loads(output.getvalue().split('__A1_FEEDBACK__')[-1])
        snapshots = report['snapshots']
        condition = next(s for s in snapshots if s['kind'] == 'condition')
        error = next((s for s in snapshots if s['kind'] == 'exception'), None)
        self.assertIsNotNone(error, report)
        self.assertEqual(condition['condition'], 'i >= 0')
        self.assertEqual(condition['locals']['i'], 1)
        self.assertEqual((error['index'], error['length']), (2, 2))
        self.assertEqual(error['inputs'], {'items': [1, 2], 'i': 1})
        self.assertEqual(error['probe'], 0)
        self.assertEqual(report['probe_outcomes'], ['IndexError'])

    def test_loop_changes_and_late_failure(self):
        fake = types.ModuleType('coverage')
        fake.Coverage = FakeCoverage
        source = ("def walk(items, fail=False):\n"
                  "    i = 0\n"
                  "    while i < len(items):\n"
                  "        i += 1\n"
                  "    if fail:\n"
                  "        return items[i]\n"
                  "    return i\n")
        # Earlier returns fill the snapshot budget; the failing probe must survive.
        tests = ['walk([1], True)' if n == 16 else 'walk([1])' for n in range(17)]
        scope = {'SOURCE': source, 'TESTS': tests}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            old = os.getcwd()
            try:
                os.chdir(directory)
                with mock.patch.dict(sys.modules, {'coverage': fake}):
                    with contextlib.redirect_stdout(output):
                        exec((ROOT / 'scripts/profile_probe.py').read_text(), scope)
            finally:
                os.chdir(old)
        report = json.loads(output.getvalue().split('__A1_FEEDBACK__')[-1])
        failure = next(s for s in report['snapshots']
                       if s['kind'] == 'exception' and s['probe'] == 16)
        self.assertEqual(failure['inputs'], {'items': [1], 'fail': True})
        self.assertEqual((failure['index'], failure['length']), (1, 1))
        change = next(s for s in report['changes']
                      if s['probe'] == 16 and s['variable'] == 'i')
        self.assertEqual((change['first'], change['last'], change['changes']), (0, 1, 1))

    def test_for_loop_variable_changes(self):
        fake = types.ModuleType('coverage')
        fake.Coverage = FakeCoverage
        source = ("def count(items):\n"
                  "    for i in range(len(items)):\n"
                  "        seen = i\n"
                  "    return seen\n")
        scope = {'SOURCE': source, 'TESTS': ['count([1, 2, 3])']}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            old = os.getcwd()
            try:
                os.chdir(directory)
                with mock.patch.dict(sys.modules, {'coverage': fake}):
                    with contextlib.redirect_stdout(output):
                        exec((ROOT / 'scripts/profile_probe.py').read_text(), scope)
            finally:
                os.chdir(old)
        report = json.loads(output.getvalue().split('__A1_FEEDBACK__')[-1])
        change = next(s for s in report['changes'] if s['variable'] == 'i')
        self.assertEqual((change['first'], change['last']), (0, 2))

    def test_exception_kept_before_return_snapshots(self):
        sandbox = types.ModuleType('sandbox_fusion')
        sandbox.run_code = lambda *args, **kwargs: None
        sandbox.RunCodeRequest = object

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        with mock.patch.dict(sys.modules, {'sandbox_fusion': sandbox}):
            from execution_feedback import format_feedback
        trace = {'snapshots': [
            *[{'kind': 'return', 'line': n, 'return': n} for n in range(10)],
            {'kind': 'exception', 'probe': 1, 'line': 12, 'error': 'IndexError',
             'index': 2, 'length': 2},
        ], 'changes': [{'kind': 'change', 'probe': 1, 'variable': 'i',
                        'first': 0, 'last': 2, 'changes': 2}]}
        feedback, count = format_feedback(trace, 'E2', Tokenizer(), max_tokens=384)
        self.assertIn('IndexError', feedback)
        self.assertIn('"length":2', feedback)
        self.assertIn('"variable":"i"', feedback)
        self.assertLessEqual(count, 384)
        compact, compact_count = format_feedback(trace, 'E4', Tokenizer(), max_tokens=128)
        self.assertIn('IndexError', compact)
        self.assertIn('"variable":"i"', compact)
        self.assertNotIn('"return"', compact)
        self.assertLessEqual(compact_count, 128)

    def test_adaptive_feedback_links_failure_to_same_probe_change(self):
        sandbox = types.ModuleType('sandbox_fusion')
        sandbox.run_code = lambda *args, **kwargs: None
        sandbox.RunCodeRequest = object

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        with mock.patch.dict(sys.modules, {'sandbox_fusion': sandbox}):
            from execution_feedback import format_feedback
        trace = {'snapshots': [{'kind': 'exception', 'probe': 0, 'line': 7,
                                'error': 'IndexError', 'index': 0, 'length': 0},
                               {'kind': 'exception', 'probe': 2, 'line': 7,
                                'error': 'IndexError', 'index': 3, 'length': 3,
                                'inputs': {'items': [1, 2, 3]}}],
                 'changes': [{'probe': 2, 'line': 5, 'condition': 'i < len(items)',
                              'variable': 'i', 'first': 0, 'last': 3, 'changes': 3},
                             {'probe': 1, 'line': 7, 'condition': 'j < 9',
                              'variable': 'j', 'first': 0, 'last': 9, 'changes': 9}]}
        feedback, tokens = format_feedback(trace, 'E5', Tokenizer(), max_tokens=128)
        self.assertIn('IndexError', feedback)
        self.assertIn('"probe":2', feedback)
        self.assertIn('"variable":"i"', feedback)
        self.assertIn('i < len(items)', feedback)
        self.assertNotIn('"variable":"j"', feedback)
        self.assertLessEqual(tokens, 128)

    def test_wrong_output_clue_omits_expected_answer(self):
        sandbox = types.ModuleType('sandbox_fusion')
        sandbox.run_code = lambda *args, **kwargs: None
        sandbox.RunCodeRequest = object

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        with mock.patch.dict(sys.modules, {'sandbox_fusion': sandbox}):
            from execution_feedback import format_feedback
        trace = {'probe_verdicts': {'2': 'assertion_failed'},
                 'last_returns': {'2': {'function': 'f', 'line': 5,
                                       'inputs': {'x': 3}, 'return': 7}},
                 'changes': [{'probe': 2, 'line': 4, 'condition': 'x > 2',
                              'variable': 'x', 'first': 3, 'last': 4, 'changes': 1}]}
        clue, tokens = format_feedback(trace, 'E6', Tokenizer(), 128)
        self.assertIn('"verdict":"assertion_failed"', clue)
        self.assertIn('"return":7', clue)
        self.assertIn('"inputs":{"x":3}', clue)
        self.assertNotIn('expected', clue.lower().split('{', 1)[-1])
        self.assertLessEqual(tokens, 128)


if __name__ == '__main__':
    unittest.main()
