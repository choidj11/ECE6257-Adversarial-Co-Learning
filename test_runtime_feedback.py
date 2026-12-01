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
        self.assertEqual(report['probe_outcomes'], ['IndexError'])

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
            {'kind': 'exception', 'line': 12, 'error': 'IndexError',
             'index': 2, 'length': 2},
        ]}
        feedback, count = format_feedback(trace, 'E2', Tokenizer(), max_tokens=384)
        self.assertIn('IndexError', feedback)
        self.assertIn('"length":2', feedback)
        self.assertLessEqual(count, 384)


if __name__ == '__main__':
    unittest.main()
