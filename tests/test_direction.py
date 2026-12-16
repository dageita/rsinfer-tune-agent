from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from rsinfer_tune.direction import progress, best_reference
from rsinfer_tune.config import Task


class DirectionTests(TestCase):
    def test_legacy_limit_ignored(self):
        raw = dict(id="gemm", kernel_regex="gemm", files=["engine/kernels/reference/ops.py"],
                   evaluator=["python"], shapes={"decode": 1}, max_attempts=1, priority=100)
        task = Task.parse(raw, Path.cwd(), "rsinfer", "repository")
        self.assertFalse(hasattr(task, "max_attempts"))
        self.assertEqual(task.priority, 100)

    def test_progress_and_cooldown(self):
        def rows(gains):
            return [dict(parent="base", action={"route": {"task": "gemm"}}, kernel_gain_pct=g) for g in gains]
        self.assertEqual(progress(rows(range(1, 50)), "base", "gemm", [])["cooldown"], 0)
        bad = rows([-3, -1])
        self.assertEqual(progress(bad, "base", "gemm", [])["cooldown"], 4)
        self.assertEqual(progress(bad, "new", "gemm", [])["cooldown"], 0)
        self.assertEqual(progress(bad, "base", "gemm", [dict(skipped="x", trial=3)] * 4)["cooldown"], 0)
        self.assertEqual(progress(rows([6, 6, 5]), "base", "gemm", [])["cooldown"], 2)

    def test_scope(self):
        base = NS(name="original", rev=NS(commit="abc"), flags={})
        row = dict(direction="gemm", run="run-test", trial="t003-kernel", parent_commit="abc",
                   parent_flags={}, comparison_scope="exact", kernel_gain_pct=6)
        state = {"knowledge": {"trial_history": [row, dict(row, kernel_gain_pct=10, comparison_scope="related")]},
                 "records": []}
        self.assertEqual(best_reference(Path("."), state, base, "gemm")["kernel_gain_pct"], 6)
        base.flags = {"changed": True}
        self.assertIsNone(best_reference(Path("."), state, base, "gemm"))
