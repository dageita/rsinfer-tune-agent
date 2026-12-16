from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from rsinfer_tune.config import Policy, Workload, METRICS
from rsinfer_tune.control import Paused
from rsinfer_tune.exploration import direction_stats, frontier, LEADS
from rsinfer_tune.measure import compare_kernel
from rsinfer_tune.runner import Runner
from rsinfer_tune.workflow import Campaign


class AdaptiveTests(TestCase):
    def test_history(self):
        files = ["engine/" + paths[1] for paths in LEADS.values()]
        rows = [{"lead": name, "skipped": "no evidence"} for name in LEADS]
        rows[0] = dict(lead="projection", trial=1, gain_pct=1.7, status="rejected", model_calls=3)
        rows[1] = dict(lead="graph-rows", trial=2, reason="startup", status="rejected")
        stats = direction_stats(rows)
        self.assertEqual(stats["graph-rows"]["measured"], 0)
        self.assertEqual(stats["projection"]["recorded_calls"], 3)
        self.assertEqual(stats["mlp"]["declines"], 1)
        self.assertEqual(list(frontier(files, rows, target=2)), ["projection"])
        self.assertGreater(len(frontier(files, rows, target=3)), 1)

    def test_estimate_cannot_promote(self):
        a, b = dict(x=100, y=100), dict(x=80, y=140)
        task = NS(shapes=dict(x=1, y=1), max_shape_regression_pct=3, min_gain_pct=3)
        result = compare_kernel([a, b, b, a], task, 5)
        self.assertFalse(result["passed"])
        estimate = result["selective_dispatch_estimate"]
        self.assertTrue(estimate["meets_kernel_floor"])
        self.assertEqual(estimate["paired_wins"], ["x"])

    def test_drift_is_a_pause(self):
        runner = Runner.__new__(Runner)
        runner.frozen_inputs = {}
        with self.assertRaises(Paused):
            runner.check_input(Path("unknown-input"))

    def test_search_skips_only_after_failure(self):
        workloads = tuple(Workload.parse(dict(id=name, requests=8, concurrency=2, output_len=8),
                                         Path.cwd(), "rsinfer") for name in ("main", "extra"))
        for gain in (0, 10):
            with TemporaryDirectory() as d:
                c = Campaign.__new__(Campaign)
                c.root = Path(d)
                c.cfg = NS(engine="rsinfer", workloads=workloads, double_check_workloads=(),
                           policy=Policy.parse({"primary": "main"}, ["main", "extra"]))
                c.state = {"probes": ["equal"]}
                c.search_control_sources = mock.Mock(return_value=[])
                c.event = mock.Mock()
                c.bench_plan = mock.Mock(return_value=dict(workloads=["main", "extra"], required_first=["main"]))
                a, b = NS(name="a"), NS(name="b")
                def leg(variant, path, workload_ids, **kwargs):
                    row = {**{k: 100 for k in METRICS}, "completed": 8,
                           "total_input_tokens": 8 * workloads[0].input_len, "total_output_tokens": 64}
                    row["output_throughput"] += gain if variant == b else 0
                    return {w: row for w in workload_ids}, ["equal"] if "main" in workload_ids else None
                c.runner = NS(serving_leg=mock.Mock(side_effect=leg))
                result = c.validation(a, b, c.root / "ab", "AB", 1)
                self.assertEqual(result["passed"], bool(gain))
                self.assertEqual(result.get("skipped_optional", []), [] if gain else ["extra"])
                self.assertEqual(c.runner.serving_leg.call_count, 4 if gain else 2)

    def test_only_passing_kernel_exports(self):
        from rsinfer_tune.common import write_json
        for speed, expected in [(100, False), (90, True)]:
            with TemporaryDirectory() as d:
                c = Campaign.__new__(Campaign)
                c.root, c.control, c.event = Path(d), mock.Mock(), mock.Mock()
                c.cfg = NS(policy=NS(max_noise_pct=5))
                c.runner = runner = mock.Mock(spec=Runner)
                runner.aka_contract.return_value = {"sdk": "pinned"}
                runner.checkpoint_measurement.side_effect = lambda label, path, identity, fn, leg: fn(path)
                runner.evaluate_kernel.side_effect = [{"x": x} for x in (100, speed, speed, 100)]
                c.current = NS(rev=NS(commit="A"))
                b = NS(name="trial", rev=NS(commit="B"))
                task = NS(id="linear", shapes={"x": 1}, max_shape_regression_pct=5, min_gain_pct=3)
                write_json(c.root / "kernel/aka/job.json", {"task_id": "task"})
                for leg in ("a1", "b1", "b2", "a2"):
                    write_json(c.root / "kernel/.checkpoints" / (leg + ".json"), {"artifact": leg, "identity": {"aka": {"sdk": "pinned"}}})
                    write_json(c.root / "kernel" / leg / "aka.json", {"assessment": {"details": {}}})
                result = c.kernel_gate(b, task, c.root)
                self.assertEqual(result["passed"], expected)
                self.assertEqual(runner.export_aka.called, expected)
                self.assertEqual([call.kwargs["aka_pair"][2] for call in runner.evaluate_kernel.call_args_list],
                                 ["baseline", "candidate", "candidate", "baseline"])

    def test_partial_wins_get_one_targeted_retry(self):
        c = Campaign.__new__(Campaign)
        c.root, c.current = Path("."), NS(name="base")
        c.cfg = NS(engine="rsinfer", tasks=[NS(id="gemm", max_attempts=2)], llm=NS(allow_patches=True))
        c.event, c.planner = mock.Mock(), NS(available=True)
        c.new_trial = lambda kind, action: action
        row = dict(trial="t001", kind="kernel", status="rejected", parent="base",
                   failure_stage="kernel_measurement", reason="kernel gate: bias regression", kernel_violations=["bias: kernel regression -5%"],
                   action=dict(proposal_origin="external_model", route=dict(task="gemm")),
                   kernel_gain_pct=-1, selective_dispatch_estimate=dict(
                       paired_wins=["decode"], zero_overhead_gain_pct=4.3, meets_kernel_floor=True))
        c.state = dict(records=[row], attempted={"gemm": 1})
        follow = c.runtime_repair()
        self.assertIn("decode", follow["direction"])
        self.assertEqual(follow["repair_of"], "t001")
        self.assertIsNone(c.runtime_repair())

    def test_shared_fallback_is_not_a_triton_win_or_gate_waiver(self):
        task = NS(shapes={"prefill": 1, "bias": 1, "decode": 1}, max_shape_regression_pct=3, min_gain_pct=3)
        a = dict(prefill=100, bias=100, decode=100)
        b = dict(prefill=90, bias=110, decode=80)
        result = compare_kernel([a, b, b, a], task, 5, unchanged=["prefill", "bias"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["selective_dispatch_estimate"]["paired_wins"], ["decode"])

    def test_activation_out_kwarg(self):
        from rsinfer_tune.source import validate_python_edit
        from rsinfer_tune.common import TuneError
        with self.assertRaisesRegex(TuneError, "dispatch takes"):
            validate_python_edit("", 'def f(self,x): return self.catalog.call("act.silu_and_mul@1", {}, x, out=x)',
                                 "engine/layers/activation/unit.py")

    def test_review_uses_related_files(self):
        from rsinfer_tune.exploration import review_pairs
        files = ["engine/layers/linear/unit.py", "engine/kernels/reference/ops.py"]
        self.assertEqual(review_pairs(files + ["engine/kernels/triton/fla/chunk.py"]), [files])
