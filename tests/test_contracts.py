from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rsinfer_tune.common import TuneError, process, strict_json
from rsinfer_tune.config import Config, METRICS, Policy, Task, Workload
from rsinfer_tune.measure import compare_kernel, compare_serving, kernel_sample, serving_sample
from rsinfer_tune.profile import marker_present, proves_engagement, read_trace, shortlist
from rsinfer_tune.source import Sources, git, validate_action
from rsinfer_tune.workflow import marker_pattern

ROOT = Path(__file__).resolve().parents[1]


def serving_metrics(throughput=100, tail=40):
    return {**{k: 12 for k in METRICS}, "output_throughput": throughput, "p99_ttft_ms": tail,
            "completed": 2, "total_input_tokens": 32, "total_output_tokens": 16,
            "duration": 16 / throughput}


def task(**fields):
    return Task.parse({"id": "hot", "kernel_regex": "hot", "shapes": {"s": 1, "l": 3},
                       "files": ["python/sglang/srt/layers/x.py"], "evaluator": ["{python}", "/test.py"],
                       **fields}, ROOT)


class Contracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.workload = Workload.parse({"id": "fast", "requests": 2, "concurrency": 1,
                                       "input_len": 16, "output_len": 8}, ROOT)
        self.cfg = SimpleNamespace(workloads=[self.workload], policy=Policy.parse({}, ["fast"]))

    def test_example_configs_and_restricted_flags(self):
        for product in ("l20", "h20"):
            cfg = Config.load(ROOT / "configs" / f"{product}.example.json")
            self.assertEqual(cfg.gpu_product.lower(), product)
            self.assertTrue(cfg.tasks[0].shape_spec.is_file())
            self.assertTrue(cfg.tasks[0].manual_actions[0].is_file())
        data = json.loads((ROOT / "configs" / "l20.example.json").read_text())
        data["sweeps"] = {"wrong": {"--dtype": "bfloat16"}}
        target = self.path / "config.json"
        target.write_text(json.dumps(data))
        with self.assertRaisesRegex(TuneError, "allowlist"):
            Config.load(target)
        data["sweeps"], data["flags"] = {}, {"--port": 1010}
        target.write_text(json.dumps(data))
        with self.assertRaisesRegex(TuneError, "prohibited flag"):
            Config.load(target)

    def test_model_action_contract(self):
        raw = {"kind": "patch", "hypothesis": "tune tile", "trace_marker": "tune_tile128",
               "edits": [{"path": task().files[0], "old": "old", "new": "new"}]}
        self.assertEqual(validate_action(raw, task()), raw)
        with self.assertRaisesRegex(TuneError, "unknown"):
            validate_action({**raw, "shell": "echo not executed"}, task())
        raw["edits"][0]["path"] = "python/sglang/srt/layers/../../../test.py"
        with self.assertRaisesRegex(TuneError, "not allowed"):
            validate_action(raw, task())
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.assertRaises(TuneError):
                strict_json(text)

    def test_parse_actual_metric_contract(self):
        out = self.path / "sample.jsonl"
        sample = serving_metrics()
        # Ignore metadata Infinity as emitted by fixed saturation cases.
        out.write_text(json.dumps({**sample, "request_rate": float("inf")}) + "\n")
        self.assertEqual(serving_sample(out, self.workload, 2), sample)
        for key, value, message in (
            ("total_output_tokens", 15, "token count"),
            ("completed", 1, "requests completed"),
            ("mean_tpot_ms", float("nan"), "mean_tpot"),
            ("p99_e2e_latency_ms", -1, "p99_e2e"),
            ("output_throughput", 200, "inconsistent"),
        ):
            out.write_text(json.dumps({**sample, key: value}) + "\n")
            with self.assertRaisesRegex(TuneError, message):
                serving_sample(out, self.workload, 2)
        out.write_text((json.dumps(sample) + "\n") * 2)
        with self.assertRaisesRegex(TuneError, "exactly one"):
            serving_sample(out, self.workload, 2)

    def test_abba_selection_and_noise(self):
        a, b = map(lambda k: {"fast": serving_metrics(k)}, [100, 107])
        result = compare_serving([[a, b, b, a]], self.cfg)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["workloads"]["fast"]["output_throughput"]["gain_pct"], 7)
        noisy = {"fast": serving_metrics(125)}
        result = compare_serving([[a, noisy, b, a]], self.cfg)
        self.assertIn("noise ceiling", str(result["violations"]))
        slower = {"fast": serving_metrics(107, tail=43)}
        result = compare_serving([[a, slower, slower, a]], self.cfg)
        self.assertFalse(result["passed"])
        self.assertIn("p99_ttft_ms", str(result["violations"]))

    def test_absolute_slo_and_final_multiobjective(self):
        a, b = map(lambda k: {"fast": serving_metrics(k)}, [100, 106])
        self.cfg.policy = Policy.parse({"final_must_improve_pct": {"mean_tpot_ms": 2}}, ["fast"])
        self.assertTrue(compare_serving([[a, b, b, a]], self.cfg)["passed"])
        final = compare_serving([[a, b, b, a]], self.cfg, final=True)
        self.assertFalse(final["passed"])
        self.assertTrue(final["final_gate"])
        self.assertIn("mean_tpot_ms", str(final["violations"]))
        self.cfg.workloads[0] = replace(self.workload, slo={"p99_ttft_ms": 35})
        self.assertIn("violates SLO", str(compare_serving([[a, b, b, a]], self.cfg)["violations"]))

    def test_serving_token_parity_gate(self):
        a = {"fast": serving_metrics()}
        b = {"fast": {**serving_metrics(110), "total_input_tokens": 33}}
        with self.assertRaisesRegex(TuneError, "same request and token"):
            compare_serving([[a, b, b, a]], self.cfg)

    def test_process_group_permission_fallback_reaps_launcher(self):
        with mock.patch("rsinfer_tune.common.os.killpg", side_effect=PermissionError):
            with process([sys.executable, "-c", "import time; time.sleep(30)"], cwd=self.path,
                         env=None, log=self.path / "child.log") as p:
                self.assertIsNone(p.poll())
        self.assertIsNotNone(p.returncode)

    def test_kernel_shape_weights_exact_revision_and_tail(self):
        file = self.path / "kernel.json"
        fields = {"shapes": {"s": {"correct": True, "latency_us": 17}, "l": {"correct": True, "latency_us": 20}}}
        file.write_text(json.dumps({"revision": "a", **fields}))
        self.assertEqual(kernel_sample(file, "a", task()), {"s": 17, "l": 20})
        with self.assertRaisesRegex(TuneError, "evaluated commit"):
            kernel_sample(file, "b", task())
        fields["shapes"]["s"]["correct"] = False
        file.write_text(json.dumps({"revision": "a", **fields}))
        with self.assertRaisesRegex(TuneError, "numerical correctness"):
            kernel_sample(file, "a", task())
        a, b = {"s": 10, "l": 100}, {"s": 12, "l": 80}
        verdict = compare_kernel([a, b, b, a], task(), max_noise_pct=5)
        self.assertGreater(verdict["gain_pct"], 3)
        self.assertFalse(verdict["passed"])

    def test_nsys_overlap_and_per_device_engagement(self):
        db = self.path / "test.sqlite"
        with sqlite3.connect(db) as conn:
            conn.executescript("""
                CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                INSERT INTO StringIds VALUES(1,'_fwd_hot'),(2,'nccl_allreduce'),
                    (3,'_fwd_hot_tune_seen_tune_next');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT,end INT,deviceId INT,demangledName INT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INT,end INT,deviceId INT);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,10,0,1), (2,8,0,1), (12,30,0,2), (0,7,1,1);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10,11,0);
            """)
        p = {"hot": "_fwd_hot", "tune_seen": marker_pattern("tune_seen")}
        trace = read_trace(db, p)
        dev = trace["devices"]["0"]
        self.assertEqual(dev["kernel_ns"], 34)  # inclusive of overlapping launches
        self.assertEqual(dev["gpu_active_ns"], 29)  # interval union incl memcpy
        self.assertEqual(dev["top"][0]["family"], "communication")
        self.assertFalse(marker_present(trace, "tune_seen"))
        self.cfg.gpus = [0, 1]
        self.cfg.profile = SimpleNamespace(min_calls=1, min_share_pct=2, min_headroom_pct=1)
        self.cfg.tasks = (task(),)
        variant = SimpleNamespace(flags={})
        route, = shortlist({"fast": trace}, variant, self.cfg)
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=3 WHERE deviceId=0 AND demangledName=1")
        after = read_trace(db, p)
        self.assertTrue(marker_present(after, "tune_seen"))
        self.assertTrue(proves_engagement(trace, after, route, "tune_seen", self.cfg))
        self.assertFalse(re.search(marker_pattern("tune_seen"), "x_tune_seen_longer"))
        self.cfg.gpus = [0, 1, 2]
        self.assertEqual(shortlist({"fast": trace}, variant, self.cfg), [])


class SourcePinTest(unittest.TestCase):
    def test_repository_action_can_edit_create_and_delete_across_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream, run = root / "upstream", root / "run"
            upstream.mkdir()
            run.mkdir()
            git(upstream, "init", "-q")
            model, layer = "engine/models/qwen/unit.py", "engine/layers/fused.py"
            kernel, obsolete = "engine/kernels/reference/ops.py", "engine/models/qwen/obsolete.py"
            originals = {model: "def project(x): return x\n", kernel: "def linear(x): return x\n", obsolete: ""}
            for name, source in originals.items():
                path = upstream / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            git(upstream, "add", "--all")
            git(upstream, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost",
                "commit", "-qm", "pin")
            pin = git(upstream, "rev-parse", "HEAD").strip()
            cfg = SimpleNamespace(gpu_product="L20", source_repo=upstream, source_commit=pin,
                                  llm=SimpleNamespace(edit_scope="repository"))
            task = SimpleNamespace(id="gemm", files=(kernel,), unit="kernels.reference", gpu_marker_required=False)
            action = {"kind": "patch", "hypothesis": "Fuse the model projection path", "trace_marker": "tune_fused1",
                      "edits": [{"path": model, "old": originals[model],
                                 "new": "from engine.layers.fused import fast\n\ndef project(x): return fast(x)\n"},
                                {"path": layer, "old": None, "new": "def fast(x): return x\n"},
                                {"path": obsolete, "old": "", "new": None}]}
            with self.assertRaisesRegex(TuneError, "not allowed"):
                validate_action(action, task)
            invalid = {**action, "edits": [{"path": "../outside.py", "old": None, "new": "x = 1"}]}
            with self.assertRaisesRegex(TuneError, "checkout-relative"):
                validate_action(invalid, task, "repository")
            sources = Sources(cfg, run)
            try:
                self.assertEqual(set(sources.repository_files(sources.base)), set(originals))
                self.assertIn("def project", sources.read_snippets(sources.base, (model,))[model]["source"])
                candidate = sources.apply(sources.base, "t001", action, task)
                self.assertIn("def fast", (candidate.path / layer).read_text())
                self.assertIn("return fast(x)", (candidate.path / model).read_text())
                self.assertFalse((candidate.path / obsolete).exists())
                self.assertEqual((upstream / model).read_text(), originals[model])
                self.assertTrue((upstream / obsolete).is_file())
            finally:
                self.assertEqual(sources.close(), [])

    def test_imports_unadvertised_commit_from_shallow_local_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "upstream"
            upstream.mkdir()
            git(upstream, "init", "-q")
            weights = upstream / "engine.txt"
            weights.write_text("pinned")
            git(upstream, "add", "engine.txt")
            author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
            git(upstream, *author, "commit", "-qm", "pin")
            pin = git(upstream, "rev-parse", "HEAD").strip()
            weights.write_text("branch head")
            git(upstream, "add", "engine.txt")
            git(upstream, *author, "commit", "-qm", "newer")

            source = root / "shallow source"
            git(root, "clone", "-q", "--depth=1", upstream.as_uri(), source)
            git(source, "fetch", "-q", "--depth=1", "origin", pin)
            head = git(source, "rev-parse", "HEAD").strip()
            self.assertNotEqual(head, pin)
            self.assertEqual(git(source, "for-each-ref", "--contains", pin).strip(), "")

            run = root / "run"
            run.mkdir()
            cfg = SimpleNamespace(gpu_product="L20", source_repo=source, source_commit=pin)
            sources = Sources(cfg, run)
            try:
                self.assertEqual(sources.base.commit, pin)
                self.assertEqual((sources.base.path / "engine.txt").read_text(), "pinned")
                self.assertEqual(git(source, "rev-parse", "HEAD").strip(), head)
                self.assertEqual(git(sources.repo, "rev-parse", sources.prefix + "base").strip(), pin)
            finally:
                self.assertEqual(sources.close(), [])


if __name__ == "__main__":
    unittest.main()
