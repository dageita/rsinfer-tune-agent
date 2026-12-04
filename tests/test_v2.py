from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from rsinfer_tune import knowledge
from rsinfer_tune.common import TuneError
from rsinfer_tune.config import Policy, Workload
from rsinfer_tune.measure import compare_serving
from rsinfer_tune.mlperf import read_mlperf
from rsinfer_tune.profile import read_trace

from test_contracts import serving_metrics


class Protocols(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.serving = Workload.parse({"id": "fast", "requests": 2, "concurrency": 1,
                                      "input_len": 16, "output_len": 8}, self.path)
        self.mlperf = Workload.parse({"id": "genai", "mlperf": {"scenario": "Server",
                                     "argv": ["driver", "{base_url}", "{out}"], "inputs": ["data.json"]}},
                                    self.path)

    def test_aba_requires_b_to_beat_both_controls(self):
        cfg = SimpleNamespace(workloads=[self.serving], policy=Policy.parse({}, ["fast"]))
        a1, b, a2 = ({"fast": serving_metrics(x)} for x in (100, 106, 107))
        self.assertTrue(compare_serving([[a1, b]], cfg, protocol="AB")["passed"])
        self.assertFalse(compare_serving([[a1, b, a2]], cfg, protocol="ABA")["passed"])
        ok = compare_serving([[a1, b, a1]], cfg, protocol="ABA")
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["protocol"], "ABA")

    def test_mlperf_normalization_and_frozen_settings(self):
        summary = self.path / "mlperf_log_summary.txt"
        detail = self.path / "mlperf_log_detail.txt"
        summary.write_text("Scenario : Server\nMode : PerformanceOnly\nResult is : VALID\n"
                           "99.0 percentile first token latency (ns) : 22100000\n")
        values = {"requested_scenario": "Server", "effective_scenario": "Server",
                  "requested_test_mode": "PerformanceOnly", "effective_test_mode": "PerformanceOnly",
                  "effective_target_qps": 99, "effective_min_duration_ms": 60000,
                  "effective_min_query_count": 4000, "effective_performance_sample_count": 1024,
                  "result_query_count": 9000, "result_validity": "VALID", "result_completed_samples_per_sec": 95,
                  "result_time_per_output_token_99_percentile_ns": 8000000}
        def logs():
            detail.write_text("".join(":::MLLOG " + json.dumps({"key": k, "value": v}) + "\n"
                                      for k, v in values.items()))
        logs()
        a = read_mlperf(self.path, "Server")
        self.assertAlmostEqual(a["mlperf_p99_ttft_ms"], 22.1)
        self.assertEqual(a["mlperf_p99_tpot_ms"], 8)
        with self.assertRaisesRegex(TuneError, "VALID"):
            summary.write_text(summary.read_text().replace("VALID", "INVALID"))
            values["result_validity"] = "INVALID"
            logs()
            read_mlperf(self.path, "Server")
        diagnostic = read_mlperf(self.path, "Server", diagnostic=True)
        self.assertTrue(diagnostic["profile_only"])
        self.assertEqual(diagnostic["validity"], "INVALID")
        values["result_validity"] = "VALID"
        cfg = SimpleNamespace(workloads=[self.mlperf],
                              policy=Policy.parse({"objective": "mlperf_samples_per_s"}, ["genai"]))
        b = {**a, "mlperf_samples_per_s": 98, "completed": 9010}
        self.assertTrue(compare_serving([[{"genai": a}, {"genai": b}, {"genai": a}]], cfg, protocol="ABA")["passed"])
        b["settings"] = {**a["settings"], "effective_target_qps": 100}
        with self.assertRaisesRegex(TuneError, "settings differed"):
            compare_serving([[{"genai": a}, {"genai": b}]], cfg, protocol="AB")

    def test_missing_mlperf_metrics_are_not_invented(self):
        a = {"backend": "mlperf", "scenario": "Server", "validity": "VALID", "completed": 100, "settings": {},
             "mlperf_samples_per_s": 11}
        cfg = SimpleNamespace(workloads=[self.mlperf],
                              policy=Policy.parse({"objective": "mlperf_p99_tpot_ms"}, ["genai"]))
        with self.assertRaisesRegex(TuneError, "required metrics missing"):
            compare_serving([[{"genai": a}, {"genai": a}]], cfg, protocol="AB")

    def test_daily_knowledge_idempotent_and_revision_scoped(self):
        date = datetime(2026, 11, 30, 3, tzinfo=timezone.utc)
        sha = "8" * 40
        calls = []
        scope = {"vendor": "nvidia", "arch": "hopper", "product": "any", "operator_family": "attention"}
        card_path = "records/doc/nvidia/hopper/a.json"

        def fetch(url, **_):
            calls.append(url)
            if url.endswith("index.json"):
                return json.dumps({"records": [{"path": card_path, "status": "active", "title": "decode attention",
                                                  "retrieval": {"scope": scope}}]})
            if url.endswith(card_path):
                return json.dumps({"retrieval": {"scope": scope}, "payload": {"summary": "a reference idea"}})
            return json.dumps([{"sha": sha, "commit": {
                "message": "Update relevant docs\nsecond line", "committer": {"date": "2026-11-29T08:00:00Z"}}}])

        run = knowledge.sync(self.path, clock=lambda: date, fetch=fetch)
        self.assertEqual(run["failed"], [])
        self.assertEqual(run["ok"], len(knowledge.SOURCES))
        data = json.loads((self.path / "gpu_wiki.json").read_text())
        self.assertIn(sha, data["cards"][0]["source"])
        self.assertEqual(data["cards"][0]["arch"], "hopper")
        size = len(calls)
        knowledge.sync(self.path, clock=lambda: date, fetch=fetch)
        self.assertEqual(len(calls), size)
        cfg = SimpleNamespace(gpu_product="L20", knowledge=SimpleNamespace(directory=self.path))
        from unittest import mock
        with mock.patch("rsinfer_tune.knowledge.scope", return_value="fixed"):
            self.assertEqual(knowledge.retrieve(cfg, {})["gpu_wiki"], [])
            cfg.gpu_product = "H20"
            self.assertEqual(knowledge.retrieve(cfg, {})["gpu_wiki"][0]["arch"], "hopper")

    def test_trace_links_idle_gap_to_same_process_launch_and_host_wait(self):
        db = self.path / "window.sqlite"
        with sqlite3.connect(db) as conn:
            conn.executescript("""
                CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                INSERT INTO StringIds VALUES(1,'previous'),(2,'hot_kernel'),(3,'cudaLaunchKernel'),
                  (4,'wrong_rank_launch'),(5,'futex'),(6,'decode_step');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT,end INT,deviceId INT,demangledName INT,
                    correlationId INT,globalPid INT);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(2,10,0,1,1,33554432),(30,36,0,2,7,33554432);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INT,end INT,nameId INT,globalTid INT,
                    correlationId INT);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(21,24,3,33554434,7),(26,29,4,50331651,7);
                CREATE TABLE OSRT_API(start INT,end INT,nameId INT,globalTid INT);
                INSERT INTO OSRT_API VALUES(8,19,5,33554434);
                CREATE TABLE NVTX_EVENTS(start INT,end INT,textId INT,globalTid INT);
                INSERT INTO NVTX_EVENTS VALUES(8,30,6,33554434);
            """)
        gap, = read_trace(db)["devices"]["0"]["longest_gpu_gaps"]
        self.assertEqual(gap["ns"], 20)
        self.assertEqual(gap["next_cuda_api"]["name"], "cudaLaunchKernel")
        self.assertEqual(gap["same_thread_osrt"], [{"name": "futex", "overlap_ns": 9}])
        self.assertEqual(gap["next_launch_nvtx"], ["decode_step"])


if __name__ == "__main__":
    unittest.main()
