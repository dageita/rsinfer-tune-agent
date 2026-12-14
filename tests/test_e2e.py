from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from rsinfer_tune.cli import execute, request_stop
from rsinfer_tune.common import TuneError
from rsinfer_tune.control import Paused
from rsinfer_tune.source import git

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class OfflineServingLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tune-e2e-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.repo = self.root / "sglang-input"
        self.repo.mkdir()
        git(self.repo, "init", "--quiet")
        package = self.repo / "python" / "sglang"
        layers = package / "srt" / "layers"
        layers.mkdir(parents=True)
        (package / "__init__.py").touch()
        shutil.copyfile(FIXTURES / "server.py", package / "launch_server.py")
        shutil.copyfile(FIXTURES / "bench.py", package / "bench_serving.py")
        self.rel = "python/sglang/srt/layers/stub.py"
        self.source = layers / "stub.py"
        self.source.write_text('KERNEL = "_fwd_hot"\nSPEED = 0.0\n')
        torch = self.repo / "python" / "torch.py"
        torch.write_text('''
class cuda:
    device_count = staticmethod(lambda: 1)
    get_device_capability = staticmethod(lambda _: (8, 9))
class version:
    cuda = "fake"
__version__ = "fixture"
''')
        git(self.repo, "add", "--all")
        git(self.repo, "-c", "user.name=Offline Fixture", "-c", "user.email=test@localhost",
            "commit", "--quiet", "-m", "pinned fixture")
        self.base = git(self.repo, "rev-parse", "HEAD").strip()
        # Deliberately dirty user checkout. Bench and patch must use the committed file.
        self.source.write_text("raise RuntimeError('user worktree must not be used')\n")
        self.original = self.source.read_bytes()
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.foreign = self.bin / "foreign-pid"
        for path, content in {
            "nsys": (FIXTURES / "nsys.py").read_text(),
            "nvidia-smi": """#!/bin/sh
case "$1" in
--query-gpu=*)
  echo '0, GPU-12ab, NVIDIA L20, 00000000:01:00.0, 46068, fixture, 8.9'
  echo '1, GPU-22ab, NVIDIA H20, 00000000:02:00.0, 97000, fixture, 9.0' ;;
-q)
  file="$(dirname "$0")/foreign-pid"
  if [ -f "$file" ]; then foreign="<process_info><pid>$(cat "$file")</pid><type>C</type></process_info>"; else foreign=''; fi
  printf '%s\n' "<nvidia_smi_log><gpu><uuid>GPU-12ab</uuid><processes>$foreign</processes></gpu></nvidia_smi_log>" ;;
*) exit 2 ;;
esac
""",
        }.items():
            f = self.bin / path
            f.write_text(content)
            f.chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.cfg = {
            "source_repo": str(self.repo), "source_commit": self.base, "python": sys.executable,
            "model_path": str(model), "gpu_product": "L20", "gpus": [0], "port": port,
            "workloads": [{"id": "mixed", "requests": 6, "concurrency": 2, "input_len": 16, "output_len": 8}],
            "parity_prompts": ["say hello"], "parity_tokens": 4,
            "profile": {"requests": 4, "warm_requests": 2, "min_calls": 3},
            "policy": {"config_trials": 2, "max_trials": 5, "final_blocks": 1},
            "gpu_watch": {"poll_s": 0.1, "clean_polls": 2, "wait_timeout_s": 6},
            "timeouts": {"startup": 6, "bench": 6, "http": 4, "profile": 5},
            "output_dir": str(self.root / "runs"), "lock_dir": str(self.root / "gpu-locks"),
        }

    def invoke(self, *, model=False, resume_dir=None):
        cfg_file = self.root / "config.json"
        cfg_file.write_text(json.dumps(self.cfg))
        env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch("rsinfer_tune.runner.platform.system", return_value="Linux"), \
             mock.patch("rsinfer_tune.cli.os.getuid", return_value=501), \
             mock.patch("rsinfer_tune.cli.os.geteuid", return_value=501), \
             contextlib.redirect_stdout(io.StringIO()):
            execute(Namespace(mode="resume" if resume_dir else "run", config=cfg_file, run_dir=resume_dir,
                              allow_model_code=model))

    def run_path(self):
        run, = sorted((self.root / "runs").glob("run-*"))
        return run

    def output(self):
        run = self.run_path()
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse((run / "cleanup_errors.json").exists())
        self.assertEqual(list((run / "trees").iterdir()), [])
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", self.cfg["port"])), 0)
        return run, json.loads((run / "report.json").read_text())

    def run_campaign(self, *, model=False):
        self.invoke(model=model)
        return self.output()

    def wait_for(self, predicate, seconds=12):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                if predicate():
                    return
            except (FileNotFoundError, ValueError):
                pass
            time.sleep(0.03)
        raise AssertionError("expected run state was not reached")

    def async_helper(self, callback):
        failures = []
        def act():
            try:
                callback()
            except Exception as error:
                failures.append(error)
        thread = threading.Thread(target=act, daemon=True)
        thread.start()
        return thread, failures

    def action(self, marker, active):
        path = self.root / (marker + ".json")
        path.write_text(json.dumps({"kind": "patch", "hypothesis": "test guarded patch",
                                    "trace_marker": marker, "edits": [{
                                        "path": self.rel,
                                        "old": 'KERNEL = "_fwd_hot"\nSPEED = 0.0',
                                        "new": f'KERNEL = "_fwd_hot{"_" + marker if active else ""}"'
                                               f'\nSPEED = 0.2\n# {marker}',
                                    }]}))
        return str(path)

    def test_serving_to_kernel_with_rejection_and_promotion(self):
        self.cfg["sweeps"] = {"bad_tail": {"--chunked-prefill-size": 512},
                              "good": {"--max-running-requests": 16}}
        self.cfg["policy"]["adaptive_config"] = True
        passing_action = json.loads(Path(self.action("tune_active", True)).read_text())
        model_requests = []

        class LocalGateway(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                context = json.loads(body["messages"][-1]["content"])
                model_requests.append(context)
                answer = ({"order": [key for key in ("bad_tail", "good") if key in context["choices"]]}
                          if "choices" in context else passing_action)
                result = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

            def log_message(self, *_):
                pass

        gateway = ThreadingHTTPServer(("127.0.0.1", 0), LocalGateway)
        self.addCleanup(gateway.server_close)
        thread = threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(gateway.shutdown)
        self.cfg["llm"] = {"provider": "openai_compatible", "model": "fixture",
                           "base_url": f"http://127.0.0.1:{gateway.server_port}/v1", "key_env": "",
                           "allow_patches": True, "max_calls": 3}
        fake_ncu = self.bin / "ncu"
        fake_ncu.write_text('''#!/usr/bin/env python3
import sys
from pathlib import Path
p = Path(sys.argv[sys.argv.index('--log-file')+1])
p.write_text('Section Name,Metric Name,Metric Unit,Metric Value\\nSpeed Of Light,DRAM Throughput,%,64\\n')
''')
        fake_ncu.chmod(0o755)
        self.cfg["tasks"] = [{
            "id": "fake-hot", "files": [self.rel], "kernel_regex": "_fwd_hot",
            "shapes": {"short": 1, "long": 3}, "evaluator": ["{python}", str(FIXTURES / "evaluator.py")],
            "ncu_command": ["{python}", str(FIXTURES / "evaluator.py")],
            "manual_actions": [self.action("tune_unseen", False)],
        }]
        run, report = self.run_campaign(model=True)
        self.assertEqual(report["status"], "improved")
        self.assertEqual(report["model_calls"], 3)
        self.assertEqual(model_requests[1]["choices"], ["good"])
        self.assertEqual(model_requests[1]["recent"][0]["benchmark_feedback"][0]["signal"], "ttft_or_queue")
        self.assertTrue((run / "config_rounds" / "round-002.json").is_file())
        model_context = model_requests[-1]
        self.assertIn('SPEED = 0.0', model_context["source"][self.rel]["source"])
        self.assertIn("serving_engagement", str(model_context["recent"]))
        self.assertEqual(model_context["ncu_counters"][0]["metric"], "DRAM Throughput")
        trials = report["trials"]
        self.assertEqual(sum(t["status"] == "promoted" for t in trials), 2)
        self.assertTrue(any("p99_ttft_ms" in str(t.get("violations")) for t in trials), trials)
        failed_ab = next(t for t in trials if t["kind"] == "config" and t["status"] == "rejected")
        self.assertTrue((run / failed_ab["diagnosis"] / "critical_path.json").is_file())
        self.assertFalse("aba" in failed_ab)
        for item in trials:
            self.assertTrue((run / "profiles" / ("after-" + item["trial"]) / "operator_weights.json").is_file())
        self.assertTrue(any("engagement gate" in t.get("reason", "") for t in trials), trials)
        final = report["verified_comparison"]["workloads"]["mixed"]["output_throughput"]
        self.assertAlmostEqual(final["gain_pct"], 30)
        self.assertTrue((run / "final" / "engagement" / "mixed" / "trace.json").is_file())
        self.assertFalse(list((run / failed_ab["diagnosis"]).rglob("*.nsys-rep")))
        for item in trials:
            folder = run / "profiles" / ("after-" + item["trial"])
            self.assertEqual(bool(list(folder.rglob("*.nsys-rep"))), item["status"] == "promoted")
            self.assertFalse(list(folder.rglob("trace.sqlite")))
        self.assertEqual(git(run / "repo", "rev-parse", "refs/tune/winner").strip(), report["winner_commit"])
        self.assertEqual(git(run / "repo", "rev-parse", "refs/heads/tune/L20/base").strip(), self.base)
        self.assertEqual(len(list((run / "candidate_pool").glob("*.json"))), 2)
        card, = (self.root / "runs/knowledge/branches/L20").glob("*.json")
        self.assertTrue(json.loads(card.read_text())["verified"])
        # Rebuild the audited winner from the user's exact baseline, not commit metadata.
        replay = self.root / "replay"
        git(self.repo, "worktree", "add", "--quiet", "--detach", replay, self.base)
        try:
            git(replay, "apply", "--index", run / "delivery" / "winner.patch")
            delivery = json.loads((run / "delivery" / "winner.json").read_text())
            self.assertEqual(git(replay, "write-tree").strip(), delivery["tree"])
            subprocess.run(["bash", "-n", str(run / "delivery" / "launch.sh")], check=True)
        finally:
            git(self.repo, "worktree", "remove", "--force", replay)

    def test_final_cumulative_guard_rolls_back(self):
        self.cfg["profile"] = {"enabled": False}
        self.cfg["sweeps"] = {"good1": {"--chunked-prefill-size": 4096},
                              "good2": {"--cuda-graph-max-bs": 32}}
        run, report = self.run_campaign()
        self.assertEqual([r["status"] for r in report["trials"]], ["promoted", "promoted"])
        self.assertEqual(report["status"], "final_rejected")
        self.assertEqual(report["winner_commit"], self.base)
        self.assertFalse((run / "delivery" / "winner.patch").exists())
        self.assertIn("p99_ttft_ms", str(report["verified_comparison"]["violations"]))

    def test_gpu_contamination_retries_affected_case_after_clear(self):
        self.cfg["profile"] = {"enabled": False}
        self.cfg["workloads"].append({**self.cfg["workloads"][0], "id": "second"})
        self.cfg.pop("gpus")
        self.cfg["gpu_count"] = 1
        delay = Path(self.cfg["model_path"]) / "bench-delay"
        delay.write_text("0.8")
        def disturb():
            self.wait_for(lambda: bool(list((self.root / "runs").glob("run-*/baseline/second/client.json"))))
            with self.foreign.open("w") as f:
                f.write(str(os.getpid()))
            self.wait_for(lambda: bool(list((self.root / "runs").glob("run-*/baseline/second/evidence.json"))) and
                          any(json.loads(p.read_text())["state"] == "discarded" for p in
                              (self.root / "runs").glob("run-*/baseline/second/evidence.json")))
            self.wait_for(lambda: any(json.loads(p.read_text())["state"] == "waiting_gpu" for p in
                                     (self.root / "runs").glob("run-*/status.json")))
            self.foreign.unlink()
            delay.unlink()
        thread, failures = self.async_helper(disturb)
        run, report = self.run_campaign()
        thread.join(8)
        self.assertFalse(failures)
        self.assertEqual(report["baseline_artifact"], "baseline")
        self.assertTrue((run / "baseline/.checkpoints/mixed.json").is_file())
        self.assertFalse((run / "baseline/mixed-retry-0002").exists())
        self.assertEqual(json.loads((run / "baseline/second/evidence.json").read_text())["state"], "discarded")
        self.assertEqual(json.loads((run / "baseline/second-retry-0002/evidence.json").read_text())["state"], "clean")
        self.assertEqual(json.loads((run / "gpus.json").read_text())[0]["uuid"], "GPU-12ab")

    def test_pause_then_resume_keeps_completed_ab_and_intact_git(self):
        self.cfg["profile"] = {"enabled": False}
        self.cfg["workloads"].append({**self.cfg["workloads"][0], "id": "second"})
        self.cfg["sweeps"] = {"eligible": {"--max-running-requests": 16}}
        def stop_during_aba():
            self.wait_for(lambda: bool(list((self.root / "runs").glob(
                "run-*/trials/t001-config/serving/block-01/a1/second/client.json"))))
            request_stop(self.run_path())
        thread, failures = self.async_helper(stop_during_aba)
        with self.assertRaises(Paused):
            self.invoke()
        thread.join(8)
        self.assertFalse(failures)
        run = self.run_path()
        receipt_path = run / "trials/t001-config/serving/block-01/a1/.checkpoints/mixed.json"
        before = receipt_path.read_bytes()
        old_ab = (run / "trials/t001-config/ab/comparison.json").read_bytes()
        state = json.loads((run / "checkpoint.json").read_text())
        self.assertIn("ab", state["pending"]["steps"])
        self.assertEqual(state["records"], [])
        self.assertEqual(json.loads((run / "status.json").read_text())["state"], "paused")
        self.repo.rename(self.repo.with_name("moved-input"))
        self.source = self.repo.with_name("moved-input") / self.rel
        renamed = Path(self.cfg["model_path"]) / "config.json"
        old_config, st = renamed.read_bytes(), renamed.stat()
        renamed.write_text('{"changed": true}')
        with self.assertRaisesRegex(TuneError, "pinned experiment inputs changed"):
            self.invoke(resume_dir=run)
        renamed.write_bytes(old_config)
        os.utime(renamed, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.invoke(resume_dir=run)
        _, report = self.output()
        self.assertEqual(report["status"], "improved")
        self.assertEqual(len(report["trials"]), 1)
        self.assertEqual(report["trials"][0]["aba"], "trials/t001-config/serving")
        self.assertTrue((run / report["trials"][0]["aba"] / "block-01/a1/second-retry-0002").is_dir())
        self.assertEqual(receipt_path.read_bytes(), before)
        self.assertFalse((receipt_path.parent.parent / "mixed-retry-0002").exists())
        self.assertEqual((run / "trials/t001-config/ab/comparison.json").read_bytes(), old_ab)
        self.assertEqual(git(run / "repo", "rev-parse", "refs/heads/tune/L20/bases/t001-config").strip(), self.base)

    def test_runs_serving_and_mlperf_in_one_matrix(self):
        self.cfg["profile"] = {"enabled": False}
        argv = ["{python}", str(FIXTURES / "mlperf.py"), "--base-url", "{base_url}", "--out", "{out}"]
        self.cfg["workloads"].append({"id": "loadgen", "mlperf": {"argv": argv,
            "confirmation_argv": [*argv, "--duration", "3000"], "scenario": "Server", "inputs": [str(FIXTURES / "mlperf.py")]}})
        self.cfg["policy"].update(primary="loadgen", objective="mlperf_tokens_per_s")
        self.cfg["sweeps"] = {"queue": {"--max-running-requests": 16}}
        run, report = self.run_campaign()
        self.assertEqual(report["status"], "improved")
        metrics = report["verified_comparison"]["workloads"]
        self.assertEqual(set(metrics), {"mixed", "loadgen"})
        self.assertAlmostEqual(metrics["loadgen"]["mlperf_tokens_per_s"]["gain_pct"], 10)
        t = report["trials"][0]
        for where, value in ((t["aba"], 3000), ("final", 6000)):
            sample = json.loads((run / where / "block-01/a1/loadgen/sample.json").read_text())
            self.assertEqual(sample["settings"]["effective_min_duration_ms"], value)


if __name__ == "__main__":
    unittest.main()
