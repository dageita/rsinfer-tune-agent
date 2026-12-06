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
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from rsinfer_tune.cli import execute
from rsinfer_tune.common import TuneError
from rsinfer_tune.config import Config
from rsinfer_tune.evaluators.rsinfer_http import streamed_completion, workload_digest
from rsinfer_tune.measure import _counts
from rsinfer_tune.rsinfer_backend import RSInferRunner, live_skip
from rsinfer_tune.source import git
from rsinfer_tune import vendor

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


class RSInferContracts(unittest.TestCase):
    def test_configs_and_pin(self):
        if not (ROOT / ".git").exists():
            self.skipTest("source-only distribution")
        for name in ("rsinfer-l20", "rsinfer-h20", "rsinfer-mlperf-h20"):
            cfg = Config.load(ROOT / "configs" / (name + ".example.json"))
            self.assertEqual(cfg.engine, "rsinfer")
            self.assertEqual(cfg.source_commit, vendor.pinned(ROOT))
            self.assertEqual(cfg.tasks[0].unit, "kernels.triton")

    def test_cold_only_live_plan(self):
        plan = {"restart_engine": False, "procs": [{"restart": None}], "control": None,
                "spawn": [], "stop": [], "topology": None}
        self.assertIsNone(live_skip(plan))
        self.assertIn("cold", live_skip({**plan, "restart_engine": True}))
        self.assertIn("process restart", live_skip({**plan, "procs": [{"restart": {}}]}))
        self.assertIn("state/artifact", live_skip({**plan, "procs": [{"actions": [{"action":"refit"}]}]}))
        root_bump = {"reload": {"changed_modules": ["kernels.triton.ops"], "units_to_reload": []}}
        self.assertIsNone(live_skip({**plan, "control": root_bump}))
        self.assertIn("control-plane Unit", live_skip({**plan, "control": {"reload": {"units_to_reload": ["ctrl"]}}}))

    def test_stream_rejects_cross_identity_completion(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.headers = {"x-engine-identity": "expected"}
        response.__iter__.return_value = iter([
            b'data: {"choices":[{"finish_reason":null}]}\n',
            b'data: {"choices":[{"finish_reason":"length"}],"engine_finish_reason":"length",'
            b'"engine_identities":["expected","mutated"],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n',
            b'data: [DONE]\n',
        ])
        with mock.patch("rsinfer_tune.evaluators.rsinfer_http.build_opener") as opener:
            opener.return_value.open.return_value = response
            with self.assertRaisesRegex(RuntimeError, "engine identities"):
                streamed_completion("http://127.0.0.1:30000", "model", "expected", "p", 2, 10)

    def test_workload_fingerprint_rejects_same_total_different_requests(self):
        first = [{"input": 3, "output": 2}, {"input": 5, "output": 2}]
        second = list(reversed(first))
        counts = {"backend": "rsinfer", "completed": 2, "total_input_tokens": 8, "total_output_tokens": 4}
        a = dict(counts, workload_sha256=workload_digest(["one", "two"], first))
        b = dict(counts, workload_sha256=workload_digest(["one", "two"], second))
        _counts([a, a])
        with self.assertRaisesRegex(TuneError, "exact prompts or per-request"):
            _counts([a, b])

    def test_submodule_sync_keeps_committed_pin_until_reviewed(self):
        with tempfile.TemporaryDirectory(prefix="rsi-pin-") as tmp:
            root = Path(tmp).resolve()
            upstream, project = root / "remote", root / "project"
            for repo in (upstream, project):
                repo.mkdir()
                git(repo, "init", "--quiet", "--initial-branch=master")
            def commit(repo, name):
                git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", name)
                return git(repo, "rev-parse", "HEAD").strip()
            for relative in ("deploy/rsinfer.py", "engine/framework.toml", "engine/core/control/client.py"):
                f = upstream / relative
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("# contract\n")
            git(upstream, "add", ".")
            old = commit(upstream, "base")
            git(project, "-c", "protocol.file.allow=always", "submodule", "add", "--name", "rsinfer",
                str(upstream), vendor.PATH)
            commit(project, "pin")
            (upstream / "deploy/rsinfer.py").write_text("# new\n")
            git(upstream, "add", ".")
            new = commit(upstream, "upstream change")
            self.assertEqual(vendor.pinned(project), old)
            with mock.patch.object(vendor, "REMOTE", str(upstream)):
                dirty = project / vendor.PATH / "local.txt"
                dirty.write_text("untracked user data")
                with self.assertRaisesRegex(TuneError, "dirty"):
                    vendor.update(project, "master", apply=True)
                dirty.unlink()
                review = vendor.update(project, "master")
                self.assertEqual((review["upstream"], review["staged"], review["checked_out"]), (new, old, old))
                staged = vendor.update(project, "master", apply=True)
                self.assertEqual((staged["committed"], staged["staged"], staged["checked_out"]), (old, new, new))
                self.assertEqual(vendor.pinned(project), old)
            commit(project, "reviewed submodule change")
            self.assertEqual(vendor.pinned(project), new)


class RSInferCampaign(unittest.TestCase):
    def test_cold_aba_and_native_control_probe(self):
        tmp = tempfile.TemporaryDirectory(prefix="rsinfer-e2e-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        repo, model, tool_bin = root / "source", root / "model", root / "bin"
        for path in (repo / "engine" / "core", repo / "deploy", model, tool_bin):
            path.mkdir(parents=True)
        shutil.copyfile(FIXTURES / "rsinfer_deploy.py", repo / "deploy/rsinfer.py")
        (repo / "engine/core/__init__.py").write_text("# tracked")
        (model / "config.json").write_text('{"model_type":"qwen3_5"}')
        (model / "tokenizer.json").write_text('{}')
        (model / "fake.safetensors").write_bytes(b"mock not a checkpoint")
        git(repo, "init", "-q")
        git(repo, "add", "--all")
        git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", "baseline")
        sha = git(repo, "rev-parse", "HEAD").strip()
        old_smi = tool_bin / "nvidia-smi"
        old_smi.write_text('''#!/bin/sh
case "$1" in
--query-gpu=*) echo '7, GPU-21ab, NVIDIA L20, 00000000:19:00.0, 46000, 999, 8.9' ;;
-q) echo '<nvidia_smi_log><gpu><uuid>GPU-21ab</uuid><processes/></gpu></nvidia_smi_log>' ;;
*) exit 1 ;;
esac
''')
        profiler = tool_bin / "nsys"
        shutil.copyfile(FIXTURES / "rsinfer_nsys.py", profiler)
        for tool in (old_smi, profiler):
            tool.chmod(0o755)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config = root / "config.json"
        search, holdout = root / "search.json", root / "holdout.json"
        for label, path in (("search", search), ("holdout", holdout)):
            path.write_text(json.dumps([f"{label} sample {i}" for i in range(8)]))
        config.write_text(json.dumps({
            "engine": "rsinfer", "source_repo": str(repo), "source_commit": sha, "gpu_product": "L20",
            "gpu_count": 1, "gpus": [7], "python": sys.executable, "model_path": str(model), "port": port,
            "flags": {"sched.overlap": False}, "sweeps": {"enable_overlap": {"sched.overlap": True}},
            "policy": {"max_trials": 1, "final_blocks": 1, "min_gain_pct": 10, "max_noise_pct": 60},
            "profile": {"enabled": True, "requests": 3, "warm_requests": 2},
            "parity_tokens": 4, "parity_prompts": ["stable prompt"],
            "workloads": [{"id":"probe","requests": 4,"concurrency": 1,"output_len": 4,"input_len": 3,"warmup": 1,
                           "prompts_path": str(search), "exact_input_len": True}],
            "final_workloads": [{"id":"holdout","requests": 4,"concurrency": 1,"output_len": 4,"input_len": 3,
                                 "warmup": 1, "prompts_path": str(holdout), "exact_input_len": True}],
            "gpu_watch": {"poll_s":0.1,"clean_polls":1,"wait_timeout_s":4},
            "timeouts": {"startup":6,"shutdown":7,"http":4,"doctor":6,"bench":6,"profile":5,"mutation":8},
            "output_dir":str(root/"runs"),"lock_dir":str(root/"locks"),
        }))
        env = dict(os.environ, PATH=str(tool_bin) + os.pathsep + os.environ["PATH"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("rsinfer_tune.runner.platform.system", return_value="Linux"), \
                mock.patch.object(RSInferRunner, "import_probe", 'print("{\\"stub\\":true}")'), \
                mock.patch.object(RSInferRunner, "cuda_ordinal_probe", 'import os; assert os.environ["CUDA_VISIBLE_DEVICES"]=="0"'), \
                mock.patch.object(RSInferRunner, "_is_owned_worker", return_value=True), \
                mock.patch("rsinfer_tune.rsinfer_backend.UNIT_PROBE", 'print("fixture no tasks")'), \
                contextlib.redirect_stdout(io.StringIO()):
            execute(Namespace(mode="doctor", config=config, allow_model_code=False, smoke=True))
            execute(Namespace(mode="run", config=config, allow_model_code=False))
        doctor, = (root / "runs").glob("doctor-*")
        self.assertEqual(json.loads((doctor / "smoke.json").read_text())["completed_requests"], 2)
        self.assertFalse((doctor / "candidate_pool").exists())
        directory, = (root / "runs").glob("run-*")
        report = json.loads((directory/"report.json").read_text())
        self.assertEqual(report["status"], "improved", report)
        self.assertEqual(report["engine"], "rsinfer")
        self.assertEqual(report["holdout_workloads"], ["holdout"])
        self.assertTrue((directory / "final/block-01/b1/holdout/sample.json").is_file())
        self.assertFalse((directory / "trials/t001-config/ab/block-01/b1/holdout").exists())
        self.assertFalse((directory / "profiles/baseline/holdout").exists())
        candidate, = report["trials"]
        self.assertEqual(candidate["live_probe"]["status"], "verified")
        self.assertEqual(candidate["live_probe"]["base_identity"], candidate["live_probe"]["restored_identity"])
        self.assertNotEqual(candidate["live_probe"]["candidate_identity"], candidate["live_probe"]["base_identity"])
        leg = json.loads((directory/"trials/t001-config/ab/block-01/b1/probe/sample.json").read_text())
        self.assertEqual(leg["backend"], "rsinfer")
        self.assertIn("engine_identity", leg)
        self.assertEqual(leg["total_input_tokens"], 12)
        self.assertRegex(leg["workload_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual((directory/"trials/t001-config/ab/block-01/b1/probe/rsinfer-run/stop-timeout.txt").read_text(), "7")
        self.assertTrue((directory/"profiles/baseline/probe/trace.sqlite").is_file())
        self.assertTrue((directory/"profiles/after-t001-config/probe/trace.sqlite").is_file())
        subprocess.run(["bash", "-n", directory / "delivery/launch.sh"], check=True)
        self.assertEqual(git(repo,"rev-parse","HEAD").strip(), sha)
        self.assertTrue(list((directory/"repo").glob(".git")))
        self.assertFalse(list((directory/"trees").glob("*")))
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(("127.0.0.1",port)),0)


if __name__ == "__main__":
    unittest.main()
