from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from rsinfer_tune.baseline_cache import prior_baseline_sources
from rsinfer_tune.cli import main
from rsinfer_tune.common import TuneError, write_json
from rsinfer_tune.config import Config
from rsinfer_tune.evaluators.rsinfer_http import streamed_completion, workload_digest
from rsinfer_tune.gpu import GPUUnavailable
from rsinfer_tune.measure import _counts
from rsinfer_tune.rsinfer_backend import EngineSession, RSInferRunner, live_skip
from rsinfer_tune.runner import Runner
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


class GPUSelection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="rsinfer-gpu-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.config = self.root / "campaign.json"
        data = json.loads((ROOT / "configs/rsinfer-qwen35-9b-l20.example.json").read_text())
        data.pop("scenario_matrix")
        data["policy"]["primary"] = "probe"
        data["profile"].update(workloads=["probe"], objective_routing=False)
        data.pop("benchmark_manifest", None)
        data["workloads"] = [{"id": "probe", "requests": 4, "concurrency": 1, "output_len": 4}]
        data.update(source_commit="a" * 40, output_dir="runs", gpus=[0], tasks=[], llm={"provider": "off"})
        write_json(self.config, data)

    def test_invalid_gpu_options_fail_before_starting_a_run(self):
        for options, message in (
            (["--gpu", "0", "--kernel-gpu", "0"], "duplicate GPU selectors"),
            (["--gpus", "1,2"], "needs exactly gpu_count=1"),
            (["--gpu", "2", "--gpu", "2"], "duplicate GPU selectors"),
            (["--gpu", ""], "expected an nvidia-smi GPU index or full UUID"),
        ):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["doctor", str(self.config), *options]), 1)
                self.assertIn(message, err.getvalue())
        self.assertFalse((self.root / "runs").exists())

    def test_team_isolation_and_alias(self):
        from rsinfer_tune.team import attach_kernel_runner
        from rsinfer_tune.workflow import Campaign
        data = json.loads(self.config.read_text())
        (self.root / "config.json").write_text("{}")
        data.update(model_path=str(self.root), python=sys.executable, profile={"enabled": False},
                    lock_dir=str(self.root / "locks"))
        cfg = Config.parse(data, base_dir=self.root)
        runner = RSInferRunner(cfg, ROOT, self.root)
        worker = attach_kernel_runner(runner, "1")
        c = Campaign.__new__(Campaign)
        c.runner = runner
        self.assertIs(c.kernel_worker, worker)
        self.assertGreater(worker.port, runner.port + cfg.port_search_span)
        def inventory(_argv, _cwd, _env, path, _timeout):
            path.write_text("0, GPU-21ab, NVIDIA L20, 00000000:19:00.0, 46000, 999, 8.9\n"
                            "1, GPU-22ab, NVIDIA L20, 00000000:01:00.0, 46000, 999, 8.9\n")
        with mock.patch("rsinfer_tune.runner.platform.system", return_value="Linux"), \
                mock.patch("rsinfer_tune.runner.shutil.which", return_value="fixture"), \
                mock.patch.object(runner, "_run", side_effect=inventory), \
                mock.patch("rsinfer_tune.runner.Monitor") as monitor, mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(TuneError, "same physical GPU"), runner.gpu_reservation(("0", "GPU-21ab")):
                self.fail("alias was admitted")
            with runner.gpu_reservation():
                self.assertEqual(runner.env["CUDA_VISIBLE_DEVICES"], "GPU-21ab")
                self.assertEqual(worker.env["CUDA_VISIBLE_DEVICES"], "GPU-22ab")
                self.assertEqual(monitor.call_count, 2)
                self.assertEqual(len(runner.gpus), 1)
                self.assertEqual(len(worker.gpus), 1)
                self.assertNotEqual(runner.root, worker.root)
                roles = json.loads((self.root / "gpu_roles.json").read_text())
            with runner.gpu_reservation((roles["serving"], roles["kernel"])):
                self.assertEqual(worker.gpus[0]["uuid"], roles["kernel"])

    def test_independent_review(self):
        from rsinfer_tune.team import review_patch
        planner = mock.Mock()
        planner.guide.return_value = {"routes": ["repair"], "reason": "bad out argument"}
        answer = review_patch(planner, {"source": {"a": "a", "b": "b"}}, {"edits": [{"path": "a"}]}, 3)
        self.assertEqual(answer["decision"], "repair")
        self.assertEqual(planner.guide.call_args.args[3]["source"], {"a": "a"})
        planner.guide.return_value["routes"] = []
        with self.assertRaises(TuneError):
            review_patch(planner, {"source": {}}, {"edits": []}, 3)

    def test_multiple_cli_selectors_preserve_order(self):
        data = json.loads(self.config.read_text())
        data.update(gpu_count=3, gpus=[0, 1, 2])
        write_json(self.config, data)
        options = ["--gpus", "4, 2", "--gpu", "GPU-21ab"]
        with mock.patch.object(RSInferRunner, "gpu_reservation", autospec=True,
                               side_effect=GPUUnavailable("fixture: skip GPU work")) as reserve, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["doctor", str(self.config), *options]), 1)
        runner, _ = reserve.call_args.args
        self.assertEqual(runner.cfg.gpus, ("4", "2", "GPU-21ab"))
        self.assertEqual(runner.cfg.gpu_count, 3)

    def test_selection_never_falls_back_outside_the_request_or_allocation(self):
        def inventory(_runner, _argv, _cwd, _env, path, _timeout):
            path.write_text("0, GPU-21ab, NVIDIA L20, 00000000:19:00.0, 46000, 999, 8.9\n"
                            "3, GPU-22ab, NVIDIA L20, 00000000:01:00.0, 46000, 999, 8.9\n"
                            "5, GPU-23ab, NVIDIA H20, 00000000:02:00.0, 97000, 999, 9.0\n")

        (self.root / "config.json").write_text("{}")
        data = json.loads(self.config.read_text())
        data.update(model_path=str(self.root), python=sys.executable, profile={"enabled": False})
        with mock.patch("rsinfer_tune.runner.platform.system", return_value="Linux"), \
                mock.patch("rsinfer_tune.runner.shutil.which", return_value="fixture"), \
                mock.patch.object(Runner, "_run", autospec=True, side_effect=inventory), \
                mock.patch.dict(os.environ, {}, clear=True):
            for selectors, mask, message in (
                (["99"], "GPU-21ab", "not found in nvidia-smi inventory"),
                (["3"], "GPU-21AB", "outside CUDA_VISIBLE_DEVICES"),
                (["5"], "GPU-23ab", "expected L20"),
                (["0", "GPU-21AB"], "GPU-21ab", "same physical GPU"),
            ):
                with self.subTest(selectors=selectors), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask}):
                    cfg = Config.parse({**data, "gpus": selectors, "gpu_count": len(selectors)}, base_dir=self.root)
                    with self.assertRaisesRegex(TuneError, message), Runner(cfg, ROOT, self.root).gpu_reservation():
                        self.fail("unavailable GPU selection was admitted")
        self.assertFalse((self.root / "gpus.json").exists())

    def test_resume_recovers_cli_selection_before_reservation_then_pins_uuid(self):
        original = self.config.read_bytes()
        attempts = []

        def unavailable(runner, pinned):
            attempts.append((runner.cfg.gpus, pinned))
            raise GPUUnavailable("fixture: cannot acquire GPU lease")

        with mock.patch.object(RSInferRunner, "gpu_reservation", autospec=True, side_effect=unavailable), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["run", str(self.config), "--gpu", "7"]), 1)
            run, = (self.root / "runs").glob("run-*")
            self.assertFalse((run / "gpus.json").exists())
            self.assertEqual(main(["resume", str(run)]), 1)
            write_json(run / "gpus.json", [{"uuid": "GPU-21ab"}])
            self.assertEqual(main(["resume", str(run)]), 1)

        self.assertEqual(attempts, [(("7",), ()), (("7",), ()), (("7",), ("GPU-21ab",))])
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(json.loads((run / "input_config.json").read_text())["gpus"], ["7"])


class RootModelCode(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="rsinfer-root-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.config = self.root / "campaign.json"
        self.data = json.loads((ROOT / "configs/rsinfer-qwen35-9b-l20.example.json").read_text())
        self.data.pop("scenario_matrix")
        self.data["policy"]["primary"] = "probe"
        self.data["profile"].update(workloads=["probe"], objective_routing=False)
        self.data.pop("benchmark_manifest", None)
        self.data["policy"].pop("optimization_goal", None)
        self.data["workloads"] = [{"id": "probe", "requests": 4, "concurrency": 1, "output_len": 4}]
        self.data.update(source_commit="a" * 40, output_dir="runs", llm={
            "provider": "openai_compatible", "model": "fixture", "base_url": "https://model.example.invalid/v1",
            "key_env": "", "required": True, "allow_patches": True,
        })
        write_json(self.config, self.data)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch("rsinfer_tune.cli.os.getuid", return_value=501))
        stack.enter_context(mock.patch("rsinfer_tune.cli.os.geteuid", return_value=0))
        self.probe = stack.enter_context(mock.patch("rsinfer_tune.cli.Planner.probe", return_value={"ready": True}))
        self.reserve = stack.enter_context(mock.patch.object(
            RSInferRunner, "gpu_reservation", side_effect=GPUUnavailable("fixture: stop before GPU work")))

    def invoke(self, mode, path, *options):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([mode, str(path), *options]), 1)
        return err.getvalue()

    def test_effective_root_requires_extra_authorization_before_model_or_gpu(self):
        err = self.invoke("run", self.config, "--gpu", "2", "--allow-model-code")
        self.assertIn("model-generated GPU code is blocked as root", err)
        self.assertIn("--allow-root-model-code", err)
        self.probe.assert_not_called()
        self.reserve.assert_not_called()

    def test_root_flag_does_not_bypass_other_model_code_requirements(self):
        no_profile = {**self.data, "profile": {**self.data["profile"], "enabled": False},
                      "tasks": [{**task, "manual_actions": []} for task in self.data["tasks"]]}
        for data, options in ((self.data, ()), ({**self.data, "tasks": []}, ("--allow-model-code",)),
                              (no_profile, ("--allow-model-code",))):
            with self.subTest(options=options, tasks=len(data["tasks"]), profile=data["profile"]["enabled"]):
                write_json(self.config, data)
                err = self.invoke("run", self.config, "--allow-root-model-code", *options)
                self.assertIn("model source edits need --allow-model-code, tasks or an RSInfer optimization goal", err)
        self.probe.assert_not_called()
        self.reserve.assert_not_called()

    def test_root_opt_in_is_logged_and_required_again_on_resume(self):
        opts = ("--allow-model-code", "--allow-root-model-code")
        self.assertIn("fixture: stop before GPU work", self.invoke("run", self.config, "--gpu", "2", *opts))
        run, = (self.root / "runs").glob("run-*")
        self.assertIn("blocked as root", self.invoke("resume", run, "--allow-model-code"))
        self.assertIn("fixture: stop before GPU work", self.invoke("resume", run, *opts))
        self.assertEqual(self.probe.call_count, 2)
        self.assertEqual(self.reserve.call_count, 2)
        events = [json.loads(row) for row in (run / "events.jsonl").read_text().splitlines()]
        warnings = [event for event in events if event["phase"] == "root-model-code-authorized"]
        self.assertEqual(len(warnings), 2)
        self.assertTrue(all("does not sandbox" in event["message"] for event in warnings))

    def test_doctor_and_rank_only_can_still_start_as_root(self):
        self.assertIn("fixture: stop before GPU work", self.invoke("doctor", self.config, "--smoke"))
        write_json(self.config, {**self.data, "llm": {**self.data["llm"], "allow_patches": False}})
        self.assertIn("fixture: stop before GPU work", self.invoke("run", self.config))
        self.assertEqual(self.reserve.call_count, 2)


class RSInferReadiness(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="rsinfer-readiness-")
        self.addCleanup(temp.cleanup)
        out = Path(temp.name)
        self.session = EngineSession(out / "rsinfer-run", out, {}, profile_session="fixture")
        self.log = out / "nsys-launch.log"
        self.log.write_text("fixture launcher detail\n")
        self.runner = mock.Mock()
        self.runner.cfg.timeouts = {"startup": 1}
        self.runner._api.return_value = b'{"status":"ok"}'
        self.identity = "0123456789abcdef"

    def receipt(self):
        write_json(self.session.run_dir / "control/control.json", {"control": "tcp://127.0.0.1:22998",
            "result": {"status": "committed", "new_identity": self.identity}})

    def ready(self, status):
        launcher = mock.Mock()
        launcher.poll.return_value = status
        return RSInferRunner._ready(self.runner, self.session, launcher, self.log)

    def test_profiling_can_start_with_a_live_or_successfully_detached_launcher(self):
        self.receipt()
        for status in (None, 0):
            with self.subTest(status=status):
                self.assertEqual(self.ready(status), self.identity)
        self.assertEqual(self.runner._api.call_args_list, [mock.call("/health", timeout=2)] * 2)

    def test_failed_profiler_or_exited_foreground_server_is_rejected(self):
        self.receipt()
        with self.assertRaisesRegex(TuneError, r"nsys launch exited 7 .*nsys-launch\.log\nfixture launcher detail"):
            self.ready(7)
        self.session.profile_session = ""
        with self.assertRaisesRegex(TuneError, "RSInfer launcher exited 0"):
            self.ready(0)
        self.runner._api.assert_not_called()

    def test_successful_detach_still_needs_readiness_before_startup_deadline(self):
        self.runner.cfg.timeouts["startup"] = 0
        with self.assertRaisesRegex(TuneError, r"RSInfer startup timed out .*nsys-launch\.log"):
            self.ready(0)
        self.runner._api.assert_not_called()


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
--query-gpu=*)
  echo '3, GPU-21ab, NVIDIA L20, 00000000:19:00.0, 46000, 999, 8.9'
  echo '7, GPU-22ab, NVIDIA L20, 00000000:01:00.0, 46000, 999, 8.9' ;;
-q) printf '<nvidia_smi_log><gpu><uuid>%s</uuid><processes/></gpu></nvidia_smi_log>\\n' "$4" ;;
*) exit 1 ;;
esac
''')
        profiler = tool_bin / "nsys"
        shutil.copyfile(FIXTURES / "rsinfer_nsys.py", profiler)
        for tool in (old_smi, profiler):
            tool.chmod(0o755)
        occupied = socket.socket()
        self.addCleanup(occupied.close)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        config = root / "config.json"
        search, confirmation = root / "search.json", root / "confirmation.json"
        for label, path in (("search", search), ("confirmation", confirmation)):
            path.write_text(json.dumps([f"{label} sample {i}" for i in range(8)]))
        config.write_text(json.dumps({
            "engine": "rsinfer", "source_repo": str(repo), "source_commit": sha, "gpu_product": "L20",
            "gpu_count": 1, "gpus": [7], "python": sys.executable, "model_path": str(model), "port": port,
            "flags": {"sched.overlap": False}, "sweeps": {"enable_overlap": {"sched.overlap": True}},
            # Synthetic sub-millisecond TTFT is dominated by HTTP scheduling noise.
            "policy": {"max_trials": 1, "final_blocks": 2, "min_gain_pct": 10, "max_noise_pct": 60,
                       "max_regression_pct": {"mean_ttft_ms": 100, "p99_ttft_ms": 100}},
            "profile": {"enabled": True, "requests": 3, "warm_requests": 2},
            "parity_tokens": 4, "parity_prompts": ["stable prompt"],
            "workloads": [{"id":"probe","requests": 4,"concurrency": 1,"output_len": 4,"input_len": 3,"warmup": 1,
                           "prompts_path": str(search), "exact_input_len": True}],
            "double_check_workloads": [{"id":"check-probe","requests": 5,"concurrency": 1,"output_len": 4,"input_len": 3,
                                        "warmup": 1, "prompts_path": str(confirmation), "exact_input_len": True}],
            "double_check_primary": "check-probe",
            "gpu_watch": {"poll_s":0.1,"clean_polls":1,"wait_timeout_s":4},
            "timeouts": {"startup":6,"shutdown":7,"http":4,"doctor":6,"bench":6,"profile":5,"mutation":8},
            "output_dir":str(root/"runs"),"lock_dir":str(root/"locks"),
        }))
        killed = []
        bench = RSInferRunner.bench

        def bench_with_interruption(runner, workload, out, **kwargs):
            if "ab" in out.parts and out.parent.name == "b1" and not killed:
                launcher = runner.session.launcher
                os.kill(launcher.pid, signal.SIGKILL)
                launcher.wait(timeout=5)
                killed.append(launcher.pid)
            return bench(runner, workload, out, **kwargs)

        env = dict(os.environ, PATH=str(tool_bin) + os.pathsep + os.environ["PATH"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("rsinfer_tune.runner.platform.system", return_value="Linux"), \
                mock.patch.object(RSInferRunner, "import_probe", 'print("{\\"stub\\":true}")'), \
                mock.patch.object(RSInferRunner, "cuda_ordinal_probe",
                                  'import os, sys; assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and sys.argv[1] == "GPU-21ab"'), \
                mock.patch.object(RSInferRunner, "bench", bench_with_interruption), \
                mock.patch.object(RSInferRunner, "_is_owned_worker", return_value=True), \
                mock.patch("rsinfer_tune.rsinfer_backend.UNIT_PROBE", 'print("fixture no tasks")'), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(main(["doctor", str(config), "--smoke", "--gpu", "3"]), 0, log.getvalue())
            self.assertEqual(main(["run", str(config), "--gpus", "GPU-21AB"]), 0, log.getvalue())
        doctor, = (root / "runs").glob("doctor-*")
        self.assertEqual(json.loads((doctor / "smoke.json").read_text())["completed_requests"], 2)
        self.assertFalse((doctor / "candidate_pool").exists())
        directory, = (root / "runs").glob("run-*")
        for out, selection in ((doctor, "3"), (directory, "GPU-21AB")):
            self.assertEqual(json.loads((out / "input_config.json").read_text())["gpus"], [selection])
            selected, = json.loads((out / "gpus.json").read_text())
            self.assertEqual((selected["index"], selected["uuid"]), ("3", "GPU-21ab"))
        self.assertEqual(json.loads(config.read_text())["gpus"], [7])
        report = json.loads((directory/"report.json").read_text())
        self.assertEqual(report["status"], "improved", report)
        self.assertEqual(report["engine"], "rsinfer")
        self.assertNotIn("holdout_workloads", report)
        self.assertEqual(report["double_check_workloads"], ["check-probe"])
        self.assertEqual(set(report["verified_comparison"]["workloads"]), {"check-probe"})
        self.assertEqual(report["verified_comparison"]["protocol"], "AB")
        self.assertFalse(list((directory / "final").glob("block-*/a2")))
        self.assertFalse((directory / "final/block-01").exists())
        self.assertTrue((directory / "final/block-02/b1/check-probe/sample.json").is_file())
        candidate, = report["trials"]
        self.assertEqual(report["verified_comparison"]["reused_double_check"],
                         {"artifact": candidate["aba"], "blocks": 1})
        self.assertFalse((directory / candidate["ab"] / "block-01/b1/check-probe").exists())
        self.assertFalse((directory / candidate["double_check"] / "block-01/a2").exists())
        self.assertFalse((directory / candidate["aba"] / "block-01/b1/probe").exists())
        cfg = Config.parse(json.loads((directory / "input_config.json").read_text()), base_dir=root)
        signature = json.loads((directory / "checkpoint.json").read_text())["signature"]
        next_run = directory.parent / "run-next"
        matches = prior_baseline_sources(cfg, signature, next_run, {"probe"})
        self.assertEqual(matches["probe"], [directory / "baseline"])
        other_gpu = {**signature, "gpus": [{**signature["gpus"][0], "uuid": "GPU-different"}]}
        self.assertEqual(prior_baseline_sources(cfg, other_gpu, next_run, {"probe"})["probe"], [])
        changed_settings = replace(cfg, rsinfer=replace(cfg.rsinfer, max_rows=cfg.rsinfer.max_rows + 1))
        self.assertEqual(prior_baseline_sources(changed_settings, signature, next_run, {"probe"})["probe"], [])
        changed_requests = replace(cfg, workloads=(replace(cfg.workloads[0], requests=6),))
        self.assertEqual(prior_baseline_sources(changed_requests, signature, next_run, {"probe"})["probe"], [])
        check_sample = json.loads((directory / candidate["aba"] / "block-01/b1/check-probe/sample.json").read_text())
        self.assertEqual(check_sample["completed"], 5)
        card_path = root / "runs/knowledge/branches/L20" / (directory.name + ".json")
        self.assertEqual(json.loads(card_path.read_text())["gain_workload"], "check-probe")
        self.assertEqual(candidate["live_probe"]["status"], "verified")
        self.assertTrue(candidate["live_probe"]["same_processes"])
        self.assertEqual(candidate["live_probe"]["reloads"], [])
        self.assertIn("t001-config", (directory / "experience.md").read_text())
        self.assertEqual(candidate["live_probe"]["base_identity"], candidate["live_probe"]["restored_identity"])
        self.assertNotEqual(candidate["live_probe"]["candidate_identity"], candidate["live_probe"]["base_identity"])
        block = directory / "trials/t001-config/ab/block-01"
        self.assertEqual(len(killed), 1)
        reused = json.loads((block / "a1/.checkpoints/probe.json").read_text())
        self.assertEqual(reused["reused_from"], "baseline/.checkpoints/probe.json")
        self.assertFalse((block / "a1/probe").exists())
        double_control = directory / candidate["double_check"] / "block-01/a1"
        self.assertTrue((double_control / "check-probe/sample.json").is_file())
        self.assertFalse((block / "a1/probe-retry-0002").exists())
        self.assertEqual(json.loads((block / "b1/probe/evidence.json").read_text())["state"], "interrupted")
        leg = json.loads((block / "b1/probe-retry-0002/sample.json").read_text())
        self.assertEqual(leg["backend"], "rsinfer")
        self.assertIn("engine_identity", leg)
        self.assertEqual(leg["total_input_tokens"], 12)
        self.assertRegex(leg["workload_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual((block / "b1/probe-retry-0002/rsinfer-run/stop-timeout.txt").read_text(), "7")
        for stage in ("baseline", "after-t001-config"):
            trace_dir = directory / "profiles" / stage / "probe"
            self.assertTrue((trace_dir / "trace.json").is_file())
            self.assertFalse((trace_dir / "trace.sqlite").exists())
            self.assertEqual(bool(list(trace_dir.glob("capture*.nsys-rep"))), stage == "after-t001-config")
            self.assertTrue((trace_dir / "rsinfer-run/stopped").is_file())
        subprocess.run(["bash", "-n", directory / "delivery/launch.sh"], check=True)
        self.assertEqual(git(repo,"rev-parse","HEAD").strip(), sha)
        self.assertTrue(list((directory/"repo").glob(".git")))
        self.assertFalse(list((directory/"trees").glob("*")))
        endpoint = json.loads((directory / "baseline/probe/endpoint.json").read_text())
        self.assertLess(port, endpoint["port"])
        self.assertLessEqual(endpoint["port"], port + 20)
        self.assertEqual(occupied.getsockname()[1], port)
        occupied.close()
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(("127.0.0.1",port)),0)


if __name__ == "__main__":
    unittest.main()
