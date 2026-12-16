import json
import os
import time
import socket
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rsinfer_tune.common import TuneError, write_json
from rsinfer_tune.control import lease
from rsinfer_tune.profile_storage import prune_profiles
from rsinfer_tune.config import GPUWatch
from rsinfer_tune.gpu import Contaminated, Monitor
from rsinfer_tune.runner import PortRangeExhausted, Runner, ServingInterrupted


class ServingRecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "workload"
        self.runner = Runner.__new__(Runner)
        self.runner.ticket = None
        self.runner.control = mock.Mock(session="fixture")

    def configure_port(self, port, span):
        self.runner.cfg = SimpleNamespace(port=port, port_search_span=span)
        self.runner.port = port

    def test_busy_loopback_port_uses_next_available_port(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            self.configure_port(port, 20)

            @contextmanager
            def launch(*args, **kwargs):
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", self.runner.port))
                    listener.listen()
                    yield listener.getsockname()[1]

            self.runner._server_attempt = launch
            with self.runner.server(None, {}, self.out) as selected:
                self.assertLess(port, selected)
                self.assertLessEqual(selected, port + 20)
                self.assertEqual(self.runner.base_url, f"http://127.0.0.1:{selected}")
            self.assertEqual(json.loads((self.out / "endpoint.json").read_text())["port"], selected)
            self.assertEqual(self.runner.port, selected)
            self.assertNotEqual(occupied.fileno(), -1)

            with mock.patch.object(self.runner, "_available", wraps=self.runner._available) as probe:
                with self.runner.server(None, {}, self.out / "next-leg") as next_port:
                    self.assertEqual(next_port, selected)
                probe.assert_called_once_with(selected)

            self.configure_port(port, 0)
            with self.assertRaisesRegex(PortRangeExhausted, str(port)):
                with self.runner.server(None, {}, self.out / "exhausted"):
                    self.fail("Should not call the benchmark on the occupied port")

    def test_replacement_port_collision_advances_without_revisiting_earlier_ports(self):
        from rsinfer_tune.runner import _PortInUse

        self.configure_port(30000, 2)
        collision = _PortInUse("occupied")
        self.runner._available = mock.Mock(side_effect=[collision, None, collision, None, None])

        @contextmanager
        def launch(*args, **kwargs):
            yield self.runner.port

        self.runner._server_attempt = launch
        for i, port in enumerate((30001, 30002, 30002)):
            with self.runner.server(None, {}, self.out / str(i)) as selected:
                self.assertEqual(selected, port)
        self.assertEqual([call.args[0] for call in self.runner._available.call_args_list],
                         [30000, 30001, 30001, 30002, 30002])
        events = [call.args[0] for call in self.runner.control.event.call_args_list]
        self.assertEqual(events.count("port-fallback"), 2)

    def test_startup_bind_race_retries_with_a_fresh_attempt(self):
        self.configure_port(30000, 1)
        self.runner._available = mock.Mock()
        attempts = []

        @contextmanager
        def launch(rev, flags, out, **kwargs):
            attempts.append((self.runner.port, out))
            if len(attempts) == 1:
                raise TuneError("bind: [Errno 98] Address already in use")
            yield "ready"

        self.runner._server_attempt = launch
        with self.runner.server(None, {}, self.out) as result:
            self.assertEqual(result, "ready")
        self.assertEqual(attempts, [(30000, self.out), (30001, self.out / "port-30001")])

    def test_unrelated_startup_failure_is_not_retried(self):
        self.configure_port(30000, 1)
        self.runner._available = mock.Mock()
        self.runner._server_attempt = mock.Mock(side_effect=TuneError("checkpoint invalid"))
        with self.assertRaisesRegex(TuneError, "checkpoint invalid"):
            with self.runner.server(None, {}, self.out):
                self.fail("Should not call the benchmark after a failed launch")
        self.runner._server_attempt.assert_called_once()

    def test_gpu_busy_waits_and_discards_entire_contaminated_group(self):
        watch = GPUWatch.parse({"poll_s": 1, "clean_polls": 2, "wait_timeout_s": 0.1,
                                "max_retries": 1})
        self.runner.cfg = SimpleNamespace(gpu_watch=watch)
        clock = 10.0
        busy_polls = 3

        def read():
            nonlocal busy_polls
            foreign = busy_polls > 0
            busy_polls -= 1
            return {"gpu": {"processes": [{"pid": 90, "type": "C"}] if foreign else []}}

        monitor = Monitor(watch, read, self.out.parent / "gpu_status.json", self.runner.control)
        monitor.owners.owns = mock.Mock(return_value=False)
        self.runner.monitor = monitor

        def wait(_):
            nonlocal clock
            clock += 1
            monitor.poll()

        self.runner.control.wait.side_effect = wait
        attempts = []

        def benchmark(out):
            nonlocal busy_polls
            attempts.append(out)
            if len(attempts) <= 2:
                # Interrupt after part of a pair, then let the other process
                # finish before the next group starts.
                (out / "a1-sample").write_text("partial")
                busy_polls = 3
                monitor.poll()
                self.runner.check()
                self.fail("GPU contamination should interrupt this group")
            self.assertFalse((out / "a1-sample").exists())
            return "complete"

        with mock.patch("rsinfer_tune.gpu.time.monotonic", side_effect=lambda: clock):
            monitor.poll()
            value, final = self.runner.guarded("pair", self.out, benchmark)
        self.assertEqual(value, "complete")
        self.assertEqual(final.name, "workload-retry-0003")
        self.assertEqual([json.loads((d / "evidence.json").read_text())["state"]
                          for d in attempts], ["discarded", "discarded", "clean"])
        phases = [call.args[0] for call in self.runner.control.event.call_args_list]
        self.assertIn("waiting-gpu", phases)
        self.assertIn("gpu-ready", phases)

    def test_hidden_gpu_process_is_detected_by_unattributed_memory(self):
        watch = GPUWatch.parse({})
        stats = {"used_memory": "39395 MiB", "processes": []}
        monitor = Monitor(watch, lambda: {"GPU-test": stats}, self.out.parent / "gpu.json",
                          self.runner.control)
        monitor.poll()
        self.assertEqual(monitor.state, "busy")
        self.assertEqual(monitor.unattributed, {"GPU-test": 39395})
        stats["processes"] = [{"pid": 123, "used_memory": "39300 MiB"}]
        monitor.owners.owns = mock.Mock(return_value=True)
        with mock.patch("rsinfer_tune.gpu.process_identity", return_value=(1, 123, 123, 10)):
            monitor.poll()
            self.assertEqual(monitor.state, "clean")
            stats["used_memory"] = "41000 MiB"
            monitor.poll()
        self.assertEqual(monitor.state, "busy")
        self.assertEqual(monitor.unattributed, {"GPU-test": 1700})
        from rsinfer_tune.gpu import Contaminated
        stats.update(used_memory="0 MiB", processes=[])
        monitor.poll()
        with self.assertRaisesRegex(Contaminated, "1700.*123"):
            monitor.check(0)


    def test_retiring_own_worker_allocation_preserves_measurement_epoch(self):
        stats = {"used_memory": "37300 MiB", "processes": [{"pid": 101, "used_memory": "37300 MiB"}]}
        monitor = Monitor(GPUWatch.parse({}), lambda: {"gpu": stats}, self.out.parent / "gpu.json",
                          self.runner.control)
        processes = {101: (1, 101, 101, 42)}
        monitor.owners.owns = lambda pid: pid == 101 and pid in processes
        with mock.patch("rsinfer_tune.gpu.process_identity", side_effect=processes.get):
            monitor.poll()
            ticket = monitor.epoch
            with monitor.retire_engine():
                processes.clear()
                monitor.barrier(ticket)
                self.assertEqual(monitor.state, "draining")
            stats["processes"].clear()
            monitor.barrier(ticket)
            self.assertEqual(monitor.state, "draining")
            self.assertEqual(monitor.clean, 0)
            stats["used_memory"] = "0 MiB"
            monitor.barrier(ticket)
            self.assertEqual(monitor.state, "clean")
            stats["used_memory"] = "37300 MiB"
            with self.assertRaises(Contaminated) as ctx:
                monitor.barrier(ticket)
            self.assertTrue(ctx.exception.foreign_activity)

    def test_retirement_still_detects_reused_pid_and_unexplained_memory(self):
        for mode in ("reused_pid", "another_pid", "extra_memory", "grace_expired"):
            with self.subTest(mode=mode):
                stats = {"used_memory": "37300 MiB", "processes": [{"pid": 101, "used_memory": "37300 MiB"}]}
                monitor = Monitor(GPUWatch.parse({}), lambda: {"gpu": stats}, self.out.parent / "gpu.json",
                                  self.runner.control)
                processes = {101: (1, 101, 101, 42)}
                monitor.owners.owns = lambda pid: processes.get(pid) == (1, 101, 101, 42)
                with mock.patch("rsinfer_tune.gpu.process_identity", side_effect=processes.get), \
                     mock.patch("rsinfer_tune.gpu.time.monotonic", return_value=10) as clock:
                    monitor.poll()
                    ticket = monitor.epoch
                    with monitor.retire_engine():
                        processes.clear()
                        if mode == "reused_pid":
                            processes[101] = (1, 101, 101, 43)
                        elif mode == "another_pid":
                            stats["processes"].append({"pid": 102, "used_memory": "50 MiB"})
                            stats["used_memory"] = "37350 MiB"
                        else:
                            stats["processes"].clear()
                            if mode == "extra_memory":
                                stats["used_memory"] = "40000 MiB"
                    if mode == "grace_expired":
                        clock.return_value = 16
                    with self.assertRaises(Contaminated) as ctx:
                        monitor.barrier(ticket)
                    self.assertTrue(ctx.exception.foreign_activity)

    def test_service_exit_retries_only_the_active_measurement(self):
        self.runner.monitor = mock.Mock()
        self.runner.monitor.wait_clean.return_value = 0
        fn = mock.Mock(return_value={"sample": 1})
        first = self.out / "first"
        self.runner.checkpoint_measurement("first", first, {"revision": "abc"}, fn)
        second = self.out / "second"
        retry = mock.Mock(side_effect=[ServingInterrupted("worker killed"), {"sample": 2}])
        value = self.runner.checkpoint_measurement("second", second, {}, retry, service_retries=2)
        self.assertEqual(value, {"sample": 2})
        self.assertEqual(json.loads((second / "evidence.json").read_text())["state"], "interrupted")
        self.assertEqual(self.runner.checkpoint_measurement("first", first, {"revision": "abc"}, fn), {"sample": 1})
        fn.assert_called_once_with(first)


    def test_search_control_reuses_matching_clean_receipt_and_measures_misses(self):
        runner = self.runner
        runner.root = self.out.parent
        runner.monitor = mock.Mock()
        runner.monitor.wait_clean.return_value = 0
        baseline = runner.root / "baseline"
        identity = {"commit": "original", "flags": {"sched.overlap": False},
                    "workload": "qa", "short": False, "final": False}
        sample = {"backend": "rsinfer", "workload_sha256": "a" * 64}
        source = baseline / ".checkpoints/qa.json"
        write_json(source, {"identity": identity, "value": [sample, None], "artifact": "qa-retry-0002"})
        write_json(baseline / "qa-retry-0002/evidence.json", {"state": "clean"})
        write_json(baseline / "qa-retry-0002/sample.json", sample)
        measure = mock.Mock(return_value=[sample, None])

        def control(trial, key=identity):
            out = runner.root / trial / "a1/qa"
            return runner.checkpoint_measurement(trial, out, key, measure, reuse_search_from=(baseline,))

        self.assertEqual(control("t001"), [sample, None])
        self.assertEqual(control("t002"), [sample, None])
        self.assertEqual(control("t002"), [sample, None])
        measure.assert_not_called()
        receipt = json.loads((runner.root / "t002/a1/.checkpoints/qa.json").read_text())
        self.assertEqual(receipt["reused_from"], "baseline/.checkpoints/qa.json")

        control("t003", {**identity, "flags": {"sched.overlap": True}})
        write_json(baseline / "qa-retry-0002/evidence.json", {"state": "discarded"})
        control("t004")
        self.assertEqual(measure.call_count, 2)


    def test_imported_baseline_is_reused_by_search_and_preserves_original_receipt(self):
        runner = self.runner
        older, newer = (self.out.parent / name for name in ("run-older", "run-newer"))
        runner.root = newer
        baseline = older / "baseline"
        stamp = {"commit": "original", "flags": {}, "workload": "qa", "short": False, "final": False}
        sample, probe = {"backend": "rsinfer", "workload_sha256": "f" * 64}, ["same output"]
        write_json(baseline / "qa/evidence.json", {"state": "clean"})
        write_json(baseline / "qa/sample.json", sample)
        write_json(baseline / "qa/parity.json", probe)
        write_json(baseline / ".checkpoints/qa.json", {"identity": stamp, "artifact": "qa", "value": [sample, probe]})
        measure = mock.Mock(side_effect=AssertionError("no cold launch expected"))
        out = newer / "baseline"
        self.assertEqual(runner.checkpoint_measurement("baseline", out / "qa", stamp, measure,
                                                       reuse_search_from=(baseline,), require_probe=True),
                         [sample, probe])
        search = newer / "trials/t001/ab/block-01/a1"
        self.assertEqual(runner.checkpoint_measurement("search", search / "qa", stamp, measure,
                                                       reuse_search_from=(out,), require_probe=True),
                         [sample, probe])
        receipt = json.loads((search / ".checkpoints/qa.json").read_text())
        self.assertEqual(receipt["reused_from"], "../run-older/baseline/.checkpoints/qa.json")
        measure.assert_not_called()


class ProfileRetentionTest(unittest.TestCase):
    def test_expiry_preview_and_apply_only_touch_old_raw_profiles_of_idle_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            traces = {}
            for name, state in (("old", "completed"), ("new", "completed"),
                                ("paused", "paused"), ("failed", "failed"),
                                ("running", "running"), ("locked", "paused")):
                run = root / f"run-{name}"
                write_json(run / "run_meta.json", {"kind": "run"})
                write_json(run / "status.json", {"state": state})
                (run / ".run.lock").touch()
                if name == "failed":
                    trace = run / "trials" / "t001" / "diagnosis" / "a" / "trace.sqlite"
                else:
                    trace = run / "profiles" / "after-t001-config" / "probe" / "capture.nsys-rep"
                write_json(trace, {})
                write_json(trace.with_name("trace.json"), {})
                write_json(run / "checkpoint.json", {"resume": True})
                if name != "new":
                    old = time.time() - 5 * 86400
                    os.utime(trace, (old, old))
                traces[name] = trace
            with lease(root / "run-locked/.run.lock"):
                preview = prune_profiles(root, 3)
                self.assertEqual(preview["files"], 3)
                self.assertEqual(preview["skip_reasons"][str(root / "run-locked")], "run lock is held")
                self.assertIn(str(root / "run-running"), preview["skipped_active_or_incomplete"])
                self.assertTrue(all(trace.is_file() for trace in traces.values()))
                self.assertEqual(prune_profiles(root, 3, apply=True)["files"], 3)
            for name in ("old", "paused", "failed"):
                self.assertFalse(traces[name].exists())
                self.assertTrue(traces[name].with_name("trace.json").is_file())
                self.assertTrue((root / f"run-{name}" / "checkpoint.json").is_file())
            self.assertTrue(all(traces[name].is_file() for name in ("new", "running", "locked")))
