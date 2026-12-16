"""Adapter to RSInfer's pinned deploy CLI and serving/control protocols.

Profile a private warm engine using Nsight's interactive session. Hot probes are
not benchmarks: only clean cold runs can enter the campaign's evidence store.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from .control import Paused
from .common import TuneError, canonical, obj, process, run, strict_json, tail, write_json
from .config import all_cases
from .evaluators.rsinfer_http import parse_prompts
from .experiment_history import startup_diagnostic
from .gpu import Contaminated, GPUUnavailable, process_identity
from .measure import serving_sample
from .profile import read_trace
from .runner import Runner, ServingInterrupted, digest, model_files
from .source import git

LAUNCHER = "deploy/rsinfer.py"
BENCH = Path(__file__).parent / "evaluators/rsinfer_http.py"
IDENTITY = re.compile(r"[0-9a-f]{16}")
RS_IMPORT_PROBE = r'''
import sys
if sys.version_info < (3, 12):
    raise SystemExit("RSInfer requires a Python >=3.12 serving environment")
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import torch, msgspec, zmq, fastapi, uvicorn, transformers, safetensors
expected_root = Path(os.environ["TUNE_SOURCE_PYTHON"]).resolve()
core = importlib.util.find_spec("core")
assert core and core.origin and Path(core.origin).resolve().parent == expected_root / "core", core
count = torch.cuda.device_count()
assert count == int(os.environ["TUNE_VISIBLE_GPU_COUNT"]), count
caps = [".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(count)]
assert all(c == os.environ["TUNE_COMPUTE_CAP"] for c in caps), caps
packages = {}
for package in ("torch", "triton", "flashinfer-python", "transformers", "tokenizers", "safetensors", "msgspec",
                "pyzmq", "fastapi", "uvicorn", "mlcommons-loadgen"):
    try:
        packages[package] = version(package)
    except PackageNotFoundError:
        pass
print(json.dumps({"python_version": sys.version, "torch": torch.__version__,
                  "torch_cuda": torch.version.cuda, "caps": caps, "packages": packages,
                  "engine_source": core.origin}))
'''
# Query just the CUDA device UUID, without creating a CUDA context or using a
# card's memory. The pinned NodeAgent rewrites CUDA_VISIBLE_DEVICES to an ordinal.
CUDA_ORDINAL_PROBE = r'''
import ctypes as c, sys, uuid
d = c.CDLL("libcuda.so.1")
def ok(result):
    if result != 0:
        raise RuntimeError(f"CUDA driver response {result}")
ok(d.cuInit(0))
count, dev = c.c_int(), c.c_int()
ok(d.cuDeviceGetCount(c.byref(count)))
if count.value != 1:
    raise RuntimeError(f"numeric CUDA mapping did not expose exactly one device: {count.value}")
ok(d.cuDeviceGet(c.byref(dev), 0))
value = (c.c_ubyte * 16)()
ok(getattr(d, "cuDeviceGetUuid_v2", d.cuDeviceGetUuid)(c.byref(value), dev))
found = "GPU-" + str(uuid.UUID(bytes=bytes(value)))
if found.lower() != sys.argv[1].lower():
    raise RuntimeError(f"RSInfer ordinal resolved to {found}, not reserved GPU {sys.argv[1]}")
print(found)
'''
UNIT_PROBE = r'''
import json, sys, tomllib
from pathlib import Path
engine = Path("engine").resolve()
for task in json.loads(sys.argv[1]):
    for name in task["files"]:
        f = Path(name).resolve()
        for parent in f.parents:
            if parent == engine:
                raise SystemExit(f"{name} has no owning Unit")
            manifest = parent / "unit.toml"
            if manifest.is_file():
                unit = tomllib.loads(manifest.read_text())["unit"]
                if unit["id"] != task["unit"] or unit["kind"] != "logic" or "worker" not in unit["process"]:
                    raise SystemExit(f"{name} is not owned by worker logic Unit {task['unit']}")
                break
print("RSINFER_KERNEL_UNIT_CONTRACT_OK")
'''


def cli_json(path):
    # Some torch-related warnings precede the CLI's pretty-printed object.
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("{"):
            try:
                return obj(strict_json("\n".join(lines[i:])), f"RSInfer reply from {path}")
            except TuneError:
                continue
    raise TuneError(f"no valid RSInfer control reply at {path}")


def identity(value):
    if not isinstance(value, str) or not IDENTITY.fullmatch(value):
        raise TuneError("missing/malformed RSInfer system identity")
    return value


def live_skip(plan):
    """Restrict probes to in-place reloads and config changes (no state actions)."""
    obj(plan, "RSInfer action plan", required=("restart_engine", "procs", "control", "spawn", "stop", "topology"))
    if plan["restart_engine"] is not False or plan["spawn"] or plan["stop"] or plan["topology"] is not None:
        return "framework or topology transition requires an independent cold instance"
    control = plan["control"]
    if control is not None:
        # A code change can propagate the new module snapshot to *all* process
        # roles, including the control plane. That receipt is not a control Unit
        # reload. Allow just the code-root/changed-module handoff for kernels.*.
        obj(control, "RSInfer control participant")
        reload = obj(control.get("reload") or {}, "RSInfer control reload")
        invalidated = reload.get("changed_modules", [])
        if (control.get("restart") is not None or any(control.get(k) for k in ("actions", "stage", "drain", "config"))
                or any(reload.get(k) for k in ("units_to_reload", "units_to_add", "units_to_remove", "config"))
                or not isinstance(invalidated, list)
                or any(not isinstance(n, str) or not n.startswith("kernels.") for n in invalidated)):
            return "control-plane Unit mutation requires an independent cold instance"
    if not isinstance(plan["procs"], list) or not all(isinstance(p, dict) for p in plan["procs"]):
        raise TuneError("invalid RSInfer process action plan")
    if any(p.get("restart") is not None or p.get("actions") or p.get("stage")
           or any((p.get("reload") or {}).get(k) for k in ("units_to_add", "units_to_remove"))
           for p in plan["procs"]):
        return "process restart, state/artifact action or Unit staging outside the live-probe policy"
    return None


def live_reload_summary(plan):
    result = []
    for proc in plan["procs"]:
        reload = proc.get("reload")
        if not reload:
            continue
        units = [row.get("manifest", {}).get("unit", {}).get("id")
                 for row in (reload.get("units_to_reload") or []) if isinstance(row, dict)]
        result.append({"proc": proc.get("proc"), "units": [unit for unit in units if unit],
                       "changed_modules": reload.get("changed_modules", [])})
    return result


@dataclass
class EngineSession:
    run_dir: Path
    source: Path
    env: dict
    identity: str = ""
    profile_session: str = ""
    roster: tuple | None = None
    launcher: object = None


class RSInferRunner(Runner):
    engine_dir = "engine"
    import_probe = RS_IMPORT_PROBE
    cuda_ordinal_probe = CUDA_ORDINAL_PROBE

    def __init__(self, cfg, project, root, control=None):
        super().__init__(cfg, project, root, control)
        self.session = None
        self.cuda_ordinals = []
        self.bench_script = BENCH
        self.settings = cfg.rsinfer
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"

    @property
    def live_enabled(self):
        return self.settings.live_probe

    def effective_flags(self, flags):
        return flags  # False is a first-class RSInfer config value, not "unset".

    def checkout_env(self, rev, caches):
        return {**super().checkout_env(rev, caches),
                "FLASHINFER_WORKSPACE_BASE": str(caches / "flashinfer")}

    def _clean(self, rev):
        super()._clean(rev)
        if not (rev.path / self.engine_dir).is_dir() or not (rev.path / LAUNCHER).is_file():
            raise TuneError("RSInfer source checkout requires engine/ and deploy/rsinfer.py")
        # Upstream uploads the full engine directory (not Git diff). Never
        # introduce ignored/untracked assets or symlink escapes into snapshots.
        paths = git(rev.path, "ls-files", "-z", "--", self.engine_dir).split("\0")
        tracked = set(paths) - {""}
        actual = set()
        for current, dirs, files in os.walk(rev.path / self.engine_dir, followlinks=False):
            folder = Path(current)
            dirs[:] = [name for name in dirs if name != "__pycache__"]
            for name in (*dirs, *files):
                p = folder / name
                if p.is_symlink():
                    raise TuneError(f"symlink not allowed in RSInfer engine tree: {p}")
            actual.update(str((folder / f).relative_to(rev.path)) for f in files if not f.endswith(".pyc"))
        if not tracked or actual != tracked:
            changed = sorted(actual ^ tracked)[:6]
            raise TuneError(f"RSInfer engine tree contains files outside the pinned revision: {changed}")

    def _deploy(self, source, *args):
        return [str(self.cfg.python), str(source / LAUNCHER), *map(str, args)]

    def _serving_argv(self, source, run_dir, flags):
        s = self.settings
        return self._deploy(source, "serve", self.cfg.model_path, "--source", source, "--run", run_dir,
                            "--host", "127.0.0.1", "--control-host", "127.0.0.1", "--port", self.port,
                            "--gpus", ",".join(map(str, self.cuda_ordinals)), "--served-model-name",
                            s.served_model_name, "--dtype", s.dtype, "--max-rows", s.max_rows,
                            "--max-context", s.max_context, "--mem-fraction", s.mem_fraction,
                            "--cuda-graph", s.cuda_graph, "--timeout", self.cfg.timeouts["startup"],
                            *(("--tokenizer", s.tokenizer_path) if s.tokenizer_path else ()),
                            *(item for k, value in sorted(flags.items()) for item in ("--set", f"{k}={canonical(value)}")))

    def delivery_argv(self, flags):
        return self._serving_argv(Path("{checkout}"), "{run}", flags)

    def delivery_checks(self):
        # A portable publication across machines needs a new placement plan;
        # a delivered replay must not silently point a numeric ordinal elsewhere.
        lines = [
            'RUN_DIR=${2:?Pass an empty RSInfer runtime directory as argv[2]}',
            'mkdir -p "$RUN_DIR"',
            'test -z "$(ls -A "$RUN_DIR")" || { echo "RSInfer run directory must be empty" >&2; exit 1; }',
            'test -z "$(git ls-files --others -- engine)" || { echo "Untracked files under engine/" >&2; exit 1; }',
            'export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID',
        ]
        for ordinal, dev in zip(self.cuda_ordinals, self.gpus):
            verify = shlex.join([str(self.cfg.python), "-c", self.cuda_ordinal_probe, dev["uuid"]])
            lines.append(f"CUDA_VISIBLE_DEVICES={ordinal} {verify} >/dev/null")
        return "\n".join(lines) + "\n"

    def doctor_engine(self, anchor, env, preflight):
        model = obj(strict_json((self.cfg.model_path / "config.json").read_bytes()), "model config")
        types = model.get("architectures") or []
        if (model.get("model_type") not in ("qwen3_5", "qwen3_5_text")
                and not (isinstance(types, list) and
                         any(a in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM") for a in types))):
            raise TuneError("L20/H20 adapter currently requires an RSInfer Qwen3.5-family (qwen38) recipe; "
                            "DS1017 upstream is not a verified L20/H20 recipe")
        if not any(x.is_file() for x in self.cfg.model_path.glob("*.safetensors")):
            raise TuneError("model requires real *.safetensors; RSInfer dummy fallback is forbidden")
        require_cuda_env = ("CUDA_HOME", "CUDA_PATH")
        if not any(env.get(key) for key in require_cuda_env):
            # CF. upstream kernels.cuda and FlashInfer build paths. torch may
            # infer CUDA_HOME from nvcc in PATH, so this is not a separate requirement.
            if not shutil.which("nvcc", path=env.get("PATH")):
                self.control.event("rsinfer-toolchain-note", message="nvcc not on PATH; CUDA JIT Units may need toolkit setup")
        tokenizer = self.settings.tokenizer_path or self.cfg.model_path
        if not (tokenizer / "tokenizer.json").is_file():
            raise TuneError(f"RSInfer needs a local fast tokenizer: {tokenizer / 'tokenizer.json'}")
        self.tokenizer_files = model_files(tokenizer)
        self.cuda_ordinals = []
        ids = [d["uuid"] for d in self.inventory]
        for dev in self.gpus:
            ordinal = ids.index(dev["uuid"])
            self._run([self.cfg.python, "-c", self.cuda_ordinal_probe, dev["uuid"]], anchor.path,
                      {**env, "CUDA_VISIBLE_DEVICES": str(ordinal)}, preflight / f"cuda-ordinal-{ordinal}.log", "doctor")
            self.cuda_ordinals.append(ordinal)
        if self.cfg.llm.edit_scope == "task":
            self._run([self.cfg.python, "-c", UNIT_PROBE,
                       canonical([{"unit": t.unit, "files": t.files} for t in self.cfg.tasks])],
                      anchor.path, env, preflight / "units.log", "doctor")
        if not self.bench_script.is_file():
            raise TuneError(f"RSInfer HTTP bench client not installed: {self.bench_script}")
        counts = {}
        for workload in all_cases(self.cfg):
            if workload.prompts:
                if workload.prompts not in counts:
                    try:
                        counts[workload.prompts] = len(parse_prompts(workload.prompts))
                    except (OSError, ValueError) as exc:
                        raise TuneError(f"{workload.id}: invalid prompts_path: {exc}") from exc
                if counts[workload.prompts] < workload.requests + workload.warmup:
                    raise TuneError(f"{workload.id}: {workload.prompts} has "
                                    f"{counts[workload.prompts]} prompts; needs "
                                    f"{workload.requests + workload.warmup} "
                                    f"({workload.requests} requests + {workload.warmup} warmup)")
        dry = preflight / "rsinfer-dry-run"
        self._run([*self._serving_argv(anchor.path, dry, self.cfg.flags), "--dry-run"], anchor.path,
                  env, preflight / "rsinfer-plan.log", "doctor")
        self._verify_boot_input(dry, self.cfg.flags)
        if self.cfg.profile.enabled:
            for label, subcommand, keys in (
                ("nsys", None, ()),
                ("nsys-launch", "launch", ("--session-new", "--trace", "--cuda-graph-trace",
                                           "--trace-fork-before-exec")),
                ("nsys-start", "start", ("--session", "--output", "--sample", "--cpuctxsw")),
                ("nsys-stop", "stop", ("--session",)),
                ("nsys-shutdown", "shutdown", ("--session", "--kill")),
            ):
                log = preflight / (label + ".log")
                argv = [self.nsys, subcommand, "--help"] if subcommand else [self.nsys, "--version"]
                self._run(argv, anchor.path, env, log, "doctor")
                advertised = set(re.findall(r"--[a-z][a-z0-9-]*", log.read_text(encoding="utf-8", errors="replace")))
                missing = sorted(set(keys) - advertised)
                if missing:
                    raise TuneError(f"nsys {subcommand} missing required options: {', '.join(missing)}; see {log}")
        return {"recipe": "qwen38", "placement": "dp-per-gpu" if self.cfg.gpu_count > 1 else "single-rank",
                "cuda_ordinals": self.cuda_ordinals, "client_sha256": digest(self.bench_script),
                "live_probe": self.live_enabled, "tokenizer_files": self.tokenizer_files}

    def _verify_boot_input(self, directory, flags):
        config = obj(strict_json((directory / "config.json").read_bytes()), "RSInfer effective startup config")
        topo = obj(strict_json((directory / "topology.json").read_bytes()), "RSInfer topology")
        expected = {"weights.path": str(self.cfg.model_path), "frontend.model": self.settings.served_model_name,
                    "frontend.tokenizer_path": str(self.settings.tokenizer_path or self.cfg.model_path),
                    "frontend.http_bind": "127.0.0.1", "frontend.http_port": self.port,
                    "model.dtype": self.settings.dtype, "sched.domains": self.cfg.gpu_count,
                    "batch.max_rows": self.settings.max_rows, "batch.max_context_len": self.settings.max_context,
                    "holder.mem_fraction": self.settings.mem_fraction, "plan.cuda_graph": self.settings.cuda_graph,
                    **flags}
        if any(config.get(k) != v for k, v in expected.items()):
            raise TuneError("RSInfer startup config drift (weight, dtype, endpoint, placement or flags)")
        placement = topo.get("placement")
        expected_mesh = {"tp": 1} if self.cfg.gpu_count == 1 else {"dp": self.cfg.gpu_count}
        if (not isinstance(placement, list) or any(not isinstance(row, dict) for row in placement)
                or [p.get("device") for p in placement] != self.cuda_ordinals
                or [p.get("rank") for p in placement] != list(range(self.cfg.gpu_count))
                or obj(topo.get("mesh"), "RSInfer topology mesh").get("dims") != expected_mesh):
            raise TuneError("RSInfer topology did not place each rank on its reserved GPU")
        return config

    def _ready(self, session, proc, log):
        timeout = self.cfg.timeouts["startup"]
        end = time.monotonic() + timeout
        message = ""
        while True:
            self.check()
            status = proc.poll()
            # A successful detached Nsight launch is not proof of readiness;
            # it still needs the same control receipt and HTTP health check.
            if status is not None and not (session.profile_session and status == 0):
                if status < 0 and not session.profile_session:
                    super()._check_service(proc)
                name = "nsys launch" if session.profile_session else "RSInfer launcher"
                raise TuneError(f"{name} exited {status} before RSInfer readiness; see {log}\n{tail(log)}")
            try:
                ready = obj(strict_json((session.run_dir / "control" / "control.json").read_bytes()),
                            "RSInfer startup readiness")
            except (OSError, TuneError) as error:
                message = str(error)
            else:
                raw_address = ready.get("control")
                if not isinstance(raw_address, str):
                    raise TuneError("RSInfer readiness omitted the control address")
                address = urlsplit(raw_address)
                result = ready.get("result")
                if (address.scheme != "tcp" or address.hostname != "127.0.0.1" or not address.port
                        or not isinstance(result, dict) or result.get("status") != "committed"):
                    diagnostic = startup_diagnostic(result)
                    if diagnostic:
                        raise TuneError(f"RSInfer startup aborted: {diagnostic}")
                    raise TuneError(f"RSInfer failed to commit a loopback startup: {session.run_dir / 'control/control.json'}")
                ident = identity(result.get("new_identity"))
                try:
                    body = obj(strict_json(self._api("/health", timeout=2)), "RSInfer health")
                    if body.get("status") == "ok":
                        return ident
                except Contaminated:
                    raise
                except TuneError as error:
                    message = str(error)
            if time.monotonic() >= end:
                raise TuneError(f"RSInfer startup timed out ({timeout}s): {message}; see {log}")
            self.control.wait(0.2, self.check)

    def _check_runtime(self, session, log, expected=None):
        state = self._control(session, log, "status")
        current = identity(state.get("identity"))
        if (state.get("busy") is not False or state.get("recovery_required") is not False
                or type(state.get("queued")) is not int or state["queued"] != 0):
            raise TuneError("RSInfer not quiescent or recovery is required")
        procs = state.get("procs", [])
        if not isinstance(procs, list) or any(not isinstance(p, dict) for p in procs):
            raise TuneError("RSInfer status omitted a valid process roster")
        ids = {"host-a/frontend/0", "host-a/sched/0", *(f"host-a/worker/{i}" for i in range(self.cfg.gpu_count))}
        if (len(procs) != len(ids) or any(not isinstance(p.get("proc"), str) for p in procs)
                or {p["proc"] for p in procs} != ids
                or any(p.get("state") != "RUNNING" for p in procs)
                or any(p.get("identity") != current for p in procs)
                or any(not self._is_owned_worker(p) for p in procs)):
            if self.service_check is not None:
                self.check()  # Distinguish a lost process from a malformed roster.
            raise TuneError("RSInfer process role/PID ownership mismatch or process lost")
        roster = []
        for row in procs:
            pid = row["local_pid"]
            snapshot = process_identity(pid)
            if snapshot is None:
                raise ServingInterrupted(f"RSInfer {row['proc']} (PID {pid}) exited")
            roster.append((row["proc"], pid, snapshot[3]))
        roster = tuple(sorted(roster))
        if session.roster is None:
            session.roster = roster
        elif roster != session.roster:
            raise TuneError("RSInfer process roster changed during an evidence leg")
        if expected is not None and current != expected:
            raise TuneError(f"RSInfer identity drift: {expected} → {current}")
        return current

    def _check_service(self, session):
        super()._check_service(session.launcher)
        for role, pid, start in session.roster:
            current = process_identity(pid)
            if current is None or current[3] != start:
                raise ServingInterrupted(f"RSInfer {role} (PID {pid}) exited during measurement")

    def _is_owned_worker(self, row):
        pid = row.get("local_pid")
        return type(pid) is int and pid > 0 and self.monitor.owners.owns(pid)

    def _control(self, session, log, action, *opts):
        self._run(self._deploy(session.source, "control", "--run", session.run_dir, action, *opts),
                  session.source, session.env, log, "mutation" if action != "status" else "doctor")
        return cli_json(log)

    def _cleanup(self, session, out):
        # Stop only the engine referred to by this private directory. No
        # monitor/cancel checks here: cleanup must run after contamination too.
        deadline = self.cfg.timeouts["shutdown"]
        try:
            run(self._deploy(session.source, "stop", "--run", session.run_dir, "--timeout", str(deadline)),
                cwd=session.source, env=session.env, log=out / "engine-stop.log", timeout=deadline + 15)
        except (OSError, TuneError) as error:
            raise GPUUnavailable(f"cannot confirm RSInfer cleanup for {session.run_dir}; inspect engine-stop.log") from error
        finally:
            if session.profile_session:
                try:
                    run([self.nsys, "shutdown", "--session=" + session.profile_session, "--kill=none"],
                        cwd=out, env=session.env, log=out / "nsys-shutdown.log", timeout=15)
                except (OSError, TuneError):
                    pass  # Nsight can auto-exit when the launched app dies; engine stop above is authoritative.

    def _startup_port_conflict(self, error, attempt):
        if super()._startup_port_conflict(error, attempt):
            return True
        logs = (attempt / "rsinfer-run/host-a/snapshots/.run").glob("frontend-*/log")
        return any(re.search(r"address already in use|EADDRINUSE", tail(log), re.IGNORECASE)
                   for log in logs)

    @contextmanager
    def _server_attempt(self, rev, flags, out, *, capture=False, diagnostic=False):
        out.mkdir(parents=True, exist_ok=True)
        self.check()
        env = self.prepare(rev)
        self._clean(rev)
        if model_files(self.cfg.model_path) != self.model_files:
            raise Paused("model snapshot changed after preflight")
        if model_files(self.settings.tokenizer_path or self.cfg.model_path) != self.tokenizer_files:
            raise Paused("tokenizer snapshot changed after preflight")
        token = uuid.uuid4().hex
        session = EngineSession(out / "rsinfer-run", rev.path, {**env, "RSI_TUNE_ENGINE_TOKEN": token})
        argv = self._serving_argv(rev.path, session.run_dir, flags)
        write_json(out / "launch.json", {"engine": "rsinfer", "revision": rev.commit,
                                          "flags": flags, "argv": argv, "run": str(session.run_dir)})
        try:
            with ExitStack() as shutdown, ExitStack() as stack:
                stack.enter_context(self.monitor.owners.track_engine(token))
                try:
                    if capture:
                        session.profile_session = "rsi" + token
                        command = [self.nsys, "launch", "--session-new=" + session.profile_session,
                                   "--trace=cuda,nvtx,osrt" if diagnostic else "--trace=cuda,nvtx",
                                   "--trace-fork-before-exec=true",
                                   "--cuda-graph-trace=node", *argv]
                        write_json(out / "nsys-launch.json", command)
                        log = out / "nsys-launch.log"
                    else:
                        command, log = argv, out / "server.log"
                    # Nsight may wait for the serving process to exit. Keep the
                    # launcher owned while we use the live engine; never wait
                    # for it to exit before checking readiness or starting a trace.
                    proc = stack.enter_context(process(command, cwd=out if capture else rev.path, env=session.env,
                                                       log=log, track=self.monitor.owners.track,
                                                       leave_successful_group=capture))
                    session.launcher = proc
                    session.identity = self._ready(session, proc, log)
                    self._verify_boot_input(session.run_dir, flags)
                    self._check_runtime(session, out / "status-start.json", session.identity)
                    write_json(out / "engine_identity.json", {"commit": rev.commit, "requested": flags,
                                                              "started": session.identity})
                    self.session = session
                    yield session
                    self._check_runtime(session, out / "status-end.json", session.identity)
                    self._clean(rev)
                finally:
                    self.session = None
                    shutdown.enter_context(self.monitor.retire_engine())
                    self._cleanup(session, out)
        finally:
            self.session = None

    def parity(self, out):
        session = self.session
        rows = []
        for prompt in self.cfg.parity_prompts:
            reply = obj(strict_json(self._api("/v1/completions", {
                "model": self.settings.served_model_name, "prompt": prompt, "stream": False, "temperature": 0,
                "max_tokens": self.cfg.parity_tokens, "ignore_eos": True,
            })), "RSInfer parity reply")
            try:
                choices, used = reply["choices"], reply["usage"]
                if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
                        or not isinstance(used, dict)):
                    raise TuneError("RSInfer greedy completion is malformed")
                choice = choices[0]
                if (reply.get("engine_identities") != [session.identity]
                        or choice["finish_reason"] != "length" or reply["engine_finish_reason"] != "length"
                        or type(used["completion_tokens"]) is not int or used["completion_tokens"] != self.cfg.parity_tokens
                        or not isinstance(choice["text"], str) or type(used["prompt_tokens"]) is not int
                        or used["prompt_tokens"] <= 0 or used["total_tokens"] != used["prompt_tokens"] + self.cfg.parity_tokens):
                    raise TuneError("RSInfer greedy completion did not match the identity/length contract")
                rows.append({"text": choice["text"], "usage": used, "finish": choice["finish_reason"]})
            except (KeyError, TypeError, IndexError) as error:
                raise TuneError("invalid greedy parity reply from RSInfer") from error
        write_json(out / "parity.json", rows)
        return rows

    def smoke(self, anchor, out):
        # No metrics from this short check are eligible for promotion, and it
        # does not require LoadGen even if the campaign's main workload uses it.
        case = self.cfg.workload(self.cfg.policy.primary)
        if case.mlperf:
            case = replace(case, prompts=None, mlperf=None, input_len=8, output_len=self.cfg.parity_tokens)
        case = replace(case, requests=2, concurrency=1, rate="inf")
        with self.server(anchor, self.cfg.flags, out / "server") as session:
            self.parity(out / "parity")
            sample = self.bench(case, out / "serving", warmup=0)
            return {"engine_identity": session.identity, "revision": anchor.commit,
                    "completed_requests": sample["completed"], "promotion_evidence": False}

    def mlperf_environment(self):
        return {"TUNE_ENGINE": "rsinfer", "TUNE_SERVED_MODEL": self.settings.served_model_name,
                "TUNE_ENGINE_IDENTITY": self.session.identity}

    def bench(self, w, out, *, requests=None, warmup=None, profile_warm=False):
        anchor, env = self.bench_client
        n = w.requests if requests is None else requests
        out.mkdir(parents=True, exist_ok=True)
        raw = out / "bench.jsonl"
        expected = self.session.identity
        argv = [self.cfg.python, self.bench_script, "--url", self.base_url, "--model",
                self.settings.served_model_name, "--identity", expected, "--output", raw,
                "--requests", str(n), "--concurrency", str(min(n, w.concurrency)),
                "--prompt-words", str(w.input_len), "--tokens", str(w.output_len),
                "--rate", "inf" if profile_warm else str(w.rate),
                "--warmup", str(w.warmup if warmup is None else warmup), "--seed",
                str(w.seed + (2**32 if profile_warm and not w.prompts else 0)),
                "--timeout", str(self.cfg.timeouts["http"])]
        if w.prompts:
            self.check_input(w.prompts)
            argv += ["--prompts", w.prompts]
            if w.exact_input_len:
                argv += ["--require-input-tokens", str(w.input_len)]
            if profile_warm:
                argv += ["--tail-prompts"]
        if digest(self.bench_script) != self.engine_info["client_sha256"]:
            raise Paused("RSInfer bench client changed after preflight")
        write_json(out / "client.json", {"argv": list(map(str, argv)), "engine_identity": expected,
                                          "benchmark_source": anchor.commit})
        self._run(argv, anchor.path, {**env, "CUDA_VISIBLE_DEVICES": ""}, out / "bench.log", "bench")
        raw_sample = obj(strict_json(raw.read_bytes()), "RSInfer HTTP benchmark")
        load_sha = raw_sample.get("workload_sha256")
        if (raw_sample.get("backend") != "rsinfer" or raw_sample.get("engine_identity") != expected
                or not isinstance(load_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", load_sha)):
            raise TuneError("benchmark evidence did not bind to the running RSInfer identity")
        sample = serving_sample(raw, w, n, exact_input=w.exact_input_len)
        if w.prompts:
            self.check_input(w.prompts)
        sample.update(engine_identity=expected, backend="rsinfer", workload_sha256=load_sha)
        write_json(out / "sample.json", sample)
        return sample

    def doctor(self, anchor, preflight):
        result = super().doctor(anchor, preflight)
        self.engine_info = result["engine_info"]
        if self.cfg.benchmark_manifest:
            from .scenarios import verify_corpus
            manifest = verify_corpus(self.cfg, result, self.check)
            write_json(preflight / "scenario_manifest.json", manifest)
        return result

    def trace(self, variant, w, patterns, out, *, diagnostic=False):
        profile_kind = "critical-path" if diagnostic else "operator"
        self.control.event("profile-startup", workload=w.id,
                           message=f"{variant.name} | {profile_kind} | starting instrumented server")
        with self.server(variant.rev, variant.flags, out, capture=True, diagnostic=diagnostic) as session:
            if not w.mlperf:
                warm = min(w.requests, max(w.concurrency, self.cfg.profile.warm_requests))
                self.bench(w, out / "warmup", requests=min(warm, w.warmup) if w.prompts else warm,
                           warmup=0, profile_warm=True)
            arg = "--session=" + session.profile_session
            def nsys(*parts):
                self._run([self.nsys, parts[0], arg, *parts[1:]], out, session.env,
                          out / f"nsys-{parts[0]}.log", "profile")
            # Interactive launch can reject these CPU options even if its help
            # mentions them. Leave auto-stop on exit enabled and stop explicitly
            # at the end of the warm load window while the engine is still up.
            self.control.event("profile-capture", workload=w.id,
                               message=f"{variant.name} | warmed up | capturing Nsight timeline")
            nsys("start", "--output", str(out / "capture"), "--sample=none", "--cpuctxsw=none")
            if w.mlperf:
                sample = self.mlperf(w, out / "load", for_profile=True)
            else:
                n = min(w.requests, max(w.concurrency, self.cfg.profile.requests))
                sample = self.bench(w, out / "load", requests=n, warmup=0)
            nsys("stop")
        reports = sorted(out.glob("capture*.nsys-rep"))
        if len(reports) != 1 or not reports[0].stat().st_size:
            raise TuneError(f"expected one warm-window Nsight Systems report in {out}")
        self.control.event("profile-export", workload=w.id,
                           message=f"{variant.name} | {sample['completed']} requests | exporting and analyzing capture")
        db = out / "trace.sqlite"
        self._run([self.nsys, "export", "--type=sqlite", "--output", db, reports[0]],
                  variant.rev.path, self.prepare(variant.rev), out / "export.log", "profile")
        trace = read_trace(db, patterns, self.cfg.profile.top)
        trace["load"] = {"workload": w.id, "backend": "mlperf" if w.mlperf else "rsinfer",
                         "completed": sample["completed"], "engine_identity": session.identity}
        if w.mlperf:
            trace["load"]["loadgen_validity_instrumented"] = sample["validity"]
        write_json(out / "trace.json", trace)
        return trace

    def live_probe(self, anchor, candidate, out, probes):
        self._clean(candidate.rev)
        with self.server(anchor.rev, anchor.flags, out / "base") as session:
            old = session.identity
            if self.parity(out / "before") != probes:
                raise TuneError("RSInfer live-probe baseline parity failed")
            changed = {k: v for k, v in candidate.flags.items() if anchor.flags.get(k) != v}
            restored = {k: anchor.flags[k] for k in changed}
            wait = ("--wait-empty", str(min(self.cfg.timeouts["mutation"], 120)), "--json")
            target = ("--source", str(candidate.rev.path), "--config", canonical(changed))
            checked = self._control(session, out / "check.json", "check", *target)
            new = identity(checked.get("candidate"))
            reply = self._transaction(session, out / "plan.json", *target, *wait, "--dry-run")
            if reply["status"] != "planned" or reply["old_identity"] != old or reply["new_identity"] != new or new == old:
                raise TuneError("RSInfer check/dry-run identity disagreed with the experiment")
            restriction = live_skip(reply["plan"])
            if restriction:
                evidence = {"status": "cold-only", "reason": restriction, "base_identity": old,
                            "planned_identity": new}
            else:
                applied = self._transaction(session, out / "apply.json", *target, *wait)
                if (applied["status"] != "committed" or applied["old_identity"] != old or
                        applied["new_identity"] != new or applied.get("restarted")):
                    raise TuneError("RSInfer apply did not commit its prechecked identity")
                session.identity = self._check_runtime(session, out / "status-applied.json", new)
                parity_ok = self.parity(out / "after") == probes
                reverted = self._transaction(session, out / "revert.json", "--source", str(anchor.rev.path),
                                             "--config", canonical(restored), *wait)
                if (reverted["status"] != "committed" or reverted["old_identity"] != new or
                        reverted["new_identity"] != old or reverted.get("restarted")):
                    raise TuneError("RSInfer reverse apply did not restore the exact baseline identity")
                session.identity = self._check_runtime(session, out / "status-restored.json", old)
                if self.parity(out / "restored") != probes or not parity_ok:
                    raise TuneError("RSInfer live candidate or rollback changed the greedy output")
                evidence = {"status": "verified", "base_identity": old, "candidate_identity": new,
                            "restored_identity": session.identity, "change_id": applied.get("change_id"),
                            "restore_change_id": reverted.get("change_id"), "same_processes": True,
                            "source_changed": candidate.rev.commit != anchor.rev.commit,
                            "reloads": live_reload_summary(applied["plan"]),
                            "rollback_reloads": live_reload_summary(reverted["plan"])}
            self._control(session, out / "history.json", "logs")
            write_json(out / "live_probe.json", evidence)
            return evidence

    def _transaction(self, session, log, *args):
        result = self._control(session, log, "apply", *args).get("result")
        return obj(result, "RSInfer ChangeResult", required=("status", "old_identity", "new_identity", "plan"))
