from __future__ import annotations

import csv
import errno
import fcntl
import hashlib
import io
import os
import platform
import re
import shutil
import signal
import socket
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from subprocess import TimeoutExpired

from .common import TuneError, canonical, http, obj, process, run, strict_json, tail, write_json
from .control import Control, Paused, fresh, now
from .gpu import ARCH, Contaminated, GPUUnavailable, Monitor, snapshot
from .config import all_cases, case_primary, cases
from .measure import kernel_sample, serving_sample
from .mlperf import read_mlperf
from .profile import ncu_focus, read_trace
from .source import git

GPU_FIELDS = "index,uuid,name,pci.bus_id,memory.total,driver_version,compute_cap"
IMPORT_PROBE = '''
import importlib.util
import json
import torch
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
site = Path(os.environ["TUNE_SOURCE_PYTHON"]).resolve()
module = importlib.util.find_spec("sglang")
assert module and module.origin and site in Path(module.origin).resolve().parents, module
expected = os.environ["TUNE_VISIBLE_GPU_COUNT"]
assert torch.cuda.device_count() == int(expected), (torch.cuda.device_count(), expected)
caps = [".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(int(expected))]
assert all(c == os.environ["TUNE_COMPUTE_CAP"] for c in caps), caps
roots = [Path(p).resolve() for p in os.environ["TUNE_BUILT_ROOTS"].split(os.pathsep) if p]
native = importlib.util.find_spec("sgl_kernel")
if roots:
    assert native and native.origin and any(p in Path(native.origin).resolve().parents for p in roots), native
packages = {}
for name in ("torch", "triton", "flashinfer-python", "sgl-kernel", "transformers", "numpy", "mlcommons-loadgen"):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        pass
print(json.dumps({"python_version": sys.version, "packages": packages, "torch": torch.__version__,
                  "torch_cuda": torch.version.cuda, "caps": caps, "sglang": module.origin,
                  "sgl_kernel": native.origin if native else None}))
'''


def flag_argv(flags):
    return [name if value is True else f"{name}={value}"
            for name, value in sorted(flags.items()) if value is not False and value is not None]


def digest(path, check=None):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(8 * 1024 * 1024), b""):
            if check:
                check()
            sha.update(piece)
    return sha.hexdigest()


def model_files(root):
    # Record and guard file identity without re-reading tens of GB of weights per leg.
    suffixes = {".safetensors", ".bin", ".pt", ".gguf", ".model", ".tiktoken", ".json", ".txt", ".jinja"}
    files = {}
    for p in sorted(root.rglob("*")):
        if p.suffix not in suffixes or not p.is_file():
            continue
        st = p.stat()
        files[str(p.relative_to(root))] = {"path": str(p.resolve()), "size": st.st_size,
                                          "mtime_ns": st.st_mtime_ns}
    return files


class PortRangeExhausted(TuneError):
    """No port in the configured range could start a serving engine."""


class ServingInterrupted(GPUUnavailable):
    """A verified serving process disappeared before its workload finished."""


class _PortInUse(TuneError):
    """The loopback address already belongs to another listener."""


class Runner:
    engine_dir = "python"
    import_probe = IMPORT_PROBE
    service_check = None

    def __init__(self, cfg, project, root, control=None):
        self.cfg, self.project, self.root = cfg, project, root
        self.port = cfg.port
        self.gpus = []
        self.prepared = set()
        self.control = control or Control(root)
        self.monitor = None
        self.ticket = None
        # Scoped child environment, not a security sandbox. In particular no planner key,
        # SSH agent, generic service credentials, inherited PYTHONPATH or preload.
        self.env = {k: v for k, v in os.environ.items() if
                    k in {"HOME", "USER", "LOGNAME", "PATH", "LANG", "TMPDIR",
                          "CUDA_HOME", "CUDA_PATH", "CC", "CXX", "CMAKE_PREFIX_PATH",
                          "CPATH", "LIBRARY_PATH", "TRITON_PTXAS_PATH",
                          "LD_LIBRARY_PATH", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"}
                    or k.startswith("LC_")}
        self.env.pop(cfg.llm.key_env, None)
        self.env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        self.smi = "nvidia-smi"
        self.nsys = "nsys"
        self.ncu = "ncu"

    def _run(self, argv, cwd, env, log, timeout):
        run([str(x) for x in argv], cwd=cwd, env=env, log=log, timeout=self.cfg.timeouts[timeout],
            check=self.check, track=self.monitor.owners.track if self.monitor else None)

    def check(self):
        self.control.check()
        if self.ticket is not None:
            self.monitor.check(self.ticket)
        if self.service_check is not None:
            self.service_check()

    def guarded(self, label, path, fn, *, service_retries=0):
        """Run one measurement atomically with respect to observed GPU occupancy."""
        if self.ticket is not None:
            raise TuneError("nested GPU measurement group")
        retries = 0
        while True:
            self.ticket = self.monitor.wait_clean(label)
            out = fresh(path)
            evidence = {"gpu_uuids": [d["uuid"] for d in getattr(self, "gpus", [])], "group": label, "session": self.control.session, "started_at": now(),
                        "epoch": self.ticket, "state": "in_progress"}
            write_json(out / "evidence.json", evidence)
            self.control.event("measuring", group=label, leg=None, workload=None, message="", state="running")
            try:
                self.monitor.barrier(self.ticket)
                try:
                    value = fn(out)
                except (TuneError, OSError) as error:
                    if isinstance(error, ServingInterrupted) or not isinstance(
                            error, (Contaminated, GPUUnavailable)):
                        self.monitor.barrier(self.ticket)  # contamination is not a candidate rejection
                    raise
                self.monitor.barrier(self.ticket)
                self.control.check()
            except Contaminated as error:
                write_json(out / "evidence.json", {**evidence, "state": "discarded", "reason": str(error)})
                self.control.event("measurement-discarded", group=label, message=str(error))
                if not error.foreign_activity:
                    retries += 1
                    limit = self.cfg.gpu_watch.max_retries
                    if limit and retries > limit:
                        raise GPUUnavailable(f"GPU monitor retry budget reached for {label}") from error
            except ServingInterrupted as error:
                write_json(out / "evidence.json", {**evidence, "state": "interrupted", "reason": str(error)})
                if not service_retries:
                    raise
                service_retries -= 1
                self.control.event("service-interrupted", group=label, message=str(error))
            except (KeyboardInterrupt, TuneError, OSError) as error:
                write_json(out / "evidence.json", {**evidence, "state": "interrupted" if isinstance(
                    error, KeyboardInterrupt) else "failed", "reason": str(error)})
                raise
            else:
                write_json(out / "evidence.json", {**evidence, "state": "clean", "finished_at": now()})
                return value, out
            finally:
                self.ticket = None

    @contextmanager
    def gpu_reservation(self, pinned=()):
        if platform.system() != "Linux":
            raise TuneError("doctor/run need a Linux L20/H20 worker. Use unittest for CPU-only validation.")
        smi = shutil.which(self.smi, path=self.env.get("PATH"))
        if not smi:
            raise TuneError(f"missing required command: {self.smi}")
        # Use the same executable for inventory and occupancy after activating the venv.
        self.smi = smi
        for name in ("git", *((self.nsys,) if self.cfg.profile.enabled else ())):
            if not shutil.which(name, path=self.env.get("PATH")):
                raise TuneError(f"missing required command: {name}")
        if not self.cfg.python.is_file() or not os.access(self.cfg.python, os.X_OK):
            raise TuneError(f"configured Python is not executable: {self.cfg.python}")
        if not self.cfg.model_path.is_dir() or not (self.cfg.model_path / "config.json").is_file():
            raise TuneError("model_path must be a local model snapshot with config.json")
        log = self.root / "gpu_inventory.csv"
        self._run([self.smi, f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
                  self.root, self.env, log, "doctor")
        inv = [dict(zip(GPU_FIELDS.split(","), [x.strip() for x in row]))
               for row in csv.reader(io.StringIO(log.read_text(encoding="utf-8"))) if len(row) == 7]
        self.inventory = sorted(inv, key=lambda d: d["pci.bus_id"].lower())
        by_key = {d[k].lower(): d for d in inv for k in ("index", "uuid")}
        allowed = {d["uuid"] for d in inv}
        inherited_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if inherited_mask is not None:
            # CUDA ordinals are not necessarily nvidia-smi indices. Only map them when
            # the scheduler explicitly used PCI bus order; full UUIDs are unambiguous.
            mask = []
            for token in inherited_mask.split(","):
                token = token.strip()
                if token.isdecimal() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
                    index = int(token)
                    if index < len(self.inventory):
                        mask.append(self.inventory[index]["uuid"])
                        continue
                elif token.startswith("GPU-") and token.lower() in by_key:
                    mask.append(by_key[token.lower()]["uuid"])
                    continue
                raise TuneError("ambiguous CUDA_VISIBLE_DEVICES; use the allocation's full GPU UUIDs "
                                "or an explicit PCI_BUS_ID ordinal mask")
            allowed = set(mask)

        def eligible(dev):
            return (dev["uuid"] in allowed
                    and re.search(rf"(?:^|\s){self.cfg.gpu_product}(?:\s|$|-)", dev["name"])
                    and re.fullmatch(r"GPU-[0-9A-Fa-f-]+", dev["uuid"])
                    and dev["compute_cap"] == ARCH[self.cfg.gpu_product])

        partner = getattr(self, "kernel_runner", None)
        needed = self.cfg.gpu_count + int(partner is not None)
        requested = pinned or (self.cfg.gpus + partner.cfg.gpus if partner else self.cfg.gpus)
        if requested:
            if len(requested) != needed:
                raise TuneError(f"expected {needed} GPU selectors, got {len(requested)}")
            pool = []
            for selector in requested:
                dev = by_key.get(selector.lower()) if isinstance(selector, str) else None
                if dev is None:
                    raise TuneError(f"GPU {selector!r} not found in nvidia-smi inventory; check nvidia-smi -L")
                if dev["uuid"] not in allowed:
                    raise TuneError(f"GPU {selector!r} ({dev['uuid']}) is outside CUDA_VISIBLE_DEVICES; "
                                    "choose a GPU from the job allocation")
                if not eligible(dev):
                    raise TuneError(f"GPU {selector!r} is {dev['name']} (compute {dev['compute_cap']}), "
                                    f"expected {self.cfg.gpu_product} (compute {ARCH[self.cfg.gpu_product]})")
                pool.append(dev)
        else:
            pool = [dev for dev in self.inventory if eligible(dev)]
            if len(pool) < needed:
                raise TuneError(f"not enough verified, visible {self.cfg.gpu_product} devices (need {needed})")
        if len({d["uuid"] for d in pool}) != len(pool):
            raise TuneError("two selectors resolved to the same physical GPU")
        if not requested:
            try:
                initial = snapshot(self.smi, self.env, [d["uuid"] for d in pool], self.cfg.gpu_watch.query_timeout_s)
                pool.sort(key=lambda d: bool(initial[d["uuid"]]["processes"]))
            except TuneError:
                pass  # Ownership monitor below must establish visibility before any GPU work.
        self.cfg.lock_dir.mkdir(parents=True, exist_ok=True)
        waited = False
        while True:
            self.control.check()
            with ExitStack() as stack:
                selected = []
                for dev in pool:
                    uuid = dev["uuid"]
                    lock = (self.cfg.lock_dir / (uuid + ".lock")).open("a+")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        if requested:
                            break
                        continue
                    stack.enter_context(lock)
                    selected.append(dev)
                    if len(selected) == needed:
                        break
                if len(selected) == needed:
                    groups = [(self, selected)] if not partner else [(self, selected[:1]), (partner, selected[1:])]
                    for worker, devices in groups:
                        worker.inventory = self.inventory
                        worker.smi = self.smi
                        worker.gpus = devices
                        ids = [d["uuid"] for d in devices]
                        worker.env.update(CUDA_VISIBLE_DEVICES=",".join(ids),
                                          PATH=str(worker.cfg.python.parent) + os.pathsep + worker.env.get("PATH", os.defpath))
                        write_json(worker.root / "gpus.json", devices)
                        worker.monitor = stack.enter_context(Monitor(worker.cfg.gpu_watch,
                            lambda w=worker, u=ids: snapshot(w.smi, w.env, u, w.cfg.gpu_watch.query_timeout_s),
                            worker.root / "gpu_status.json", worker.control))
                    label = ", ".join(f"{d['index']} ({d['uuid']})" for d in selected)
                    self.control.event("gpu-reserved", gpu_uuids=[d["uuid"] for d in selected], state="running",
                                       message=f"nvidia-smi index and UUID: {label}")
                    if partner:
                        mapping = {"serving": selected[0]["uuid"], "kernel": selected[1]["uuid"]}
                        write_json(self.root / "gpu_roles.json", mapping)
                        self.control.event("gpu-roles", message=str(mapping))
                    try:
                        yield
                    finally:
                        for worker, _ in groups:
                            worker.monitor = None
                    return
            if not waited:
                self.control.event("waiting-gpu-lock", state="waiting_gpu", message="another tuning process holds a GPU lock")
                waited = True
            self.control.wait(min(self.cfg.gpu_watch.poll_s, 1))

    def checkout_env(self, rev, caches):
        caches.mkdir(parents=True, exist_ok=True)
        roots = [str(rev.path / rel) for rel in self.cfg.built_pythonpaths]
        env = dict(self.env, PYTHONPATH=os.pathsep.join([str(rev.path / self.engine_dir), *roots]),
                   TRITON_CACHE_DIR=str(caches / "triton"),
                   CUDA_CACHE_PATH=str(caches / "cuda"),
                   TORCH_EXTENSIONS_DIR=str(caches / "torch"),
                   TORCHINDUCTOR_CACHE_DIR=str(caches / "inductor"),
                   XDG_CACHE_HOME=str(caches / "xdg"),
                   TUNE_SOURCE_PYTHON=str(rev.path / self.engine_dir),
                   TUNE_VISIBLE_GPU_COUNT=str(len(self.gpus)),
                   TUNE_COMPUTE_CAP=ARCH[self.cfg.gpu_product],
                   TUNE_BUILT_ROOTS=os.pathsep.join(roots))
        return env

    def frozen_command(self, argv):
        # A model patch may change its allowed kernel code, never the harness.
        for arg in argv:
            if arg.startswith("/"):
                p = Path(arg)
                if p in self.frozen_inputs:
                    self.check_input(p)

    def expand(self, command, rev, out):
        replacements = {"{python}": str(self.cfg.python), "{project}": str(self.project),
                        "{worktree}": str(rev.path), "{out}": str(out), "{base_url}": self.base_url,
                        "{model}": str(self.cfg.model_path), "{config_dir}": str(self.cfg.config_dir)}
        return [re.sub(r"\{(?:python|project|worktree|out|base_url|model|config_dir)\}", lambda m: replacements[m[0]], arg)
                for arg in command]

    def _clean(self, rev):
        if (git(rev.path, "rev-parse", "HEAD").strip() != rev.commit
                or git(rev.path, "status", "--porcelain", "--untracked-files=no").strip()):
            raise TuneError(f"tracked source differs from evaluated commit {rev.commit}")

    def prepare(self, rev):
        caches = self.root / "cache" / rev.id
        env = self.checkout_env(rev, caches)
        if (rev.id, rev.commit) not in self.prepared:
            self._clean(rev)
            if self.cfg.build:
                self._run(self.expand(self.cfg.build, rev, caches), rev.path, env, caches / "build.log", "build")
                for rel in self.cfg.built_pythonpaths:
                    p = rev.path / rel
                    if p.resolve() != p or not p.is_dir():
                        raise TuneError(f"build did not produce a local directory at {p}")
            self._run([self.cfg.python, "-c", self.import_probe], rev.path, env, caches / "imports.log", "doctor")
            self._clean(rev)
            self.prepared.add((rev.id, rev.commit))
        return env

    def doctor_engine(self, anchor, env, preflight):
        cmds = [
            ("server", [self.cfg.python, "-m", "sglang.launch_server", "--help"]),
        ]
        serving = [w for w in all_cases(self.cfg) if not w.mlperf]
        if serving:
            cmds.append(("bench", [self.cfg.python, "-m", self.cfg.bench_module, "--help"]))
        if self.cfg.profile.enabled:
            cmds.extend([("nsys", [self.nsys, "--version"]),
                         ("nsys-profile", [self.nsys, "profile", "--help"])])
        for name, argv in cmds:
            self._run(argv, anchor.path, env, preflight / f"{name}.log", "doctor")
        matches = lambda name: set(re.findall(r"--[a-z][a-z0-9-]*",
                                               (preflight / f"{name}.log").read_text(encoding="utf-8")))
        server_flags = matches("server")
        required = {"--model-path", "--host", "--port", "--tp-size", *self.cfg.flags}
        required.update(k for sweep in self.cfg.sweeps.values() for k in sweep)
        if required - server_flags:
            raise TuneError(f"pinned server is missing flags: {sorted(required - server_flags)}")
        required_bench = {"--backend", "--base-url", "--model", "--tokenizer", "--dataset-name",
                          "--num-prompts", "--max-concurrency", "--request-rate", "--disable-tqdm",
                          "--seed", "--output-file", "--warmup-requests"}
        if any(w.dataset is None for w in serving):
            required_bench |= {"--tokenize-prompt", "--random-input-len",
                               "--random-output-len", "--random-range-ratio"}
            if not re.search(r"\brandom-ids\b", (preflight / "bench.log").read_text(encoding="utf-8")):
                raise TuneError("pinned bench has no random-ids dataset")
        if any(w.dataset for w in serving):
            required_bench |= {"--dataset-path", "--sharegpt-output-len"}
        if any(w.flush_cache for w in serving):
            required_bench.add("--flush-cache")
        if serving and required_bench - matches("bench"):
            raise TuneError(f"bench module missing flags: {sorted(required_bench - matches('bench'))}")
        if self.cfg.profile.enabled:
            required_nsys = {"--trace", "--sample", "--cpuctxsw", "--cuda-graph-trace", "--capture-range",
                             "--capture-range-end", "--trace-fork-before-exec", "--kill", "--output"}
            if required_nsys - matches("nsys-profile"):
                raise TuneError(f"nsys missing options: {sorted(required_nsys - matches('nsys-profile'))}")
        return {}

    def doctor(self, anchor, preflight):
        env = self.prepare(anchor)
        engine_info = self.doctor_engine(anchor, env, preflight)
        serving = [w for w in all_cases(self.cfg) if not w.mlperf]
        self.specs = {}
        fingerprint_files = set()
        for arg in self.expand(self.cfg.build, anchor, preflight):
            build_input = Path(arg)
            if build_input.is_absolute() and build_input.is_file() and build_input != self.cfg.python and anchor.path not in build_input.parents:
                fingerprint_files.add(build_input)
        for task in self.cfg.tasks:
            for file in task.files:
                path = anchor.path / file
                if not path.is_file() or path.resolve() != path:
                    raise TuneError(f"kernel task {task.id}: file absent or symlink: {file}")
            for action in task.manual_actions:
                if not action.is_file():
                    raise TuneError(f"kernel task {task.id}: manual action absent: {action}")
                fingerprint_files.add(action)
            for command in (task.evaluator, task.ncu_command):
                for arg in self.expand(command, anchor, preflight):
                    p = Path(arg)
                    if p.is_absolute() and p.is_file() and p != self.cfg.python and anchor.path not in p.parents:
                        fingerprint_files.add(p)
            if task.shape_spec:
                raw = task.shape_spec.read_bytes()
                if len(raw) > 50_000:
                    raise TuneError(f"kernel task {task.id}: shape spec too large")
                specs = obj(strict_json(raw.decode("utf-8")), "shape spec", task.shapes, task.shapes)
                frozen = preflight / f"shapes-{task.id}.json"
                frozen.write_bytes(raw)
                self.specs[task.id] = {"data": specs, "path": str(frozen),
                                       "sha256": hashlib.sha256(raw).hexdigest()}
        if self.cfg.benchmark_manifest:
            fingerprint_files.add(self.cfg.benchmark_manifest)
        for workload in all_cases(self.cfg):
            if workload.dataset and not workload.dataset.is_file():
                raise TuneError(f"local ShareGPT dataset not found: {workload.dataset}")
            if workload.prompts:
                fingerprint_files.add(workload.prompts)
            if workload.mlperf:
                fingerprint_files.update(workload.mlperf.inputs)
                for command in (workload.mlperf.argv, workload.mlperf.confirmation_argv, workload.mlperf.profile_argv):
                    if command:
                        expanded = self.expand(command, anchor, preflight)
                        exe = expanded[0]
                        if not shutil.which(exe, path=env.get("PATH")):
                            raise TuneError(f"{workload.id}: LoadGen harness executable not found: {exe}")
                        for arg in expanded:
                            p = Path(arg)
                            if p.is_absolute() and p.is_file() and p != self.cfg.python and anchor.path not in p.parents:
                                fingerprint_files.add(p)
        datasets = {w.id: {"path": str(w.dataset), "sha256": digest(w.dataset, self.check)}
                    for w in serving if w.dataset}
        self.frozen_inputs = {}
        for path in sorted(fingerprint_files):
            if not path.is_file():
                raise TuneError(f"declared experiment input is missing: {path}")
            stamp = self.file_stamp(path)
            sha = digest(path, self.check)
            if self.file_stamp(path) != stamp:
                raise TuneError(f"experiment input changed while hashing: {path}")
            self.frozen_inputs[path] = {**stamp, "sha256": sha}
        self.model_files = model_files(self.cfg.model_path)
        write_json(preflight / "model_files.json", self.model_files)
        packages = strict_json((self.root / "cache" / anchor.id / "imports.log").read_text().splitlines()[-1])
        signature = {
            "engine": self.cfg.engine, "engine_info": engine_info,
            "source_commit": anchor.commit, "model_path": str(self.cfg.model_path),
            "model_config_sha256": digest(self.cfg.model_path / "config.json"),
            "model_files": self.model_files, "gpus": self.gpus,
            "datasets": datasets, "nsys_enabled": self.cfg.profile.enabled,
            "shape_specs": {k: v["sha256"] for k, v in self.specs.items()},
            "files": {str(p): v for p, v in self.frozen_inputs.items()},
            "ncu_available": bool(shutil.which(self.ncu, path=self.env.get("PATH"))),
            "source": str(self.cfg.source_repo), "python": str(self.cfg.python),
            "versions": {k: v for k, v in packages.items() if k not in {"sglang", "engine_source"}},
            "nsys_version": (preflight / "nsys.log").read_text().strip() if self.cfg.profile.enabled else None,
        }
        if self.cfg.llm.skills:
            from .tuning_skills import load_skills

            guidance = load_skills(self.cfg.llm.skills)
            write_json(preflight / "tuning_skills.json", guidance)
            signature["tuning_skills_sha256"] = digest(preflight / "tuning_skills.json")
        write_json(preflight / "inputs.json", signature)
        self.dataset_digests = datasets
        self.bench_client = (anchor, env)
        return signature

    @staticmethod
    def file_stamp(path):
        st = path.stat()
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "realpath": str(path.resolve())}

    def check_input(self, path):
        frozen = self.frozen_inputs.get(path)
        if frozen is None or self.file_stamp(path) != {k: v for k, v in frozen.items() if k != "sha256"}:
            raise Paused(f"frozen experiment input was changed: {path}")

    @staticmethod
    def _available(port):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                s.listen(1)
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    raise _PortInUse(f"loopback port {port} is already in use") from exc
                raise TuneError(f"cannot check loopback port {port}: {exc}") from exc

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    def _startup_port_conflict(self, error, attempt):
        return bool(re.search(r"address already in use|EADDRINUSE", str(error), re.IGNORECASE))

    @contextmanager
    def server(self, rev, flags, out, *, capture=False, diagnostic=False):
        """Reuse the last serving port and advance only on a listener conflict."""
        first = preferred = self.port
        last = min(65535, self.cfg.port + self.cfg.port_search_span)
        launched = False
        try:
            for port in range(first, last + 1):
                self.check()
                try:
                    self._available(port)
                except _PortInUse as exc:
                    self.control.event("port-unavailable", message=str(exc), port=port)
                    continue
                self.port = port
                attempt = out / f"port-{port}" if launched else out
                launched = True
                with ExitStack() as stack:
                    try:
                        session = stack.enter_context(self._server_attempt(
                            rev, flags, attempt, capture=capture, diagnostic=diagnostic))
                    except (GPUUnavailable, Contaminated):
                        raise
                    except TuneError as exc:
                        # The engine's own cleanup has already run. A listener that
                        # remains can be a competing launch between probe and bind.
                        self.check()
                        try:
                            self._available(port)
                        except _PortInUse:
                            pass
                        else:
                            if not self._startup_port_conflict(exc, attempt):
                                raise
                        self.control.event("port-unavailable", port=port,
                                           message=f"loopback port {port} conflicted during startup; see {attempt}")
                        continue
                    write_json(out / "endpoint.json", {"port": port, "url": self.base_url,
                                                       "startup_artifacts": str(attempt)})
                    preferred = port
                    if port != first:
                        self.control.event("port-fallback", port=port,
                                           message=f"serving on loopback port {port} (previous {first})")
                    yield session
                    return
            raise PortRangeExhausted(f"no available loopback serving port in {first}–{last}")
        finally:
            self.port = preferred

    def effective_flags(self, flags):
        return {k: v for k, v in flags.items() if v is not False and v is not None}

    def delivery_argv(self, flags):
        return self.launch_argv(flags)

    def delivery_checks(self):
        return ""

    def launch_argv(self, flags):
        return [str(self.cfg.python), "-m", "sglang.launch_server", "--host", "127.0.0.1",
                "--port", str(self.port), "--model-path", str(self.cfg.model_path),
                "--tp-size", str(self.cfg.gpu_count),
                *flag_argv(flags)]

    def _api(self, endpoint, body=None, timeout=None):
        return http(self.base_url + endpoint, body=body, timeout=timeout or self.cfg.timeouts["http"],
                    local=True, check=self.check)

    def _check_service(self, proc):
        status = proc.poll()
        if status is not None:
            raise ServingInterrupted(f"serving launcher exited ({status}) during measurement")

    @contextmanager
    def _server_attempt(self, rev, flags, out, *, capture=False, diagnostic=False):
        out.mkdir(parents=True, exist_ok=True)
        env = self.prepare(rev)
        if model_files(self.cfg.model_path) != self.model_files:
            raise Paused("model snapshot files changed after preflight")
        self.check()
        self._clean(rev)
        argv = self.launch_argv(flags)
        if capture:
            argv = [self.nsys, "profile", "--trace=cuda,nvtx,osrt" if diagnostic else "--trace=cuda,nvtx",
                    "--sample=none", "--cpuctxsw=none",
                    "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
                    "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--kill=sigterm",
                    "--output", str(out / "capture"), *argv]
        write_json(out / "launch.json", {"argv": argv, "revision": rev.commit, "flags": flags})
        with ExitStack() as shutdown, process(
                argv, cwd=rev.path, env=env, log=out / "server.log", track=self.monitor.owners.track) as p:
            try:
                expiry = time.monotonic() + self.cfg.timeouts["startup"]
                while True:
                    self.check()
                    if p.poll() is not None:
                        if p.returncode < 0 and not capture:
                            self._check_service(p)
                        raise TuneError(f"SGLang exited before readiness: {tail(out / 'server.log')}")
                    try:
                        self._api("/health", timeout=2)
                        self._check_service(p)
                        break
                    except (Contaminated, ServingInterrupted):
                        raise
                    except TuneError as exc:
                        if time.monotonic() >= expiry:
                            raise TuneError(f"SGLang readiness timeout; see {out / 'server.log'}: {exc}") from exc
                        self.control.wait(0.25, self.check)
                yield p
            finally:
                shutdown.enter_context(self.monitor.retire_engine())
                # Let Nsight stop the profiled target (including children it launched),
                # before the generic process-group cleanup. Ctrl+C is Nsight's normal shutdown.
                if capture and p.poll() is None:
                    try:
                        p.send_signal(signal.SIGINT)
                        p.wait(timeout=8)
                    except (ProcessLookupError, PermissionError, TimeoutExpired):
                        pass
        self._clean(rev)

    def parity(self, out):
        rows = []
        for idx, prompt in enumerate(self.cfg.parity_prompts):
            result = strict_json(self._api("/generate", {
                "text": prompt, "stream": False, "sampling_params": {
                    "temperature": 0, "max_new_tokens": self.cfg.parity_tokens, "ignore_eos": True,
                },
            }).decode("utf-8"))
            ids = result.get("output_ids") if isinstance(result, dict) else None
            if (not isinstance(ids, list) or len(ids) != self.cfg.parity_tokens
                    or any(type(i) is not int or i < 0 for i in ids)):
                raise TuneError(f"greedy probe {idx} missing full output_ids")
            rows.append(ids)
        write_json(out / "parity.json", rows)
        return rows

    def bench(self, w, out, *, requests=None, warmup=None):
        anchor, env = self.bench_client  # immutable client even when serving code changes
        out.mkdir(parents=True, exist_ok=True)
        n = requests or w.requests
        argv = [str(self.cfg.python), "-m", self.cfg.bench_module, "--backend", "sglang",
                "--base-url", self.base_url, "--model", str(self.cfg.model_path),
                "--tokenizer", str(self.cfg.model_path), "--num-prompts", str(n),
                "--max-concurrency", str(min(n, w.concurrency)), "--request-rate", str(w.rate),
                "--seed", str(w.seed), "--warmup-requests", str(w.warmup if warmup is None else warmup),
                "--disable-tqdm", "--output-file", str(out / "bench.jsonl")]
        if w.flush_cache:
            argv.append("--flush-cache")
        if w.dataset is None:
            argv += ["--dataset-name", "random-ids", "--tokenize-prompt",
                     "--random-input-len", str(w.input_len), "--random-output-len", str(w.output_len),
                     "--random-range-ratio", "1"]
        else:
            if digest(w.dataset, self.check) != self.dataset_digests[w.id]["sha256"]:
                raise Paused(f"{w.id}: dataset changed after preflight")
            argv += ["--dataset-name", "sharegpt", "--dataset-path", str(w.dataset),
                     "--sharegpt-output-len", str(w.output_len)]
        write_json(out / "client.json", {"argv": argv, "revision": anchor.commit})
        self._run(argv, anchor.path, {**env, "CUDA_VISIBLE_DEVICES": ""}, out / "bench.log", "bench")
        self._clean(anchor)
        sample = serving_sample(out / "bench.jsonl", w, n)
        write_json(out / "sample.json", sample)
        return sample

    def mlperf_environment(self):
        return {"TUNE_ENGINE": "sglang"}

    def mlperf(self, w, out, *, short=False, for_profile=False):
        w_spec = w.mlperf
        for p in w_spec.inputs:
            self.check_input(p)
        anchor, env = self.bench_client
        out.mkdir(parents=True, exist_ok=True)
        cmd = (w_spec.profile_argv or w_spec.confirmation_argv or w_spec.argv) if for_profile else (
            (w_spec.confirmation_argv or w_spec.argv) if short else w_spec.argv)
        argv = self.expand(cmd, anchor, out)
        self.frozen_command(argv)
        write_json(out / "client.json", {"backend": "mlperf", "argv": argv, "revision": anchor.commit,
                                         "scenario": w_spec.scenario, "confirmation": short, "profile": for_profile})
        self._run(argv, anchor.path, {**env, "CUDA_VISIBLE_DEVICES": "", "TUNE_BASE_URL": self.base_url,
                                     "TUNE_MLPERF_SCENARIO": w_spec.scenario, **self.mlperf_environment()}, out / "mlperf_harness.log", "bench")
        self._clean(anchor)
        self.frozen_command(argv)
        sample = read_mlperf(out, w_spec.scenario, diagnostic=for_profile)
        for p in w_spec.inputs:
            self.check_input(p)
        write_json(out / "sample.json", sample)
        return sample

    def _serving_case(self, candidate, w, out, leg, *, short, final):
        requests = w.requests
        if not w.mlperf and short and not self.cfg.double_check_workloads:
            requests = min(w.requests, max(w.concurrency, self.cfg.policy.aba_requests))
        workload_details = f"LoadGen {w.mlperf.scenario}" if w.mlperf else (
            f"requests={requests} concurrency={w.concurrency} warmup={w.warmup}")
        self.control.event("bench-leg", variant=candidate.name, leg=leg, workload=w.id,
                           message=f"{candidate.name} | starting server | {workload_details}")
        try:
            with self.server(candidate.rev, candidate.flags, out) as instance:
                self.service_check = lambda: self._check_service(instance)
                self.control.event("bench-running", variant=candidate.name, leg=leg, workload=w.id,
                                   message=f"{candidate.name} | server ready on port {self.port} | {workload_details}")
                if w.mlperf:
                    sample = self.mlperf(w, out, short=short)
                else:
                    sample = self.bench(w, out, requests=requests)
                probe = self.parity(out) if w.id == case_primary(self.cfg, final=final, short=short) else None
                self.check()
                self.monitor.barrier(self.ticket)
        finally:
            self.service_check = None
        self.control.event("bench-done", variant=candidate.name, leg=leg, workload=w.id,
                           message=f"{candidate.name} | completed={sample['completed']}")
        return sample, probe

    @staticmethod
    def clean_search_receipt(source, identity, *, require_probe=False):
        try:
            receipt = strict_json(source.read_bytes())
            if "reused_from" in receipt or canonical(receipt["identity"]) != canonical(identity):
                return None
            artifact = receipt["artifact"]
            workload = re.escape(identity["workload"])
            if not re.fullmatch(rf"{workload}(?:-retry-[0-9]+)?", artifact):
                return None
            out = source.parent.parent / artifact
            evidence = strict_json((out / "evidence.json").read_bytes())
            sample, probe = receipt["value"]
            if require_probe and (not probe or probe != strict_json((out / "parity.json").read_bytes())):
                return None
            if (evidence["state"] == "clean" and sample["backend"] == "rsinfer"
                    and re.fullmatch(r"[0-9a-f]{64}", sample["workload_sha256"])
                    and sample == strict_json((out / "sample.json").read_bytes())):
                return receipt
        except (OSError, TuneError, KeyError, TypeError, ValueError):
            pass  # Optional reuse. A missing or unusable receipt requires a fresh leg.
        return None

    def checkpoint_measurement(self, label, path, identity, fn, *, service_retries=0, leg=None,
                               workload=None, reuse_search_from=(), require_probe=False):
        receipt_path = path.parent / ".checkpoints" / f"{path.name}.json"
        if receipt_path.is_file():
            receipt = strict_json(receipt_path.read_bytes())
            if receipt["identity"] != identity:
                raise TuneError(f"measurement checkpoint inputs changed: {receipt_path}")
            self.control.event("measurement-resumed", group=label, leg=leg, workload=workload)
            return receipt["value"]
        for directory in reuse_search_from:
            source = directory / ".checkpoints" / receipt_path.name
            if source == receipt_path:
                continue
            receipt = self.clean_search_receipt(source, identity, require_probe=require_probe)
            if receipt is None and directory == self.root / "baseline":
                # Follow an imported baseline receipt once to its actual cold sample.
                try:
                    link = strict_json(source.read_bytes())
                    prior = (self.root / link["reused_from"]).resolve()
                    run, phase, checkpoints, name = prior.relative_to(self.root.parent).parts
                    if run.startswith("run-") and (phase, checkpoints, name) == ("baseline", ".checkpoints", source.name):
                        receipt = self.clean_search_receipt(prior, identity, require_probe=require_probe)
                        if receipt and receipt["value"] == link["value"]:
                            source = prior
                        else:
                            receipt = None
                except (OSError, TuneError, KeyError, TypeError, ValueError):
                    pass
            if receipt is not None:
                origin = os.path.relpath(source, self.root)
                write_json(receipt_path, {"identity": identity, "value": receipt["value"], "reused_from": origin})
                self.control.event("measurement-reused", group=label, leg=leg, workload=workload,
                                   message=f"search control from {origin}")
                return receipt["value"]
        value, attempt = self.guarded(label, path, fn, service_retries=service_retries)
        write_json(receipt_path, {"identity": identity, "value": value, "artifact": attempt.name})
        return value

    def serving_leg(self, candidate, out, *, short=False, final=False, group=None, workload_ids=None,
                    reuse_search_from=(), baseline_sources=None):
        samples, probe = {}, None
        label = group or f"{candidate.name}-{out.name}"
        # Each cache miss gets an independent cold launch. Completed receipts
        # are usable even before the controller writes its trial journal.
        workloads = cases(self.cfg, final=final, short=short)
        if workload_ids is not None:
            by_id = {w.id: w for w in workloads}
            workloads = tuple(by_id[name] for name in workload_ids)
        if reuse_search_from or baseline_sources:
            self._clean(candidate.rev)
        primary = case_primary(self.cfg, final=final, short=short)
        for w in workloads:
            self.control.check()
            reuse = ()
            if not (w.mlperf or short or final):
                reuse = baseline_sources.get(w.id, ()) if baseline_sources is not None else reuse_search_from
            if reuse and w.prompts:
                self.check_input(w.prompts)
            identity = {"commit": candidate.rev.commit, "flags": candidate.flags,
                        "workload": w.id, "short": short, "final": final}
            samples[w.id], case_probe = self.checkpoint_measurement(
                f"{label}/{w.id}", out / w.id, identity,
                lambda path: self._serving_case(candidate, w, path, out.name, short=short, final=final),
                service_retries=2, leg=out.name, workload=w.id, reuse_search_from=reuse,
                require_probe=w.id == primary)
            if w.id == primary and case_probe is not None:
                probe = case_probe
        return samples, probe

    def trace(self, candidate, w, patterns, out, *, diagnostic=False):
        out.mkdir(parents=True, exist_ok=True)
        with self.server(candidate.rev, candidate.flags, out, capture=True, diagnostic=diagnostic) as p:
            startup = Path(strict_json((out / "endpoint.json").read_bytes())["startup_artifacts"])
            if not w.mlperf:
                self.bench(w, out / "warmup",
                           requests=min(w.requests, max(w.concurrency, self.cfg.profile.warm_requests)))
            self._api("/start_profile", {"activities": ["CUDA_PROFILER"], "output_dir": str(out)})
            try:
                if w.mlperf:
                    load = self.mlperf(w, out / "load", for_profile=True)
                else:
                    n = min(w.requests, max(w.concurrency, self.cfg.profile.requests))
                    load = self.bench(w, out / "load", requests=n, warmup=0)
            except (TuneError, OSError) as exc:
                if isinstance(exc, Contaminated):
                    raise
                try:
                    self._api("/stop_profile", {})
                except TuneError:
                    pass  # Preserve the failed workload as the primary error.
                raise
            self._api("/stop_profile", {})
            expiry = time.monotonic() + self.cfg.timeouts["profile"]
            while True:
                reports = [f for f in startup.glob("capture*.nsys-rep") if f.stat().st_size > 0]
                if len(reports) == 1:
                    break
                if len(reports) > 1 or p.poll() is not None or time.monotonic() >= expiry:
                    raise TuneError(f"expected one .nsys-rep; check CUDA_PROFILER and {startup / 'server.log'}")
                self.control.wait(0.2, self.check)
        db = out / "trace.sqlite"
        self._run([self.nsys, "export", "--type=sqlite", "--output", db, reports[0]], candidate.rev.path,
                  self.prepare(candidate.rev), out / "export.log", "profile")
        trace = read_trace(db, patterns, self.cfg.profile.top)
        trace["load"] = {"workload": w.id, "backend": "mlperf" if w.mlperf else "serving",
                         "completed": load["completed"]}
        if w.mlperf:
            trace["load"]["loadgen_validity_instrumented"] = load["validity"]
        write_json(out / "trace.json", trace)
        return trace

    def aka_contract(self, task):
        from .aka_worker import PIN, SDK
        if (self.cfg.engine == "rsinfer" and len(self.gpus) == 1
                and task.id == "qwen35-bf16-linear-projection"
                and task.files == ("engine/kernels/reference/ops.py",)
                and task.evaluator == ("{python}", "{project}/rsinfer_tune/evaluators/rsinfer_bf16_linear.py")
                and task.id in self.specs and (SDK / "aka/__init__.py").is_file()):
            worker = Path(__file__).with_name("aka_worker.py")
            return {"sdk": PIN, "worker": digest(worker),
                    "adapter": digest(worker.parent / "evaluators/aka_linear.py"),
                    "shapes": self.specs[task.id]["sha256"]}

    def export_aka(self, folder, revision):
        receipt = strict_json((folder / ".checkpoints/b2.json").read_bytes())
        evidence = folder / receipt["artifact"] / "aka.json"
        self._run([self.cfg.python, "-I", Path(__file__).with_name("aka_worker.py"),
                   "export", folder / "aka", evidence, revision.path],
                  revision.path, self.prepare(revision), folder / "aka/export.log", "kernel")
        self._clean(revision)

    def evaluate_kernel(self, revision, task, out, *, aka_pair=None):
        out.mkdir(parents=True, exist_ok=True)
        env = self.prepare(revision)
        self.check()
        env.update(TUNE_RESULT_PATH=str(out / "kernel.json"), **self.task_env(revision, task))
        argv = self.expand(task.evaluator, revision, out)
        self.frozen_command(argv)
        command = argv
        if aka_pair:
            anchor, candidate, role = aka_pair
            self._clean(anchor)
            self._clean(candidate)
            command = [self.cfg.python, "-I", Path(__file__).with_name("aka_worker.py"),
                       out.parent / "aka", anchor.path, candidate.path, out, role,
                       max(1, int(self.cfg.timeouts["kernel"]))]
        self._run(command, revision.path, env, out / "evaluator.log", "kernel")
        self.frozen_command(argv)
        self._clean(revision)
        return kernel_sample(out / "kernel.json", revision.commit, task)

    def profile_kernel(self, revision, task, out):
        out.mkdir(parents=True, exist_ok=True)
        if not task.ncu_command or not shutil.which(self.ncu, path=self.env.get("PATH")):
            raise TuneError("ncu or task.ncu_command not configured")
        env = self.prepare(revision)
        env.update(self.task_env(revision, task))
        self.check()
        cmd = [self.ncu, "--target-processes", "all", "--kernel-name-base", "demangled",
               "--kernel-name", f"regex:{task.ncu_kernel_regex}", "--launch-count", "2",
               "--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis",
               "--section", "Occupancy", "--section", "SchedulerStats", "--csv", "--page", "details",
               "--export", str(out / "kernel"),
               "--log-file", str(out / "ncu.csv"), *self.expand(task.ncu_command, revision, out)]
        write_json(out / "command.json", {"argv": cmd, "revision": revision.commit})
        self.frozen_command(cmd)
        self._run(cmd, revision.path, env, out / "ncu.log", "ncu")
        self.frozen_command(cmd)
        self._clean(revision)
        focused = ncu_focus(out / "ncu.csv")
        if not focused:
            raise TuneError(f"NCU returned no matching counters, inspect {out}")
        write_json(out / "counters.json", focused)
        return focused

    def task_env(self, revision, task):
        env = {"TUNE_REVISION": revision.commit, "TUNE_TASK": task.id,
               "TUNE_SHAPES": canonical(task.shapes), "TUNE_WORKTREE": str(revision.path)}
        if task.id in self.specs:
            spec = self.specs[task.id]
            if digest(Path(spec["path"])) != spec["sha256"]:
                raise Paused(f"frozen shape contract changed: {task.id}")
            env["TUNE_SHAPE_SPEC"] = spec["path"]
        return env
