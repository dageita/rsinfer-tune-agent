from __future__ import annotations

import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

from .common import TuneError, write_json
from .control import now

ARCH = {"L20": "8.9", "H20": "9.0"}


class Contaminated(TuneError):
    """A polled measurement period is unusable; never count it as a tuning failure."""


class GPUUnavailable(TuneError):
    """An infrastructure wait exhausted its configured limit."""


def snapshot(smi, env, uuids, timeout):
    # The XML process list includes graphics/other on drivers that expose them.
    cmd = [smi, "-q", "-x", "-i", ",".join(uuids)]
    try:
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env=env,
                                timeout=timeout, check=True)
        doc = ET.fromstring(result.stdout)
    except (OSError, subprocess.SubprocessError, ET.ParseError) as exc:
        raise TuneError(f"cannot read GPU occupancy: {exc}") from exc
    seen = {}
    for gpu in doc.findall("gpu"):
        uid = (gpu.findtext("uuid") or "").strip()
        if uid not in uuids:
            continue
        if uid in seen:
            raise TuneError(f"duplicate GPU in monitor output: {uid}")
        mig = (gpu.findtext("mig_mode/current_mig") or "").strip().lower()
        if mig == "enabled":
            raise TuneError(f"MIG is not supported by campaign monitor: {uid}")
        procs = gpu.find("processes")
        if procs is None or (procs.text or "").strip().lower() not in ("", "none", "no running processes found"):
            raise TuneError(f"unavailable or unidentified process list for {uid}")
        processes = []
        for p in procs:
            if p.tag != "process_info":
                raise TuneError(f"unrecognized GPU process on {uid}")
            pid = (p.findtext("pid") or "").strip()
            mode = (p.findtext("type") or "").strip()
            # MPS's server PID does not identify the context's clients.
            if not pid.isdecimal() or int(pid) <= 0 or "M" in mode.split("+"):
                raise TuneError(f"unverifiable GPU owner (MPS/PID) on {uid}")
            processes.append({"pid": int(pid), "type": mode})
        seen[uid] = {"processes": processes,
                     "utilization": gpu.findtext("utilization/gpu_util"),
                     "used_memory": gpu.findtext("fb_memory_usage/used")}
    if set(seen) != set(uuids):
        raise TuneError("monitor output did not cover exactly the reserved GPU UUIDs")
    return seen


def process_identity(pid):
    """Linux /proc: (parent, process group, session, start ticks)."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
        fields = s[s.rfind(")") + 2:].split()
        return tuple(int(fields[i]) for i in (1, 2, 3, 19))
    except (OSError, IndexError, ValueError):
        return None


class Owners:
    def __init__(self):
        self.roots = {}
        self.engine_tokens = set()
        self.lock = threading.Lock()

    @contextmanager
    def track_engine(self, token):
        # An interactive Nsight launch can re-parent native RSInfer's NodeAgent.
        # The per-instance marker is inherited by those processes, not by bench clients.
        exact = ("RSI_TUNE_ENGINE_TOKEN=" + token).encode("ascii")
        with self.lock:
            self.engine_tokens.add(exact)
        try:
            yield
        finally:
            with self.lock:
                self.engine_tokens.discard(exact)

    @contextmanager
    def track(self, proc):
        with self.lock:
            self.roots[proc.pid] = process_identity(proc.pid)
        try:
            yield
        finally:
            with self.lock:
                self.roots.pop(proc.pid, None)

    def owns(self, pid):
        with self.lock:
            roots = dict(self.roots)
            tokens = set(self.engine_tokens)
        value = process_identity(pid)
        if tokens and value is not None:
            try:
                environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                # Check starttime again; a PID can be recycled between /proc reads.
                if tokens.intersection(environment) and process_identity(pid) == value:
                    return True
            except OSError:
                pass
        if pid in roots and roots[pid] == value and value is not None:
            return True
        # Group check also handles cases where an intermediate process was reaped.
        if value is not None and value[1] in roots:
            root = roots[value[1]]
            if root and value[2] == root[2] and value[3] >= root[3]:
                return True
        # Nsight/launch wrappers may create a different process group.
        cur = pid
        for _ in range(48):
            row = process_identity(cur)
            if row is None or row[0] <= 1 or row[0] == cur:
                return False
            cur = row[0]
            if cur in roots:
                return roots[cur] is not None and process_identity(cur) == roots[cur]
        return False


class Monitor:
    def __init__(self, cfg, read, out, control):
        self.cfg, self.read, self.out, self.control = cfg, read, out, control
        self.owners = Owners()
        self.state_lock = threading.Lock()
        self.poll_lock = threading.Lock()
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="sglang-gpu-monitor", daemon=True)
        self.epoch, self.clean, self.last = 0, 0, None
        self.state, self.blockers = "starting", []

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.halt.set()
        self.thread.join(self.cfg.query_timeout_s + 1)

    def poll(self):
        with self.poll_lock:
            error, foreign, devices = None, [], {}
            try:
                devices = self.read()
                for uid, stats in devices.items():
                    for proc in stats["processes"]:
                        if not self.owners.owns(proc["pid"]):
                            foreign.append({"uuid": uid, **proc})
            except (TuneError, OSError) as exc:
                error = str(exc)
            with self.state_lock:
                self.state = "unobservable" if error else "busy" if foreign else "clean"
                self.blockers = foreign
                self.last = time.monotonic()
                if self.state == "clean":
                    self.clean += 1
                else:
                    self.clean = 0
                    self.epoch += 1
                data = {"state": self.state, "foreign": foreign, "error": error, "epoch": self.epoch,
                        "clean_polls": self.clean, "sampled_at": now(), "devices": devices}
            write_json(self.out, data)

    def _loop(self):
        while not self.halt.is_set():
            try:
                self.poll()
            except Exception:
                # The supervisor never authorizes work using a dead monitor heartbeat.
                with self.state_lock:
                    self.state, self.clean = "unobservable", 0
                    self.epoch += 1
            self.halt.wait(self.cfg.poll_s)

    def _fresh(self):
        return self.last is not None and (
            time.monotonic() - self.last <= 2 * self.cfg.poll_s + self.cfg.query_timeout_s)

    def wait_clean(self, group):
        begin = time.monotonic()
        waited = False
        while True:
            self.control.check()
            with self.state_lock:
                if self.clean >= self.cfg.clean_polls and self._fresh() and self.state == "clean":
                    ticket = self.epoch
                    break
                reason = f"{self.state}; foreign PIDs: {[p['pid'] for p in self.blockers]}"
            if not waited:
                self.control.event("waiting-gpu", group=group, state="waiting_gpu", message=reason)
                waited = True
            if self.cfg.wait_timeout_s and time.monotonic() - begin >= self.cfg.wait_timeout_s:
                raise GPUUnavailable(f"GPU readiness timed out: {reason}")
            self.control.wait(min(self.cfg.poll_s, 0.25))
        if waited:
            self.control.event("gpu-ready", group=group, state="running")
        return ticket

    def check(self, ticket):
        with self.state_lock:
            if self.epoch != ticket or self.state != "clean" or not self._fresh():
                raise Contaminated(f"GPU occupancy did not remain clean (epoch {ticket}→{self.epoch}, {self.state})")

    def barrier(self, ticket):
        self.poll()
        self.check(ticket)
