from __future__ import annotations

import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

from .common import TuneError, write_json
from .control import now

ARCH = {"L20": "8.9", "H20": "9.0"}
RETIRE_GRACE_S = 5


class Contaminated(TuneError):
    """A polled measurement period is unusable; never count it as a tuning failure."""

    def __init__(self, message, *, foreign_activity=False):
        super().__init__(message)
        self.foreign_activity = foreign_activity


class GPUUnavailable(TuneError):
    """GPU health or cleanup could not be established."""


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
            processes.append({"pid": int(pid), "type": mode, "used_memory": p.findtext("used_memory")})
        seen[uid] = {"processes": processes,
                     "utilization": gpu.findtext("utilization/gpu_util"),
                     "used_memory": gpu.findtext("fb_memory_usage/used")}
    if set(seen) != set(uuids):
        raise TuneError("monitor output did not cover exactly the reserved GPU UUIDs")
    return seen


def memory_mib(value):
    match = re.fullmatch(r"\s*(\d+)\s*MiB\s*", value or "")
    return int(match[1]) if match else None


def process_identity(pid):
    """Linux /proc: (parent, process group, session, start ticks)."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
        fields = s[s.rfind(")") + 2:].split()
        if fields[0] in ("Z", "X"):
            return None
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
        self.last_busy_epoch = 0
        self.last_busy_reason = ""
        self.recent_allocations = {}
        self.retiring = False
        self.state, self.blockers, self.unattributed = "starting", [], {}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.halt.set()
        self.thread.join(self.cfg.query_timeout_s + 1)

    @contextmanager
    def retire_engine(self):
        # Serialize the transition with NVML snapshots. Keep only allocations
        # positively attributed to this engine while its owners were live.
        with self.poll_lock:
            self.retiring = True
        try:
            yield
        finally:
            with self.poll_lock:
                self.retiring = False
                expires = time.monotonic() + RETIRE_GRACE_S
                for rows in self.recent_allocations.values():
                    for pid, (start, size, until) in rows.items():
                        rows[pid] = (start, size, min(until, expires))

    def _occupancy(self, devices):
        foreign, unattributed, draining = [], {}, {}
        clock = time.monotonic()
        for uid, stats in devices.items():
            live = set()
            rows = self.recent_allocations.setdefault(uid, {})
            ghost_pids = []
            sizes = {}
            for proc in stats["processes"]:
                pid = proc["pid"]
                sizes[pid] = memory_mib(proc.get("used_memory"))
                before = process_identity(pid)
                is_owned = self.owners.owns(pid)
                current = process_identity(pid) if is_owned or pid in rows else before
                if is_owned and current is not None and current == before:
                    live.add(pid)
                    rows[pid] = (current[3], sizes[pid], float("inf"))
                    continue
                previous = rows.get(pid)
                if (current is None and previous and clock <= previous[2]
                        and (sizes[pid] is None or sizes[pid] <= (previous[1] or 0))):
                    ghost_pids.append(pid)
                    if sizes[pid] is None and previous[1] is not None:
                        sizes[pid] = previous[1]
                else:
                    foreign.append({"uuid": uid, **proc})
            # Bound anonymous memory to missing allocations previously seen on
            # this GPU. A live process with a reused PID never gets credit.
            budget = 0
            for pid, (start, size, until) in list(rows.items()):
                if pid in live:
                    continue
                identity = process_identity(pid)
                if (identity is not None and (identity[3] != start or not self.retiring)
                        or clock > until):
                    del rows[pid]
                    continue
                rows[pid] = (start, size, min(until, clock + RETIRE_GRACE_S))
                if pid not in sizes:
                    budget += size or 0
            total = memory_mib(stats.get("used_memory"))
            excess = total - sum(sizes.values()) if total is not None and None not in sizes.values() else 0
            tolerance = self.cfg.unattributed_memory_mib
            if excess > tolerance + budget:
                unattributed[uid] = excess
            elif ghost_pids or excess > tolerance or (self.retiring and live):
                draining[uid] = {"pids": ghost_pids, "unattributed_memory_mib": max(0, excess)}
            else:
                self.recent_allocations[uid] = {pid: row for pid, row in rows.items() if pid in live}
        return foreign, unattributed, draining

    def poll(self):
        with self.poll_lock:
            error, foreign, devices, unattributed, draining = None, [], {}, {}, {}
            try:
                devices = self.read()
                foreign, unattributed, draining = self._occupancy(devices)
            except (TuneError, OSError) as exc:
                error = str(exc)
            with self.state_lock:
                if error:
                    self.state = "unobservable"
                elif foreign or unattributed:
                    self.state = "busy"
                else:
                    self.state = "draining" if draining else "clean"
                self.blockers, self.unattributed = foreign, unattributed
                self.last = time.monotonic()
                if self.state == "clean":
                    self.clean += 1
                else:
                    self.clean = 0
                    if self.state != "draining":
                        self.epoch += 1
                    if self.state == "busy":
                        self.last_busy_epoch = self.epoch
                        observed = {uid: (stats.get("used_memory"), [p["pid"] for p in stats["processes"]])
                                    for uid, stats in devices.items()}
                        self.last_busy_reason = (
                            f"busy epoch {self.epoch}, foreign PIDs={[p['pid'] for p in foreign]}, "
                            f"unattributed MiB={unattributed}, total and visible PIDs={observed}, "
                            f"retiring={self.retiring}")
                data = {"state": self.state, "foreign": foreign, "unattributed_memory_mib": unattributed,
                        "retiring_allocations": draining, "error": error, "epoch": self.epoch,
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
        unobservable_since = None
        last_state = None
        while True:
            self.control.check()
            with self.state_lock:
                state = self.state if self._fresh() else "unobservable"
                if self.clean >= self.cfg.clean_polls and state == "clean":
                    ticket = self.epoch
                    break
                reason = f"{state}; foreign PIDs: {[p['pid'] for p in self.blockers]}"
                if self.unattributed:
                    reason += f"; unattributed memory (MiB): {self.unattributed}"
            if state != last_state:
                self.control.event("waiting-gpu", group=group, state="waiting_gpu", message=reason)
                last_state = state
            # Foreign workloads may legitimately run longer than a monitor health timeout.
            if state == "unobservable":
                clock = time.monotonic()
                if unobservable_since is None:
                    unobservable_since = clock
                if self.cfg.wait_timeout_s and clock - unobservable_since >= self.cfg.wait_timeout_s:
                    raise GPUUnavailable(f"GPU readiness timed out: {reason}")
            else:
                unobservable_since = None
            self.control.wait(min(self.cfg.poll_s, 0.25))
        if last_state is not None:
            self.control.event("gpu-ready", group=group, state="running")
        return ticket

    def check(self, ticket):
        with self.state_lock:
            if self.epoch != ticket or self.state not in ("clean", "draining") or not self._fresh():
                raise Contaminated(
                    f"GPU occupancy did not remain clean (epoch {ticket}→{self.epoch}, {self.state})"
                    + (f" | {self.last_busy_reason}" if self.last_busy_epoch > ticket else ""),
                    foreign_activity=self.last_busy_epoch > ticket)

    def barrier(self, ticket):
        self.poll()
        self.check(ticket)
