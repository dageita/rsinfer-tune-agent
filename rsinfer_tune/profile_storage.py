"""Retention for regenerable Nsight artifacts. Keep benchmark evidence intact."""
from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from .common import TuneError, strict_json


IDLE_RUN_STATES = {"completed", "failed", "paused"}


def capture_file(name):
    return name.startswith("capture") and name.endswith(".nsys-rep")


def raw_profiles(root):
    if root.is_symlink():
        return
    for directory, children, names in os.walk(root, followlinks=False):
        if "rsinfer-run" in children:
            children.remove("rsinfer-run")
        for name in names:
            if capture_file(name) or name in {"trace.sqlite", "trace.sqlite-wal", "trace.sqlite-shm",
                                               "trace.sqlite-journal"}:
                path = Path(directory) / name
                if not path.is_symlink() and path.is_file():
                    yield path


def compact_profile(root, *, keep_capture=False):
    for path in raw_profiles(root):
        if not (keep_capture and capture_file(path.name)):
            path.unlink(missing_ok=True)


def profile_directories(run):
    yield run / "profiles"
    trials = run / "trials"
    if trials.is_dir() and not trials.is_symlink():
        for trial in trials.iterdir():
            if trial.is_dir() and not trial.is_symlink():
                yield from trial.glob("diagnosis*")
                yield from trial.glob("engagement*")
    final = run / "final"
    if not final.is_symlink():
        yield final / "engagement"


def prune_profiles(runs, older_than_days, *, apply=False):
    if older_than_days < 1 or not runs.is_dir():
        raise TuneError("prune-profiles requires an existing runs directory and at least one day")
    cutoff = time.time() - older_than_days * 86400
    result = {"applied": apply, "older_than_days": older_than_days, "files": 0, "bytes": 0,
              "runs": {}, "skipped_active_or_incomplete": [], "skip_reasons": {}}

    def skip(run, reason):
        result["skipped_active_or_incomplete"].append(str(run))
        result["skip_reasons"][str(run)] = reason

    for run in sorted(runs.glob("run-*")):
        if run.is_symlink() or not (run / "run_meta.json").is_file():
            continue
        lock = run / ".run.lock"
        if lock.is_symlink() or not lock.is_file():
            skip(run, "no verifiable run lock")
            continue
        with lock.open("r") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                skip(run, "run lock is held")
                continue
            status_path = run / "status.json"
            try:
                status = strict_json(status_path.read_bytes()) if not status_path.is_symlink() else None
                state = status.get("state") if isinstance(status, dict) else None
            except (OSError, TuneError):
                state = None
            if not isinstance(state, str) or state not in IDLE_RUN_STATES:
                skip(run, f"run state is {state!r}" if isinstance(state, str) else "run state is unavailable")
                continue
            counts = {"files": 0, "bytes": 0}
            for scope in profile_directories(run):
                for path in raw_profiles(scope):
                    info = path.stat()
                    if info.st_mtime >= cutoff:
                        continue
                    if apply:
                        path.unlink()
                    counts["files"] += 1
                    counts["bytes"] += info.st_size
            if counts["files"]:
                result["runs"][str(run)] = counts
                for key, value in counts.items():
                    result[key] += value
    return result
