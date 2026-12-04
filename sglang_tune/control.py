from __future__ import annotations

import fcntl
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .common import TuneError, append_json, write_json


class Paused(KeyboardInterrupt):
    """A cooperative stop. GPU/model operations unwind, persisted decisions survive."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def lease(path: Path):
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise TuneError(f"another process holds {path}") from exc
        yield


def fresh(path: Path):
    """Create an evidence directory, without ever appending to interrupted outputs."""
    for i in range(1, 10001):
        out = path if i == 1 else path.with_name(f"{path.name}-retry-{i:04d}")
        try:
            out.mkdir(parents=True, exist_ok=False)
            return out
        except FileExistsError:
            continue
    raise TuneError(f"too many retries for {path}")


class Control:
    def __init__(self, root, stop_event=None):
        self.root = root
        self.stop_event = stop_event or threading.Event()
        self.session = uuid.uuid4().hex
        self.status = {"session": self.session, "pid": os.getpid(), "state": "running", "phase": "preflight",
                       "seq": 0, "updated_at": now()}
        write_json(root / "status.json", self.status)

    def check(self):
        request = self.root / f"stop-{self.session}.request"
        if self.stop_event.is_set() or request.is_file():
            raise Paused("stop requested; in-flight evidence will not be reused")

    def event(self, phase, **fields):
        self.status.update(phase=phase, updated_at=now(), seq=self.status["seq"] + 1)
        self.status.update(fields)
        row = {"time": self.status["updated_at"], "session": self.session, "seq": self.status["seq"],
               "phase": phase, **fields}
        append_json(self.root / "events.jsonl", row)
        write_json(self.root / "status.json", self.status)
        details = " ".join(str(fields[k]) for k in ("trial", "group", "leg", "workload") if fields.get(k))
        message = fields.get("message", "")
        print(f"[{phase}] {details} {message}".rstrip(), flush=True)

    def wait(self, seconds, check=None):
        end = time.monotonic() + seconds
        while True:
            self.check()
            if check:
                check()
            left = end - time.monotonic()
            if left <= 0:
                return
            self.stop_event.wait(min(left, 0.2))
