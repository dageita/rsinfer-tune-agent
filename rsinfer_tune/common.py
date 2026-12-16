from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, nullcontext
from pathlib import Path


class TuneError(RuntimeError):
    """A failed contract, command, or measurement."""


class HTTPFailure(TuneError):
    def __init__(self, message, *, retryable):
        super().__init__(message)
        self.retryable = retryable


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append_json(path: Path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(canonical(value) + "\n")


def strict_json(text):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise TuneError(f"duplicate JSON key: {k}")
            result[k] = v
        return result

    def invalid(token):
        raise TuneError(f"not a finite JSON number: {token}")

    def parse_float(token):
        value = float(token)
        return value if math.isfinite(value) else invalid(token)

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=invalid, parse_float=parse_float)
    except (ValueError, RecursionError) as exc:
        raise TuneError(f"invalid JSON: {exc}") from exc


def number(value, label, *, low=0, high=None, integer=False):
    if (type(value) not in (int, float) or (integer and type(value) is not int)
            or (not integer and (abs(value) > 1e100 or not math.isfinite(value)))
            or value < low or (high is not None and value > high)):
        raise TuneError(f"invalid {label}: {value!r}")
    return value


def obj(value, label, allowed=None, required=()):
    if not isinstance(value, dict):
        raise TuneError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(allowed) if allowed is not None else set()
    if missing or unknown:
        raise TuneError(f"{label}: missing={sorted(missing)}, unknown={sorted(unknown)}")
    return value


def string(value, label, limit=4096):
    if (not isinstance(value, str) or not value.strip() or len(value) > limit
            or re.search(r"[\x00\ud800-\udfff]", value)):
        raise TuneError(f"invalid {label}")
    return value


def slug(value, label="id"):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", value):
        raise TuneError(f"invalid {label}: {value!r}")
    return value


def seq(value, label, *, minimum=0, maximum=1000):
    if maximum is None:
        if not isinstance(value, list) or len(value) < minimum:
            raise TuneError(f"{label} must be an array with at least {minimum} entries")
        return value
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise TuneError(f"{label} must be an array ({minimum}–{maximum} entries)")
    return value


def boolean(value, label):
    if type(value) is not bool:
        raise TuneError(f"{label} must be true or false")
    return value


def tail(path: Path, limit=2500):
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - limit))
        return f.read().decode(errors="replace").strip()


def stop_group(proc, grace=3):
    # Group may outlive the parent (launcher failure, spawned TP workers).
    proc.poll()
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        # Some hosts cannot signal a just-exited group. Fall back to the owned
        # launcher PID if it is still running; always reap it below.
        if proc.poll() is None:
            proc.terminate()
    else:
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(0.05)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=grace)


@contextmanager
def process(argv, *, cwd, env, log, track=None, leave_successful_group=False):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as stream:
        try:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            raise TuneError(f"cannot launch {argv[0]}: {exc}") from exc
        stopped = False
        try:
            with (track(proc) if track else nullcontext()):
                try:
                    yield proc
                finally:
                    stopped = True
                    if not leave_successful_group or proc.poll() != 0:
                        stop_group(proc)
        finally:
            # Ownership registration may itself fail; we still own this process.
            if not stopped:
                stop_group(proc)


def run(argv, *, cwd, env, log, timeout, check=None, track=None, leave_successful_group=False):
    with process(argv, cwd=cwd, env=env, log=log, track=track,
                 leave_successful_group=leave_successful_group) as proc:
        try:
            if check is None:
                status = proc.wait(timeout=timeout)
            else:
                end = time.monotonic() + timeout
                while True:
                    check()
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    try:
                        status = proc.wait(timeout=min(remaining, 0.15))
                        check()
                        break
                    except subprocess.TimeoutExpired:
                        continue
        except subprocess.TimeoutExpired as exc:
            raise TuneError(f"{argv[0]} timed out ({timeout}s); see {log}") from exc
        if status:
            raise TuneError(f"{argv[0]} exited {status}; see {log}\n{tail(log)}")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def http(url, *, body=None, headers=None, timeout=10, local=False, limit=2_000_000, check=None):
    if check is not None:
        # Poll cancellation in the caller. urllib has no portable way to interrupt a
        # blocked connect/read without racing another thread's TLS socket. The daemon
        # holds only the bounded request; no GPU/process handles or state mutations.
        from queue import Empty, Queue
        from threading import Thread

        check()
        queue = Queue(1)

        def request():
            try:
                result = http(url, body=body, headers=headers, timeout=timeout, local=local, limit=limit)
                queue.put((True, result))
            except Exception as exc:
                queue.put((False, exc))

        Thread(target=request, daemon=True, name="tune-http").start()
        until = time.monotonic() + timeout
        while True:
            check()
            remaining = until - time.monotonic()
            if remaining <= 0:
                raise HTTPFailure("HTTP wall timeout", retryable=True)
            try:
                ok, result = queue.get(timeout=min(0.15, remaining))
            except Empty:
                continue
            check()
            if ok:
                return result
            raise result
    data = canonical(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    proxies = urllib.request.ProxyHandler({} if local else urllib.request.getproxies())
    try:
        with urllib.request.build_opener(proxies, NoRedirect()).open(req, timeout=timeout) as response:
            data = response.read(limit + 1)
            if len(data) > limit:
                raise TuneError("HTTP response exceeded limit")
            return data
    except urllib.error.HTTPError as exc:
        exc.close()
        raise HTTPFailure(f"HTTP {exc.code} at {req.host}{req.selector}",
                          retryable=exc.code in (408, 425, 429) or 500 <= exc.code <= 599) from exc
    except (OSError, urllib.error.URLError) as exc:
        raise HTTPFailure(f"request failed at {req.host}{req.selector}: {exc}", retryable=True) from exc
