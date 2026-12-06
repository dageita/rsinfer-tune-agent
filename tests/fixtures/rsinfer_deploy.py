"""Subprocess fixture for native CLI argument/Identity/evidence wiring, not engine performance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser()
actions = ap.add_subparsers(dest="action", required=True)
s = actions.add_parser("serve")
s.add_argument("model")
for key in ("source", "run", "host", "control-host", "port", "gpus", "served-model-name", "tokenizer",
            "dtype", "max-rows", "max-context", "mem-fraction", "cuda-graph", "timeout"):
    s.add_argument("--" + key)
s.add_argument("--set", action="append", default=[])
s.add_argument("--dry-run", action="store_true")
s = actions.add_parser("control")
s.add_argument("--run", required=True)
s.add_argument("command")
s.add_argument("--source")
s.add_argument("--config", type=json.loads, default={})
s.add_argument("--wait-empty")
s.add_argument("--json", action="store_true")
s.add_argument("--dry-run", action="store_true")
s = actions.add_parser("stop")
s.add_argument("--run", required=True)
s.add_argument("--timeout")
a = ap.parse_args()
root = Path(a.run)
state = root / "fixture-state.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def ident(cfg, source):
    return hashlib.sha256(json.dumps([cfg, str(source)], sort_keys=True).encode()).hexdigest()[:16]


if a.action == "serve":
    config = {"weights.path": a.model, "frontend.model": a.served_model_name, "frontend.http_bind": a.host,
              "frontend.tokenizer_path": a.tokenizer or a.model,
              "frontend.http_port": int(a.port), "model.dtype": a.dtype, "sched.domains": len(a.gpus.split(",")),
              "batch.max_rows": int(a.max_rows), "batch.max_context_len": int(a.max_context),
              "holder.mem_fraction": float(a.mem_fraction), "plan.cuda_graph": a.cuda_graph}
    config.update({k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)})
    save(root / "config.json", config)
    ranks = len(a.gpus.split(","))
    save(root / "topology.json", {"placement": [{"device": int(gpu), "rank": i}
                                                for i, gpu in enumerate(a.gpus.split(","))],
                                 "mesh": {"dims": {"tp": 1} if ranks == 1 else {"dp": ranks}}})
    if a.dry_run:
        sys.exit(0)
    save(state, {"identity": ident(config, a.source), "config": config, "source": a.source, "pid": os.getpid(),
                 "kernel": "gdn_fixture"})
    save(root / "control/control.json", {"control": "tcp://127.0.0.1:22998",
        "result": {"status": "committed", "new_identity": read(state)["identity"]}})

    def shutdown(*_):
        (root / "stopped").touch()
        sys.exit(0)
    signal.signal(signal.SIGTERM, shutdown)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            st = read(state)
            n = request["max_tokens"]
            assert self.path == "/v1/completions" and request["model"] == st["config"]["frontend.model"]
            self.send_response(200)
            self.send_header("x-engine-identity", st["identity"])
            self.end_headers()
            usage = {"completion_tokens": n, "prompt_tokens": len(request["prompt"].split()), "total_tokens":
                     n + len(request["prompt"].split())}
            meta = {"usage": usage, "engine_identities": [st["identity"]], "engine_finish_reason": "length"}
            if not request["stream"]:
                self.wfile.write(json.dumps({"choices": [{"finish_reason": "length", "text": "same"}], **meta}).encode())
                return
            def write(data):
                self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
                self.wfile.flush()
            delay = 0.018 if not st["config"]["sched.overlap"] else 0.002
            for i in range(n):
                time.sleep(delay)
                end = i == n - 1
                write({"choices": [{"finish_reason": "length" if end else None, "text": "x"}],
                       **(meta if end else {})})
            self.wfile.write(b"data: [DONE]\n\n")

    HTTPServer((a.host, int(a.port)), Handler).serve_forever()
elif a.action == "stop":
    if not root.is_dir():
        sys.exit(0)  # No runtime was created if the profiler rejected launch.
    (root / "stop-timeout.txt").write_text(a.timeout)
    if state.is_file() and not (root / "stopped").exists():
        try:
            os.kill(read(state)["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic()+1
        while time.monotonic() < deadline and not (root / "stopped").exists():
            time.sleep(0.01)
else:
    st = read(state)
    if a.command == "status":
        print(json.dumps({"identity": st["identity"], "busy": False, "queued": 0, "recovery_required": False,
                          "procs": [{"proc":"host-a/" + role + "/0", "state": "RUNNING", "local_pid": st["pid"],
                                     "identity": st["identity"]}
                                    for role in ("worker","frontend","sched")]}))
    elif a.command == "logs":
        print(json.dumps({"changes": []}))
    else:
        src, cfg = a.source or st["source"], {**st["config"], **a.config}
        new = ident(cfg, src)
        if a.command == "check":
            print(json.dumps({"candidate": new, "diagnostics": []}))
        elif a.command == "apply":
            if not a.dry_run:
                save(state, {**st, "identity": new, "source": src, "config": cfg})
            print(json.dumps({"result": {"old_identity": st["identity"], "new_identity": new, "change_id": 2,
                                         "status": "planned" if a.dry_run else "committed",
                                         "plan": {"restart_engine": False, "procs": [], "control": None,
                                                  "spawn": [], "stop": [], "topology": None}}}))
