from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from . import knowledge, vendor
from .common import TuneError, strict_json, write_json
from .config import Config, gpu_selectors
from .control import Control, Paused, lease
from .gpu import GPUUnavailable
from .planner import Planner
from .profile import read_trace
from .runner import Runner
from .source import Sources
from .workflow import Campaign

PACKAGE_PARENT = Path(__file__).resolve().parents[1]


def engine_fingerprint():
    sha = hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob("*.py")):
        sha.update(str(p.relative_to(PACKAGE_PARENT)).encode() + b"\0" + p.read_bytes() + b"\0")
    return sha.hexdigest()


@contextmanager
def community_refresh(cfg, root):
    stop = threading.Event()
    worker = None
    if cfg.knowledge.refresh_on_run:
        def check():
            if stop.is_set():
                raise Paused()
        def loop():
            while not stop.is_set():
                try:
                    result = knowledge.sync(cfg.knowledge.directory, check=check)
                    write_json(root / "knowledge_sync.json", result)
                except Paused:
                    return
                except (TuneError, OSError) as error:
                    write_json(root / "knowledge_sync.json", {"error": str(error)})
                stop.wait(900)
        worker = threading.Thread(target=loop, name="tune-knowledge", daemon=True)
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker:
            worker.join(timeout=2)


def execute(args):
    resumed = args.mode == "resume"
    default_engine = getattr(args, "default_engine", None)
    if resumed:
        root = args.run_dir.resolve()
        meta = strict_json((root / "run_meta.json").read_bytes())
        origin = root / "input_config.json"
        raw = origin.read_bytes()
        if (meta.get("format") != Campaign.VERSION or meta.get("kind") != "run"
                or hashlib.sha256(raw).hexdigest() != meta.get("config_sha256")):
            raise TuneError(f"this is not an intact V{Campaign.VERSION} run/config snapshot")
        if meta.get("engine_sha256") != engine_fingerprint():
            raise TuneError("resume requires the same framework code used to create this run")
        project = vendor.project_root(Path(meta["config_directory"]))
        cfg = Config.parse(strict_json(raw), base_dir=meta["config_directory"], pinned_commit=meta["source_commit"],
                           project=project, default_engine=default_engine)
    else:
        origin = args.config.resolve()
        raw = origin.read_bytes()
        project = vendor.project_root(origin.parent)
        config = strict_json(raw)
        cfg = Config.parse(config, base_dir=origin.parent, project=project, default_engine=default_engine)
        if default_engine and cfg.engine != default_engine:
            raise TuneError(f"use a configuration explicitly setting engine={default_engine}")
        if gpu_args := getattr(args, "gpu_selectors", None):
            gpus = gpu_selectors([s.strip() for arg in gpu_args for s in arg.split(",")], "--gpu/--gpus")
            if len(gpus) != cfg.gpu_count:
                raise TuneError(f"--gpu/--gpus needs exactly gpu_count={cfg.gpu_count} selectors (got {len(gpus)})")
            cfg = replace(cfg, gpus=gpus)
            # The effective selection must survive a pause before gpus.json is written.
            effective = {**config, "gpus": list(gpus), "gpu_count": cfg.gpu_count}
            raw = (json.dumps(effective, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{cfg.gpu_product}-{stamp}-", dir=cfg.output_dir))
        (root / "input_config.json").write_bytes(raw)
        write_json(root / "run_meta.json", {"format": Campaign.VERSION, "kind": args.mode,
            "config_directory": str(origin.parent), "config_sha256": hashlib.sha256(raw).hexdigest(),
            "engine_sha256": engine_fingerprint(), "gpu_product": cfg.gpu_product,
            "engine": cfg.engine, "source_commit": cfg.source_commit})
    if default_engine and cfg.engine != default_engine:
        raise TuneError(f"use a configuration explicitly setting engine={default_engine}")
    print(f"Run artifacts: {root}", flush=True)
    with lease(root / ".run.lock"):
        checkpoint = root / "checkpoint.json"
        if resumed and checkpoint.is_file() and strict_json(checkpoint.read_bytes()).get("stage") == "complete":
            print(f"Run already completed. See {root / 'report.md'}")
            return
        control = Control(root, getattr(args, "stop_event", None))
        smoke = args.mode == "doctor" and getattr(args, "smoke", False)
        if cfg.engine == "rsinfer":
            from .rsinfer_backend import RSInferRunner
            runner = RSInferRunner(cfg, project, root, control)
        else:
            runner = Runner(cfg, project, root, control)
        sources = None
        try:
            if smoke and cfg.engine != "rsinfer":
                raise TuneError("doctor --smoke is only available for RSInfer")
            for task in cfg.tasks:
                if task.manual_actions and not cfg.profile.enabled:
                    raise TuneError("manual kernel candidates also require serving profile engagement")
            can_patch = args.mode != "doctor" and cfg.llm.allow_patches
            if can_patch and (not args.allow_model_code or not cfg.tasks or not cfg.profile.enabled):
                raise TuneError("model source edits need --allow-model-code, tasks and enabled profiling")
            if can_patch and (os.getuid() == 0 or os.geteuid() == 0):
                if not getattr(args, "allow_root_model_code", False):
                    raise TuneError("model-generated GPU code is blocked as root; use a non-root user or pass "
                                    "--allow-root-model-code only in an isolated, disposable GPU container")
                control.event("root-model-code-authorized", message=(
                    "WARNING: model-generated code may run with root privileges; "
                    "--allow-root-model-code authorizes this but does not sandbox the code"))
            if cfg.llm.required:
                proof = Planner(cfg.llm, check=control.check).probe()
                write_json(root / "model_check.json", proof)
                control.event("model-ready", message="external model API admitted before reserving GPU")
            pinned = ()
            if resumed and (root / "gpus.json").is_file():
                pinned = tuple(d["uuid"] for d in strict_json((root / "gpus.json").read_bytes()))
            with runner.gpu_reservation(pinned):
                try:
                    control.check()
                    sources = Sources(cfg, root, check=control.check)
                    sig, out = runner.guarded("preflight", root / "preflight", lambda d: runner.doctor(sources.base, d))
                    write_json(root / "doctor.json", {"commit": sources.base.commit, "gpus": sig["gpus"],
                                                     "preflight_dir": str(out)})
                    if args.mode != "doctor":
                        # Freeze model/context data before launching optional network refresh.
                        campaign = Campaign(cfg, sources, runner, root, sig)
                        with community_refresh(cfg, root):
                            campaign.run()
                    else:
                        if smoke:
                            proof, _ = runner.guarded("rsinfer-smoke", root / "smoke", lambda d:
                                runner.smoke(sources.base, d))
                            write_json(root / "smoke.json", proof)
                        control.event("preflight-passed", state="completed", message=(
                            "serving/Identity smoke passed; no promotion evidence" if smoke else
                            "no ranking or benchmark was run"))
                finally:
                    if sources:
                        errors = sources.close()
                        if errors:
                            write_json(root / "cleanup_errors.json", errors)
        except (KeyboardInterrupt, GPUUnavailable) as exc:
            control.event("paused", state="paused", message=str(exc) or "interrupted")
            if args.mode != "doctor":
                module = "rsinfer_tune" if cfg.engine == "rsinfer" else "sglang_tune"
                print(f"Resume: python3 -m {module} resume {str(root)!r}", file=sys.stderr, flush=True)
            raise
        except (TuneError, OSError, ValueError) as exc:
            control.event("failed", state="failed", message=str(exc))
            write_json(root / "failed.json", {"error": str(exc)})
            raise


def is_active(root):
    p = root / ".run.lock"
    if not p.is_file():
        return False
    with p.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def request_stop(root):
    status = strict_json((root / "status.json").read_bytes())
    if not is_active(root) or status["state"] in ("completed", "failed", "paused"):
        raise TuneError("no active controller for this workspace")
    session = status["session"]
    if not isinstance(session, str) or len(session) != 32 or any(c not in "0123456789abcdef" for c in session):
        raise TuneError("invalid controller session ID")
    (root / f"stop-{session}.request").touch()
    print("Stop requested; the worker will interrupt its own tools and keep the checkpoint.")


def show_status(root, watch, event):
    if not (root / "status.json").is_file():
        raise TuneError(f"no run status in {root}")
    previous = None
    while True:
        state = strict_json((root / "status.json").read_bytes())
        active = is_active(root)
        gpu = knowledge.read_optional(root / "gpu_status.json", {})
        checkpoint = knowledge.read_optional(root / "checkpoint.json", {})
        summary = {"run": str(root), **state, "active": active,
                   "checkpoint_stage": checkpoint.get("stage"),
                   "gpu": {k: gpu[k] for k in ("state", "foreign", "error") if k in gpu},
                   "last_gpu_sample": gpu.get("sampled_at")}
        # Don't spam a terminal just because the heartbeat timestamp advanced.
        key = {k: v for k, v in summary.items() if k != "last_gpu_sample"}
        if key != previous or not watch:
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            previous = key
        if not watch or not active or state["state"] in ("failed", "paused", "completed"):
            break
        if event.wait(0.5):
            break


def rsinfer_main():
    return main(prog="rsinfer-tune", default_engine="rsinfer")


def sglang_main():
    return main(prog="sglang-tune", default_engine="sglang")


def main(argv=None, *, prog="rsinfer-tune", default_engine="rsinfer"):
    parser = argparse.ArgumentParser(prog=prog, description="Resumable RSInfer/SGLang tuning on L20/H20")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("doctor", "run", "resume"):
        command = modes.add_parser(mode)
        command.add_argument("run_dir" if mode == "resume" else "config", type=Path)
        command.add_argument("--allow-model-code", action="store_true",
                             help="allow model-authored patches only on a disposable dedicated worker")
        if mode in ("run", "resume"):
            command.add_argument("--allow-root-model-code", action="store_true",
                                 help="additionally authorize model-authored code as root; "
                                      "only use in an isolated, disposable GPU container")
        if mode in ("doctor", "run"):
            command.add_argument("--gpu", "--gpus", dest="gpu_selectors", action="append",
                                 metavar="INDEX_OR_UUID[,..]",
                                 help="override configured gpus with nvidia-smi indices or full GPU UUIDs; "
                                      "comma-separated or repeatable, count must match gpu_count")
        if mode == "doctor":
            command.add_argument("--smoke", action="store_true",
                                 help="also cold-start RSInfer and verify the serving/Identity protocol")
    prepare = modes.add_parser("prepare-scenarios", help="freeze the ShareGPT scenario benchmark for Qwen3.5-9B/L20")
    prepare.add_argument("config", type=Path)
    prepare.add_argument("--dataset", type=Path, required=True, help="local ShareGPT JSON")
    prepare.add_argument("--out", type=Path, required=True, help="new directory for campaign.json and prepared inputs")
    prepare.add_argument("--search-concurrency", type=int, default=10)
    sweep = prepare.add_mutually_exclusive_group()
    sweep.add_argument("--final-concurrencies", help="comma-separated points from the script (default: 20)")
    sweep.add_argument("--full-sweep", action="store_true", help="opt into all 102 final scenario points")
    model = modes.add_parser("model-check", help="check external model API/strict JSON without using GPU")
    model.add_argument("config", type=Path)
    status = modes.add_parser("status", help="read current stage, benchmark leg, GPU occupancy and checkpoint")
    status.add_argument("run_dir", type=Path)
    status.add_argument("--watch", action="store_true")
    stop = modes.add_parser("stop", help="request cooperative stop, retaining a resumable checkpoint")
    stop.add_argument("run_dir", type=Path)
    kb = modes.add_parser("knowledge", help="refresh public repository metadata; never executes community code")
    kb.add_argument("action", choices=("sync", "watch"))
    kb.add_argument("directory", type=Path)
    up = modes.add_parser("upstream", help="inspect or explicitly stage a new RSInfer Git submodule pin")
    up.add_argument("action", choices=("status", "sync"))
    up.add_argument("--ref", default="master", help="RSInfer branch/tag or commit to fetch")
    up.add_argument("--apply", action="store_true", help="checkout and stage the fetched Git link; no auto-commit")
    trace = modes.add_parser("analyze-trace", help="summarize exported Nsight SQLite, no GPU needed")
    trace.add_argument("sqlite", type=Path)
    trace.add_argument("--top", type=int, default=20, choices=range(1, 101), metavar="1..100")
    args = parser.parse_args(argv)
    args.stop_event = threading.Event()
    args.default_engine = default_engine
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def terminate(_signum, _frame):
        args.stop_event.set()

    def check():
        if args.stop_event.is_set():
            raise Paused()

    for sig in previous:
        signal.signal(sig, terminate)
    try:
        if args.mode == "status":
            show_status(args.run_dir.resolve(), args.watch, args.stop_event)
        elif args.mode == "stop":
            request_stop(args.run_dir.resolve())
        elif args.mode == "analyze-trace":
            print(json.dumps(read_trace(args.sqlite, top=args.top), indent=2, ensure_ascii=False))
        elif args.mode == "prepare-scenarios":
            from .scenarios import SCRIPT_CONCURRENCIES, prepare
            cs = SCRIPT_CONCURRENCIES if args.full_sweep else tuple(int(s) for s in (args.final_concurrencies or "20").split(","))
            print(json.dumps(prepare(args.config, args.dataset, args.out, args.search_concurrency, cs, check=check),
                             indent=2, ensure_ascii=False))
        elif args.mode == "model-check":
            cfg = Config.load(args.config, default_engine=default_engine)
            print(json.dumps(Planner(cfg.llm, check=check).probe(), indent=2, ensure_ascii=False))
        elif args.mode == "upstream":
            project = vendor.project_root(Path.cwd())
            value = (vendor.status(project) if args.action == "status" else
                     vendor.update(project, args.ref, apply=args.apply))
            print(json.dumps(value, indent=2, ensure_ascii=False))
        elif args.mode == "knowledge":
            while True:
                result = knowledge.sync(args.directory.resolve(), check=check)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if args.action == "sync" or args.stop_event.wait(900):
                    return int(bool(result["failed"])) if args.action == "sync" else 0
        else:
            execute(args)
        return 0
    except (TuneError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
