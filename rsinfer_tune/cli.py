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
from . import experiment_history
from .planner import Planner
from .profile import read_trace
from .profile_storage import prune_profiles
from .runner import PortRangeExhausted, Runner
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
    kernel_gpu = getattr(args, "kernel_gpu", None)
    default_engine = getattr(args, "default_engine", None)
    if resumed:
        root = args.run_dir.resolve()
        meta = strict_json((root / "run_meta.json").read_bytes())
        kernel_gpu = meta.get("kernel_gpu")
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
        if cfg.scenario_matrix is not None and not cfg.benchmark_manifest:
            raise TuneError("prepare-scenarios must freeze scenario_matrix before run/doctor")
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
        if kernel_gpu is not None:
            kernel_gpu = gpu_selectors([kernel_gpu])[0]
            if cfg.engine != "rsinfer" or cfg.gpu_count != 1 or len(cfg.gpus) != 1:
                raise TuneError("--kernel-gpu requires single-GPU RSInfer and an explicit --gpu")
            gpu_selectors([*cfg.gpus, kernel_gpu])
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{cfg.gpu_product}-{stamp}-", dir=cfg.output_dir))
        (root / "input_config.json").write_bytes(raw)
        write_json(root / "run_meta.json", {"format": Campaign.VERSION, "kind": args.mode,
            "config_directory": str(origin.parent), "config_sha256": hashlib.sha256(raw).hexdigest(),
            "kernel_gpu": kernel_gpu, "engine_sha256": engine_fingerprint(), "gpu_product": cfg.gpu_product,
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
        partner = None
        if kernel_gpu is not None:
            from .team import attach_kernel_runner
            partner = attach_kernel_runner(runner, kernel_gpu)
        sources = None
        try:
            if cfg.profile.retention_days and args.mode != "doctor":
                try:
                    pruned = prune_profiles(cfg.output_dir, cfg.profile.retention_days, apply=True)
                except (TuneError, OSError) as error:
                    control.event("profile-prune-failed", message=str(error))
                else:
                    if pruned["files"]:
                        control.event("profiles-pruned", files=pruned["files"], bytes=pruned["bytes"],
                                      message=f"removed {pruned['files']} expired raw profile files")
            if smoke and cfg.engine != "rsinfer":
                raise TuneError("doctor --smoke is only available for RSInfer")
            for task in cfg.tasks:
                if task.manual_actions and not cfg.profile.enabled:
                    raise TuneError("manual kernel candidates also require serving profile engagement")
            can_patch = args.mode != "doctor" and cfg.llm.allow_patches
            discovery = cfg.engine == "rsinfer" and bool(cfg.policy.optimization_goal)
            if can_patch and (not args.allow_model_code or not (cfg.tasks or discovery) or not cfg.profile.enabled):
                raise TuneError("model source edits need --allow-model-code, tasks or an RSInfer optimization goal, "
                                "and enabled profiling")
            if can_patch and (os.getuid() == 0 or os.geteuid() == 0):
                if not getattr(args, "allow_root_model_code", False):
                    raise TuneError("model-generated GPU code is blocked as root; use a non-root user or pass "
                                    "--allow-root-model-code only in an isolated, disposable GPU container")
                control.event("root-model-code-authorized", message=(
                    "WARNING: model-generated code may run with root privileges; "
                    "--allow-root-model-code authorizes this but does not sandbox the code"))
            if cfg.benchmark_manifest:
                from .scenarios import verify_workload_plan

                verify_workload_plan(cfg)
            if cfg.llm.required:
                proof = Planner(cfg.llm, check=control.check,
                                trace_dir=root / "model-dialogues" / control.session, event=control.event,
                                retry_transport=args.mode != "doctor").probe()
                write_json(root / "model_check.json", proof)
                control.event("model-ready", message="external model API admitted before reserving GPU")
            pinned = ()
            if resumed and partner and (root / "gpu_roles.json").is_file():
                roles = strict_json((root / "gpu_roles.json").read_bytes())
                pinned = (roles["serving"], roles["kernel"])
            elif resumed and not partner and (root / "gpus.json").is_file():
                pinned = tuple(d["uuid"] for d in strict_json((root / "gpus.json").read_bytes()))
            with runner.gpu_reservation(pinned):
                try:
                    control.check()
                    sources = Sources(cfg, root, check=control.check)
                    sig, out = runner.guarded("preflight", root / "preflight", lambda d: runner.doctor(sources.base, d))
                    if partner:
                        aux, _ = partner.guarded("kernel-preflight", partner.root / "preflight",
                                                 lambda d: partner.doctor(sources.base, d))
                        sig["kernel_gpus"] = aux["gpus"]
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
        except (KeyboardInterrupt, GPUUnavailable, PortRangeExhausted) as exc:
            control.event("paused", state="paused", message=str(exc) or "interrupted")
            if args.mode != "doctor":
                module = "rsinfer_tune" if cfg.engine == "rsinfer" else "sglang_tune"
                print(f"Resume: python3 -m {module} resume {str(root)!r}", file=sys.stderr, flush=True)
            raise
        except (TuneError, OSError, ValueError) as exc:
            control.event("failed", state="failed", message=str(exc))
            write_json(root / "failed.json", {"error": str(exc)})
            raise



def continuation_config(root, output):
    """Build a new campaign template based on the delivered winner."""
    from .config import all_cases
    from .scenarios import SCENARIOS, relocate_template
    from .source import git

    root = root.resolve()
    status = strict_json((root / "status.json").read_bytes())
    if status.get("state") != "completed":
        raise TuneError("continue-config requires a completed run")
    winner = strict_json((root / "delivery" / "winner.json").read_bytes())
    meta = strict_json((root / "run_meta.json").read_bytes())
    snapshot = (root / "input_config.json").read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != meta["config_sha256"]:
        raise TuneError("input_config.json does not match the run metadata")
    raw = strict_json(snapshot)
    if (matrix := raw.get("scenario_matrix")) is not None:
        # Older compact snapshots assigned concurrency positions by phase.
        points = list(dict.fromkeys(matrix["concurrencies"]))
        counts = matrix["requests"]
        if type(counts) is int:
            counts = [counts, 2 * counts]
        raw["scenario_matrix"] = {**matrix, "concurrencies": points,
                                  "requests": [max(n, max(points)) for n in counts[:2]]}
    cfg = Config.parse(raw, base_dir=meta["config_directory"], pinned_commit=meta["source_commit"])
    if cfg.engine != "rsinfer" or not cfg.benchmark_manifest:
        raise TuneError("continue-config requires a prepared RSInfer scenario run")
    if winner.get("base_commit") != cfg.source_commit:
        raise TuneError("delivery commit does not match the recorded baseline")

    commit = winner["winner_commit"]
    try:
        git(cfg.source_repo, "cat-file", "-e", f"{commit}^{{commit}}")
        source = cfg.source_repo
    except TuneError:
        source = root / "repo"
        git(source, "cat-file", "-e", f"{commit}^{{commit}}")
    raw = relocate_template(raw, cfg)
    raw.update(source_repo=str(source), source_commit=commit, flags=winner["flags"])
    if not cfg.scenario_matrix:
        known = {row[0] for row in SCENARIOS}
        recorded_cases = all_cases(cfg)
        names = [w.id.removeprefix("holdout-").removeprefix("check-").rsplit("-c", 1)[0]
                 for w in recorded_cases]
        if not set(names) <= known:
            raise TuneError("cannot derive a compact scenario list from this run")
        screen = cfg.workload(cfg.policy.primary)
        confirmed = cfg.double_check_workloads
        check = (cfg.workload(cfg.double_check_primary) if confirmed else screen)
        points = list(dict.fromkeys(w.concurrency for w in recorded_cases))
        check_count = check.requests if confirmed else min(
            screen.requests, max(screen.concurrency, cfg.policy.aba_requests))
        counts = [screen.requests, check_count]
        raw["scenario_matrix"] = {
            "scenarios": list(dict.fromkeys(names)),
            "concurrencies": points,
            "requests": [max(count, max(points)) for count in counts],
        }
    for key in ("workloads", "double_check_workloads", "double_check_primary", "final_workloads",
                "benchmark_manifest"):
        raw.pop(key, None)
    raw.get("policy", {}).pop("primary", None)
    raw.get("profile", {}).pop("workloads", None)
    raw["sweeps"] = {key: flags for key, flags in raw.get("sweeps", {}).items()
                     if any(raw["flags"].get(k) != v for k, v in flags.items())}
    output = output.resolve()
    Config.parse(raw, base_dir=output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return {"config": str(output), "base_commit": commit, "candidate": winner["candidate"],
            "scenario_matrix": raw["scenario_matrix"]}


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
            command.add_argument("--kernel-gpu", metavar="INDEX_OR_UUID",
                                 help="reserve a distinct GPU for RSInfer kernels and live probes")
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
    prepare.add_argument("--search-concurrency", type=int, help="legacy search concurrency (default: 10)")
    sweep = prepare.add_mutually_exclusive_group()
    sweep.add_argument("--double-check-concurrencies", "--final-concurrencies",
                       help="legacy comma-separated double-check points from the script (default: 20)")
    sweep.add_argument("--full-sweep", action="store_true", help="opt into all 102 double-check scenario points")
    follow = modes.add_parser("continue-config", help="seed a new scenario template from a completed run")
    follow.add_argument("run_dir", type=Path)
    follow.add_argument("--out", type=Path, required=True, help="new JSON template")
    model = modes.add_parser("model-check", help="check external model API/strict JSON without using GPU")
    model.add_argument("config", type=Path)
    history = modes.add_parser("history", help="index local run evidence and regenerate the experience report")
    history.add_argument("--runs-dir", type=Path, default=Path("runs"))
    history.add_argument("--knowledge-dir", type=Path)
    history.add_argument("--out", type=Path, default=Path("docs/experiment-history.md"))
    status = modes.add_parser("status", help="read current stage, benchmark leg, GPU occupancy and checkpoint")
    status.add_argument("run_dir", type=Path)
    status.add_argument("--watch", action="store_true")
    prune = modes.add_parser("prune-profiles", help="preview or delete expired raw traces from idle completed, failed or paused runs")
    prune.add_argument("--runs-dir", type=Path, default=Path("runs"))
    prune.add_argument("--older-than-days", type=int, default=14)
    prune.add_argument("--apply", action="store_true", help="delete the listed files")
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
        elif args.mode == "history":
            directory = args.knowledge_dir or (args.runs_dir / "knowledge")
            cards = []
            for root in sorted(args.runs_dir.glob("run-*")):
                check()
                if root.is_symlink():
                    continue
                card = experiment_history.read_run(root)
                if card is None:
                    continue
                cards.append(card)
                if not is_active(root):
                    with lease(root / ".run.lock"):
                        experiment_history.publish(directory, root)
            experiment_history.export_markdown(cards, args.out)
            print(f"Indexed {len(cards)} runs and {sum(len(card['trials']) for card in cards)} trials. Report: {args.out}")
        elif args.mode == "stop":
            request_stop(args.run_dir.resolve())
        elif args.mode == "prune-profiles":
            result = prune_profiles(args.runs_dir.resolve(), args.older_than_days, apply=args.apply)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.mode == "analyze-trace":
            print(json.dumps(read_trace(args.sqlite, top=args.top), indent=2, ensure_ascii=False))
        elif args.mode == "prepare-scenarios":
            from .scenarios import SCRIPT_CONCURRENCIES, prepare
            cs = SCRIPT_CONCURRENCIES if args.full_sweep else None
            if args.double_check_concurrencies is not None:
                cs = tuple(int(s) for s in args.double_check_concurrencies.split(","))
            print(json.dumps(prepare(args.config, args.dataset, args.out, args.search_concurrency, cs, check=check),
                             indent=2, ensure_ascii=False))
        elif args.mode == "continue-config":
            print(json.dumps(continuation_config(args.run_dir, args.out), indent=2, ensure_ascii=False))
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
