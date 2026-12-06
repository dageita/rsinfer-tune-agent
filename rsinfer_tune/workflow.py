from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass, field

from .common import TuneError, canonical, strict_json, write_json
from .control import now
from .gpu import GPUUnavailable
from .knowledge import learn, retrieve
from .measure import compare_kernel, compare_serving
from .planner import METHODS, Planner, compact_profiles, config_rank, diagnose, scenario_feedback
from .profile import compare_traces, marker_present, operator_weights, proves_engagement, shortlist
from .runner import ARCH
from .source import git, validate_action


@dataclass(frozen=True)
class Variant:
    rev: object
    flags: dict
    name: str
    engagements: tuple = field(default_factory=tuple)


def marker_pattern(marker):
    # Text boundary avoids matching a longer experimental name. Triton/CUDA report demangled names.
    return re.escape(marker) + r"(?=_tune_|[^A-Za-z0-9_]|$)"


class Campaign:
    VERSION = 5

    def __init__(self, cfg, sources, runner, root, signature, planner=None):
        self.cfg, self.sources, self.runner, self.root = cfg, sources, runner, root
        self.control = runner.control
        self.path = root / "checkpoint.json"
        self.original = Variant(sources.base, cfg.flags, "original")
        self.current = self.original
        if self.path.is_file():
            self.state = strict_json(self.path.read_bytes())
            if self.state.get("version") != self.VERSION:
                raise TuneError("unsupported checkpoint format")
            if self.state.get("signature") != signature:
                changed = sorted(k for k in signature if signature[k] != self.state["signature"].get(k))
                raise TuneError(f"pinned experiment inputs changed: {', '.join(changed)}; start a new run")
            saved = self.state["current"]
            rev = (sources.base if saved["commit"] == sources.base.commit else
                   sources.checkout(saved["ref_id"], saved["commit"]))
            self.current = Variant(rev, saved["flags"], saved["name"], tuple(saved["engagements"]))
        else:
            self.state = {
                "version": self.VERSION, "signature": signature, "stage": "baseline",
                "current": self.describe(self.original), "records": [], "pending": None,
                "stale": 0, "cursor": 0, "order": None, "attempted": {}, "stopped": [],
                "actions_seen": [], "profiles": {}, "next_profile": None, "model_calls": 0,
                "knowledge": retrieve(cfg, signature),
            }
            write_json(root / "knowledge_snapshot.json", self.state["knowledge"])
            self.save()
        self.planner = planner or Planner(cfg.llm, check=self.control.check,
                                           on_call=self.on_model_call, calls=self.state["model_calls"])
        self.restore_records()

    @staticmethod
    def describe(candidate):
        return {"name": candidate.name, "ref_id": candidate.rev.id, "commit": candidate.rev.commit,
                "flags": candidate.flags, "engagements": list(candidate.engagements)}

    @property
    def trials(self):
        return len(self.state["records"])

    @property
    def profiles(self):
        return self.state["profiles"]

    def save(self):
        self.state["updated_at"] = now()
        write_json(self.path, self.state)

    def on_model_call(self, calls):
        self.state["model_calls"] = calls
        self.save()  # Budget is written before the API call, including mid-response interruption.

    def summarize(self):
        return {"stage": self.state["stage"], "done_trials": self.trials,
                "max_trials": self.cfg.policy.max_trials, "incumbent": self.current.name,
                "active_trial": self.state["pending"]["trial"] if self.state["pending"] else None}

    def event(self, phase, **data):
        self.control.event(phase, **self.summarize(), **data)

    def restore_records(self):
        # Journal is authoritative. Rebuild these readable projections on resume,
        # including if interrupted between checkpoint commit and decision export.
        text = "".join(canonical(row) + "\n" for row in self.state["records"])
        path = self.root / "candidates.jsonl"
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        for row in self.state["records"]:
            output = self.root / row["artifact"] / "decision.json"
            if not output.is_file():
                write_json(output, row)

    def substep(self, pending, key, compute):
        steps = pending.setdefault("steps", {})
        if key not in steps:
            steps[key] = compute()
            self.save()
        return steps[key]

    def validation(self, anchor, b, folder, protocol, blocks, *, final=False, short=False):
        variants = {"AB": (("a1", anchor), ("b1", b)),
                    "ABA": (("a1", anchor), ("b1", b), ("a2", anchor))}[protocol]
        def measure(out):
            measured = []
            for i in range(blocks):
                row = []
                for leg, variant in variants:
                    samples, probe = self.runner.serving_leg(variant, out / f"block-{i+1:02d}" / leg,
                                                             short=short, final=final)
                    if probe != self.state["probes"]:
                        raise TuneError(f"greedy output token parity mismatch: {variant.name} block {i+1} {leg}")
                    row.append(samples)
                measured.append(row)
            return compare_serving(measured, self.cfg, final=final, protocol=protocol)
        result, actual = self.runner.guarded(f"{b.name}-{protocol.lower()}", folder, measure)
        result["artifact"] = str(actual.relative_to(self.root))
        write_json(actual / "comparison.json", result)
        return result

    def collect(self, variant, label):
        if not self.cfg.profile.enabled:
            return {}
        profiles = {}
        patterns = {task.id: task.kernel_regex for task in self.cfg.tasks}
        target = self.root / "profiles" / label
        for name in self.cfg.profile.workloads:
            self.event("profiling", trial=variant.name, workload=name, group=label)
            try:
                trace, out = self.runner.guarded(f"{label}-{name}", target / name, lambda d:
                    self.runner.trace(variant, self.cfg.workload(name), patterns, d))
                profiles[name] = {**trace, "artifact": str(out.relative_to(self.root))}
                if len(trace["devices"]) != self.cfg.gpu_count:
                    self.event("profile-partial", message=f"{label}/{name}: missing GPU rank(s)")
            except GPUUnavailable:
                raise
            except (TuneError, OSError) as error:
                self.event("profile-unavailable", message=f"{label}/{name}: {error}")
        write_json(target / "routing.json", shortlist(profiles, variant, self.cfg))
        write_json(target / "operator_weights.json", operator_weights(profiles, variant, self.cfg))
        write_json(target / "system_diagnosis.json", diagnose(profiles))
        self.event("profiled", message=f"{label}: {len(profiles)} workload trace(s)")
        return profiles

    def reprofile(self):
        if self.state["next_profile"]:
            self.state["profiles"] = self.collect(self.current, self.state["next_profile"])
            self.state["next_profile"] = None
            self.save()

    def new_trial(self, kind, action):
        trial = f"t{self.trials+1:03d}-{kind}"
        p = {"trial": trial, "kind": kind, "action": action, "parent": self.describe(self.current), "steps": {}}
        self.state["pending"] = p
        self.save()
        return p

    def cutoff(self):
        return self.trials >= self.cfg.policy.max_trials or self.state["stale"] >= self.cfg.policy.patience

    def rank_options(self, options):
        s = self.state
        recent = [{k: row[k] for k in ("trial", "status", "action", "benchmark_feedback", "repair_context") if k in row}
                  for row in s["records"][-3:]]
        feedback = recent[-1].get("benchmark_feedback", []) if recent and recent[-1]["status"] == "rejected" else []
        order = config_rank(options, self.profiles, self.cfg, feedback)
        hints = s["knowledge"]["seed"]["prior_flags"]
        if not self.profiles and not feedback:
            order.sort(key=lambda k: min((hints.index(f) for f in options[k] if f in hints), default=99))
        history = {sw["id"] for r in s["knowledge"]["measured"] if r["base_commit"] == self.original.rev.commit
                   for sw in r["verified_sweeps"] if isinstance(sw, dict) and options.get(sw["id"]) == sw["flags"]}
        order.sort(key=lambda k: k not in history)
        ranker = "deterministic"
        if self.planner.available:
            try:
                order = self.planner.rank(order, {"options": options, "current_flags": self.current.flags,
                    "gpu": self.cfg.gpu_product, "engine": self.cfg.engine, "profiles": compact_profiles(self.profiles),
                    "objective": self.cfg.policy.objective, "knowledge": s["knowledge"], "recent": recent})
                ranker = "external_model"
            except (TuneError, OSError) as exc:
                self.event("planner-fallback", message=str(exc)[:1200])
        return order, ranker

    def config_trial(self):
        s = self.state
        limit = self.cfg.policy.config_trials
        if s["pending"]:
            return s["pending"]
        if self.cutoff() or self.trials >= limit or not self.cfg.sweeps:
            return None
        effective = self.runner.effective_flags
        if self.cfg.policy.adaptive_config:
            tried = {row["action"]["id"] for row in s["records"] if row["kind"] == "config"}
            options = {k: flags for k, flags in self.cfg.sweeps.items() if k not in tried and
                       effective({**self.current.flags, **flags}) != effective(self.current.flags)}
            if not options:
                return None
            order, ranker = self.rank_options(options)
            write_json(self.root / "config_rounds" / f"round-{self.trials + 1:03d}.json",
                       {"order": order, "ranker": ranker,
                        "previous_trial": s["records"][-1]["trial"] if s["records"] else None})
            ident = order[0]
            return self.new_trial("config", {"id": ident, "flags": options[ident], "ranker": ranker})
        if s["order"] is None:
            order, ranker = self.rank_options(self.cfg.sweeps)
            s.update(order=order, config_ranker=ranker)
            write_json(self.root / "config_order.json", order)
            self.save()
        while s["cursor"] < len(s["order"]):
            i = s["cursor"]
            ident = s["order"][i]
            flags = self.cfg.sweeps[ident]
            s["cursor"] += 1
            if effective({**self.current.flags, **flags}) != effective(self.current.flags):
                return self.new_trial("config", {"id": ident, "flags": flags, "ranker": s["config_ranker"]})
            self.save()
        return None

    def kernel_trial(self):
        s = self.state
        if s["pending"]:
            return s["pending"]
        if self.cutoff():
            return None
        tasks = {t.id: t for t in self.cfg.tasks}
        ranked = shortlist(self.profiles, self.current, self.cfg)
        for route in ranked:
            task = tasks[route["task"]]
            index = s["attempted"].get(task.id, 0)
            if task.id in s["stopped"] or index >= task.max_attempts:
                continue
            if index < len(task.manual_actions) or (self.cfg.llm.allow_patches and self.planner.available):
                s["attempted"][task.id] = index + 1
                origin = "manual" if index < len(task.manual_actions) else "external_model"
                return self.new_trial("kernel", {"route": route, "attempt": index + 1, "proposal_origin": origin})
        self.event("kernel-stop", message="no eligible trace route or candidate budget" if not ranked else
                   "hot routes remain, but no more configured proposals for them")
        return None

    def proposal(self, pending, task, out):
        index = pending["action"]["attempt"] - 1
        if index < len(task.manual_actions):
            path = task.manual_actions[index]
            self.runner.check_input(path)
            action = strict_json(path.read_bytes())
        else:
            recent = self.state["records"][-5:]
            arch = "sm_" + ARCH[self.cfg.gpu_product].replace(".", "")
            counters = []
            if task.ncu_command:
                try:
                    counters, _ = self.runner.guarded(f"{pending['trial']}-ncu", out / "ncu", lambda d:
                        self.runner.profile_kernel(self.current.rev, task, d))
                except GPUUnavailable:
                    raise
                except (TuneError, OSError) as exc:
                    self.event("ncu-unavailable", message=str(exc)[:1200])
            action = self.planner.suggest({
                "gpu_product": self.cfg.gpu_product, "architecture": arch, "objective": self.cfg.policy.objective,
                "engine": self.cfg.engine, "unit": task.unit,
                "flags": self.current.flags, "route": pending["action"]["route"], "shape_weights": task.shapes,
                "shape_spec": self.runner.specs.get(task.id, {}).get("data"),
                "profiles": compact_profiles(self.profiles), "ncu_counters": counters,
                "methods": METHODS["common"] + METHODS[arch], "knowledge": self.state["knowledge"],
                "source": self.sources.snippets(self.current.rev, task),
                "recent": [{k: row[k] for k in ("trial", "status", "failure_stage", "gain_pct",
                         "violations", "hypothesis", "kernel_gain_pct", "repair_context", "benchmark_feedback")
                            if k in row} for row in recent],
            })
        action = validate_action(action, task)
        if action["kind"] == "patch":
            marker = action["trace_marker"]
            if marker in {t.id for t in self.cfg.tasks} or marker in {e["marker"] for e in self.current.engagements}:
                raise TuneError("trace marker already in use")
            edits = canonical(action["edits"]).replace(marker, "TUNE_MARKER")
            key = self.current.rev.commit + ":" + hashlib.sha256(edits.encode()).hexdigest()
            if key in self.state["actions_seen"]:
                raise TuneError("duplicate proposal for this revision")
            pending["fingerprint"] = key
        write_json(out / "action.json", action)
        return action

    def kernel_gate(self, candidate, task, out):
        def measure(folder):
            samples = [self.runner.evaluate_kernel(v.rev, task, folder / name) for name, v in
                       (("a1", self.current), ("b1", candidate), ("b2", candidate), ("a2", self.current))]
            return compare_kernel(samples, task, self.cfg.policy.max_noise_pct)
        result, folder = self.runner.guarded(f"{candidate.name}-kernel", out / "kernel", measure)
        result["artifact"] = str(folder.relative_to(self.root))
        write_json(folder / "comparison.json", result)
        return result

    def engagement(self, candidate, route, task, marker, out):
        case = self.cfg.workload(route["case"])
        patterns = {task.id: task.kernel_regex, marker: marker_pattern(marker)}
        def measure(folder):
            a = self.runner.trace(self.current, case, patterns, folder / "a")
            b = self.runner.trace(candidate, case, patterns, folder / "b")
            if marker_present(a, marker) or not proves_engagement(a, b, route, marker, self.cfg):
                raise TuneError("kernel engagement gate: new marker not uniquely active on the routed GPU")
            return True
        _, folder = self.runner.guarded(f"{candidate.name}-engagement", out / "engagement", measure)
        return str(folder.relative_to(self.root))

    def diagnose(self, candidate, pending, out, feedback):
        if not self.cfg.profile.enabled or not self.cfg.profile.diagnose_rejections:
            return None
        target = next((row["case"] for row in feedback if row["gate_violation"]),
                      pending["action"].get("route", {}).get("case", self.cfg.policy.primary))
        w = self.cfg.workload(target)
        patterns = {t.id: t.kernel_regex for t in self.cfg.tasks}
        def capture(folder):
            a = self.runner.trace(self.current, w, patterns, folder / "a", diagnostic=True)
            b = self.runner.trace(candidate, w, patterns, folder / "b", diagnostic=True)
            return compare_traces(a, b)
        self.event("trace-diagnosis", trial=pending["trial"], workload=w.id)
        try:
            result, folder = self.runner.guarded(f"{candidate.name}-critical-path", out / "diagnosis", capture)
        except GPUUnavailable:
            raise
        except (TuneError, OSError) as error:
            self.event("diagnosis-unavailable", message=str(error)[:1200])
            return None
        result["artifact"] = str(folder.relative_to(self.root))
        result["case"] = target
        write_json(folder / "critical_path.json", result)
        return result

    def run_trial(self, p):
        if p["parent"] != self.describe(self.current):
            raise TuneError("pending trial and incumbent Git identity mismatch")
        trial, kind = p["trial"], p["kind"]
        out = self.root / "trials" / trial
        out.mkdir(parents=True, exist_ok=True)
        self.sources.pin(f"bases/{trial}", self.current.rev.commit)
        write_json(out / "base.json", self.describe(self.current))
        write_json(out / "proposal.json", {k: p[k] for k in ("trial", "kind", "parent", "action")})
        self.event("trial-start", trial=trial)
        candidate = None
        failure_stage = "proposal"
        result = None
        error = None
        info = {}
        try:
            if kind == "config":
                candidate = Variant(self.current.rev, {**self.current.flags, **p["action"]["flags"]},
                                    trial, self.current.engagements)
            else:
                route = p["action"]["route"]
                task = next(t for t in self.cfg.tasks if t.id == route["task"])
                action = self.substep(p, "source_action", lambda: self.proposal(p, task, out))
                info["hypothesis"] = action["hypothesis"]
                if action["kind"] == "stop":
                    self.state["stopped"] = sorted(set(self.state["stopped"]) | {task.id})
                    raise TuneError(f"planner stopped {task.id}: {action['hypothesis']}")
                failure_stage = "apply"
                marker = action["trace_marker"]
                rev = self.sources.attempt(trial, self.current.rev, action, task)
                candidate = Variant(rev, self.current.flags, trial, self.current.engagements +
                    ({"case": route["case"], "device": route["device"], "task": task.id, "marker": marker},))
                (out / "incremental.patch").write_text(self.sources.patch(self.current.rev.commit, rev.commit))
                failure_stage = "kernel_measurement"
                gate = self.substep(p, "kernel", lambda: self.kernel_gate(candidate, task, out))
                info.update(kernel_gain_pct=gate["gain_pct"], kernel_evidence=gate["artifact"])
                if not gate["passed"]:
                    raise TuneError("kernel gate: " + "; ".join(gate["violations"]))
                failure_stage = "serving_engagement"
                info["engagement"] = self.substep(p, "engagement", lambda:
                    self.engagement(candidate, route, task, marker, out))
            self.sources.pin(f"attempts/{trial}", candidate.rev.commit)
            if getattr(self.runner, "live_enabled", False):
                failure_stage = "rsinfer_live_probe"
                def probe():
                    value, directory = self.runner.guarded(f"{trial}-live-probe", out / "live", lambda d:
                        self.runner.live_probe(self.current, candidate, d, self.state["probes"]))
                    return {**value, "artifact": str(directory.relative_to(self.root))}
                info["live_probe"] = self.substep(p, "live_probe", probe)
            failure_stage = "serving_ab"
            ab = self.substep(p, "ab", lambda: self.validation(self.current, candidate, out / "ab", "AB", 1))
            info["ab"] = ab["artifact"]
            result = ab
            if ab["passed"]:
                failure_stage = "serving_aba"
                result = self.substep(p, "aba", lambda: self.validation(
                    self.current, candidate, out / "serving", "ABA", self.cfg.policy.blocks, short=True))
                info["aba"] = result["artifact"]
            info["benchmark_feedback"] = scenario_feedback(result, self.cfg)
            if not result["passed"]:
                diagnosis = self.substep(p, "diagnosis", lambda: self.diagnose(candidate, p, out,
                                                                               info["benchmark_feedback"]))
                if diagnosis:
                    info["diagnosis"] = diagnosis["artifact"]
                    info["diagnosis_case"] = diagnosis["case"]
                    info["repair_context"] = [{"device": k, "active_ns_per_query": v["gpu_active_ns_per_completed"],
                                              "gap_ns": v["max_idle_gap_ns"], "hypotheses": v["hypotheses"],
                                              "next_api": [g.get("next_cuda_api", {}).get("name") for g in
                                                           v["critical_path_suspects_b"][:2]]}
                                             for k, v in diagnosis["devices"].items()]
        except GPUUnavailable:
            raise
        except (TuneError, OSError) as exc:
            error = str(exc)[:2800]
        passed = error is None and result is not None and result["passed"] and "aba" in info
        row = {"trial": trial, "kind": kind, "action": p["action"], "parent": self.current.name,
               "parent_commit": self.current.rev.commit, "parent_flags": self.current.flags,
               "artifact": str(out.relative_to(self.root)), **info, "status": "promoted" if passed else "rejected"}
        if candidate:
            row.update(commit=candidate.rev.commit, flags=candidate.flags)
        if error:
            row["reason"] = error
        if not passed:
            row["failure_stage"] = failure_stage
        if result:
            row["gain_pct"] = result["workloads"][self.cfg.policy.primary][self.cfg.policy.objective]["gain_pct"]
            row["violations"] = result["violations"]
        previous = self.current
        if passed:
            self.sources.pin(f"candidates/{trial}", candidate.rev.commit)
            write_json(self.root / "candidate_pool" / f"{trial}.json",
                       {**self.describe(candidate), "base": self.describe(previous), "ab": info["ab"], "aba": info["aba"]})
            self.current = candidate
            self.state["current"] = self.describe(candidate)
            self.state["stale"] = 0
        else:
            self.state["stale"] += 1
        if p.get("fingerprint"):
            self.state["actions_seen"].append(p["fingerprint"])
        self.state["records"].append(row)
        self.state["pending"] = None
        if self.cfg.profile.reprofile_each_round or passed:
            self.state["next_profile"] = f"after-{trial}"
        self.save()
        self.restore_records()
        self.event(row["status"], trial=trial, message=row.get("reason", ""))
        if passed and previous.rev not in (self.original.rev, self.current.rev):
            self.sources.release(previous.rev)
        if not passed and candidate and candidate.rev != self.current.rev:
            self.sources.release(candidate.rev)

    def confirm_engagement(self, out):
        groups = {}
        for entry in self.current.engagements:
            groups.setdefault(entry["case"], []).append(entry)
        for case, entries in groups.items():
            patterns = {e["marker"]: marker_pattern(e["marker"]) for e in entries}
            trace, _ = self.runner.guarded(f"final-{case}-engagement", out / case, lambda d:
                self.runner.trace(self.current, self.cfg.workload(case), patterns, d))
            for e in entries:
                devices = trace["devices"]
                if (len(devices) != self.cfg.gpu_count or e["device"] not in devices or
                        devices[e["device"]]["matches"][e["marker"]]["calls"] < self.cfg.profile.min_calls):
                    raise TuneError(f"assembled winner dropped {e['marker']} from {case} on device {e['device']}")

    def run(self):
        if self.state["stage"] == "complete":
            return self.state["outcome"]["status"]
        if self.cfg.llm.provider != "off" and not self.planner.available:
            self.event("planner-offline", message="model unavailable or budget exhausted")
        if self.state["stage"] == "baseline":
            write_json(self.root / "experiment_base.json", {**self.describe(self.original), "git_ref":
                       self.sources.prefix + "base", "knowledge_branch": self.cfg.gpu_product,
                       "gpus": [d["uuid"] for d in self.runner.gpus]})
            if "initial" not in self.state:
                self.event("baseline", message=self.original.rev.commit)
                (initial, probes), out = self.runner.guarded("original-baseline", self.root / "baseline",
                    lambda d: self.runner.serving_leg(self.original, d))
                write_json(out / "metrics.json", initial)
                self.state.update(initial=initial, probes=probes, baseline_artifact=str(out.relative_to(self.root)))
                self.save()
            profiles = self.collect(self.original, "baseline")
            if self.cfg.profile.enabled and not profiles:
                raise TuneError("initial profiling did not produce any usable trace; inspect profiles/baseline")
            self.state.update(profiles=profiles, stage="config")
            self.save()
        if self.state["stage"] == "config":
            while True:
                self.reprofile()
                pending = self.config_trial()
                if not pending:
                    break
                self.run_trial(pending)
            self.state.update(stale=0, stage="kernel")
            self.save()
        if self.state["stage"] == "kernel":
            while True:
                self.reprofile()
                pending = self.kernel_trial()
                if not pending:
                    break
                self.run_trial(pending)
            self.state["stage"] = "final"
            self.save()
        if "outcome" not in self.state:
            final = error = None
            if self.current != self.original:
                self.event("final-validation", message=f"{self.current.name} vs original (full ABA)")
                try:
                    self.confirm_engagement(self.root / "final" / "engagement")
                    final = self.validation(self.original, self.current, self.root / "final",
                                            "ABA", self.cfg.policy.final_blocks, final=True)
                except GPUUnavailable:
                    raise
                except (TuneError, OSError) as exc:
                    error = str(exc)
            passed = final and final["passed"] and error is None
            status = ("improved" if passed else "final_rejected" if self.current != self.original
                      else "no_candidate_validated")
            self.state["outcome"] = {"status": status, "comparison": final, "error": error}
            self.save()
        self.control.check()
        outcome = self.state["outcome"]
        winner = self.current if outcome["status"] == "improved" else self.original
        self.sources.retain(winner.rev)
        self.deliver(winner, outcome["status"], outcome["comparison"], outcome["error"])
        self.state["stage"] = "complete"
        self.save()
        self.event("finished", message=outcome["status"], state="completed")
        return outcome["status"]

    def deliver(self, winner, status, final, error):
        root = self.root / "delivery"
        root.mkdir(exist_ok=True)
        anchor = self.original.rev.commit
        expected_tree = git(winner.rev.path, "rev-parse", "HEAD^{tree}").strip()
        patch = self.sources.patch(anchor, winner.rev.commit)
        if patch:
            (root / "winner.patch").write_text(patch, encoding="utf-8")
        else:
            (root / "winner.patch").unlink(missing_ok=True)
        argv = self.runner.delivery_argv(winner.flags)
        uuids = ",".join(d["uuid"] for d in self.runner.gpus)
        script = root / "launch.sh"
        build = ""
        # Native extension build paths and hooks are recorded but not silently executed in delivery.
        for rel in self.cfg.built_pythonpaths:
            build += f'test -d "$CHECKOUT"/{shlex.quote(rel)} || {{ echo "Build native extensions first" >&2; exit 1; }}\n'
        pythonpath = ":".join([f"$CHECKOUT/{self.runner.engine_dir}", *["$CHECKOUT/" + rel for rel in self.cfg.built_pythonpaths]])
        command = " ".join(
            ('"$CHECKOUT"' + shlex.quote(arg[len("{checkout}"):])) if arg.startswith("{checkout}") else
            '"$RUN_DIR"' if arg == "{run}" else shlex.quote(arg) for arg in argv)
        engine_guard = self.runner.delivery_checks()
        script.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'CHECKOUT=$(cd "${1:?Pass an isolated engine checkout as argv[1]}" && pwd -P)\n'
            'cd "$CHECKOUT"\n'
            f'test "$(git write-tree)" = {shlex.quote(expected_tree)} || '
            '{ echo "Checkout index must match the delivered tree (apply winner.patch with --index)" >&2; exit 1; }\n'
            'git diff --quiet -- || { echo "Tracked working tree differs from the delivered tree" >&2; exit 1; }\n'
            + build + engine_guard + f'export PYTHONPATH="{pythonpath}"\n'
            'export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
            f'CUDA_VISIBLE_DEVICES={shlex.quote(uuids)}\nexport CUDA_VISIBLE_DEVICES\n'
            'exec ' + command + '\n', encoding="utf-8")
        script.chmod(0o755)
        write_json(root / "winner.json", {"status": status, "engine": self.cfg.engine, "base_commit": anchor, "winner_commit": winner.rev.commit,
                                         "candidate": winner.name, "tree": expected_tree, "flags": winner.flags,
                                         "argv": argv, "gpu_uuids": uuids.split(","), "build": list(self.cfg.build),
                                         "built_pythonpaths": list(self.cfg.built_pythonpaths),
                                         "engagements": list(winner.engagements)})
        summary = {"status": status, "base_commit": anchor, "winner_commit": winner.rev.commit,
                   "trials": self.state["records"], "initial": self.state["initial"], "verified_comparison": final,
                   "final_error": error, "model_calls": self.planner.calls}
        summary["gpu_product"] = self.cfg.gpu_product
        summary["engine"] = self.cfg.engine
        summary["baseline_artifact"] = self.state["baseline_artifact"]
        summary["search_workloads"] = [w.id for w in self.cfg.workloads]
        summary["holdout_workloads"] = [w.id for w in self.cfg.final_workloads]
        summary["protocol"] = "AB → independent ABA → final full ABA"
        write_json(self.root / "report.json", summary)
        try:
            learn(self.cfg, self.state["knowledge"], summary, strict_json((root / "winner.json").read_bytes()), self.root)
        except (TuneError, OSError) as exc:
            self.event("knowledge-write-failed", message=str(exc))
        rows = [f"# {self.cfg.engine} 调优报告", "", f"- 结果：**{status}**", f"- 原始 commit：`{anchor}`",
                f"- 交付 commit：`{winner.rev.commit}`（{winner.name}）",
                f"- 引擎：{self.cfg.engine}", f"- GPU：{self.cfg.gpu_product} × {self.cfg.gpu_count}",
                f"- 主目标：{self.cfg.policy.primary}/{self.cfg.policy.objective}",
                f"- 共 {self.trials} 次候选试验",
                "", "## 最终验收（原始版 A / 组装候选 B）", ""]
        if error:
            rows += [f"未通过：{error}", ""]
        if final:
            rows += ["| Workload | 指标 | A 中位数 | B 中位数 | 配对收益（正为好） |",
                     "|---|---|---:|---:|---:|"]
            for case, metrics in final["workloads"].items():
                for key, val in metrics.items():
                    rows.append(f"| {case} | {key} | {val['a_median']:.3f} | {val['b_median']:.3f} | {val['gain_pct']:+.2f}% |")
            rows += ["", *[f"- {v}" for v in final["violations"]]]
        elif not error:
            rows += ["无候选通过中间门禁；保留原始配置和源码。"]
        rows += ["", "## 候选试验", "", "| ID | 父候选 | 判定 | 主指标配对收益 | 首个拒绝原因 |",
                 "|---|---|---|---:|---|"]
        for row in self.state["records"]:
            gain = f"{row['gain_pct']:+.2f}%" if "gain_pct" in row else "—"
            note = row.get("reason") or next(iter(row.get("violations", [])), "—")
            note = " ".join(note.split())[:200].replace("|", "\\|")
            rows.append(f"| {row['trial']} | {row['parent']} | {row['status']} | {gain} | {note} |")
        rows += ["", "细节见 report.json、profiles/、trials/、events.jsonl；交付物在 delivery/。"]
        (self.root / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
