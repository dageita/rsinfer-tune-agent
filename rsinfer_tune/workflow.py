from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass, field

from .common import TuneError, canonical, strict_json, write_json
from .config import Task, case_primary, cases, double_check_only_final, flag_map, validate_rsinfer_sweep
from .control import now
from .discovery import observed_routes
from .gpu import GPUUnavailable
from .experiment_history import publish
from .knowledge import learn, retrieve
from .measure import compare_kernel, compare_serving
from .planner import METHODS, Planner, compact_profiles, config_rank, diagnose, scenario_feedback
from .profile import compare_traces, marker_present, operator_weights, paired_routes, proves_engagement, rematch_trace, shortlist
from .profile_storage import compact_profile
from .runner import ARCH, PortRangeExhausted
from .source import git, normalize_trace_marker, validate_action


@dataclass(frozen=True)
class Variant:
    rev: object
    flags: dict
    name: str
    engagements: tuple = field(default_factory=tuple)


def marker_pattern(marker):
    # Text boundary avoids matching a longer experimental name. Triton/CUDA report demangled names.
    return re.escape(marker) + r"(?=_tune_|[^A-Za-z0-9_]|$)"


class ProposalUnavailable(TuneError):
    """The model produced no usable patch for this route."""


def route_id(route):
    return "/".join((route["task"], route["case"], str(route["device"])))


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
                                           on_call=self.on_model_call, calls=self.state["model_calls"],
                                           trace_dir=root / "model-dialogues" / self.control.session, event=self.control.event, retry_transport=True)
        self.restore_records()
        if self.state["records"]:
            self.publish_experience()

    def publish_experience(self):
        kb = getattr(self.cfg, "knowledge", None)
        if kb is not None and kb.learn:
            try:
                publish(kb.directory, self.root, state=self.state)
            except (TuneError, OSError) as error:
                self.event("knowledge-write-failed", message=str(error))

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

    @staticmethod
    def workload_choices(workloads):
        return {w.id: {k: getattr(w, k) for k in ("role", "concurrency", "requests", "input_len", "output_len")}
                for w in workloads}

    def bench_plan(self, folder, anchor, candidate=None, *, short=False, final=False):
        if not self.cfg.llm.phase_guidance:
            return None
        path = folder / "bench_plan.json"
        if path.is_file():
            return strict_json(path.read_bytes())
        workloads = cases(self.cfg, final=final, short=short)
        choices = self.workload_choices(workloads)
        primary = case_primary(self.cfg, final=final, short=short)
        engagement_cases = {e["case"] for e in getattr(candidate, "engagements", ())}
        required = [w.id for w in workloads if w.id == primary or w.slo or
                    w.id.removeprefix("check-") in engagement_cases or
                    (final and w.id == self.cfg.double_check_primary)]
        screen = (self.state.get("pending") or {}).get("steps", {}).get("ab")
        phase = "final" if final else "double-check" if short else "search" if candidate else "baseline"
        guidance = self.phase_guidance(
            "bench-plan", "Select the frozen workloads and concurrency points needed for this performance "
            "question. Mandatory cases run automatically. Choose additional cases most likely to expose "
            "bottlenecks or regressions. A and B run the same set.", choices,
            {"phase": phase, "objective": self.cfg.policy.objective, "mandatory_workloads": required,
             "control_flags": anchor.flags, "candidate_flags": candidate.flags if candidate else None,
             "profiles": compact_profiles(self.profiles),
             "search_feedback": scenario_feedback(screen, self.cfg) if screen else [],
             "recent": [row.get("benchmark_feedback", []) for row in self.state["records"][-2:]]},
            limit=len(choices))
        names = list(dict.fromkeys([*guidance["workloads"], *required])) if guidance.get("reason") else list(choices)
        startup = self.phase_guidance(
            "startup", "Choose the first planned case for cold startup and explain the main risk it probes. "
            "Service readiness checks and launch parameters are fixed.",
            {name: choices[name] for name in names},
            {"phase": phase, "engine": self.cfg.engine, "gpu": self.cfg.gpu_product,
             "control_flags": anchor.flags, "candidate_flags": candidate.flags if candidate else None})
        if startup["workloads"]:
            first = startup["workloads"][0]
            names.remove(first)
            names.insert(0, first)
        plan = {"phase": phase, "workloads": names, "bench_guidance": guidance, "startup_guidance": startup}
        write_json(path, plan)
        self.event("bench-plan", message=f"{phase} | {len(names)}/{len(choices)} workloads | {', '.join(names)}")
        return plan

    def validation(self, anchor, b, folder, protocol, blocks, *, final=False, short=False, reuse=None):
        variants = (("a1", anchor), ("b1", b))
        self.event("validation", group=f"{b.name}-{protocol.lower()}",
                   message=f"{'final' if final else 'double-check' if short else 'search'} {protocol}, "
                           f"{blocks} block(s), {anchor.name} vs {b.name}")
        measured = []
        check_only = final and double_check_only_final(self.cfg)
        plan = self.bench_plan(folder, anchor, b, short=short, final=final)
        names = plan["workloads"] if plan else None
        if reuse and plan:
            prior_path = reuse / "bench_plan.json"
            if not prior_path.is_file() or set(strict_json(prior_path.read_bytes())["workloads"]) != set(names):
                reuse = None
        prior_blocks = self.cfg.policy.blocks if reuse else 0
        for i in range(max(blocks, prior_blocks)):
            evidence_dir = reuse if i < prior_blocks else folder
            row = []
            for leg, variant in variants:
                samples, probe = self.runner.serving_leg(
                    variant, evidence_dir / f"block-{i+1:02d}" / leg,
                    short=short or check_only, final=final and not check_only,
                    group=f"{b.name}-{protocol.lower()}", workload_ids=names)
                if probe != self.state["probes"]:
                    raise TuneError(f"greedy output token parity mismatch: {variant.name} block {i+1} {leg}")
                row.append(samples)
            measured.append(row)
        result = compare_serving(measured, self.cfg, final=final, short=short, protocol=protocol, workload_ids=names)
        result["artifact"] = str(folder.relative_to(self.root))
        if reuse:
            result["reused_double_check"] = {"artifact": str(reuse.relative_to(self.root)), "blocks": prior_blocks}
        write_json(folder / "comparison.json", result)
        return result

    def capture_profile(self, variant, workload, patterns, out, *, keep_capture=False, diagnostic=False):
        complete = False
        try:
            trace = self.runner.trace(variant, workload, patterns, out, diagnostic=diagnostic)
            complete = True
            return trace
        finally:
            compact_profile(out, keep_capture=keep_capture and complete)

    def profile_sample(self, variant, case, patterns, out, label, *, keep_capture=False, diagnostic=False):
        workload = self.cfg.workload(case)
        receipt = None
        if self.cfg.profile.objective_routing:
            identity = canonical([variant.rev.commit, variant.flags, case, diagnostic])
            key = hashlib.sha256(identity.encode()).hexdigest()
            receipt = self.root / "profiles" / ".trace-cache" / f"{key}.json"
            if receipt.is_file():
                artifact = self.root / strict_json(receipt.read_bytes())["artifact"]
                trace_path = artifact / "trace.json"
                if trace_path.is_file():
                    trace = rematch_trace(strict_json(trace_path.read_bytes()), patterns)
                    self.event("profile-reuse", workload=case, message=f"{variant.name} | {artifact.relative_to(self.root)}")
                    return trace, artifact

        trace, artifact = self.runner.guarded(label, out, lambda folder: self.capture_profile(
            variant, workload, patterns, folder, keep_capture=keep_capture, diagnostic=diagnostic))
        if receipt and len(trace["devices"]) == self.cfg.gpu_count:
            write_json(receipt, {"artifact": str(artifact.relative_to(self.root))})
        return trace, artifact

    def collect(self, variant, label, workloads=None):
        if not self.cfg.profile.enabled:
            return {}
        profiles = {}
        patterns = {task.id: task.kernel_regex for task in self.cfg.tasks}
        target = self.root / "profiles" / label
        keep_capture = any(label == f"after-{row['trial']}" and row["status"] == "promoted"
                           for row in self.state["records"])
        if workloads is None and self.cfg.profile.objective_routing:
            workloads = tuple(dict.fromkeys((self.cfg.policy.primary,
                                             case_primary(self.cfg, short=True))))
            self.event("profile-plan", message=f"{label} | objective and double-check: {', '.join(workloads)}")
        if workloads is None:
            workloads = self.cfg.profile.workloads
            if self.cfg.llm.phase_guidance:
                plan_path = target / "profile_plan.json"
                if plan_path.is_file():
                    plan = strict_json(plan_path.read_bytes())
                else:
                    primary = self.cfg.policy.primary
                    choices = self.workload_choices(w for w in self.cfg.workloads if w.id != primary)
                    advice = self.phase_guidance(
                        "profile-plan", "Choose up to two additional frozen workload and concurrency points. "
                        "The serving objective workload is already required. Prioritize traces that can "
                        "change the next optimization direction.", choices,
                        {"variant_flags": variant.flags, "objective": self.cfg.policy.objective,
                         "required_workload": primary, "profiles": compact_profiles(self.profiles),
                         "recent": [row.get("benchmark_feedback", []) for row in self.state["records"][-2:]]},
                        limit=min(2, len(choices)))
                    names = list(dict.fromkeys([primary, *(advice["workloads"] or workloads)]))
                    plan = {"workloads": names, "guidance": advice}
                    write_json(plan_path, plan)
                workloads = plan["workloads"]
                self.event("profile-plan", message=f"{label} | {', '.join(workloads)}")
        for name in workloads:
            self.event("profiling", trial=variant.name, workload=name, group=label,
                       message=f"Nsight trace | requests={self.cfg.profile.requests} "
                               f"warm_requests={self.cfg.profile.warm_requests}")
            try:
                trace, out = self.profile_sample(variant, name, patterns, target / name,
                                                 f"{label}-{name}", keep_capture=keep_capture)
                profiles[name] = {**trace, "artifact": str(out.relative_to(self.root))}
                if len(trace["devices"]) != self.cfg.gpu_count:
                    self.event("profile-partial", message=f"{label}/{name}: missing GPU rank(s)")
            except (GPUUnavailable, PortRangeExhausted):
                raise
            except (TuneError, OSError) as error:
                self.event("profile-unavailable", message=f"{label}/{name}: {error}")
        approved = {self.root / trace["artifact"] for trace in profiles.values()} if keep_capture else set()
        for attempt in target.iterdir() if target.is_dir() else ():
            if attempt not in approved:
                compact_profile(attempt)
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
        goal = getattr(self.cfg.policy, "optimization_goal", "")
        return self.trials >= self.cfg.policy.max_trials or (
            not goal and self.state["stale"] >= self.cfg.policy.patience)

    def historical_config_rejections(self):
        return [row["flags"] for row in self.state.get("knowledge", {}).get("rejected_configs", [])
                if row["parent_commit"] == self.current.rev.commit and row["parent_flags"] == self.current.flags]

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
                    "objective": self.cfg.policy.objective, "optimization_goal": self.cfg.policy.optimization_goal,
                    "knowledge": s["knowledge"], "recent": recent},
                    round_number=self.trials + 1)
                ranker = "external_model"
                self.event("config-ranking", message="model order: " + ", ".join(order))
            except (TuneError, OSError) as exc:
                self.event("planner-fallback", message=str(exc)[:1200])
        return order, ranker

    def generate_config_trial(self):
        if not (self.cfg.rsinfer and self.cfg.llm.phase_guidance and self.planner.available):
            return None
        recent = [r for r in self.state["records"] if r["kind"] == "config"]
        tested = [r["flags"] for r in recent if r.get("commit") == self.current.rev.commit and "flags" in r]
        tested.extend(self.historical_config_rejections())
        context = {"gpu": self.cfg.gpu_product, "objective": self.cfg.policy.objective,
                   "current_flags": self.current.flags, "allowed_keys": sorted(self.cfg.flags),
                   "optimization_goal": getattr(self.cfg.policy, "optimization_goal", ""),
                   "max_rows": self.cfg.rsinfer.max_rows, "configured_sweeps": self.cfg.sweeps,
                   "tested_flags": tested, "profiles": compact_profiles(self.profiles),
                   "historical_evidence": self.state.get("knowledge", {}).get("trial_history", []),
                   "recent": [{k: r[k] for k in ("trial", "action", "status", "gain_pct", "benchmark_feedback")
                               if k in r} for r in recent[-5:]]}
        out = self.root / "config_rounds" / f"round-{self.trials + 1:03d}.json"
        for _ in range(2):
            if not self.planner.available:
                return None
            try:
                proposal = self.planner.propose_config(context, round_number=self.trials + 1)
                delta = flag_map(proposal["flags"], "model config proposal", mutable=True, engine="rsinfer")
                validate_rsinfer_sweep(delta, self.cfg.flags, self.cfg.rsinfer.max_rows)
                merged = {**self.current.flags, **delta}
                if delta and (len(delta) > 3 or merged == self.current.flags or merged in tested):
                    raise TuneError("proposal exceeds three changes or repeats a measured/current configuration")
            except (TuneError, OSError) as exc:
                context["previous_proposal_error"] = str(exc)[:300]
                self.event("planner-fallback", message=f"config proposal: {exc}")
                continue
            action = {"id": f"model-{self.trials + 1:03d}", "flags": delta, "ranker": "external_model",
                      "hypothesis": proposal["hypothesis"], "proposal_origin": "external_model"}
            write_json(out, action)
            self.event("config-proposal", message=f"{canonical(delta)} | {proposal['hypothesis']}")
            if delta:
                return self.new_trial("config", action)
            return None
        return None

    def config_trial(self):
        s = self.state
        limit = self.cfg.policy.config_trials
        if s["pending"]:
            return s["pending"]
        if self.cutoff() or self.trials >= limit:
            return None
        effective = self.runner.effective_flags
        rejected = self.historical_config_rejections()
        if self.cfg.policy.adaptive_config:
            tried = {row["action"]["id"] for row in s["records"] if row["kind"] == "config"}
            options = {k: flags for k, flags in self.cfg.sweeps.items() if k not in tried and
                       effective({**self.current.flags, **flags}) != effective(self.current.flags)
                       and {**self.current.flags, **flags} not in rejected}
            if not options:
                return self.generate_config_trial()
            order, ranker = self.rank_options(options)
            write_json(self.root / "config_rounds" / f"round-{self.trials + 1:03d}.json",
                       {"order": order, "ranker": ranker,
                        "previous_trial": s["records"][-1]["trial"] if s["records"] else None})
            ident = order[0]
            return self.new_trial("config", {"id": ident, "flags": options[ident], "ranker": ranker})
        if not self.cfg.sweeps:
            return self.generate_config_trial()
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
            merged = {**self.current.flags, **flags}
            if effective(merged) != effective(self.current.flags) and merged not in rejected:
                return self.new_trial("config", {"id": ident, "flags": flags, "ranker": s["config_ranker"]})
            self.save()
        return self.generate_config_trial()

    def phase_guidance(self, phase, instruction, choices, context, *, limit=1):
        if not (self.cfg.llm.phase_guidance and self.planner.available and choices):
            return {"workloads": []}
        if phase in ("profile-plan", "profiling", "kernel-profile-expand") and self.planner.calls + 1 >= self.cfg.llm.max_calls:
            return {"workloads": []}
        try:
            context = {**context, "optimization_goal": getattr(self.cfg.policy, "optimization_goal", "")}
            result = self.planner.guide(phase, instruction, choices, context, limit=limit,
                                        round_number=self.trials + 1 if phase != "startup" else None)
        except (TuneError, OSError) as exc:
            self.event("planner-fallback", message=f"{phase}: {exc}")
            return {"workloads": []}
        self.event("phase-guided", guide_phase=phase, selected=result["workloads"],
                   message=f"{phase}: {result['reason']} | selected {result['workloads']}")
        return result

    def supplementary_profiles(self):
        if not ((self.cfg.tasks or getattr(self.cfg.policy, "optimization_goal", "")) and
                self.cfg.profile.enabled and self.cfg.llm.phase_guidance):
            return
        reviews = self.state.setdefault("profile_reviews", {})
        key = self.current.name
        if key not in reviews:
            choices = {w.id: {"concurrency": w.concurrency, "role": w.role,
                              "input_len": w.input_len, "output_len": w.output_len}
                       for w in self.cfg.workloads if w.id not in self.profiles}
            reviews[key] = self.phase_guidance(
                "profiling", "The current trace shortlist is empty. Assess the blocked routes and "
                "pick up to two unprofiled scenarios most likely to reveal a meaningful operator bottleneck.",
                choices, {"operator_weights": operator_weights(self.profiles, self.current, self.cfg),
                          "profiles": compact_profiles(self.profiles), "objective": self.cfg.policy.objective},
                limit=2)
            self.save()
        review = reviews[key]
        if review.get("workloads") and not review.get("measured"):
            self.profiles.update(self.collect(self.current, f"supplemental-{key}", review["workloads"]))
            review["measured"] = True
            self.save()

    def kernel_search_context(self):
        rows = []
        for record in reversed([r for r in self.state["records"] if r["kind"] == "kernel"][-6:]):
            item = {key: record[key] for key in ("trial", "action", "hypothesis", "failure_stage",
                                                 "reason", "kernel_gain_pct", "benchmark_feedback") if key in record}
            evidence = record.get("kernel_evidence")
            if evidence:
                path = self.root / evidence / "comparison.json"
                if path.is_file():
                    item["measured_kernel_comparison"] = strict_json(path.read_bytes())
            if len(rows) < 2 and record.get("artifact"):
                patch = self.root / record["artifact"] / "incremental.patch"
                if patch.is_file():
                    with patch.open(encoding="utf-8") as stream:
                        item["previous_patch_excerpt"] = stream.read(3500)
            rows.append(item)
        return rows

    def explore_objective_routes(self, choices, tasks, summary, reason):
        if not (self.cfg.llm.phase_guidance and self.cfg.llm.allow_patches and self.planner.available):
            return None
        key = self.current.name
        reviews = self.state.setdefault("objective_exploration", {}).setdefault(key, [])
        routes = dict(list(choices.items())[:12]) if self.planner.calls + 1 < self.cfg.llm.max_calls else {}
        declined = {"reason": reason}
        if not routes and len(reviews) >= 2 and all(review["measured"] for review in reviews):
            return None
        tried = {review["id"] for review in reviews}
        sources = {ident: self.sources.snippets(self.current.rev, tasks[route["task"]])
                   for ident, route in list(routes.items())[:5] if route["task"] in tasks}
        for step in range(4):
            if reviews and not reviews[-1]["measured"]:
                review = reviews[-1]
                self.profiles.update(self.collect(self.current, f"objective-review-{key}-{len(reviews)}",
                                                  [review["id"]]))
                review["measured"] = True
                self.save()
            if not self.planner.available:
                break
            if self.planner.calls + 1 >= self.cfg.llm.max_calls:
                break
            workloads = self.workload_choices(
                w for w in self.cfg.workloads
                if w.id not in self.profiles and w.id not in tried) if len(reviews) < 2 and step < 3 else {}
            try:
                result = self.planner.search_kernel(
                    routes, workloads, {**summary, "declined": declined, "editable_source": sources,
                                        "supporting_traces": compact_profiles(self.profiles),
                                        "recent": self.kernel_search_context()},
                    round_number=self.trials + 1)
            except (TuneError, OSError) as exc:
                declined = {"reason": str(exc)}
                self.event("planner-fallback", message=f"kernel search: {exc}")
                continue
            self.event("kernel-search", message=f"{result['kind']} | {result.get('id', '')} | {result['reason']}")
            if result["kind"] == "stop":
                return None
            if result["kind"] == "hypothesis":
                ident = result["id"]
                normalized = " ".join(result["reason"].lower().split())
                if any(" ".join((row["action"].get("direction") or "").lower().split()) == normalized
                       for row in self.state["records"] if row["kind"] == "kernel"):
                    declined = {"reason": "Repeated hypothesis; propose a genuinely different mechanism"}
                    continue
                return ident, result["reason"]
            tried.add(result["id"])
            reviews.append({**result, "measured": False})
            self.save()
        return None

    def objective_kernel_trial(self):
        primary = self.cfg.policy.primary
        verification = case_primary(self.cfg, short=True)
        profiles = {case: self.profiles[case] for case in (primary, verification) if case in self.profiles}
        if primary not in profiles or verification not in profiles:
            self.event("kernel-stop", message="No complete trace pair for the serving objective and double-check")
            return None

        state = self.state
        tasks = {t.id: t for t in self.cfg.tasks}
        rows = operator_weights(profiles, self.current, self.cfg)
        model_enabled = self.cfg.llm.allow_patches and self.planner.available
        if self.cfg.engine == "rsinfer" and model_enabled:
            rows.extend(observed_routes(self.current.rev, profiles, self.cfg, state["records"],
                                        self.control.check, excluded_tasks=state["stopped"], limit=None).values())
        floor = self.cfg.profile.min_headroom_pct
        if self.cfg.policy.objective in ("output_throughput", "request_throughput"):
            floor = max(floor, self.cfg.policy.min_gain_pct)
        choices = {}
        blocked = state.get("unusable_routes", {}).get(self.current.name, {})
        for route in paired_routes(rows, primary, verification, floor):
            task_id = route["task"]
            if route_id(route) in blocked or task_id in state["stopped"]:
                continue
            task = tasks.get(task_id)
            index = state["attempted"].get(task_id, 0)
            if task and index >= task.max_attempts:
                continue
            manual = bool(task and index < len(task.manual_actions))
            if manual or model_enabled:
                choices[route_id(route)] = {**route, "task_focus": task.focus if task else "",
                                            "attempt": index + 1 if task else route["attempt"],
                                            "proposal_origin": "manual" if manual else "external_model"}
        hotspot = profiles[primary]["devices"][profiles[primary]["representative_device"]]["top"][:3]
        summary = {"objective": self.cfg.policy.objective, "primary_workload": primary,
                   "acceptance_workload": verification, "headroom_floor_pct": floor,
                   "optimization_goal": self.cfg.policy.optimization_goal,
                   "profiles": compact_profiles(profiles),
                   "recent": self.kernel_search_context(),
                   "historical_evidence": state.get("knowledge", {}).get("trial_history", [])}
        eligible = dict(list(choices.items())[:5])
        selected = next(iter(eligible), None)
        direction = None
        search_reason = None if selected else "No eligible operator met the paired headroom target."
        reviews = state.get("objective_exploration", {}).get(self.current.name, [])
        if reviews and not reviews[-1]["measured"]:
            search_reason = "Resume the pending exploration profile."
        if (not search_reason and self.cfg.llm.phase_guidance and self.planner.available
                and self.planner.calls + 1 < self.cfg.llm.max_calls):
            try:
                guidance = self.planner.guide(
                    "kernel-direction", "Choose a route and a testable optimization for the throughput or latency goal. "
                    "A route can support several different implementations. Do not repeat a rejected mechanism. "
                    "Use the measured per-shape results and the weaker headroom estimate across both workloads.",
                    eligible, summary, field="routes", round_number=self.trials + 1)
                if guidance["routes"]:
                    selected = guidance["routes"][0]
                    direction = guidance["reason"]
                else:
                    search_reason = guidance["reason"]
            except (TuneError, OSError) as exc:
                self.event("planner-fallback", message=f"objective kernel direction: {exc}")
        if search_reason:
            self.event("kernel-search-needed", message=search_reason)
            alternative = self.explore_objective_routes(choices, tasks, summary, search_reason)
            if alternative is None:
                self.event("kernel-stop", message=f"Direction search found no usable hypothesis "
                           f"for {primary} and {verification} (headroom target {floor:.2f}%). "
                           "Main observed kernels: " + "; ".join(
                               f"{x['name'][:120]} ({x['share_pct']:.1f}%)" for x in hotspot))
                return None
            selected, direction = alternative
        route = choices[selected]
        discovered = route["task"] not in tasks
        if not discovered:
            state["attempted"][route["task"]] = route["attempt"]
        self.event("kernel-direction", message=f"{selected} | paired headroom proxy "
                   f"{route['paired_headroom_pct']:.2f}% | {direction or 'highest measured opportunity'}")
        return self.new_trial("kernel", {"route": route, "attempt": route["attempt"],
                                          "proposal_origin": route["proposal_origin"],
                                          "discovered": discovered, "direction": direction})

    def kernel_trial(self):
        s = self.state
        if s["pending"]:
            return s["pending"]
        if self.cutoff():
            return None
        if getattr(getattr(self.cfg, "profile", None), "objective_routing", False):
            return self.objective_kernel_trial()
        tasks = {t.id: t for t in self.cfg.tasks}
        ranked = shortlist(self.profiles, self.current, self.cfg)
        if not ranked:
            self.supplementary_profiles()
            ranked = shortlist(self.profiles, self.current, self.cfg)
        choices = {}
        for route in ranked:
            task = tasks[route["task"]]
            index = s["attempted"].get(task.id, 0)
            if task.id in s["stopped"] or index >= task.max_attempts:
                continue
            if index < len(task.manual_actions) or (self.cfg.llm.allow_patches and self.planner.available):
                ident = route_id(route)
                if ident not in s.get("unusable_routes", {}).get(getattr(self.current, "name", ""), {}):
                    choices[ident] = (route, index, "manual" if index < len(task.manual_actions) else "external_model")
        if choices:
            selected = next(iter(choices))
            direction = None
            needs_proposal = any(entry[2] == "external_model" for entry in choices.values())
            if (self.cfg.llm.phase_guidance and self.planner.available and
                    (not needs_proposal or self.planner.calls + 1 < self.cfg.llm.max_calls)):
                try:
                    guidance = self.planner.guide(
                        "kernel-direction",
                        "Choose the most promising eligible operator route and state one testable optimization direction. "
                        "Use activity, headroom, recent failures, and skills. Identify which bottleneck to measure.",
                        {key: {**entry[0], "task_focus": tasks[entry[0]["task"]].focus}
                         for key, entry in choices.items()},
                        {"gpu": self.cfg.gpu_product, "objective": self.cfg.policy.objective,
                         "optimization_goal": getattr(self.cfg.policy, "optimization_goal", ""),
                         "profiles": compact_profiles(self.profiles),
                         "historical_evidence": s.get("knowledge", {}).get("trial_history", []),
                         "recent": [{k: row[k] for k in ("trial", "status", "gain_pct", "reason", "violations")
                                     if k in row} for row in s["records"][-5:]]},
                        field="routes", round_number=self.trials + 1)
                    if guidance["routes"]:
                        selected = guidance["routes"][0]
                        direction = guidance["reason"]
                except (TuneError, OSError) as exc:
                    self.event("planner-fallback", message=f"kernel direction: {exc}")
            route, index, origin = choices[selected]
            s["attempted"][route["task"]] = index + 1
            action = {"route": route, "attempt": index + 1, "proposal_origin": origin}
            if direction is not None:
                action["direction"] = direction
                self.event("kernel-direction", message=f"{selected}: {direction}")
            return self.new_trial("kernel", action)
        pending = self.discover_kernel_trial()
        if pending:
            return pending
        self.event("kernel-stop", message="no eligible trace route or candidate budget" if not ranked else
                   "hot routes remain, but no more configured proposals for them")
        return None

    def discovery_profile_more(self):
        reviews = self.state.setdefault("discovery_profiles", {}).setdefault(self.current.name, [])
        covered = {case for review in reviews if review.get("measured") for case in review["workloads"]}
        if reviews and not reviews[-1].get("measured"):
            review = reviews[-1]
        else:
            choices = {w.id: {"concurrency": w.concurrency, "role": w.role}
                       for w in self.cfg.workloads if w.id not in self.profiles and w.id not in covered}
            if not choices:
                return False
            review = self.phase_guidance(
                "kernel-profile-expand", "Choose workload cases to expose new operator bottlenecks.",
                choices, {"optimization_goal": self.cfg.policy.optimization_goal,
                          "profiles": compact_profiles(self.profiles)}, limit=2)
            if not review["workloads"]:
                review["workloads"] = list(choices)[:2]
            reviews.append(review)
            self.save()
        label = f"discovery-{self.current.name}-{len(reviews):02d}"
        self.profiles.update(self.collect(self.current, label, review["workloads"]))
        review["measured"] = True
        self.save()
        return True

    def discover_kernel_trial(self):
        goal = getattr(self.cfg.policy, "optimization_goal", "")
        if not (goal and self.cfg.engine == "rsinfer" and self.cfg.profile.enabled and self.cfg.llm.allow_patches
                and self.planner.available):
            return None
        self.supplementary_profiles()
        while self.planner.available:
            blocked = self.state.get("unusable_routes", {}).get(self.current.name, {})
            choices = observed_routes(self.current.rev, self.profiles, self.cfg, self.state["records"],
                                      self.control.check, excluded_routes=blocked,
                                      excluded_tasks=self.state["stopped"])
            if choices and any(route["attempt"] == 1 for route in choices.values()):
                break
            if not self.discovery_profile_more():
                if choices:
                    break
                self.event("kernel-discovery-empty",
                           message="no untried traced operator mapped to an editable RSInfer kernel Unit")
                return None
        else:
            return None
        selected = next(iter(choices))
        direction = f"Test the serving impact of optimizing the observed {choices[selected]['symbol']} launch."
        if self.planner.calls + 1 < self.cfg.llm.max_calls:
            try:
                result = self.planner.guide(
                    "kernel-discovery", "Select one observed kernel and propose a testable optimization toward the goal. "
                    "Prefer untried routes. Compare the headroom proxy and prioritize a route on the actual objective workload. "
                    "Avoid hypotheses whose plausible serving gain is below the required gain.",
                    choices, {"optimization_goal": goal, "objective": self.cfg.policy.objective,
                              "primary_workload": self.cfg.policy.primary,
                              "required_gain_pct": self.cfg.policy.min_gain_pct, "flags": self.current.flags, "profiles": compact_profiles(self.profiles),
                              "historical_evidence": self.state.get("knowledge", {}).get("trial_history", []),
                              "recent": [{k: row[k] for k in ("trial", "status", "reason", "gain_pct", "hypothesis")
                                          if k in row} for row in self.state["records"][-5:]]},
                    field="routes", round_number=self.trials + 1)
                if result["routes"]:
                    selected, direction = result["routes"][0], result["reason"]
                else:
                    self.event("kernel-discovery-review", message=result["reason"])
            except (TuneError, OSError) as exc:
                self.event("planner-fallback", message=f"kernel discovery: {exc}")
        self.event("kernel-discovery", message=f"{selected}: {direction}")
        route = choices[selected]
        return self.new_trial("kernel", {"route": route, "attempt": route["attempt"],
                                          "proposal_origin": "external_model",
                                          "discovered": True, "direction": direction})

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
                except (GPUUnavailable, PortRangeExhausted):
                    raise
                except (TuneError, OSError) as exc:
                    self.event("ncu-unavailable", message=str(exc)[:1200])
            run_tag = hashlib.sha256(self.root.name.encode()).hexdigest()[:12]
            marker = f"tune_r{run_tag}_{pending['trial'].replace('-', '_')}"
            context = {
                "required_trace_marker": marker,
                "gpu_product": self.cfg.gpu_product, "architecture": arch, "objective": self.cfg.policy.objective,
                "engine": self.cfg.engine, "unit": task.unit,
                "flags": self.current.flags, "route": pending["action"]["route"], "shape_weights": task.shapes,
                "direction": pending["action"].get("direction"), "task_focus": task.focus,
                "optimization_goal": self.cfg.policy.optimization_goal,
                "gpu_marker_required": getattr(task, "gpu_marker_required", False),
                "measured_kernel_feedback": self.kernel_search_context(),
                "shape_spec": self.runner.specs.get(task.id, {}).get("data"),
                "profiles": compact_profiles(self.profiles), "ncu_counters": counters,
                "methods": METHODS["common"] + METHODS[arch], "knowledge": self.state["knowledge"],
                "source": self.sources.snippets(self.current.rev, task),
                "recent": [{k: row[k] for k in ("trial", "status", "failure_stage", "gain_pct",
                         "violations", "hypothesis", "kernel_gain_pct", "repair_context", "benchmark_feedback")
                            if k in row} for row in recent],
            }
            for _ in range(3):
                if not self.planner.available:
                    break
                raw = self.planner.suggest(context, round_number=self.trials + 1)
                write_json(out / "model_action.json", raw)
                try:
                    action = self.validated_proposal(normalize_trace_marker(raw, marker), pending, task)
                except TuneError as error:
                    context["repair_error"] = str(error)
                    self.event("proposal-repair", trial=pending["trial"], message=str(error))
                    continue
                write_json(out / "action.json", action)
                return action
            raise ProposalUnavailable(context.get("repair_error", "No model budget for a valid patch"))
        action = self.validated_proposal(action, pending, task)
        write_json(out / "action.json", action)
        return action

    def validated_proposal(self, action, pending, task):
        action = validate_action(action, task)
        if action["kind"] == "patch":
            if pending["action"].get("discovered"):
                target = pending["action"]["route"]["kernel_regex"]
                if not any(re.search(target, edit["old"]) for edit in action["edits"]):
                    raise TuneError("discovered proposal must edit the observed kernel symbol")
            marker = action["trace_marker"]
            if marker in {t.id for t in self.cfg.tasks} or marker in {e["marker"] for e in self.current.engagements}:
                raise TuneError("trace marker already in use")
            if getattr(task, "gpu_marker_required", False):
                code = "\n".join(edit["new"] for edit in action["edits"])
                entry = r"(?m)^\s*@(?:triton\.)?jit\b(?:(?!^\s*def\b)[\s\S]){0,1200}\bdef\s+\w*" + re.escape(marker) + r"\w*\s*\("
                if not re.search(entry, code):
                    raise TuneError("task requires the trace marker on a Triton GPU entrypoint; a Python wrapper is not dispatch evidence")
            edits = canonical(action["edits"]).replace(marker, "TUNE_MARKER")
            key = self.current.rev.commit + ":" + hashlib.sha256(edits.encode()).hexdigest()
            if key in self.state["actions_seen"]:
                raise TuneError("duplicate proposal for this revision")
            pending["fingerprint"] = key
        return action

    def kernel_gate(self, candidate, task, out):
        folder = out / "kernel"
        samples = []
        for name, variant in (("a1", self.current), ("b1", candidate), ("b2", candidate), ("a2", self.current)):
            self.control.check()
            samples.append(self.runner.checkpoint_measurement(
                f"{candidate.name}-kernel/{name}", folder / name, {"commit": variant.rev.commit, "task": task.id},
                lambda path: self.runner.evaluate_kernel(variant.rev, task, path), leg=name))
        result = compare_kernel(samples, task, self.cfg.policy.max_noise_pct)
        result["artifact"] = str(folder.relative_to(self.root))
        write_json(folder / "comparison.json", result)
        return result

    def engagement(self, candidate, route, task, marker, out):
        if self.cfg.profile.objective_routing:
            folder = out / "engagement"
            verification = tuple(dict.fromkeys((route["case"], route.get("acceptance_case", route["case"]))))
            patterns = {task.id: task.kernel_regex, marker: marker_pattern(marker)}
            evidence = {}
            for name in verification:
                a, a_dir = self.profile_sample(self.current, name, patterns, folder / name / "a",
                                               f"{candidate.name}-engagement-{name}-control")
                b, b_dir = self.profile_sample(candidate, name, patterns, folder / name / "b",
                                               f"{candidate.name}-engagement-{name}-candidate")
                device = route.get("acceptance_device") if name == route.get("acceptance_case") else route["device"]
                measured_route = {**route, "device": device or route["device"]}
                if marker_present(a, marker) or not proves_engagement(a, b, measured_route, self.cfg):
                    raise TuneError(f"{name}: new marker not uniquely active on the routed GPU")
                evidence[name] = {"a": str(a_dir.relative_to(self.root)), "b": str(b_dir.relative_to(self.root))}
            write_json(folder / "verification.json", evidence)
            return str(folder.relative_to(self.root))
        case = self.cfg.workload(route["case"])
        patterns = {task.id: task.kernel_regex, marker: marker_pattern(marker)}
        def measure(folder):
            a = self.capture_profile(self.current, case, patterns, folder / "a")
            b = self.capture_profile(candidate, case, patterns, folder / "b")
            if marker_present(a, marker) or not proves_engagement(a, b, route, marker, self.cfg):
                raise TuneError("kernel engagement gate: new marker not uniquely active on the routed GPU")
            return True
        _, folder = self.runner.guarded(f"{candidate.name}-engagement", out / "engagement", measure)
        return str(folder.relative_to(self.root))

    def diagnose(self, candidate, pending, out, feedback):
        if not self.cfg.profile.enabled or not self.cfg.profile.diagnose_rejections:
            return None
        if self.cfg.profile.objective_routing:
            feedback = [row for row in feedback if row["gate_violation"] and any(
                metric["worst_pair_pct"] < -self.cfg.policy.max_regression_pct[name]
                for name, metric in row["metrics"].items())]
            if not feedback:
                self.event("trace-skipped", trial=pending["trial"], message="No measured material regression to diagnose")
                return None
        target = next((row["case"] for row in feedback if row["gate_violation"]),
                      pending["action"].get("route", {}).get("case", self.cfg.policy.primary))
        if self.cfg.llm.phase_guidance:
            eligible = {row["case"]: row for row in feedback if row["gate_violation"]}
            review = self.substep(pending, "bench_guidance", lambda: self.phase_guidance(
                "bench", "Explain the measured regression and choose the failed case to profile next.",
                eligible, {"candidate_flags": candidate.flags, "feedback": feedback,
                           "objective": self.cfg.policy.objective}))
            if review["workloads"]:
                target = review["workloads"][0]
        w = self.cfg.workload(target)
        patterns = {t.id: t.kernel_regex for t in self.cfg.tasks}
        def capture(folder):
            a = self.capture_profile(self.current, w, patterns, folder / "a", diagnostic=True)
            b = self.capture_profile(candidate, w, patterns, folder / "b", diagnostic=True)
            return compare_traces(a, b)
        self.event("trace-diagnosis", trial=pending["trial"], workload=w.id)
        try:
            if self.cfg.profile.objective_routing:
                folder = out / "diagnosis"
                a, _ = self.profile_sample(self.current, w.id, patterns, folder / "a",
                                           f"{candidate.name}-diagnostic-control", diagnostic=True)
                b, _ = self.profile_sample(candidate, w.id, patterns, folder / "b",
                                           f"{candidate.name}-diagnostic-candidate", diagnostic=True)
                result = compare_traces(a, b)
            else:
                result, folder = self.runner.guarded(f"{candidate.name}-critical-path", out / "diagnosis", capture)
        except (GPUUnavailable, PortRangeExhausted):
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
        action_summary = p["action"].get("direction") or p["action"].get("hypothesis")
        if action_summary is None:
            action_summary = canonical(p["action"].get("flags", p["action"].get("route", {})))
        self.event("trial-start", trial=trial,
                   message=f"{kind} | {self.trials + 1}/{self.cfg.policy.max_trials} | {action_summary}")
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
                discovered = p["action"].get("discovered", False)
                if discovered:
                    task = Task(route["task"], route["kernel_regex"], tuple(route["files"]), (), {}, {},
                                1.25, 0, 0, 1, (), route["kernel_regex"], (), None, route["unit"])
                    info["kernel_validation"] = "serving_parity_and_dispatch"
                else:
                    task = next(t for t in self.cfg.tasks if t.id == route["task"])
                action = self.substep(p, "source_action", lambda: self.proposal(p, task, out))
                info["hypothesis"] = action["hypothesis"]
                self.event("kernel-proposal", trial=trial, message=action["hypothesis"])
                if action["kind"] == "stop":
                    self.state["stopped"] = sorted(set(self.state["stopped"]) | {task.id})
                    raise ProposalUnavailable(f"planner stopped {task.id}: {action['hypothesis']}")
                failure_stage = "apply"
                marker = action["trace_marker"]
                rev = self.sources.attempt(trial, self.current.rev, action, task)
                dispatch_cases = dict.fromkeys((route["case"], route.get("acceptance_case", route["case"])))
                candidate = Variant(rev, self.current.flags, trial, self.current.engagements + tuple(
                    {"case": case, "device": (route.get("acceptance_device") or route["device"])
                     if case == route.get("acceptance_case") else route["device"],
                     "task": task.id, "marker": marker} for case in dispatch_cases))
                (out / "incremental.patch").write_text(self.sources.patch(self.current.rev.commit, rev.commit))
                if not discovered:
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
                failure_stage = "serving_double_check"
                result = self.substep(p, "double_check", lambda: self.validation(
                    self.current, candidate, out / "serving", "AB", self.cfg.policy.blocks, short=True))
                info["double_check"] = result["artifact"]
                info["aba"] = info["double_check"]  # Compatibility for existing artifact readers.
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
        except ProposalUnavailable as exc:
            blocked = self.state.setdefault("unusable_routes", {}).setdefault(self.current.name, {})
            blocked[route_id(route)] = str(exc)
            if not discovered and self.state["attempted"].get(task.id, 0):
                self.state["attempted"][task.id] -= 1
            self.state["pending"] = None
            self.save()
            self.event("proposal-skipped", trial=trial, message=f"{exc} | trial budget unchanged")
            return
        except (GPUUnavailable, PortRangeExhausted):
            raise
        except (TuneError, OSError) as exc:
            error = str(exc)[:2800]
        passed = error is None and result is not None and result["passed"] and "double_check" in info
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
            primary = result.get("primary_workload", self.cfg.policy.primary)
            row["gain_workload"] = primary
            row["gain_pct"] = result["workloads"][primary][self.cfg.policy.objective]["gain_pct"]
            row["violations"] = result["violations"]
        previous = self.current
        if passed:
            self.sources.pin(f"candidates/{trial}", candidate.rev.commit)
            write_json(self.root / "candidate_pool" / f"{trial}.json",
                       {**self.describe(candidate), "base": self.describe(previous), "ab": info["ab"], "double_check": info["double_check"], "aba": info["aba"]})
            self.current = candidate
            self.state["current"] = self.describe(candidate)
            self.state["stale"] = 0
        else:
            self.state["stale"] += 1
        if p.get("fingerprint"):
            self.state["actions_seen"].append(p["fingerprint"])
        self.state["records"].append(row)
        self.state["pending"] = None
        if passed or (self.cfg.profile.reprofile_each_round and not self.cfg.profile.objective_routing):
            self.state["next_profile"] = f"after-{trial}"
        self.save()
        self.restore_records()
        self.publish_experience()
        detail = row.get("reason") or next(iter(row.get("violations", ())), "")
        if "gain_pct" in row:
            detail = f"{row['gain_workload']}: {row['gain_pct']:+.2f}% | {detail}"
        self.event(row["status"], trial=trial, message=detail.rstrip(" |"))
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
            trace, _ = self.profile_sample(self.current, case, patterns, out / case, f"final-{case}-engagement")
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
                out = self.root / "baseline"
                plan = self.bench_plan(out, self.original)
                initial, probes = self.runner.serving_leg(
                    self.original, out, group="original-baseline",
                    workload_ids=plan["workloads"] if plan else None)
                write_json(out / "metrics.json", initial)
                self.state.update(initial=initial, probes=probes, baseline_artifact=str(out.relative_to(self.root)))
                self.save()
            profiles = self.collect(self.original, "baseline")
            if self.cfg.profile.enabled and not profiles:
                raise TuneError("initial profiling did not produce any usable trace; inspect profiles/baseline")
            self.state.update(profiles=profiles, stage="config")
            self.save()
        if self.state["stage"] == "config":
            self.event("stage-start", message="configuration tuning")
            while True:
                self.reprofile()
                pending = self.config_trial()
                if not pending:
                    break
                self.run_trial(pending)
            self.state.update(stale=0, stage="kernel")
            self.save()
        if self.state["stage"] == "kernel":
            goal = self.cfg.policy.optimization_goal or self.cfg.policy.objective
            self.event("stage-start", message=f"operator tuning | goal={goal}")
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
                reuse = None
                if double_check_only_final(self.cfg):
                    # Reuse the same A/B evidence only if its control was the original.
                    trial = next(row for row in self.state["records"] if row["trial"] == self.current.name)
                    if trial["parent_commit"] == self.original.rev.commit and trial["parent_flags"] == self.original.flags:
                        reuse = self.root / trial["double_check"]
                phase = "double-check AB" if double_check_only_final(self.cfg) else "full AB"
                self.event("final-validation", message=f"{self.current.name} vs original ({phase})")
                try:
                    self.confirm_engagement(self.root / "final" / "engagement")
                    final = self.validation(self.original, self.current, self.root / "final",
                                            "AB", self.cfg.policy.final_blocks, final=True, reuse=reuse)
                except (GPUUnavailable, PortRangeExhausted):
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
        reason = ("max_trials" if self.trials >= self.cfg.policy.max_trials else
                  "model budget exhausted" if self.planner.calls >= self.cfg.llm.max_calls else
                  "no eligible candidates remain")
        self.event("finished", message=f"{outcome['status']} | {reason} | "
                   f"{self.trials}/{self.cfg.policy.max_trials} trials", state="completed")
        self.publish_experience()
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
        summary["double_check_workloads"] = [w.id for w in self.cfg.double_check_workloads]
        if self.cfg.final_workloads:
            summary["holdout_workloads"] = [w.id for w in self.cfg.final_workloads]
        elif not self.cfg.double_check_workloads:
            summary["holdout_workloads"] = []
        summary["protocol"] = ("search AB / double-check AB (including final acceptance)"
                               if double_check_only_final(self.cfg) else "AB / independent AB / final full AB")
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
            if row.get("gain_workload") and row["gain_workload"] != self.cfg.policy.primary:
                gain += f" ({row['gain_workload']})"
            note = row.get("reason") or next(iter(row.get("violations", [])), "—")
            note = " ".join(note.split())[:200].replace("|", "\\|")
            rows.append(f"| {row['trial']} | {row['parent']} | {row['status']} | {gain} | {note} |")
        rows += ["", "细节见 report.json、profiles/、trials/、events.jsonl；交付物在 delivery/。"]
        (self.root / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
