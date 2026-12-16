"""Compact, source-scoped evidence from local RSI experiment artifacts."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .common import TuneError, strict_json, write_json
from .exploration import serving_mechanism


SERVING_STAGES = {"serving_ab", "serving_aba", "serving_double_check"}
MEASURED_OUTCOMES = {"promoted", "serving_rejected", "kernel_rejected"}


def read_object(path):
    try:
        value = strict_json(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, TuneError):
        return {}


def startup_diagnostic(result):
    if not isinstance(result, dict) or not isinstance(result.get("diagnostics"), list):
        return ""
    errors = []
    for entry in result["diagnostics"]:
        if not isinstance(entry, dict) or entry.get("severity") != "error" or not entry.get("reason"):
            continue
        reason = re.sub(r" at /[^\n]+/snapshots/[^/]+/engine/", " at engine/", str(entry["reason"]))
        errors.append(f"{entry.get('code', '')} {entry.get('subject', '')} {reason}"[:500])
    return " | ".join(errors[:3])


def prior_startup_failure(root, trial):
    reason = trial.get("reason", "")
    if reason.startswith("RSInfer startup aborted: "):
        return reason
    if not reason.startswith("RSInfer failed to commit a loopback startup: "):
        return ""
    path = Path(reason.split(": ", 1)[1])
    if path.parts[-3:] != ("rsinfer-run", "control", "control.json"):
        return ""
    if not path.resolve().is_relative_to((root / "trials").resolve()):
        return ""
    detail = startup_diagnostic(read_object(path).get("result"))
    return "RSInfer startup aborted: " + detail if detail else ""


def trial_summary(row):
    action = row.get("action", {})
    route = action.get("route", {})
    stage = row.get("failure_stage")
    reason = row.get("reason") or next(iter(row.get("violations", [])), "")
    if row.get("status") == "promoted":
        outcome = "promoted"
    elif any(word in reason.lower() for word in (
            "bench client changed after preflight", "connection refused", "http wall timeout", "no space left", "gpu readiness", "address already in use",
            "engine exited", "server exited", "request failed at ", "http 429", "http 50")):
        outcome = "infrastructure"
    elif stage in SERVING_STAGES and "gain_pct" in row and row.get("violations") and not row.get("reason"):
        outcome = "serving_rejected"
    elif stage == "kernel_measurement" and "kernel_gain_pct" in row:
        outcome = "kernel_rejected"
    elif stage == "proposal":
        outcome = "proposal"
    else:
        outcome = "validation"
    keep = ("trial", "kind", "parent_commit", "parent_flags", "commit", "flags", "gain_pct",
            "gain_workload", "kernel_gain_pct", "failure_stage", "artifact", "mechanism")
    return {**{k: row[k] for k in keep if k in row}, "outcome": outcome,
            "direction": action.get("id") or route.get("symbol") or route.get("task") or "",
            "route_case": route.get("case"),
            "hypothesis": (row.get("hypothesis") or action.get("hypothesis") or action.get("direction") or "")[:450],
            "reason": reason[:400],
            "hot_update": (row.get("live_probe") or {}).get("status"),
            "hot_reloaded_units": sorted({unit for entry in (row.get("live_probe") or {}).get("reloads", [])
                                          for unit in entry.get("units", [])})}


def read_run(root, *, state=None, status=None):
    meta = read_object(root / "run_meta.json")
    cfg = read_object(root / "input_config.json")
    if not meta or not cfg:
        return None
    state = read_object(root / "checkpoint.json") if state is None else state
    status = read_object(root / "status.json") if status is None else status
    report = read_object(root / "report.json")
    delivery = read_object(root / "delivery" / "winner.json")
    gate = report.get("verified_comparison") or {}
    primary = gate.get("primary_workload") or cfg.get("policy", {}).get("primary")
    metric = cfg.get("policy", {}).get("objective", "output_throughput")
    gain = gate.get("workloads", {}).get(primary, {}).get(metric, {}).get("gain_pct")
    return {"run": root.name, "gpu_product": cfg.get("gpu_product"), "engine": cfg.get("engine", meta.get("engine")),
            "model": Path(cfg.get("model_path", "")).name, "base_commit": meta.get("source_commit"),
            "scope": (state.get("knowledge") or {}).get("scope"),
            "state": status.get("state"), "stage": state.get("stage", status.get("stage")),
            "message": str(status.get("message", ""))[:360],
            "delivery": {"status": delivery.get("status"), "candidate": delivery.get("candidate"),
                         "workload": primary, "gain_pct": gain},
            "trials": [trial_summary(row) for row in state.get("records", report.get("trials", []))]}


def card_path(directory, card):
    product = card.get("gpu_product")
    if product not in ("L20", "H20"):
        raise TuneError("history needs a supported GPU product")
    return directory / "experiments" / product / (card["run"] + ".json")


def format_md(value):
    return " ".join(str(value if value is not None else "—").split()).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def trial_table(card):
    rows = ["| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |",
            "|---|---|---|---|---:|---:|---|"]
    for t in card["trials"]:
        serving = f"{t['gain_pct']:+.3f}%" if t.get("gain_pct") is not None else "—"
        kernel = f"{t['kernel_gain_pct']:+.3f}%" if t.get("kernel_gain_pct") is not None else "—"
        evidence = t.get("reason") or t.get("hypothesis") or t.get("hot_update")
        cells = (t["trial"], t["direction"], t["outcome"], t.get("gain_workload") or t.get("route_case"),
                 serving, kernel, evidence)
        rows.append("| " + " | ".join(format_md(x) for x in cells) + " |")
    return rows


def publish(directory, root, *, state=None, status=None):
    card = read_run(root, state=state, status=status)
    if card is None:
        return
    write_json(card_path(directory, card), card)
    rows = [f"# {card['run']} experiment experience", "",
            f"- State: {format_md(card['state'])}",
            f"- Final delivery: {format_md(card['delivery']['status'])}", "", *trial_table(card), ""]
    out = root / "experience.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text("\n".join(rows), encoding="utf-8")
    tmp.replace(out)


def export_markdown(cards, path):
    totals = Counter(t["outcome"] for card in cards for t in card["trials"])
    rows = ["# RSInfer local experiment history", "",
            f"{len(cards)} runs, {sum(totals.values())} recorded trials.",
            "", "Promotion is a candidate decision. A final delivered improvement requires final acceptance.",
            "Infrastructure, proposal, and validation failures do not establish a performance regression.",
            "", "## Outcome counts", ""]
    rows.extend(f"- {key}: {count}" for key, count in sorted(totals.items()))
    rows.extend(["", "## Run index", "",
                 "| Run | State | Trials | Final delivery | Detail |", "|---|---|---:|---|---|"])
    for card in cards:
        cells = (card["run"], card["state"], len(card["trials"]), card["delivery"]["status"], card["message"])
        rows.append("| " + " | ".join(format_md(x) for x in cells) + " |")
    for card in cards:
        if card["trials"]:
            rows.extend(["", f"## {card['run']}", "", *trial_table(card)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def relevant(directory, product, engine, model, scope):
    evidence, rejected, failures = [], [], {}
    paths = sorted((directory / "experiments" / product).glob("run-*.json"), reverse=True)
    for path in paths:
        card = read_object(path)
        if card.get("engine") != engine or card.get("model") != model:
            continue
        exact = bool(scope and card.get("scope") == scope)
        run = card["run"]
        for trial in reversed(card["trials"]):
            outcome = trial["outcome"]
            if outcome not in MEASURED_OUTCOMES:
                if engine == "rsinfer" and run == path.stem and trial.get("kind") == "kernel":
                    failure = prior_startup_failure(directory.parent / run, trial)
                    if failure:
                        key = re.sub(r"\.py:\d+", ".py", failure)
                        failures.setdefault(key, {**trial, "run": run, "reason": failure,
                                                  "comparison_scope": "exact" if exact else "related",
                                                  "outcome": "startup_failed", "performance_measured": False})
                continue
            item = {**trial, "run": run, "comparison_scope": "exact" if exact else "related",
                    "final_delivery": card["delivery"]["status"]}
            if (run == path.stem and trial.get("direction", "").startswith("serving-")
                    and re.fullmatch(r"t[0-9]+-kernel", trial["trial"])):
                if not item.get("mechanism"):
                    raw = read_object(directory.parent / run / "trials" / trial["trial"] / "action.json")
                    edits = raw.get("edits")
                    if isinstance(edits, list) and all(isinstance(e, dict) for e in edits):
                        _, item["mechanism"] = serving_mechanism(edits)
            evidence.append(item)
            if (exact and outcome == "serving_rejected" and trial.get("kind") == "config"
                    and trial["gain_pct"] <= 0):
                if all(k in trial for k in ("parent_commit", "parent_flags", "flags")):
                    rejected.append({key: trial[key] for key in ("parent_commit", "parent_flags", "flags")})
    evidence.sort(key=lambda x: (x["comparison_scope"] != "exact", x["outcome"] != "promoted",
                                 x["outcome"] == "kernel_rejected"))
    diverse = {}
    for item in evidence:
        key = (item["comparison_scope"], item["outcome"], item["direction"])
        diverse.setdefault(key, item)
    selected = list(diverse.values())[:14]
    # Keep the strongest positive microbenchmark even after many newer rejections.
    strongest = {}
    for row in evidence:
        if row["comparison_scope"] == "exact" and (row.get("kernel_gain_pct") or 0) > 0:
            key = (row["direction"], row.get("parent_commit"), str(sorted(row.get("parent_flags", {}).items())))
            if key not in strongest or row["kernel_gain_pct"] > strongest[key]["kernel_gain_pct"]:
                strongest[key] = row
    selected.extend(row for row in strongest.values() if row not in selected)
    # Reserve space for the dominant kernel even when serving experiments fill the history.
    for item in evidence:
        if item["outcome"] == "kernel_rejected" and item not in selected:
            selected.append(item)
            break
    # Keep distinct implementations of one operator visible across runs.
    additional = [item for item in evidence if item["outcome"] == "kernel_rejected" and item not in selected]
    selected.extend(additional[:4])
    for item in selected:
        if "kernel_gain_pct" not in item or not re.fullmatch(r"t[0-9]+-kernel", item["trial"]):
            continue
        run = item["run"]
        if not re.fullmatch(r"run-[a-zA-Z0-9_-]+", run):
            continue
        comparison = directory.parent / run / "trials" / item["trial"] / "kernel" / "comparison.json"
        shapes = read_object(comparison).get("shapes") or {}
        if isinstance(shapes, dict):
            item["shape_worst_pair_pct"] = {key: value["worst_pair_pct"] for key, value in shapes.items()
                                            if isinstance(value, dict) and "worst_pair_pct" in value}
    return selected + list(failures.values())[:4], rejected
