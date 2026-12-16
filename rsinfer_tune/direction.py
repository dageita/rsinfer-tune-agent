"""Rank evidence within an incumbent. Never change performance acceptance."""
import re


def progress(records, parent, task, history):
    best, stale, last = None, 0, None
    for i, row in enumerate(records):
        if row.get("parent") != parent or row.get("action", {}).get("route", {}).get("task") != task:
            continue
        last = i
        gain = row.get("kernel_gain_pct")
        if gain is not None and gain > 0 and (best is None or gain > best + 0.25):
            best, stale = gain, 0
        else:
            stale += 1
    remaining = 0
    if last is not None and stale >= 2:
        # Count other trials or declined serving proposals, without double counting.
        age = len(records) - last - 1 + sum("skipped" in h and h.get("trial", 0) > last + 1 for h in history)
        remaining = max(0, min(8, stale if best else 2 * stale) - age)
    return {"best_kernel_pct": best, "stale": stale, "cooldown": remaining}


def best_reference(root, state, current, task_id):
    """Use only the same source, flags and benchmark scope. Never execute history."""
    candidates = []
    for row in state.get("knowledge", {}).get("trial_history", []):
        if (row.get("comparison_scope") == "exact" and row.get("direction") == task_id
                and row.get("parent_commit") == current.rev.commit and row.get("parent_flags") == current.flags):
            candidates.append(row)
    for row in state["records"]:
        if row.get("parent") == getattr(current, "name", "") and row.get("action", {}).get("route", {}).get("task") == task_id:
            candidates.append({**row, "run": root.name})
    wins = [r for r in candidates if (r.get("kernel_gain_pct") or 0) > 0]
    if not wins:
        return None
    row = max(wins, key=lambda r: r["kernel_gain_pct"])
    info = {k: row[k] for k in ("run", "trial", "kernel_gain_pct", "reason", "hypothesis",
                                "shape_worst_pair_pct", "kernel_violations", "selective_dispatch_estimate") if k in row}
    if re.fullmatch(r"run-[\w-]+", row["run"]) and re.fullmatch(r"t\d+-kernel", row["trial"]):
        path = root.parent / row["run"] / "trials" / row["trial"] / "incremental.patch"
        if path.is_file() and path.resolve() == path.absolute():
            with path.open(encoding="utf8", errors="replace") as f:
                info["untrusted_patch_excerpt"] = f.read(6000)
    return info
