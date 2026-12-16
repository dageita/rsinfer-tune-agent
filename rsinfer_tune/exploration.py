"""Serving hypotheses for an exhausted operator shortlist. These are leads, not measured gains."""

# Relative to engine/. Only seed the prompt with files present in this revision.
LEADS = {
    "projection": ("Reduce projection calls or intermediate copies at the producer/consumer boundary. "
                   "Check existing packing and weight loading before suggesting fusion.",
                   "models/qwen38/unit.py", "layers/linear/unit.py"),
    "graph-rows": ("Inspect padded decode rows and graph replay buckets for wasted projection work. "
                   "Preserve graph addresses and correctness for partial batches.",
                   "core/plan/graph.py", "core/plan/unit.py"),
    "mlp": ("Trace gate/up through activation to down projection. Remove redundant layouts or memory passes.",
            "layers/activation/unit.py", "models/qwen38/unit.py"),
    "batch": ("Remove avoidable CPU staging, per-token allocation or synchronization in batch construction.",
              "worker/batch/unit.py", "executors/pytorch/unit.py"),
    "residual": ("Investigate residual addition and normalization across layer boundaries, preserving rounding.",
                 "layers/norm/unit.py", "models/qwen38/unit.py"),
    "schedule": ("Reduce scheduler gaps and blocking handoffs without changing batching semantics or fairness.",
                 "core/sched/loop.py", "core/worker/unit.py"),
    "kv": ("Look for repeated page-table construction or KV metadata copies on the decode path.",
           "layers/attn/paged.py", "layers/attn/unit.py"),
    "state": ("Avoid redundant recurrent-state gathers or layout conversions, preserving slot reuse.",
              "layers/gdn/unit.py", "models/qwen38/unit.py"),
    "sampling": ("Inspect last-token selection, logits and sampling transfers. Preserve sampling and RNG semantics.",
                 "layers/sampler/unit.py", "executors/pytorch/unit.py"),
    "open": ("Find an independent mechanism anywhere in the active serving path using trace and source evidence. "
             "Look beyond individual GPU kernels and inspect the actual callers.",
             "executors/pytorch/unit.py", "models/qwen38/unit.py"),
}


def direction_stats(history):
    """Only completed comparisons are evidence about speed. Keep phases separate."""
    stats = {}
    for row in history:
        item = stats.setdefault(row["lead"], dict(visits=0, declines=0, errors=0, measured=0,
                                                 promoted=0, recorded_calls=0, optional_saved=0))
        item["visits"] += 1
        item["recorded_calls"] += row.get("model_calls", 0)
        item["optional_saved"] += row.get("optional_saved", 0)
        item["promoted"] += int(row.get("status") == "promoted")
        if "skipped" in row:
            item["declines"] += 1
        elif row.get("reason") or (row.get("status") == "rejected" and "gain_pct" not in row):
            item["errors"] += 1
        elif "gain_pct" in row:
            item["measured"] += 1
            stage = "check" if row.get("failure_stage") == "serving_double_check" or row.get("status") == "promoted" else "search"
            key = "best_" + stage + "_pct"
            if key not in item or row["gain_pct"] > item[key]:
                item[key] = round(row["gain_pct"], 4)
                item[stage + "_trial"] = row["trial"]
    return stats


def frontier(files, history, target=None):
    tracked = set(files)
    choices = {}
    for name, (focus, *paths) in LEADS.items():
        hints = ["engine/" + path for path in paths if "engine/" + path in tracked]
        if hints or name == "open":
            choices[name] = {"focus": focus, "files": hints, "visits": 0}
    for row in history:
        if row["lead"] in choices:
            choices[row["lead"]]["visits"] += 1
    # Once every lead has been inspected, cool down repeated declines or small measured effects.
    if all(item["visits"] for item in choices.values()):
        for name in list(choices):
            if name == "open":
                continue
            recent = [row for row in history[-24:] if row["lead"] == name]
            if len(recent) >= 2 and all("skipped" in row or row.get("status") == "rejected"
                                        for row in recent[-2:]):
                del choices[name]
    # Offer one extra follow-up to a near miss, without starving unvisited paths.
    if target and target > 0 and all(item["visits"] for item in choices.values()):
        for name, stats in direction_stats(history).items():
            if name in choices and stats.get("best_search_pct", 0) >= target * 0.75:
                choices[name]["priority_bonus"] = 1
    def cost(item):
        return item["visits"] - item.get("priority_bonus", 0)
    minimum = min(cost(x) for x in choices.values())
    return {k: v for k, v in choices.items() if cost(v) == minimum}


def serving_mechanism(edits):
    """Classify concrete edits using newly introduced code, excluding comments and unchanged context."""
    from difflib import SequenceMatcher

    lines = []
    for edit in edits:
        old = (edit.get("old") or "").splitlines()
        new = (edit.get("new") or "").splitlines()
        for op, _, _, start, end in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if op in ("insert", "replace"):
                lines.extend(line.split("#", 1)[0] for line in new[start:end])
    code = "\n".join(lines)
    if all(token in code for token in ("in_proj_qkvz.weight", "in_proj_ba.weight", "torch.cat")):
        return "projection", "GDN stacked QKVZ+BA projection"
    if "_dec_h2d_src" in code or ("_dec_h2d_pin" in code and "positions" in code):
        return "batch", "decode row and position staging"
    if "kv_indptr" in code and "seq_lens" in code:
        return "kv", "paged attention metadata"
    return None, None


def review_pairs(files):
    """Review a caller and its implementation together, once per incumbent."""
    tracked = set(files)
    model = "models/qwen38/unit.py"
    linear = "layers/linear/unit.py"
    pairs = [(model, linear), (linear, "kernels/reference/ops.py"),
             ("core/plan/graph.py", "core/plan/unit.py"),
             (model, "layers/gdn/unit.py"), (model, "layers/activation/unit.py"),
             ("executors/pytorch/unit.py", "worker/batch/unit.py"),
             ("layers/attn/unit.py", "layers/attn/paged.py"),
             ("core/sched/loop.py", "core/worker/unit.py")]
    return [["engine/" + path for path in pair] for pair in pairs
            if all("engine/" + path in tracked for path in pair)]
