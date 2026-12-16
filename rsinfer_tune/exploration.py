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


def frontier(files, history):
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
    minimum = min(x["visits"] for x in choices.values())
    return {k: v for k, v in choices.items() if v["visits"] == minimum}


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
