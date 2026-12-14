"""Map observed launches to tracked RSInfer kernel definitions."""
from __future__ import annotations

import hashlib
import re
import tomllib
from collections import Counter

from .source import git

DEFINITION = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE)
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def worker_unit(path, root):
    for parent in path.parents:
        if parent == root:
            return None
        manifest = parent / "unit.toml"
        if manifest.is_file() and manifest.resolve() == manifest:
            with manifest.open("rb") as stream:
                unit = tomllib.load(stream).get("unit", {})
            ident = unit.get("id", "")
            if unit.get("kind") == "logic" and "worker" in unit.get("process", ()) and ident.startswith("kernels."):
                return ident
            return None
    return None


def observed_routes(rev, profiles, cfg, records, check, *, excluded_routes=(), excluded_tasks=(), limit=32):
    known_patterns = [re.compile(task.kernel_regex) for task in cfg.tasks]
    attempted = Counter(r["action"]["route"]["task"] for r in records
                        if r["kind"] == "kernel" and r.get("parent_commit") == rev.commit
                        and r["action"].get("discovered"))
    stopped = {r["action"]["route"]["task"] for r in records
               if r["kind"] == "kernel" and r.get("parent_commit") == rev.commit and r["action"].get("discovered")
               and r.get("reason", "").startswith("planner stopped ")}
    observations = []
    symbols = set()
    for case, trace in profiles.items():
        if len(trace["devices"]) != cfg.gpu_count:
            continue
        device = trace["representative_device"]
        stats = trace["devices"][device]
        for kernel in stats["top"]:
            if (kernel["calls"] < cfg.profile.min_calls
                    or any(pattern.search(kernel["name"]) for pattern in known_patterns)):
                continue
            tokens = set(IDENTIFIER.findall(kernel["name"]))
            observations.append((case, device, kernel, tokens, stats.get("activity_pct_inside_span", 100)))
            symbols.update(tokens)
    if not observations:
        return {}

    definitions = {}
    names = git(rev.path, "ls-files", "-z", "--", "engine/kernels", check=check).split("\0")
    for name in names:
        if not name.endswith(".py"):
            continue
        check()
        path = rev.path / name
        if path.resolve() != path or not path.is_file():
            continue
        found = symbols.intersection(DEFINITION.findall(path.read_text(encoding="utf-8")))
        if not found:
            continue
        unit = worker_unit(path, rev.path)
        if unit:
            for symbol in found:
                definitions.setdefault(symbol, []).append((name, unit))

    ranked = {}
    for case, device, kernel, tokens, activity in observations:
        hits = [(symbol, *definitions[symbol][0]) for symbol in tokens if len(definitions.get(symbol, ())) == 1]
        if len(hits) != 1:
            continue
        symbol, file, unit = hits[0]
        task = "observed-" + hashlib.sha256(f"{file}:{symbol}".encode()).hexdigest()[:16]
        if task in stopped or task in excluded_tasks:
            continue
        fraction = kernel["share_pct"] * activity / 10_000
        headroom = 100 * (1 / (1 - fraction + fraction / 1.25) - 1)
        route = {"task": task, "case": case, "device": device, "headroom_proxy_pct": headroom, "files": [file], "unit": unit,
                 "kernel_regex": r"(?<!\w)" + re.escape(symbol) + r"(?!\w)",
                 "symbol": symbol, "calls": kernel["calls"], "share_pct": kernel["share_pct"],
                 "attempt": attempted[task] + 1}
        ident = f"{task}/{case}/{device}"
        if ident not in excluded_routes:
            ranked[ident] = route
    primary = getattr(getattr(cfg, "policy", None), "primary", None)
    return dict(sorted(ranked.items(), key=lambda item: (
        item[1]["attempt"], -item[1]["headroom_proxy_pct"] * (1.5 if item[1]["case"] == primary else 1),
        item[0]))[:limit])
