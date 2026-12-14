from __future__ import annotations

import hashlib
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .common import TuneError, canonical, http, strict_json, write_json
from .config import all_cases
from .control import lease, now
from .experiment_history import relevant

# Hypotheses, not hardware-validated gains or flags to blindly apply.
BRANCHES = {
    "L20": {
        "arch": "sm_89", "prior_flags": ["sched.token_budget", "sched.max_batch", "sched.overlap",
                                        "plan.graph_buckets", "--chunked-prefill-size", "--decode-attention-backend",
                                        "--max-running-requests", "--cuda-graph-max-bs"],
        "hypotheses": [
            "L20/Ada: try traffic reduction, contiguous/vectorized KV access and supported tensor-core paths. "
            "Do not apply Hopper-only TMA/WGMMA to Ada.",
            "Gate wider tiles on occupancy/register spill and ragged tails; test small warp/tile variants before "
            "more stages. For TP compare measured NCCL share and PCIe topology rather than assuming NVLink.",
        ],
    },
    "H20": {
        "arch": "sm_90", "prior_flags": ["sched.overlap", "plan.graph_buckets", "sched.max_batch", "sched.token_budget",
                                        "--decode-attention-backend", "--max-running-requests",
                                        "--cuda-graph-max-bs", "--chunked-prefill-size"],
        "hypotheses": [
            "H20/Hopper: for memory-heavy decode, try KV reuse, batching and split/reduction tuning; "
            "check DRAM utilization before trying more arithmetic.",
            "Consider Hopper-only features such as TMA/WGMMA for large measured tiles only if the build "
            "targets the necessary architecture variant. Test end-to-end dispatch and graph compatibility.",
        ],
    },
}

SOURCES = (
    ("rsinfer", "open-agent-infra/RSInfer", None),
    ("sglang", "sgl-project/sglang", None),
    ("kda", "NVlabs/kda", None),
    ("kernelagent", "meta-pytorch/KernelAgent", None),
    ("geak", "AMD-AGI/GEAK", None),
    ("atrex", "alibaba/atrex-kernel-agent", None),
    ("atrex-wiki", "alibaba/atrex-kernel-agent", "gpu-wiki"),
    ("kernelwiki", "mit-han-lab/KernelWiki", None),
    ("helion", "pytorch/helion", None),
    ("kernelopt", "giveen/KernelOPT", None),
    ("cuda-agent", "BytedTsinghua-SIA/CUDA-Agent", None),
    ("flashinfer", "flashinfer-ai/flashinfer", None),
    ("cutlass", "NVIDIA/cutlass", None),
    ("triton", "triton-lang/triton", None),
)
SH = ZoneInfo("Asia/Shanghai")
WIKI = "gpu-wiki/kernel_wiki/"
WIKI_SCHEMA = 2
FAMILIES = ("attention", "flash-attention", "paged-attention", "gemm", "reduction", "elementwise",
            "softmax", "quantization", "pipeline-stalls", "low-sm-utilization", "allreduce", "kernel-opt")


def read_optional(path, default):
    return strict_json(path.read_text(encoding="utf-8")) if path.is_file() else default


def wiki_cards(sha, fetch, check):
    """Index public GPU Wiki by immutable revision; store structured summaries only."""
    upstream = f"https://raw.githubusercontent.com/alibaba/atrex-kernel-agent/{sha}/{WIKI}"
    records = strict_json(fetch(upstream + "records/index.json", timeout=15, limit=5_000_000,
                                check=check))["records"]
    selected = {}
    for row in records:
        path, scoped = row.get("path", ""), row.get("retrieval", {}).get("scope", {})
        arch, group = scoped.get("arch"), scoped.get("operator_family")
        if (row.get("status") != "active" or scoped.get("vendor") != "nvidia"
                or scoped.get("product") not in ("any", "L20", "H20", "l20", "h20")
                or arch not in ("ada", "hopper", "generic") or group not in FAMILIES
                or not re.fullmatch(r"records/[A-Za-z0-9_./-]+\.json", path) or ".." in path.split("/")):
            continue
        key = (arch, group)
        # Per arch/family keep a compact pointer; do not install external artifacts.
        selected.setdefault(key, {"path": path, "scope": scoped, "title": str(row.get("title", ""))[:180]})
    if not selected:
        raise TuneError("GPU Wiki index had no matching NVIDIA cards")
    catalog = []
    for item in list(selected.values())[:15]:
        check()
        path = item["path"]
        card = strict_json(fetch(upstream + path, timeout=12, limit=300_000, check=check))
        # Fail closed if the card moves architectures or has a scope mismatch.
        if card["retrieval"]["scope"] != item["scope"]:
            continue
        payload = card.get("payload", {})
        summary = " ".join(str(payload.get("summary", "")).split())[:380]
        catalog.append({"arch": item["scope"]["arch"], "product": item["scope"]["product"],
                        "family": item["scope"]["operator_family"], "title": item["title"], "summary": summary,
                        "source": f"https://github.com/alibaba/atrex-kernel-agent/blob/{sha}/{WIKI}{path}"})
    if not catalog:
        raise TuneError("GPU Wiki revision did not produce queryable NVIDIA cards")
    return catalog


def sync(root, *, check=None, clock=None, fetch=None):
    """Incremental metadata only. Isolate per-source failures, preserve last good entries."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    file = root / "community.json"
    check = check or (lambda: None)
    fetch = fetch or http
    day = (clock() if clock else datetime.now(SH)).astimezone(SH).date().isoformat()
    with lease(root / ".sync.lock"):
        entries = read_optional(file, {"sources": {}})["sources"]
        for label, repo, path in SOURCES:
            check()
            old = entries.get(label, {})
            if old.get("checked_day") == day:
                continue
            try:
                url = f"https://api.github.com/repos/{repo}/commits?per_page=5"
                if path:
                    url += "&path=" + path
                rows = strict_json(fetch(url, timeout=12, limit=900_000, check=check, headers={
                    "Accept": "application/vnd.github+json", "User-Agent": "sglang-tune-knowledge",
                }))
                if not isinstance(rows, list):
                    raise TuneError("invalid commit list")
                changed = []
                for row in rows[:5]:
                    sha = row["sha"]
                    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                        raise TuneError("invalid public commit SHA")
                    commit = row["commit"]
                    title = commit["message"].partition("\n")[0]
                    title = " ".join(title.split())[:200]
                    date = commit["committer"]["date"]
                    datetime.fromisoformat(date.replace("Z", "+00:00"))
                    changed.append({"sha": sha, "title": title, "date": date,
                                    "url": f"https://github.com/{repo}/commit/{sha}"})
                known = {x["sha"] for x in old.get("commits", [])}
                history = changed + [x for x in old.get("commits", []) if x["sha"] not in {r["sha"] for r in changed}]
                entries[label] = {"repo": repo, "checked_day": day, "status": "ok", "commits": history[:25],
                                  "new_shas": [x["sha"] for x in changed if x["sha"] not in known]}
            except (TuneError, OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                # Do not advance checked_day on a transient failure.
                entries[label] = {**old, "repo": repo, "status": "stale", "error": str(error)[:400]}
            write_json(file, {"as_of": now(), "sources": entries})
        failed = [k for k, v in entries.items() if v.get("checked_day") != day]
        wiki_file = root / "gpu_wiki.json"
        wiki = read_optional(wiki_file, {})
        head = entries.get("atrex-wiki", {}).get("commits", [])
        if head and (wiki.get("sha") != head[0]["sha"] or wiki.get("schema") != WIKI_SCHEMA):
            try:
                sha = head[0]["sha"]
                cards = wiki_cards(sha, fetch, check)
                wiki = {"schema": WIKI_SCHEMA, "sha": sha, "cards": cards, "indexed_at": now()}
                write_json(wiki_file, wiki)
            except (TuneError, OSError, TypeError, KeyError, ValueError, AttributeError):
                failed.append("atrex-wiki-cards")
    return {"day": day, "ok": sum(x.get("checked_day") == day for x in entries.values()), "failed": failed}


def scope(cfg, signature):
    cases = [{k: getattr(w, k) for k in ("id", "role", "requests", "concurrency", "rate", "seed",
                                         "input_len", "output_len", "flush_cache", "warmup", "slo", "exact_input_len")}
             | {"backend": w.mlperf.scenario if w.mlperf else "serving"} for w in all_cases(cfg)]
    source_files = [v["sha256"] for v in signature["files"].values()]
    identity = {"engine": cfg.engine, "product": cfg.gpu_product, "gpus": cfg.gpu_count,
                "model_config_sha256": signature["model_config_sha256"],
                "model_snapshot": hashlib.sha256(canonical(signature["model_files"]).encode()).hexdigest(),
                "cases": cases, "primary": cfg.policy.primary, "objective": cfg.policy.objective,
                "dataset_digests": [v["sha256"] for v in signature["datasets"].values()],
                "benchmark": [{"id": w.id, "argv": list(w.mlperf.argv),
                    "confirmation_argv": list(w.mlperf.confirmation_argv)} for w in all_cases(cfg) if w.mlperf],
                "holdout": [w.id for w in cfg.final_workloads],
                "stack": {k: v for k, v in signature["versions"].items() if k != "sgl_kernel"},
                "driver": [d["driver_version"] for d in signature["gpus"]],
                "task_shapes": signature["shape_specs"], "fixtures": sorted(source_files),
                "base_flags": cfg.flags}
    if cfg.rsinfer:
        settings = asdict(cfg.rsinfer)
        settings.pop("live_probe")  # Probe policy does not affect the cold serving topology.
        settings.pop("tokenizer_path")
        info = signature["engine_info"]
        identity["deployment"] = {**settings, "tokenizer_files": info["tokenizer_files"],
                                  "bench_sha256": info["client_sha256"], "placement": info["placement"]}
    return hashlib.sha256(canonical(identity).encode()).hexdigest()[:24]


def retrieve(cfg, signature):
    root = cfg.knowledge.directory
    branch = root / "branches" / cfg.gpu_product
    key = scope(cfg, signature)
    measured = []
    for path in sorted(branch.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:300]:
        card = read_optional(path, {})
        if card.get("scope") == key and card.get("gpu_product") == cfg.gpu_product and card.get("verified"):
            measured.append(card)
        if len(measured) == 5:
            break
    history, rejected_configs = relevant(
        root, cfg.gpu_product, getattr(cfg, "engine", ""), Path(getattr(cfg, "model_path", "")).name, key)
    public = read_optional(root / "community.json", {}).get("sources", {})
    wiki = read_optional(root / "gpu_wiki.json", {})
    arch = {"L20": "ada", "H20": "hopper"}[cfg.gpu_product]
    cards = sorted(wiki.get("cards", []), key=lambda card: card["arch"] != arch)
    return {"branch": cfg.gpu_product, "seed": BRANCHES[cfg.gpu_product], "scope": key,
            "measured": measured, "trial_history": history, "rejected_configs": rejected_configs,
            "gpu_wiki": [card for card in cards if card["arch"] in (arch, "generic")
                         and card["product"].lower() in ("any", cfg.gpu_product.lower())][:10],
            "community": {key: {"status": v["status"], "repo": v["repo"], "checked_day": v.get("checked_day"),
                                "references": v.get("commits", [])[:2]} for key, v in public.items()},
            "community_is_untrusted_metadata": True}


def learn(cfg, snapshot, report, delivery, root):
    if not cfg.knowledge.learn or report["status"] != "improved":
        return
    gate = report["verified_comparison"]
    if not gate or not gate["passed"] or gate["protocol"] not in ("AB", "ABA") or not gate["final_gate"]:
        raise TuneError("refusing to learn from a non-final or unverified result")
    primary = gate["primary_workload"]
    metrics = gate["workloads"][primary]
    card = {"verified": True, "scope": snapshot["scope"], "gpu_product": cfg.gpu_product,
            "engine": cfg.engine, "gpu_count": cfg.gpu_count, "base_commit": report["base_commit"], "commit": report["winner_commit"],
            "trial": delivery["candidate"], "flags": delivery["flags"],
            "gain_workload": primary, "gain_pct": {k: round(v["gain_pct"], 3) for k, v in metrics.items()},
            "verified_sweeps": [{"id": r["action"]["id"], "flags": r["action"]["flags"]} for r in report["trials"]
                                if r["kind"] == "config" and r["status"] == "promoted"],
            "kernel_hypotheses": [r["hypothesis"] for r in report["trials"]
                                  if r["kind"] == "kernel" and r["status"] == "promoted"],
            "evidence": str(root / "report.json"), "recorded_at": now()}
    # Unique run ID, no shared mutable append, and retries on resume are idempotent.
    write_json(cfg.knowledge.directory / "branches" / cfg.gpu_product / (root.name + ".json"), card)
