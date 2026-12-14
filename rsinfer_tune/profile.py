from __future__ import annotations

import csv
import heapq
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .common import TuneError

KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
ACTIVITY = (KERNEL, "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2",
            "CUPTI_ACTIVITY_KIND_MEMSET")
FAMILIES = (
    ("communication", r"nccl|all.?reduce|reduce.?scatter|all.?gather"),
    ("attention", r"flash|fmha|attention|decode.*(?:stage|att)|_fwd_(?:grouped_)?kernel_stage|softmax"),
    ("kv_cache", r"kv.?cache|kv.?buffer|radix|set_kv"),
    ("gemm", r"gemm|cutlass|cublas|matmul|grouped_mm|moe"),
    ("norm_elementwise", r"norm|elementwise|silu|gelu|rope|rotary|activation"),
    ("sampling", r"sampling|top.?k|top.?p|argmax"),
)


def family(name):
    return next((key for key, pattern in FAMILIES if re.search(pattern, name, re.I)), "other")


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def kernel_matches(rows, patterns, total_ns):
    matches = {}
    for label, pattern in patterns.items():
        regex = re.compile(pattern)
        calls, elapsed = 0, 0
        for name, count, ns in rows:
            if regex.search(name):
                calls += count
                elapsed += ns
        matches[label] = {"calls": calls, "ns": elapsed, "share_pct": 100 * elapsed / total_ns}
    return matches


def rematch_trace(trace, patterns):
    return {**trace, "devices": {device: {**row, "matches": kernel_matches(
        row["kernel_totals"], patterns, row["kernel_ns"])} for device, row in trace["devices"].items()}}


def paired_routes(routes, search, verification, floor):
    """Find operators observed on both acceptance loads, using the weaker observed proxy."""
    candidates = {}
    for row in routes:
        if row["case"] in (search, verification) and not row.get("blockers"):
            candidates.setdefault(row["task"], {})[row["case"]] = row
    result = []
    for observed in candidates.values():
        if search not in observed or verification not in observed:
            continue
        a, b = observed[search], observed[verification]
        score = min(a["headroom_proxy_pct"], b["headroom_proxy_pct"])
        if score >= floor:
            result.append({**a, "acceptance_case": verification, "acceptance_device": b.get("device"),
                           "acceptance_headroom_pct": b["headroom_proxy_pct"], "paired_headroom_pct": score})
    return sorted(result, key=lambda row: (-row["paired_headroom_pct"], row["task"]))


def _summary(conn, patterns, top):
    cols = _columns(conn, KERNEL)
    if not {"deviceId", "start", "end"} <= cols:
        raise TuneError("trace has no CUDA kernel events; check CUPTI, CUDA graphs and capture window")
    string_cols = _columns(conn, "StringIds")
    if not {"id", "value"} <= string_cols:
        raise TuneError("Nsight SQLite is missing StringIds")
    names = [x for x in ("demangledName", "shortName", "mangledName") if x in cols]
    if not names:
        raise TuneError("Nsight SQLite is missing kernel names")
    names_sql = "COALESCE(" + ", ".join(f"s{i}.value" for i in range(len(names))) + ", '(unknown)')"
    joins = " ".join(f"LEFT JOIN StringIds s{i} ON s{i}.id = k.{key}" for i, key in enumerate(names))
    groups = {}
    for device, name, calls, total in conn.execute(
            f"SELECT k.deviceId, {names_sql}, COUNT(*), SUM(k.end-k.start) "
            f"FROM {KERNEL} k {joins} WHERE k.end > k.start AND k.deviceId IS NOT NULL "
            "GROUP BY 1, 2 ORDER BY 1, 4 DESC, 2"):
        groups.setdefault(str(device), []).append((name, calls, total))
    if not groups:
        raise TuneError("Nsight Systems captured zero CUDA kernels")
    devices = {}
    activity_tables = [table for table in ACTIVITY
                       if {"deviceId", "start", "end"} <= _columns(conn, table)]
    correlation = "k.correlationId" if "correlationId" in cols else "NULL"
    origin = "k.globalPid" if "globalPid" in cols else "NULL"
    windows = [f"SELECT k.deviceId, k.start, k.end, {names_sql}, {correlation}, {origin} "
               f"FROM {KERNEL} k {joins} WHERE k.end > k.start AND k.deviceId IS NOT NULL"]
    windows += [f"SELECT deviceId,start,end,'{t.removeprefix('CUPTI_ACTIVITY_KIND_')}',NULL,NULL FROM {t} "
                "WHERE end > start AND deviceId IS NOT NULL" for t in activity_tables if t != KERNEL]
    spans, last, gaps = {}, {}, {}
    seq = 0
    for device, start, end, name, call, pid in conn.execute(" UNION ALL ".join(windows) + " ORDER BY 1, 2"):
        key = str(device)
        event = {"name": name[:250], "start_ns": start, "end_ns": end, "correlation_id": call, "global_pid": pid}
        if key not in spans:
            spans[key] = [start, end, end - start]
            gaps[key] = []
            last[key] = event
        else:
            interval = spans[key]
            if start > interval[1]:
                gap = {"ns": start - interval[1], "before": last[key], "after": event}
                heapq.heappush(gaps[key], (gap["ns"], seq, gap))
                seq += 1
                if len(gaps[key]) > 6:
                    heapq.heappop(gaps[key])
            if end > interval[1]:
                last[key] = event
            interval[2] += max(0, end - max(start, interval[1]))
            interval[1] = max(interval[1], end)
    for device, rows in groups.items():
        total = sum(x[2] for x in rows)
        matches = kernel_matches(rows, patterns, total)
        categories = {}
        for name, _, ns in rows:
            cat = family(name)
            categories[cat] = categories.get(cat, 0) + ns
        lo, hi, busy = spans[device]
        devices[device] = {
            "kernel_ns": total, "active_span_ns": hi - lo, "gpu_active_ns": busy,
            "activity_pct_inside_span": 100 * busy / (hi - lo),
            "families_pct": {k: 100 * v / total for k, v in categories.items()},
            "top": [{"name": name[:1200], "calls": calls, "total_ns": ns, "mean_us": ns / calls / 1000,
                     "share_pct": 100 * ns / total, "family": family(name)}
                    for name, calls, ns in rows[:top]],
            "matches": matches,
            "kernel_totals": rows,
        }
    busiest = max(devices, key=lambda device: devices[device]["gpu_active_ns"])
    # Host CUDA API trace is useful for diagnosis, but summed CUDA API durations
    # can overlap on different CPU threads and are not a scheduler critical path.
    api = []
    table = "CUPTI_ACTIVITY_KIND_RUNTIME"
    if {"start", "end", "nameId"} <= _columns(conn, table):
        api = [{"name": name[:150], "calls": calls, "thread_total_ns": ns}
               for name, calls, ns in conn.execute(
                   f"SELECT s.value, COUNT(*), SUM(r.end-r.start) FROM {table} r "
                   "JOIN StringIds s ON s.id = r.nameId WHERE r.end > r.start AND s.value IS NOT NULL "
                   "GROUP BY 1 ORDER BY 3 DESC, 1 LIMIT 15")]
    osrt, nvtx = _columns(conn, "OSRT_API"), _columns(conn, "NVTX_EVENTS")
    runtime_has_link = {"correlationId", "globalTid", "start", "end", "nameId"} <= _columns(conn, table)
    for device, row in devices.items():
        targeted = [item[2] for item in sorted(gaps[device], reverse=True)]
        if runtime_has_link:
            # Match by process and correlation ID, not correlation ID alone across TP ranks.
            # Nsight encodes the low 24 bits of globalTid as its thread component.
            for gap in targeted:
                following = gap["after"]
                if following["correlation_id"] is None or following["global_pid"] is None:
                    continue
                host = conn.execute(f"SELECT r.start, r.end, s.value, r.globalTid FROM {table} r "
                    "JOIN StringIds s ON s.id = r.nameId WHERE r.correlationId = ? "
                    "AND (r.globalTid >> 24) = (? >> 24) AND r.start <= ? "
                    "ORDER BY r.start DESC LIMIT 1", (following["correlation_id"], following["global_pid"],
                                                     following["start_ns"])).fetchone()
                if host:
                    gap["next_cuda_api"] = {"name": host[2], "start_ns": host[0], "end_ns": host[1],
                                            "launch_to_kernel_ns": following["start_ns"] - host[0]}
                    gap_start, gap_end = gap["before"]["end_ns"], following["start_ns"]
                    if {"start", "end", "nameId", "globalTid"} <= osrt:
                        gap["same_thread_osrt"] = [
                            {"name": str(name)[:200], "overlap_ns": overlap}
                            for name, overlap in conn.execute(
                                "SELECT s.value, MIN(o.end, ?) - MAX(o.start, ?) AS ns FROM OSRT_API o "
                                "JOIN StringIds s ON s.id = o.nameId WHERE o.globalTid = ? AND o.start < ? "
                                "AND o.end > ? AND o.end > o.start ORDER BY ns DESC LIMIT 3",
                                (gap_end, gap_start, host[3], gap_end, gap_start))]
                    if {"start", "end", "globalTid"} <= nvtx and {"text", "textId"} & nvtx:
                        label = ("COALESCE(n.text, s.value)" if {"text", "textId"} <= nvtx else
                                 "n.text" if "text" in nvtx else "s.value")
                        join = "LEFT JOIN StringIds s ON s.id = n.textId" if "textId" in nvtx else ""
                        gap["next_launch_nvtx"] = [str(name)[:200] for name, in conn.execute(
                            f"SELECT {label} FROM NVTX_EVENTS n {join} WHERE n.globalTid = ? "
                            "AND n.start <= ? AND n.end >= ? ORDER BY n.end - n.start LIMIT 3",
                            (host[3], host[0], host[0])) if name]
        row["longest_gpu_gaps"] = targeted
    return {"representative_device": busiest, "devices": devices, "cuda_api_top": api,
            "evidence_scope": "CUDA activity timeline and launch linkage; not a request critical-path DAG"}


def read_trace(path: Path, patterns=None, top=20):
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return _summary(conn, patterns or {}, top)
    except sqlite3.Error as exc:
        raise TuneError(f"invalid Nsight Systems SQLite {path}: {exc}") from exc


def ncu_focus(path):
    """Give the planner a compact, unit-bearing subset; retain raw CSV separately."""
    if not path.is_file():
        return []
    wanted = re.compile(r"throughput|occupancy|warps per scheduler|registers per thread|duration|wavefront|"
                        r"stall|local memory|bank conflict|dram|cache hit|sectors per request", re.I)
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        rows = csv.reader(line for line in f if not line.startswith("=="))
        indexes, result, seen, section = None, [], set(), None
        for row in rows:
            if all(k in row for k in ("Metric Name", "Metric Unit", "Metric Value")):
                indexes = [row.index(k) for k in ("Metric Name", "Metric Unit", "Metric Value")]
                section = row.index("Section Name") if "Section Name" in row else None
            elif indexes and len(row) > max(indexes):
                metric, unit, value = (row[i] for i in indexes)
                label = row[section] if section is not None and len(row) > section else ""
                if wanted.search(metric) and value and (label, metric) not in seen:
                    seen.add((label, metric))
                    result.append({"section": label[:100], "metric": metric[:150],
                                   "unit": unit[:30], "value": value[:50]})
            if len(result) >= 32:
                break
    return result


def _gpu_count(cfg):
    return cfg.gpu_count if hasattr(cfg, "gpu_count") else len(cfg.gpus)


def operator_weights(profiles, candidate, cfg):
    result = []
    for case, trace in profiles.items():
        critical = trace["representative_device"]
        devices = trace["devices"]
        longest = max(dev["active_span_ns"] for dev in devices.values())
        for task in cfg.tasks:
            for device, stats in devices.items():
                match = stats["matches"][task.id]
                share_pct = match["share_pct"]
                f = (share_pct / 100) * (stats["activity_pct_inside_span"] / 100)
                headroom = 100 * (1 / (1 - f + f / task.expected_speedup) - 1)
                blockers = []
                if len(devices) != _gpu_count(cfg):
                    blockers.append("partial_rank_capture")
                if device != critical:
                    blockers.append("not_representative_rank")
                if any(candidate.flags.get(k) != v for k, v in task.required_flags.items()):
                    blockers.append("dispatch_flags")
                if match["calls"] < cfg.profile.min_calls:
                    blockers.append("insufficient_launches")
                if share_pct < cfg.profile.min_share_pct or headroom < cfg.profile.min_headroom_pct:
                    blockers.append("insufficient_headroom")
                result.append({"task": task.id, "case": case, "device": device,
                               "calls": match["calls"], "share_pct": share_pct, "kernel_ns": match["ns"],
                               "expected_speedup": task.expected_speedup, "files": list(task.files),
                               "unit": getattr(task, "unit", None),
                               "headroom_proxy_pct": headroom, "blockers": blockers,
                               "rank_score": headroom * (stats["active_span_ns"] / longest) *
                               (1 if case == cfg.policy.primary else 0.6)})
    return sorted(result, key=lambda x: (-x["rank_score"], x["task"], x["case"], x["device"]))


def shortlist(profiles, candidate, cfg):
    return [row for row in operator_weights(profiles, candidate, cfg) if not row["blockers"]]


def compare_traces(before, after):
    """Explain A/B deltas in the profiled window, independent of serving scores."""
    rows = {}
    for device in sorted(before["devices"].keys() & after["devices"].keys()):
        a, b = before["devices"][device], after["devices"][device]
        count_a = max(1, before.get("load", {}).get("completed", 1))
        count_b = max(1, after.get("load", {}).get("completed", 1))
        active_a = a["gpu_active_ns"] / count_a
        active_b = b["gpu_active_ns"] / count_b
        idle = [max((e["ns"] for e in x["longest_gpu_gaps"]), default=0) for x in (a, b)]
        hints = []
        if idle[1] > idle[0] * 1.2 and idle[1] > 0:
            hints.append("longer GPU gaps: inspect preceding GPU activity and following CUDA launch/API")
        if active_b > active_a * 1.05:
            hints.append("more GPU activity per completed query: compare launch counts, copies and kernel mix")
        if b["families_pct"].get("communication", 0) - a["families_pct"].get("communication", 0) > 5:
            hints.append("more collective share: inspect synchronization/overlap and TP stragglers")
        if not hints:
            hints.append("trace does not isolate a clear cause: inspect marked dispatch, queueing and noise")
        rows[device] = {"gpu_active_ns_per_completed": [active_a, active_b], "max_idle_gap_ns": idle,
                        "top_a": a["top"][:4], "top_b": b["top"][:4],
                        "critical_path_suspects_a": a["longest_gpu_gaps"][:3],
                        "critical_path_suspects_b": b["longest_gpu_gaps"][:3], "hypotheses": hints}
    return {"scope": "profile-window evidence; not a proved request critical path", "devices": rows}


def marker_present(trace, marker):
    return any(device["matches"][marker]["calls"] > 0 for device in trace["devices"].values())


def proves_engagement(before, after, target, marker, cfg):
    if sorted(before["devices"]) != sorted(after["devices"]) or len(after["devices"]) != _gpu_count(cfg):
        return False
    hot_device = target["device"]
    before_stat = before["devices"][hot_device]["matches"][target["task"]]
    after_stat = after["devices"][hot_device]["matches"][marker]
    return (before_stat["calls"] >= cfg.profile.min_calls
            and after_stat["calls"] >= cfg.profile.min_calls)
