from __future__ import annotations

import json
import math
import statistics as stats
from pathlib import Path

from .common import TuneError, number, obj, strict_json
from .config import METRICS, MLPERF_METRICS, case_primary, cases

COUNTS = ("completed", "total_input_tokens", "total_output_tokens")


def serving_sample(path: Path, workload, requests: int, *, exact_input=True):
    # SGLang may serialize an infinite arrival rate in its metadata. Only read/validate
    # the metric and token fields; do not copy arbitrary server_info into the Agent.
    try:
        with path.open(encoding="utf-8") as f:
            rows = [line for line in f if line.strip()]
        if len(rows) != 1:
            raise TuneError(f"expected exactly one benchmark summary at {path}")
        data = obj(json.loads(rows[0]), "benchmark summary", required=(*METRICS, *COUNTS, "duration"))
    except (OSError, ValueError) as exc:
        raise TuneError(f"cannot read benchmark summary {path}: {exc}") from exc
    sample = {k: number(data[k], k, low=1e-12) for k in ("duration", *METRICS)}
    sample.update({k: number(data[k], k, low=1, integer=True) for k in COUNTS})
    if sample["completed"] != requests:
        raise TuneError(f"{workload.id}: {sample['completed']}/{requests} requests completed")
    if sample["total_output_tokens"] != requests * workload.output_len:
        raise TuneError(f"{workload.id}: generated token count does not match the fixed workload")
    if exact_input and workload.dataset is None and sample["total_input_tokens"] != requests * workload.input_len:
        raise TuneError(f"{workload.id}: input token count does not match the fixed workload")
    if not math.isclose(sample["output_throughput"], sample["total_output_tokens"] / sample["duration"],
                        rel_tol=1e-3):
        raise TuneError(f"{workload.id}: output throughput inconsistent with measured tokens/duration")
    return sample


def _percent(a, b, direction):
    return direction * ((b - a) / a) * 100


def _spread(a, b):
    return abs(a - b) / ((a + b) / 2) * 100


def _counts(samples):
    if any(tuple(x[k] for k in COUNTS) != tuple(samples[0][k] for k in COUNTS)
           for x in samples):
        raise TuneError("compared legs did not process the same request and token counts")
    if any(x.get("backend") == "rsinfer" for x in samples):
        expected = samples[0].get("workload_sha256")
        if not expected or any(x.get("workload_sha256") != expected for x in samples):
            raise TuneError("RSInfer legs changed exact prompts or per-request token counts")


def _match_load(samples, w):
    if not w.mlperf:
        _counts(samples)
        return
    left = samples[0]
    # Server LoadGen is time and rate based; a different completed count is not
    # necessarily a work reduction. Require all VALID logs and identical settings.
    if any(s["backend"] != "mlperf" or s.get("validity") != "VALID" or s.get("profile_only") or
           s.get("log_errors") or s["scenario"] != w.mlperf.scenario or
           s["settings"] != left["settings"] for s in samples):
        raise TuneError("MLPerf scenarios or effective settings differed between legs, or evidence was not valid")
    if w.mlperf.scenario == "Offline" and any(s["completed"] != left["completed"] for s in samples):
        raise TuneError("MLPerf Offline query count differed between legs")


def compare_serving(blocks, cfg, *, final=False, short=False, protocol="ABBA", workload_ids=None):
    """Independent AB screens and ABA confirmations (ABBA retained for kernel/legacy callers)."""
    variants = {"AB": (False, True), "ABA": (False, True, False),
                "ABBA": (False, True, True, False)}.get(protocol)
    if variants is None or not blocks or any(len(b) != len(variants) for b in blocks):
        raise TuneError(f"invalid serving {protocol} block layout")
    violations = []
    comparisons = {}
    policy = cfg.policy
    primary = case_primary(cfg, final=final, short=short)
    workloads = cases(cfg, final=final, short=short)
    if workload_ids is not None:
        by_id = {w.id: w for w in workloads}
        mandatory = {w.id for w in workloads if w.slo or w.id == primary or
                     (final and w.id == getattr(cfg, "double_check_primary", None))}
        if (not mandatory <= set(workload_ids) <= by_id.keys()
                or len(workload_ids) != len(set(workload_ids))
                or any(set(leg) != set(workload_ids) for block in blocks for leg in block)):
            raise TuneError("serving evidence does not match the selected workload plan")
        workloads = tuple(by_id[name] for name in workload_ids)
    for w in workloads:
        runs = [[leg[w.id] for leg in block] for block in blocks]
        flat = [leg for block in runs for leg in block]
        _match_load(flat, w)
        if w.mlperf:
            directions = {k: v for k, v in MLPERF_METRICS.items() if any(k in row for row in flat)}
        else:
            directions = METRICS
        target = w.id == primary or (final and w.id == getattr(cfg, "double_check_primary", None))
        required_metrics = set(w.slo)
        if target:
            required_metrics |= {policy.objective, *policy.must_improve_pct,
                                 *(policy.final_must_improve_pct if final else ())}
        missing = required_metrics - directions.keys()
        if missing:
            raise TuneError(f"{w.id}: required metrics missing from the backend: {sorted(missing)}")
        metrics = {}
        for metric, direction in directions.items():
            if any(metric not in row for row in flat):
                raise TuneError(f"{w.id}: {metric} not present in every leg")
            readings = [[leg[metric] for leg in block] for block in runs]
            sides = [([v for v, is_b in zip(row, variants) if not is_b],
                      [v for v, is_b in zip(row, variants) if is_b]) for row in readings]
            deltas = [[_percent(a, b, direction) for a, b in zip(aa, bb if len(bb) > 1 else bb * len(aa))] for aa, bb in sides]
            gains = [stats.mean(d) for d in deltas]
            worst, gain = min(min(d) for d in deltas), stats.median(gains)
            noise = max((max(_spread(*side) if len(side) == 2 else 0 for side in pair)
                         for pair in sides), default=0)
            if protocol == "AB" and (short or final) and len(sides) > 1:
                for side in (0, 1):
                    repeats = [pair[side][0] for pair in sides]
                    noise = max(noise, _spread(min(repeats), max(repeats)))
            if worst < -policy.max_regression_pct[metric]:
                violations.append(f"{w.id}/{metric}: worst paired gain {worst:.2f}% exceeds regression limit")
            if metric in w.slo and any(direction * (b - w.slo[metric]) < 0 for _, bs in sides for b in bs):
                violations.append(f"{w.id}/{metric}: candidate violates SLO {w.slo[metric]:g}")
            required = policy.must_improve_pct.get(metric) if target else None
            if target and final and metric in policy.final_must_improve_pct:
                required = max(required or 0, policy.final_must_improve_pct[metric])
            if target and metric == policy.objective:
                required = max(policy.min_gain_pct, required or 0)
                if noise > policy.max_noise_pct:
                    violations.append(f"{w.id}/{metric}: repeat spread {noise:.2f}% exceeds noise ceiling")
            if required is not None and (gain < required or
                    (worst < required if protocol == "ABA" or short or final else min(gains) < 0)):
                violations.append(f"{w.id}/{metric}: gain {gain:.2f}%, worst {worst:.2f}% "
                                  f"(required {required:.2f}%{' against both A legs' if protocol == 'ABA' else ''})")
            metrics[metric] = {
                "a_median": stats.median([a for aa, _ in sides for a in aa]),
                "b_median": stats.median([b for _, bb in sides for b in bb]),
                "gain_pct": gain, "worst_pair_pct": worst, "max_repeat_spread_pct": noise,
                "blocks_pct": gains,
            }
        comparisons[w.id] = metrics
    return {"passed": not violations, "violations": violations, "workloads": comparisons,
            "final_gate": final, "protocol": protocol, "primary_workload": primary}


def kernel_sample(path, revision, task):
    try:
        data = obj(strict_json(path.read_text(encoding="utf-8")), "kernel result",
                   ("revision", "shapes"), ("revision", "shapes"))
    except OSError as exc:
        raise TuneError(f"kernel evaluator did not write {path}") from exc
    if data["revision"] != revision:
        raise TuneError("kernel evidence not bound to the evaluated commit")
    shapes = obj(data["shapes"], "kernel shapes", task.shapes, task.shapes)
    result = {}
    for shape in task.shapes:
        row = obj(shapes[shape], f"shape {shape}", ("correct", "latency_us"), ("correct", "latency_us"))
        if row["correct"] is not True:
            raise TuneError(f"kernel evaluator failed numerical correctness on {shape}")
        result[shape] = number(row["latency_us"], f"{shape} latency_us", low=1e-12)
    return result


def compare_kernel(block, task, max_noise_pct, *, unchanged=()):
    a1, b1, b2, a2 = block
    weights, violations, latencies = task.shapes, [], {}
    for shape in weights:
        left, right = stats.mean([a1[shape], a2[shape]]), stats.mean([b1[shape], b2[shape]])
        worst = min(_percent(a1[shape], b1[shape], -1), _percent(a2[shape], b2[shape], -1))
        noise = max(_spread(a1[shape], a2[shape]), _spread(b1[shape], b2[shape]))
        if worst < -task.max_shape_regression_pct:
            violations.append(f"{shape}: kernel regression {worst:.2f}%")
        if noise > max_noise_pct:
            violations.append(f"{shape}: kernel measurement spread {noise:.2f}%")
        latencies[shape] = {"a_us": left, "b_us": right, "worst_pair_pct": worst, "spread_pct": noise}
    log_ratio = sum(weights[k] * math.log(v["b_us"] / v["a_us"]) for k, v in latencies.items())
    gain = 100 * (1 - math.exp(log_ratio / sum(weights.values())))
    if gain < task.min_gain_pct:
        violations.append(f"weighted operator latency gain {gain:.2f}% < {task.min_gain_pct:.2f}%")
    # Counterfactual only. Unselected shapes keep A latency at zero dispatch cost.
    wins = [k for k, v in latencies.items() if k not in unchanged and v["worst_pair_pct"] > 0 and v["spread_pct"] <= max_noise_pct]
    ratio = sum(weights[k] * math.log(latencies[k]["b_us"] / latencies[k]["a_us"]) for k in wins)
    projected = 100 * (1 - math.exp(ratio / sum(weights.values())))
    return {"passed": not violations, "violations": violations, "gain_pct": gain, "shapes": latencies,
            "selective_dispatch_estimate": {"paired_wins": wins, "zero_overhead_gain_pct": projected,
                                            "meets_kernel_floor": projected >= task.min_gain_pct}}
