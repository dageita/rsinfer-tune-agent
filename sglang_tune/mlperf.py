"""Normalize authoritative MLPerf LoadGen PerformanceOnly logs.

The SUT, QSL, dataset and load settings belong to a user-pinned harness. A VALID
performance result is not an MLCommons submission or a model-accuracy result.
"""
from __future__ import annotations

import re

from .common import TuneError, number, strict_json

SERVING_KEYS = {
    "mlperf_samples_per_s": ("result_completed_samples_per_sec", "completed samples per second", 1),
    "mlperf_tokens_per_s": ("result_completed_tokens_per_second", "completed tokens per second", 1),
    "mlperf_p99_ttft_ms": ("result_first_token_99_percentile_latency_ns", "99 percentile first token latency (ns)", 1e6),
    "mlperf_p99_tpot_ms": ("result_time_per_output_token_99_percentile_ns", "99 percentile time to output token (ns)", 1e6),
    "mlperf_p99_e2e_ms": ("result_99_percentile_latency_ns", "99 percentile latency (ns)", 1e6),
    "mlperf_mean_ttft_ms": ("result_first_token_mean_latency_ns", "mean first token latency (ns)", 1e6),
    "mlperf_mean_tpot_ms": ("result_time_to_output_token_mean", "mean time per output token (ns)", 1e6),
}
OFFLINE_KEYS = {
    "mlperf_samples_per_s": ("result_samples_per_second", "samples per second", 1),
    "mlperf_tokens_per_s": ("result_tokens_per_second", "tokens per second", 1),
}
SETTING_KEYS = (
    "requested_scenario", "requested_test_mode", "effective_scenario", "effective_test_mode",
    "requested_server_target_qps", "requested_offline_expected_qps", "loadgen_version",
)


def read_mlperf(out, scenario, *, diagnostic=False):
    summary, detail = out / "mlperf_log_summary.txt", out / "mlperf_log_detail.txt"
    if scenario not in ("Server", "Offline"):
        raise TuneError("invalid MLPerf scenario")
    seen = {}
    log_errors = 0
    try:
        with summary.open(encoding="utf-8") as stream:
            for line in stream:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = re.sub(r"^99(?:\.0+)?(?:th)? ", "99 ", " ".join(k.lower().split()))
                seen.setdefault(k, []).append(v.strip())
        fields = {}
        wanted = {v[0] for v in (SERVING_KEYS if scenario == "Server" else OFFLINE_KEYS).values()}
        wanted.update(("result_query_count", "result_validity", *SETTING_KEYS))
        with detail.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.startswith(":::MLLOG "):
                    continue
                row = strict_json(line[len(":::MLLOG "):])
                if isinstance(row, dict) and row.get("metadata", {}).get("is_error") is True:
                    log_errors += 1
                if (isinstance(row, dict) and isinstance(row.get("key"), str)
                        and (row["key"] in wanted or row["key"].startswith("effective_"))):
                    k, value = row["key"], row.get("value")
                    if k in fields and fields[k] != value:
                        raise TuneError(f"ambiguous LoadGen field {k}; write one PerformanceOnly run per directory")
                    fields[k] = value
    except OSError as exc:
        raise TuneError(f"MLPerf harness must write LoadGen summary/detail in {out}: {exc}") from exc
    validity = fields.get("result_validity")
    if validity not in ("VALID", "INVALID") or seen.get("result is") != [validity]:
        raise TuneError("MLPerf summary/detail must agree on exactly one PerformanceOnly result")
    if not diagnostic and (validity != "VALID" or log_errors):
        raise TuneError("MLPerf did not produce a VALID, error-free PerformanceOnly result")
    if (seen.get("scenario") != [scenario] or seen.get("mode") != ["PerformanceOnly"]
            or fields.get("requested_scenario") != scenario or fields.get("effective_scenario") != scenario
            or fields.get("requested_test_mode") != "PerformanceOnly"
            or fields.get("effective_test_mode") != "PerformanceOnly"):
        raise TuneError(f"MLPerf scenario/mode mismatch (expected {scenario} PerformanceOnly)")
    for key in ("effective_target_qps", "effective_min_duration_ms", "effective_min_query_count",
                "effective_performance_sample_count"):
        number(fields.get(key), f"MLPerf {key}", low=0)
    queries = number(fields.get("result_query_count"), "MLPerf result_query_count", low=1, integer=True)
    samples = (queries if scenario == "Server" else queries * number(
        fields.get("effective_samples_per_query"), "MLPerf Offline samples per query", low=1, integer=True))
    sample = {"backend": "mlperf", "scenario": scenario, "validity": validity,
              "profile_only": diagnostic, "log_errors": log_errors, "query_count": queries, "completed": samples,
              "settings": {k: v for k, v in fields.items() if k in SETTING_KEYS or k.startswith("effective_")}}
    mapping = SERVING_KEYS if scenario == "Server" else OFFLINE_KEYS
    for metric, (detail_key, label, divisor) in mapping.items():
        raw = fields.get(detail_key)
        if raw is None and label in seen:
            if len(set(seen[label])) != 1:
                raise TuneError(f"ambiguous MLPerf summary field {label}")
            try:
                raw = float(seen[label][0])
            except ValueError as exc:
                raise TuneError(f"MLPerf malformed {label}") from exc
        if raw is not None:
            sample[metric] = number(raw, metric, low=1e-12) / divisor
    if "mlperf_samples_per_s" not in sample:
        raise TuneError("MLPerf sample throughput not found")
    return sample
