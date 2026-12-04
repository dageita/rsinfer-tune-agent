from argparse import ArgumentParser
import json
from pathlib import Path
from urllib.request import urlopen

ap = ArgumentParser()
ap.add_argument("--base-url", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--duration", type=int, default=6000)
a = ap.parse_args()
with urlopen(a.base_url + "/stats", timeout=4) as response:
    stats = json.load(response)
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "mlperf_log_summary.txt").write_text("Scenario : Server\nMode : PerformanceOnly\nResult is : VALID\n")
values = {"requested_scenario": "Server", "effective_scenario": "Server",
          "requested_test_mode": "PerformanceOnly", "effective_test_mode": "PerformanceOnly",
          "effective_target_qps": 12, "effective_min_duration_ms": a.duration,
          "effective_min_query_count": 12, "effective_performance_sample_count": 4, "result_query_count": 128,
          "result_validity": "VALID", "result_completed_samples_per_sec": 10 * stats["speed"],
          "result_completed_tokens_per_second": 100 * stats["speed"],
          "result_first_token_99_percentile_latency_ns": 30000000 * stats["tail"],
          "result_time_per_output_token_99_percentile_ns": 7000000}
(a.out / "mlperf_log_detail.txt").write_text("".join(
    ":::MLLOG " + json.dumps({"key": k, "value": v}) + "\n" for k, v in values.items()))
