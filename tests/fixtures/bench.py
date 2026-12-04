from argparse import ArgumentParser
import json
import time
from pathlib import Path
from urllib.request import urlopen

ap = ArgumentParser()
for flag in ("backend", "base-url", "model", "tokenizer", "seed", "num-prompts", "max-concurrency",
             "request-rate", "output-file", "warmup-requests", "random-input-len",
             "random-output-len", "random-range-ratio", "dataset-path", "sharegpt-output-len"):
    ap.add_argument("--" + flag)
for flag in ("tokenize-prompt", "disable-tqdm", "flush-cache"):
    ap.add_argument("--" + flag, action="store_true")
ap.add_argument("--dataset-name", choices=["random-ids", "sharegpt"])
args = ap.parse_args()
gate = Path(args.model) / "bench-delay"
if gate.exists():
    time.sleep(float(gate.read_text()))
with urlopen(args.base_url + "/stats", timeout=4) as f:
    stats = json.load(f)
n = int(args.num_prompts)
num_tokens = n * int(args.random_output_len)
rate = 100.0 * stats["speed"]
output = {"completed": n, "total_input_tokens": n * int(args.random_input_len),
          "total_output_tokens": num_tokens, "duration": num_tokens / rate,
          "output_throughput": rate, "request_throughput": n / (num_tokens / rate),
          "mean_ttft_ms": 20, "p99_ttft_ms": 30 * stats["tail"],
          "mean_tpot_ms": 4, "p99_tpot_ms": 7, "p99_e2e_latency_ms": 280}
with open(args.output_file, "w") as f:
    json.dump(output, f)
    f.write("\n")
