#!/usr/bin/env python3
"""Small LoadGen SUT/QSL adapter for a live RSInfer or SGLang endpoint.

For regression testing only. Use an independently pinned benchmark harness and
official accuracy/compliance checks for an MLPerf submission.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler


def complete(base_url, prompt, tokens, timeout, first):
    body = json.dumps({"text": prompt, "stream": True, "sampling_params": {
        "temperature": 0.0, "max_new_tokens": tokens, "ignore_eos": True,
    }}).encode()
    request = Request(base_url + "/generate", body, {"Content-Type": "application/json"})
    last, done = 0, False
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        for data in response:
            line = data.strip()
            if line == b"data: [DONE]":
                done = True
                break
            if not line or not line.startswith(b"data:"):
                continue
            item = json.loads(line[5:])
            count = item.get("meta_info", {}).get("completion_tokens", 0)
            if type(count) is not int or count < last or count > tokens:
                raise RuntimeError("invalid completion token count in SGLang stream")
            if count and not last and first:
                first()
            last = count
    if not done or last != tokens:
        raise RuntimeError(f"partial SGLang stream: {last}/{tokens} output tokens")
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path, help="JSON array of prompt strings")
    parser.add_argument("--scenario", choices=("Server", "Offline"), required=True)
    parser.add_argument("--qps", type=float, required=True)
    parser.add_argument("--duration-ms", type=int, default=15000)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--ttft-ms", type=float, default=1000)
    parser.add_argument("--tpot-ms", type=float, default=100)
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.path or url.query or url.fragment:
        parser.error("use the Agent-owned http://127.0.0.1:port endpoint")
    if not (0 < args.qps <= 1_000_000 and args.duration_ms > 0 and args.queries > 1
            and 2 <= args.tokens <= 8192 and 1 <= args.clients <= 256 and args.timeout > 0
            and 0 < args.ttft_ms < 1e9 and 0 < args.tpot_ms < 1e9):
        parser.error("invalid load settings")
    try:
        import mlperf_loadgen as lg
    except ImportError:
        parser.error("install a pinned MLCommons LoadGen Python build in the target environment")
    backend = os.environ.get("TUNE_ENGINE", "sglang")
    if backend == "rsinfer":
        if __package__:
            from .rsinfer_http import streamed_completion
        else:
            from rsinfer_http import streamed_completion
        model = os.environ["TUNE_SERVED_MODEL"]
        ident = os.environ["TUNE_ENGINE_IDENTITY"]
        def infer(prompt, first):
            return streamed_completion(args.base_url, model, ident, prompt, args.tokens, args.timeout, first)["output"]
    elif backend == "sglang":
        def infer(prompt, first):
            return complete(args.base_url, prompt, args.tokens, args.timeout, first)
    else:
        parser.error("unknown tuning backend")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or len(prompts) < 2 or any(not isinstance(x, str) or not x for x in prompts):
        parser.error("prompts must contain at least two nonempty strings")

    args.out.mkdir(parents=True, exist_ok=True)
    errors = SimpleQueue()
    settings = lg.TestSettings()
    settings.scenario = getattr(lg.TestScenario, args.scenario)
    settings.mode = lg.TestMode.PerformanceOnly
    settings.use_token_latencies = True
    settings.min_duration_ms, settings.min_query_count = args.duration_ms, args.queries
    settings.server_target_qps = args.qps
    settings.offline_expected_qps = args.qps
    settings.ttft_latency, settings.tpot_latency = int(args.ttft_ms * 1e6), int(args.tpot_ms * 1e6)
    log = lg.LogSettings()
    logs = lg.LogOutputSettings()
    logs.outdir, logs.prefix, logs.suffix = str(args.out), "mlperf_log_", ""
    log.log_output = logs

    def handle(ident, index):
        seen_first = False

        def first():
            nonlocal seen_first
            lg.FirstTokenComplete([lg.QuerySampleResponse(ident, 0, 0, 1)])
            seen_first = True

        count = 0
        try:
            count = infer(prompts[index], first if args.scenario == "Server" else None)
        except Exception as error:
            errors.put(str(error))
            # Fail after draining LoadGen, not while holding outstanding callbacks.
            if args.scenario == "Server" and not seen_first:
                first()
        finally:
            lg.QuerySamplesComplete([lg.QuerySampleResponse(ident, 0, 0, count)])

    # Warm the actual SUT outside LoadGen's timed interval. The runner keeps the
    # whole child under its contamination guard, including these requests.
    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        if backend == "rsinfer":
            list(pool.map(lambda p: infer(p, None), prompts[:args.clients]))
        def issue(samples):
            for sample in samples:
                pool.submit(handle, sample.id, sample.index)

        sut = lg.ConstructSUT(issue, lambda: None)
        qsl = lg.ConstructQSL(len(prompts), len(prompts), lambda _: None, lambda _: None)
        try:
            lg.StartTestWithLogSettings(sut, qsl, settings, log, str(args.out / "no-audit.config"))
        finally:
            lg.DestroyQSL(qsl)
            lg.DestroySUT(sut)
    if not errors.empty():
        raise SystemExit("benchmark requests failed: " + errors.get())


if __name__ == "__main__":
    main()
