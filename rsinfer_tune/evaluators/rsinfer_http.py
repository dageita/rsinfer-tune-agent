"""Strict, dependency-free bench client for RSInfer's versioned HTTP responses.

Standalone so it runs in the pinned serving Python even when the controller is
not installed there. The controller validates the workload counts again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

WORDS = ("the of and to in is be by on for not he at she they you with have but can why how when "
         "under text fast process token queue network device host row context plan compute memory "
         "thread data question answer system local across compare schedule step next first last "
         "weight model math read write search number keep pick add divide long small new old "
         "early return image table running profile between may single model epoch kernel").split()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def loopback(url):
    u = urlsplit(url)
    if (u.scheme != "http" or u.hostname != "127.0.0.1" or not u.port
            or u.username or u.password or u.path or u.query or u.fragment):
        raise ValueError("expected an Agent-owned http://127.0.0.1:<port> endpoint")


def parse_prompts(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) < 2 or any(not isinstance(p, str) or not p.strip() for p in rows):
        raise ValueError("prompts must contain at least two non-empty strings")
    return rows


def workload_digest(inputs, rows):
    """Bind the exact requests and the observed per-request token lengths, not just totals."""
    digest = hashlib.sha256()
    for prompt, row in zip(inputs, rows):
        digest.update(json.dumps([prompt, row["input"], row["output"]], ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def streamed_completion(url, model, identity, prompt, tokens, timeout, on_first=None):
    """Count real choice events and require both final usage and identity evidence."""
    if not identity:
        raise ValueError("missing expected RSInfer identity")
    body = {"model": model, "prompt": prompt, "max_tokens": tokens, "stream": True,
            "ignore_eos": True, "temperature": 0}
    request = Request(url + "/v1/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    now = time.perf_counter
    first = last = final_at = None
    prompt_tokens = output_tokens = None
    done = False
    started = now()
    try:
        response = build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=timeout)
    except HTTPError as exc:
        with exc:
            detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"RSInfer HTTP {exc.code}: {detail}") from exc
    with response:
        if response.headers.get("x-engine-identity") != identity:
            raise RuntimeError("RSInfer request started on a different engine identity")
        for line in response:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            msg = json.loads(raw)
            if "error" in msg:
                raise RuntimeError("RSInfer reported a streaming error")
            choices = msg.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("malformed RSInfer choice chunk")
            stamp = now()
            if final_at is not None:
                raise RuntimeError("additional stream chunk after finish")
            if first is None:
                first = stamp  # completions (not chat) sends no role-only chunk
                if on_first:
                    on_first()
            last = stamp
            reason = choices[0].get("finish_reason")
            if reason is not None:
                usage = msg.get("usage", {})
                prompt_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if (reason != "length" or msg.get("engine_finish_reason") != "length"
                        or msg.get("engine_identities") != [identity] or type(prompt_tokens) is not int
                        or prompt_tokens <= 0 or type(output_tokens) is not int or output_tokens != tokens
                        or usage.get("total_tokens") != prompt_tokens + output_tokens):
                    raise RuntimeError("RSInfer completion usage, finish reason or engine identities changed")
                final_at = stamp
    if not done or final_at is None or first is None or last <= first:
        raise RuntimeError("RSInfer stream incomplete or no observable inter-token timing")
    return {"input": prompt_tokens, "output": output_tokens, "ttft": (first - started)*1000,
            "tpot": (last - first)*1000/(tokens - 1), "e2e": (final_at - started)*1000}


def bench(args):
    loopback(args.url)
    choose = parse_prompts(args.prompts) if args.prompts else None
    if choose is not None and len(choose) < args.requests + args.warmup:
        raise ValueError("prompts_path needs enough distinct rows for measured and warmup requests")
    rng = random.Random(args.seed)
    if choose is not None:
        # A disjoint warmup suffix, so changing warmup count does not change measured rows.
        rng.shuffle(choose)
    warm_rng = random.Random(args.seed + 1_000_000_007)
    def text(index, warm=False):
        if choose is not None:
            return choose[-(index + 1)] if warm else choose[index]
        draw = warm_rng if warm else rng
        return " ".join(draw.choices(WORDS, k=args.prompt_words))

    def invoke(prompt, at=None):
        queue_ms = 0 if at is None else max(0.0, (time.perf_counter() - at) * 1000)
        row = streamed_completion(args.url, args.model, args.identity, prompt, args.tokens, args.timeout)
        if args.require_input_tokens is not None and row["input"] != args.require_input_tokens:
            raise RuntimeError(f"RSInfer reported {row['input']} prompt tokens; expected {args.require_input_tokens}")
        row["ttft"] += queue_ms
        row["e2e"] += queue_ms
        return row

    inputs = [text(i, warm=args.tail_prompts) for i in range(args.requests)]
    warmup = [text(i, warm=True) for i in range(args.warmup)]
    arrivals = random.Random(args.seed + 1_000_000_009)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(invoke, warmup))
        start = time.perf_counter()
        at = start
        futures = []
        for prompt in inputs:
            if math.isfinite(args.rate):
                at += arrivals.expovariate(args.rate)
                # Schedule arrivals outside the pool; queue wait from arrival time
                # is charged to this request, including finite-concurrency backpressure.
                time.sleep(max(0.0, at - time.perf_counter()))
                futures.append(pool.submit(invoke, prompt, at))
            else:
                futures.append(pool.submit(invoke, prompt))
        rows = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    output = sum(r["output"] for r in rows)
    p99 = lambda k: sorted(row[k] for row in rows)[math.ceil(len(rows)*0.99) - 1]
    mean = lambda k: statistics.mean(r[k] for r in rows)
    return {"backend": "rsinfer", "engine_identity": args.identity, "completed": len(rows),
            "workload_sha256": workload_digest(inputs, rows),
            "total_input_tokens": sum(r["input"] for r in rows), "total_output_tokens": output,
            "duration": elapsed, "request_throughput": len(rows)/elapsed, "output_throughput": output/elapsed,
            "mean_ttft_ms": mean("ttft"), "p99_ttft_ms": p99("ttft"),
            "mean_tpot_ms": mean("tpot"), "p99_tpot_ms": p99("tpot"), "p99_e2e_latency_ms": p99("e2e")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("url", "model", "identity"):
        parser.add_argument("--" + key, required=True)
    for key in ("concurrency", "requests", "tokens", "prompt-words", "seed", "warmup"):
        parser.add_argument("--" + key, required=True, type=int)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--require-input-tokens", type=int, help="verify each response's prompt usage, not just the sum")
    parser.add_argument("--tail-prompts", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.concurrency <= args.requests and args.tokens >= 2 and args.warmup >= 0
            and args.timeout > 0 and args.rate > 0 and args.prompt_words >= 1):
        parser.error("invalid workload")
    if args.require_input_tokens is not None and (not args.prompts or args.require_input_tokens < 1):
        parser.error("--require-input-tokens requires a prepared prompt file and a positive length")
    row = bench(args)
    args.output.write_text(json.dumps(row, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
