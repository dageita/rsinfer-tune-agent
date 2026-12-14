"""Validate and time the pinned RSInfer gemm.linear@1 BF16 implementation."""
from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

import torch
from kernels.reference.ops import linear


def measure(shape, seed):
    rows, inputs, outputs = (shape[key] for key in ("rows", "inputs", "outputs"))
    if not all(type(n) is int and 1 <= n <= limit
               for n, limit in zip((rows, inputs, outputs), (512, 16384, 16384))):
        raise ValueError("BF16 linear shape outside evaluator bounds")
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, inputs, device="cuda", dtype=torch.bfloat16, generator=rng)
    weight = torch.randn(outputs, inputs, device="cuda", dtype=torch.bfloat16, generator=rng)
    weight.mul_(1 / math.sqrt(inputs))
    bias = (torch.randn(outputs, device="cuda", dtype=torch.bfloat16, generator=rng)
            if shape.get("bias", False) else None)

    # The oracle bypasses the candidate's Unit wrapper and computes in FP32.
    expected = torch.nn.functional.linear(x.float(), weight.float(), bias.float() if bias is not None else None)
    expected = expected.to(torch.bfloat16)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(5):
            actual = linear(x, weight, bias)
    torch.cuda.current_stream().wait_stream(warm)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    repeat = 12
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeat):
            actual = linear(x, weight, bias)
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    times = []
    for _ in range(15):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end) * 1000 / repeat)
    return statistics.median(times)


def main():
    torch.set_float32_matmul_precision("highest")
    cases = json.loads(Path(os.environ["TUNE_SHAPE_SPEC"]).read_text(encoding="utf-8"))
    with torch.inference_mode():
        shapes = {name: {"correct": True, "latency_us": statistics.median(
            measure(shape, seed) for seed in (41, 109))} for name, shape in cases.items()}
    Path(os.environ["TUNE_RESULT_PATH"]).write_text(json.dumps(
        {"revision": os.environ["TUNE_REVISION"], "shapes": shapes}, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
