"""Qwen3.5-9B GDN packed decode contract in the pinned RSInfer serving environment."""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch

from kernels.reference.ops import fused_recurrent_gated_delta_rule_packed_decode as reference
from kernels.triton.ops import fused_recurrent_gated_delta_rule_packed_decode as candidate

HK, HV, K, V = 16, 32, 128, 128
QKV = 2 * HK * K + HV * V
SCALE = K ** -0.5


def trial(spec, seed, measure):
    total, padded, stride_pad = (spec[k] for k in ("lanes", "padded", "row_padding"))
    if not (type(total) is int and type(padded) is int and type(stride_pad) is int
            and 1 <= total <= 64 and 0 <= padded < total and 0 <= stride_pad <= 64):
        raise ValueError("invalid Qwen3.5-9B decode shape")
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    mixed = rand(total, QKV + stride_pad)[:, :QKV]
    a = rand(total, HV + stride_pad)[:, :HV]
    b = rand(total, HV + stride_pad)[:, :HV]
    decay, bias = rand(HV, dtype=torch.float32) * 0.5, rand(HV) * 0.5
    initial = rand(total + 3, HV, V, K, dtype=torch.float32) * 0.1
    slots = torch.randperm(total + 2, device=device, generator=generator)[:total].to(torch.int32) + 1
    if padded:
        # Nonterminal padded lanes and slot zero/unreferenced slots are protected.
        skip = torch.randperm(total, device=device, generator=generator)[:padded]
        slots[skip] = -1
    real = slots >= 0
    kept = slots[real].long()
    untouched = torch.ones(initial.shape[0], dtype=torch.bool, device=device)
    untouched[kept] = False
    actual, expected = initial.clone(), initial.clone()

    def launch():
        return candidate(mixed, a, b, decay, bias, SCALE, actual, slots, HV, V)

    # Compare a sequence of stateful steps, not just a stateless output.
    for _ in range(3):
        want = reference(mixed[real], a[real], b[real], decay, bias, SCALE, expected, slots[real], HV, V)
        got = launch()
        if got.shape != (1, total, HV, V) or got.dtype != mixed.dtype:
            raise RuntimeError("GDN output contract changed")
        torch.testing.assert_close(got[:, real].float(), want.float(), rtol=0.02, atol=0.02)
        torch.testing.assert_close(actual[kept], expected[kept], rtol=0.02, atol=0.005)
        if not torch.equal(actual[untouched], initial[untouched]):
            raise RuntimeError("GDN kernel changed an unreferenced or padding state slot")
    torch.cuda.synchronize()
    if not measure:
        return None

    # Graph replay measures GPU work, not the Python launch loop.
    graph = torch.cuda.CUDAGraph()
    iterations = 12
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            _ = launch()
    graph.replay()
    torch.cuda.synchronize()
    intervals = []
    for _ in range(15):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        intervals.append(begin.elapsed_time(end) * 1000 / iterations)
    return statistics.median(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-shape")
    args = parser.parse_args()
    cases = json.loads(Path(os.environ["TUNE_SHAPE_SPEC"]).read_text())
    if set(cases) != set(json.loads(os.environ["TUNE_SHAPES"])):
        raise RuntimeError("GDN fixture shape IDs differ from the registered task")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        if args.profile_shape:
            trial(cases[args.profile_shape], 53, False)
            return
        result = {k: {"correct": True, "latency_us": statistics.median(
            trial(spec, seed, True) for seed in (53, 119))} for k, spec in cases.items()}
    Path(os.environ["TUNE_RESULT_PATH"]).write_text(json.dumps(
        {"revision": os.environ["TUNE_REVISION"], "shapes": result}, allow_nan=False))


if __name__ == "__main__":
    main()
