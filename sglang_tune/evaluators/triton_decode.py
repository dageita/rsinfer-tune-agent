#!/usr/bin/env python3
"""Independent CUDA evaluator for SGLang's v0.5.8 Triton GQA decode operator.

This script lives outside the SGLang checkout; the Agent may not edit it. The
shape contract also controls the representative inputs for the NCU path.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
from pathlib import Path

import torch

from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd


def make_problem(spec, seed):
    b, hq, hk, dim = (spec[k] for k in ("batch", "q_heads", "kv_heads", "head_dim"))
    lens = list(itertools.islice(itertools.cycle(spec["contexts"]), b))
    assert all(type(x) is int and x > 0 for x in lens)
    assert 1 <= b <= 256 and hq % hk == 0 and hq > hk and 1 <= dim <= 256
    splits, max_splits = spec["splits"], spec.get("max_splits", 8)
    assert 1 <= splits <= max_splits
    pad = spec.get("row_pad", 0)
    dev, dtype = "cuda", {"bf16": torch.bfloat16, "fp16": torch.float16}[spec["dtype"]]
    generator = torch.Generator(device=dev).manual_seed(seed)
    n = sum(lens)
    # Simulate page-indirected KV addresses: contiguous runs within pages,
    # with pages assigned to positions in a deterministic shuffled order.
    page = 16
    slots = math.ceil(n / page) * page
    kv_ids = (torch.randperm(slots // page, device=dev, generator=generator)[:, None] * page
              + torch.arange(page, device=dev)[None, :]).flatten()[:n].contiguous()
    offsets = [0, *itertools.accumulate(lens)]
    indptr = torch.tensor(offsets, device=dev, dtype=torch.int32)
    q = torch.randn((b, hq, dim + pad), device=dev, dtype=dtype, generator=generator)[..., :dim]
    k = torch.randn((slots, hk, dim + pad), device=dev, dtype=dtype, generator=generator)[..., :dim]
    v = torch.randn((slots, hk, dim + pad), device=dev, dtype=dtype, generator=generator)[..., :dim]
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    logits = torch.empty((b, hq, max_splits, dim), device=dev, dtype=torch.float32)
    lse = torch.empty((b, hq, max_splits), device=dev, dtype=torch.float32)
    split_count = torch.full((b,), splits, device=dev, dtype=torch.int32)
    scale = dim**-0.5

    def launch():
        decode_attention_fwd(q, k, v, output, indptr, kv_ids, logits, lse, split_count,
                             max_splits, scale)

    def reference():
        rows = []
        copies = hq // hk
        for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
            ids = kv_ids[start:end]
            kk = k.index_select(0, ids).transpose(0, 1).repeat_interleave(copies, dim=0).float()
            vv = v.index_select(0, ids).transpose(0, 1).repeat_interleave(copies, dim=0).float()
            scores = torch.bmm(q[i].float().unsqueeze(1), kk.transpose(1, 2)) * scale
            rows.append(torch.bmm(scores.softmax(dim=-1), vv).squeeze(1))
        return torch.stack(rows)

    return launch, reference, output


def validate_and_time(spec, seed, replays, repeats, eager):
    launch, make_reference, output = make_problem(spec, seed)
    reference = make_reference()
    for _ in range(4):
        launch()
    torch.cuda.synchronize()
    tolerance = {"bf16": (0.02, 0.008), "fp16": (0.01, 0.003)}[spec["dtype"]]

    def check():
        torch.testing.assert_close(output.float(), reference, rtol=tolerance[0], atol=tolerance[1])

    check()
    graph = None
    if not eager:
        # Compile and warm the Triton code outside graph capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(replays):
                launch()
        graph.replay()
        torch.cuda.synchronize()
        check()

    reading = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        if graph:
            graph.replay()
        else:
            for _ in range(replays):
                launch()
        end.record()
        end.synchronize()
        reading.append(start.elapsed_time(end) * 1000 / replays)
    check()
    return {"latency_us": statistics.median(reading), "correct": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile-shape", help="launch only this shape eagerly, under Nsight Compute")
    cli.add_argument("--eager", action="store_true", help="measure eager rather than graph replay")
    cli.add_argument("--replays", type=int, default=40)
    cli.add_argument("--repeats", type=int, default=11)
    args = cli.parse_args()
    assert 1 <= args.replays <= 500 and 1 <= args.repeats <= 101
    shapes = json.loads(Path(os.environ["TUNE_SHAPE_SPEC"]).read_text())
    assert set(shapes) == set(json.loads(os.environ["TUNE_SHAPES"]))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(0)
    if args.profile_shape:
        launch, _, _ = make_problem(shapes[args.profile_shape], 17)
        for _ in range(2):
            launch()
        torch.cuda.synchronize()
        return
    measured = {}
    for i, (shape, info) in enumerate(sorted(shapes.items())):
        for seed in (81 + i, 901 + i):  # repeat independent correctness before reporting latency
            result = validate_and_time(info, seed, args.replays, args.repeats, args.eager)
            measured.setdefault(shape, []).append(result["latency_us"])
    results = {k: {"latency_us": statistics.median(v), "correct": True} for k, v in measured.items()}
    path = Path(os.environ["TUNE_RESULT_PATH"])
    path.write_text(json.dumps({"revision": os.environ["TUNE_REVISION"], "shapes": results},
                               allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
