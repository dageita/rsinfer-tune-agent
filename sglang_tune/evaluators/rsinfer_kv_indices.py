"""Fixed RSInfer attn.kv_indices@1 contract: packed indices and optional last slot.

The candidate supplies the actual Unit wrapper; the expected tensor is built
independently. Ragged lengths, selected rows, stride and guard bands are checked.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch

from kernels.triton.ops import create_flashinfer_kv_indices


def trial(spec, seed, timing):
    lengths = spec["lengths"]
    if not isinstance(lengths, list) or not lengths or any(type(l) is not int or l < 1 for l in lengths):
        raise ValueError("positive nonempty lengths required")
    rows, width = len(lengths), max(lengths)
    stride = width + spec.get("padding", 17)
    if rows > 128 or stride > 2**18 or stride < width:
        raise ValueError("invalid KV fixture bounds")
    # Compute the oracle in an immutable CPU tensor before dispatch.
    rng = torch.Generator().manual_seed(seed)
    table = torch.randint(1, 2**27, (rows + 3, stride), dtype=torch.int32, generator=rng)[:, :width]
    row_ids = torch.randperm(rows + 3, generator=rng)[:rows].int()
    expected = torch.cat([table[int(i), :n] for i, n in zip(row_ids, lengths)])
    tails = torch.stack([table[int(i), n - 1] for i, n in zip(row_ids, lengths)])
    a = table.contiguous() if stride == width else torch.empty_strided(table.shape, table.stride(), dtype=table.dtype)
    a.copy_(table)
    buf = a.to("cuda")
    if stride != width and buf.stride(0) != stride:  # .to can compact a non-dense CPU view.
        buf = torch.empty_strided(table.shape, table.stride(), dtype=table.dtype, device="cuda")
        buf.copy_(table)
    ids = row_ids.to("cuda")
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    ptr = torch.cat([lens.new_zeros(1), lens.cumsum(0, dtype=torch.int32)])
    sentinel = -379
    dest = torch.full((expected.numel() + 19,), sentinel, device="cuda", dtype=torch.int32)
    last = torch.full((rows + 7,), sentinel, device="cuda", dtype=torch.int32) if spec.get("write_last", True) else None

    def launch():
        create_flashinfer_kv_indices(buf, ids, lens, ptr, dest, last)

    def verify():
        got = dest.cpu()
        if not torch.equal(got[:expected.numel()], expected) or not bool((got[expected.numel():] == sentinel).all()):
            raise RuntimeError("packed indices or guard band mismatch")
        if last is not None:
            got_last = last.cpu()
            if not torch.equal(got_last[:rows], tails) or not bool((got_last[rows:] == sentinel).all()):
                raise RuntimeError("last cache slot or guard band mismatch")

    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        for _ in range(5):
            launch()
    torch.cuda.current_stream().wait_stream(warm_stream)
    verify()
    if not timing:
        return None
    graph = torch.cuda.CUDAGraph()
    inner = 24
    with torch.cuda.graph(graph):
        for _ in range(inner):
            launch()
    graph.replay()
    torch.cuda.synchronize()
    verify()
    timings = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1000 / inner)
    return statistics.median(timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-shape")
    args = parser.parse_args()
    cases = json.loads(Path(os.environ["TUNE_SHAPE_SPEC"]).read_text())
    with torch.inference_mode():
        if args.profile_shape:
            trial(cases[args.profile_shape], 41, False)
            return
        result = {name: {"correct": True, "latency_us": statistics.median(
            trial(case, seed, True) for seed in (41, 109))} for name, case in cases.items()}
    Path(os.environ["TUNE_RESULT_PATH"]).write_text(json.dumps(
        {"revision": os.environ["TUNE_REVISION"], "shapes": result}, allow_nan=False))


if __name__ == "__main__":
    main()
