"""Frozen AKA command harness for the RSInfer BF16 projection contract."""
import json
import math
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
spec = json.loads((root / "workload.json").read_text())
os.environ["CUDA_VISIBLE_DEVICES"] = spec["gpu"]
sys.path[:0] = [str(root), str(Path(sys.argv[1]).resolve())]
import torch
from rsinfer_bf16_linear import linear, measure
from torch.overrides import TorchFunctionMode
from statistics import median

if torch.cuda.device_count() != 1:
    raise RuntimeError("Expected exactly one reserved CUDA device")
torch.set_float32_matmul_precision("highest")
times = {}
with torch.inference_mode():
    # Compile and initialize libraries before collecting any timings. Measure
    # small shapes first so large GEMMs do not bias the low-latency control.
    cases = sorted(spec["shapes"].items(), key=lambda kv: kv[1]["rows"])
    for name, shape in cases:
        try:
            measure(shape, 41)
        except Exception as exc:
            raise RuntimeError(f"warmup {name} {shape}: {exc}") from exc
    torch.cuda.synchronize()
    for name, shape in cases:
        try:
            times[name] = median(measure(shape, seed) for seed in (41, 109))
        except Exception as exc:
            raise RuntimeError(f"{name} {shape}: {exc}") from exc
# Observe exact input and result identity in a separate untimed eager call.
# Never use this diagnostic to waive the measured regression or parity gates.
class LinearProbe(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.nn.functional.linear and len(args) >= 2:
            bias_arg = args[2] if len(args) > 2 else (kwargs or {}).get("bias")
            if args[0] is x and args[1] is w and bias_arg is bias:
                self.native = result
        return result


native = []
with torch.inference_mode():
    for name, shape in cases:
        opts = dict(device="cuda", dtype=torch.bfloat16)
        x = torch.zeros(shape["rows"], shape["inputs"], **opts)
        w = torch.zeros(shape["outputs"], shape["inputs"], **opts)
        bias = torch.zeros(shape["outputs"], **opts) if shape.get("bias") else None
        with LinearProbe() as probe:
            result = linear(x, w, bias)
        if getattr(probe, "native", None) is result:
            native.append(name)
weights = spec["weights"]
score = math.exp(sum(weights[k] * math.log(t) for k, t in times.items()) / sum(weights.values()))
print("AKA_TASK_RESULT=" + json.dumps({
    "verdict": "pass", "complete": True, "environment": torch.cuda.get_device_name(0),
    "metrics": [{"name": "latency_us", "value": score, "unit": "us"}],
    "details": {"latency_us": times, "native_linear": native}}, allow_nan=False))
