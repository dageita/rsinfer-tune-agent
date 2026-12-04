"""Optional real-upstream CPU smoke: tiny checkpoint, serving and check/apply/reverse.

Invoked with the RSInfer Python 3.12+ CPU environment. It does NOT use the GPU
admission path or provide performance evidence. All state is in a temporary lab.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from rsinfer_tune.config import Config
from rsinfer_tune.control import Control
from rsinfer_tune.gpu import Monitor
from rsinfer_tune.rsinfer_backend import RSInferRunner
from rsinfer_tune.runner import digest, model_files
from rsinfer_tune.source import Sources
from rsinfer_tune.workflow import Variant


class CPUFixture(RSInferRunner):
    # Test-only adapter: real launcher and runtime, CPU placement and no GPU probes.
    def _serving_argv(self, source, run_dir, flags):
        argv = super()._serving_argv(source, run_dir, flags)
        i = argv.index("--gpus")
        argv[i:i + 2] = ["--device", "cpu", "--page-size", "4", "--conv-dtype", "f32",
                         "--cpu-bytes", str(16 << 20)]
        return argv

    def prepare(self, rev):
        return {**self.checkout_env(rev, self.root / "cache" / rev.id), "OMP_NUM_THREADS": "1"}

    def _is_owned_worker(self, row):
        # MacOS CPU has no Linux /proc; the test owns this private control endpoint.
        return type(row.get("local_pid")) is int


def smoke(root):
    upstream = PROJECT / "third_party/RSInfer"
    config_dir, tok, model = (root / x for x in ("config", "tokenizer", "model"))
    config_dir.mkdir()
    env = {**os.environ, "PYTHONPATH": str(upstream / "engine"), "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    generate = """
import json, sys
from pathlib import Path
from tests.units.support.tokenizer import save_tokenizer
from tests.units.support.worker import tiny_config
config, tokenizer = map(Path, sys.argv[1:])
save_tokenizer(tokenizer, 97, eos_in_config=False)
text = tiny_config().to_dict()
(config / "config.json").write_text(json.dumps({
    "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5", "text_config": text}))
"""
    subprocess.run([sys.executable, "-c", generate, config_dir, tok], cwd=upstream, env=env, check=True, timeout=60)
    subprocess.run([sys.executable, upstream / "deploy/rsinfer.py", "checkpoint", "--config", config_dir,
                    "--out", model, "--dtype", "f32", "--device", "cpu"],
                   cwd=upstream, env=env, check=True, timeout=90)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    prompt_path = root / "prompts.json"
    prompt_path.write_text(json.dumps([f"w{i} w{i+1} w{i+2}" for i in range(10, 35)]))
    config = root / "smoke.json"
    config.write_text(json.dumps({
        "engine": "rsinfer", "python": sys.executable, "model_path": str(model), "gpu_product": "L20",
        "gpu_count": 1, "port": port, "rsinfer": {"dtype": "f32", "cuda_graph": "off", "max_rows": 8,
            "max_context": 64, "tokenizer_path": str(tok)},
        "flags": {"sched.token_budget": 8, "sched.overlap": False, "alloc.radix_cache": False},
        "workloads": [{"id": "short", "requests": 6, "concurrency": 2, "output_len": 4,
                       "warmup": 1, "prompts_path": str(prompt_path)}],
        "parity_prompts": ["w1 w2 w3 w5", "w2 w11 w32"], "parity_tokens": 4, "profile": {"enabled": False},
        "gpu_watch": {"poll_s": 0.1, "clean_polls": 1, "wait_timeout_s": 4},
        "timeouts": {"startup": 90, "doctor": 20, "bench": 40, "mutation": 55, "http": 15},
    }))
    cfg = Config.load(config)
    sources = Sources(cfg, root)
    runner = CPUFixture(cfg, PROJECT, root, Control(root))
    runner.cuda_ordinals = [0]
    runner.bench_client = (sources.base, runner.prepare(sources.base))
    runner.engine_info = {"client_sha256": digest(runner.bench_script)}
    runner.model_files, runner.tokenizer_files = model_files(model), model_files(tok)
    runner.frozen_inputs = {prompt_path: {**runner.file_stamp(prompt_path), "sha256": digest(prompt_path)}}
    try:
        with Monitor(cfg.gpu_watch, lambda: {}, root / "cpu-monitor.json", runner.control) as m:
            runner.monitor = m
            a = Variant(sources.base, cfg.flags, "base")
            seed = json.loads((PROJECT / "configs/actions/rsinfer-kv-indices-tile256.json").read_text())
            task = SimpleNamespace(id="cpu-unit-smoke", files=tuple(edit["path"] for edit in seed["edits"]))
            trial = sources.apply(sources.base, "unit-smoke", seed, task)
            b = Variant(trial, {**cfg.flags, "sched.overlap": True}, "code-and-config")
            (samples, parity), _ = runner.guarded("cpu-bench", root / "bench", lambda d: runner.serving_leg(a, d))
            proof, _ = runner.guarded("cpu-live", root / "live", lambda d: runner.live_probe(a, b, d, parity))
            assert samples["short"]["completed"] == 6
            assert proof["status"] == "verified"
            assert proof["base_identity"] == proof["restored_identity"] != proof["candidate_identity"]
            print(json.dumps({"upstream": cfg.source_commit, "candidate_commit": trial.commit,
                              "bench_completed": samples["short"]["completed"],
                              "live_probe": proof, "scope": "CPU protocol only"}, indent=2))
    finally:
        sources.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, help="create a new artifact directory instead of a temporary directory")
    args = p.parse_args()
    if args.artifacts:
        args.artifacts.mkdir(parents=True)
        smoke(args.artifacts.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="rsinfer-cpu-") as folder:
            smoke(Path(folder).resolve())
