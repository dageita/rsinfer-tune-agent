"""Select clean RSInfer baseline receipts from compatible prior runs."""
from dataclasses import asdict
import hashlib

from .common import TuneError, strict_json
from .config import Config


def load(path):
    return strict_json(path.read_bytes())


def serving_scope(cfg, signature):
    engine = signature["engine_info"]
    settings = asdict(cfg.rsinfer)
    settings.pop("live_probe")  # The control probe is not part of a cold benchmark.
    settings["tokenizer_path"] = str(settings["tokenizer_path"] or cfg.model_path)
    return (
        signature["engine"], signature["source_commit"], cfg.flags,
        signature["gpus"], signature["versions"], signature["python"],
        signature["model_path"], signature["model_files"], signature["model_config_sha256"],
        engine["recipe"], engine["placement"], engine["cuda_ordinals"], engine["client_sha256"],
        engine["tokenizer_files"], settings, cfg.build, cfg.built_pythonpaths,
        (cfg.timeouts["startup"], cfg.timeouts["http"]),
        cfg.parity_tokens, cfg.parity_prompts,
    )


def workload_scope(workload, signature):
    prompts = signature["files"][str(workload.prompts)]["sha256"] if workload.prompts else None
    return (workload.requests, workload.concurrency, workload.rate, workload.seed, workload.warmup,
            workload.input_len, workload.output_len, workload.exact_input_len, prompts)


def prior_baseline_sources(cfg, signature, root, names):
    wanted = {w.id: workload_scope(w, signature) for w in cfg.workloads if w.id in names and not w.mlperf}
    sources = {name: [] for name in wanted}
    if not wanted:
        return sources
    target = serving_scope(cfg, signature)
    for prior in sorted(root.parent.glob("run-*"), reverse=True):
        if prior == root or prior.is_symlink():
            continue
        try:
            status = load(prior / "status.json")
            if status["state"] not in {"completed", "failed", "paused"}:
                continue
            meta = load(prior / "run_meta.json")
            raw = (prior / "input_config.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta["config_sha256"]:
                continue
            old_signature = load(prior / "checkpoint.json")["signature"]
            if old_signature["engine"] != "rsinfer" or old_signature["source_commit"] != signature["source_commit"]:
                continue
            old = Config.parse(strict_json(raw), base_dir=meta["config_directory"], pinned_commit=meta["source_commit"])
            if serving_scope(old, old_signature) != target:
                continue
            for w in old.workloads:
                if w.id not in wanted or w.mlperf or workload_scope(w, old_signature) != wanted[w.id]:
                    continue
                if w.id == cfg.policy.primary and old.policy.primary != w.id:
                    continue  # The original main workload must have supplied a parity probe.
                directory = prior / "baseline"
                if (directory / ".checkpoints" / (w.id + ".json")).is_file():
                    sources[w.id].append(directory)
        except (OSError, TuneError, KeyError, TypeError, ValueError):
            continue
    return sources
