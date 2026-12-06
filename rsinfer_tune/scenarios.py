"""Port the executed test-inference-scenario.sh matrix to RSInfer, without running that script."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import TuneError, obj, run, strict_json, write_json
from .config import Config
from .runner import digest

FORMAT = "rsinfer-qwen35-9b-sharegpt-v1"
# This table comes from the script's scenario array, not its stale --help text.
SCENARIOS = (
    ("qa", 128, 256, "mixed"),
    ("text-generation", 128, 1024, "decode"),
    ("translation", 512, 512, "mixed"),
    ("summarization", 1024, 256, "prefill"),
    ("document", 2048, 512, "prefill"),
    ("longcontext", 4096, 1024, "prefill"),
)
SCRIPT_CONCURRENCIES = (1, *range(10, 151, 10), 200)
SEARCH_IDS = {"qa", "text-generation", "summarization"}
QWEN35_9B = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 16,
             "num_key_value_heads": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
             "linear_num_key_heads": 16, "linear_num_value_heads": 32}
FROZEN_KEYS = ("id", "role", "input_len", "output_len", "requests", "concurrency", "rate", "seed",
               "warmup", "exact_input_len")


def matrix(search_concurrency, final_concurrencies):
    if type(search_concurrency) is not int or not 1 <= search_concurrency <= 200:
        raise TuneError("search concurrency must be 1..200")
    if (not final_concurrencies or len(final_concurrencies) != len(set(final_concurrencies))
            or any(c not in SCRIPT_CONCURRENCIES for c in final_concurrencies)):
        raise TuneError("final concurrency must be nonempty, unique, and from the script's 17 points")

    def item(phase, name, isl, osl, role, concurrency, index):
        id_ = f"{name}-c{concurrency}"
        return {"id": id_ if phase == "search" else "holdout-" + id_, "role": role,
                "input_len": isl, "output_len": osl, "requests": 10 * concurrency, "concurrency": concurrency,
                "rate": 20, "seed": 20000 + index * 1000 + concurrency + (10000 if phase == "holdout" else 0),
                "warmup": min(8, concurrency), "exact_input_len": True,
                "prompts_path": f"prompts/{phase}-{isl}.json"}

    return {
        "search": [item("search", name, isl, osl, role, search_concurrency, i)
                   for i, (name, isl, osl, role) in enumerate(SCENARIOS) if name in SEARCH_IDS],
        "holdout": [item("holdout", name, isl, osl, role, c, i)
                    for i, (name, isl, osl, role) in enumerate(SCENARIOS) for c in final_concurrencies],
    }


def qwen9b(cfg):
    if not (cfg.engine == "rsinfer" and cfg.gpu_product == "L20" and cfg.gpu_count == 1
            and cfg.rsinfer.dtype == "bf16"):
        raise TuneError("the scenario experiment requires RSInfer, one L20, and BF16")
    model_file = cfg.model_path / "config.json"
    raw = obj(strict_json(model_file.read_bytes()), "model config")
    text = obj(raw.get("text_config", raw), "Qwen text config")
    if (raw.get("model_type") not in ("qwen3_5", "qwen3_5_text")
            or (raw.get("quantization_config") or text.get("quantization_config"))
            or any(text.get(k) != v for k, v in QWEN35_9B.items())):
        raise TuneError("expected the unquantized dense Qwen3.5-9B text configuration")
    tokenizer = cfg.rsinfer.tokenizer_path or cfg.model_path
    if not (tokenizer / "tokenizer.json").is_file():
        raise TuneError("Qwen3.5-9B needs a local fast tokenizer.json")
    return model_file, tokenizer


def corpus_sizes(workloads):
    sizes = {}
    for phase, rows in workloads.items():
        for w in rows:
            file = w["prompts_path"]
            size = w["requests"] + w["warmup"]
            sizes[file] = {"phase": phase, "input_len": w["input_len"],
                           "count": max(size, sizes.get(file, {}).get("count", 0))}
    return sizes


def prepare(template, dataset, output, search_concurrency, final_concurrencies, check=None):
    template = template.resolve()
    cfg = Config.load(template, default_engine="rsinfer")
    model_file, tokenizer = qwen9b(cfg)
    workload_plan = matrix(search_concurrency, final_concurrencies)
    longest = max(r["input_len"] + r["output_len"] for rows in workload_plan.values() for r in rows)
    if cfg.rsinfer.max_context < longest:
        raise TuneError(f"rsinfer.max_context must be at least {longest} for the prepared matrix")
    if not dataset.is_file():
        raise TuneError(f"ShareGPT file not found: {dataset}")
    if not cfg.python.is_file() or not os.access(cfg.python, os.X_OK):
        raise TuneError(f"configured serving Python is not executable: {cfg.python}")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise TuneError(f"output directory already exists: {output}")

    # Keep the generated configuration usable when it moves out of configs/.
    raw = strict_json(template.read_bytes())
    raw.update(engine="rsinfer", source_repo=str(cfg.source_repo), source_commit=cfg.source_commit,
               python=str(cfg.python), model_path=str(cfg.model_path), output_dir=str(cfg.output_dir),
               lock_dir=str(cfg.lock_dir), workloads=workload_plan["search"],
               final_workloads=workload_plan["holdout"], benchmark_manifest="scenario_manifest.json")
    if cfg.rsinfer.tokenizer_path:
        raw.setdefault("rsinfer", {})["tokenizer_path"] = str(cfg.rsinfer.tokenizer_path)
    raw.setdefault("policy", {})["primary"] = f"text-generation-c{search_concurrency}"
    raw.setdefault("profile", {})["workloads"] = [f"text-generation-c{search_concurrency}",
                                                   f"summarization-c{search_concurrency}"]
    if "knowledge" in raw:
        raw["knowledge"]["directory"] = str(cfg.knowledge.directory)
    for task, parsed in zip(raw.get("tasks", []), cfg.tasks):
        if parsed.shape_spec:
            task["shape_spec"] = str(parsed.shape_spec)
        if parsed.manual_actions:
            task["manual_actions"] = [str(x) for x in parsed.manual_actions]
        for key in ("evaluator", "ncu_command"):
            if key in task:
                task[key] = [part.replace("{config_dir}", str(cfg.config_dir)) for part in task[key]]

    with TemporaryDirectory(prefix=".scenario-prepare-", dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        write_json(staged / "campaign.json", raw)
        # Validate the final shape of the config before expensive tokenizer work.
        Config.load(staged / "campaign.json", default_engine="rsinfer")
        write_json(staged / "scenario_manifest.json", {
            "format": FORMAT, "source_commit": cfg.source_commit, "model": "Qwen3.5-9B",
            "model_config_sha256": digest(model_file, check), "tokenizer_json_sha256": digest(tokenizer / "tokenizer.json", check),
            "dataset_sha256": digest(dataset, check), "benchmark": workload_plan,
            "corpora": corpus_sizes(workload_plan),
        })
        # Only use the supplied local tokenizer. No GPU, weights, model gateway or dataset downloads.
        env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        run([str(cfg.python), "-m", "rsinfer_tune.scenario_corpus", str(dataset.resolve()), str(tokenizer), str(staged)],
            cwd=Path(__file__).resolve().parents[1], env=env, log=staged / "prepare.log",
            timeout=cfg.timeouts["bench"], check=check)
        if digest(dataset, check) != strict_json((staged / "scenario_manifest.json").read_bytes())["dataset_sha256"]:
            raise TuneError("ShareGPT input changed during preparation")
        if check:
            check()
        staged.rename(output)
    return {"config": str(output / "campaign.json"), "manifest": str(output / "scenario_manifest.json"),
            "search_cases": len(workload_plan["search"]), "holdout_cases": len(workload_plan["holdout"])}


def verify_corpus(cfg, signature, check=None):
    """Bind the prepared protocol to the actual model, tokenizer and frozen prompt files."""
    _, tokenizer = qwen9b(cfg)
    root = cfg.benchmark_manifest.parent
    manifest = obj(strict_json(cfg.benchmark_manifest.read_bytes()), "scenario manifest")
    if (manifest.get("format") != FORMAT or manifest.get("source_commit") != cfg.source_commit
            or manifest.get("model_config_sha256") != signature["model_config_sha256"]
            or manifest.get("tokenizer_json_sha256") != digest(tokenizer / "tokenizer.json", check)):
        raise TuneError("scenario manifest does not match the source/model/tokenizer; prepare it again")
    versions = signature["versions"]["packages"]
    if manifest.get("tokenizer_versions") != {k: versions.get(k) for k in ("transformers", "tokenizers")}:
        raise TuneError("serving tokenizer dependencies differ from preparation; prepare again in this environment")
    workload_plan = obj(manifest.get("benchmark"), "scenario workload manifest", ("search", "holdout"),
                        ("search", "holdout"))
    corpora = obj(manifest.get("corpora"), "scenario corpora")
    for name, workloads in (("search", cfg.workloads), ("holdout", cfg.final_workloads)):
        entries = workload_plan[name]
        if not isinstance(entries, list) or len(entries) != len(workloads):
            raise TuneError(f"{name} scenarios differ from the prepared plan")
        for entry, w in zip(entries, workloads):
            obj(entry, "scenario", required=(*FROZEN_KEYS, "prompts_path"))
            frozen = (root / entry["prompts_path"]).resolve()
            if w.prompts != frozen or any(entry[k] != getattr(w, k) for k in FROZEN_KEYS):
                raise TuneError(f"{w.id}: workload differs from the prepared plan; prepare it again")
            record = obj(corpora.get(entry["prompts_path"]), "scenario corpus", required=("sha256", "count"))
            if (record["sha256"] != signature["files"].get(str(frozen), {}).get("sha256")
                    or record["count"] < w.requests + w.warmup):
                raise TuneError(f"{w.id}: prompt corpus differs from the prepared manifest")
    return manifest
