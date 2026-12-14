"""Port the executed test-inference-scenario.sh matrix to RSInfer, without running that script."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import TuneError, obj, run, seq, strict_json, write_json
from .config import Config, Workload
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


def matrix(search_concurrency, check_concurrencies):
    if type(search_concurrency) is not int or not 1 <= search_concurrency <= 200:
        raise TuneError("search concurrency must be 1..200")
    if (not check_concurrencies or len(check_concurrencies) != len(set(check_concurrencies))
            or any(c not in SCRIPT_CONCURRENCIES for c in check_concurrencies)):
        raise TuneError("double-check concurrency must be nonempty, unique, and from the script's 17 points")

    return {
        "search": [scenario("search", name, search_concurrency)
                   for name, *_ in SCENARIOS if name in SEARCH_IDS],
        "double_check": [scenario("double_check", name, c)
                         for name, *_ in SCENARIOS for c in check_concurrencies],
    }


def scenario(phase, name, concurrency, **overrides):
    for index, (label, isl, osl, role) in enumerate(SCENARIOS):
        if name == label:
            break
    else:
        raise TuneError(f"unknown benchmark scenario: {name!r}")
    if type(concurrency) is not int or concurrency < 1:
        raise TuneError("scenario concurrency must be a positive integer")
    id_ = f"{name}-c{concurrency}"
    prefix = {"search": "", "double_check": "check-"}[phase]
    return {"id": prefix + id_, "role": role,
            "input_len": isl, "output_len": osl, "requests": 10 * concurrency,
            "concurrency": concurrency, "rate": 20,
            "seed": (20000 + index * 1000 + concurrency + (10000 if phase == "double_check" else 0)) % 2**32,
            "warmup": min(8, concurrency), "exact_input_len": True,
            "prompts_path": f"prompts/{phase}-{isl}.json", **overrides}


def configured_matrix(raw, base):
    keys = ("scenarios", "concurrencies", "requests")
    obj(raw, "scenario_matrix", keys, keys)
    names = seq(raw["scenarios"], "scenario_matrix.scenarios", minimum=1, maximum=len(SCENARIOS))
    for name in names:
        if not isinstance(name, str) or name not in {row[0] for row in SCENARIOS}:
            raise TuneError(f"unknown benchmark scenario: {name!r}")
    if len(set(names)) != len(names):
        raise TuneError("duplicate scenario in scenario_matrix.scenarios")
    points = seq(raw["concurrencies"], "scenario_matrix.concurrencies",
                 minimum=1, maximum=120 // len(names))
    if any(type(c) is not int or c < 1 for c in points):
        raise TuneError("scenario_matrix.concurrencies must contain positive integers")
    if len(set(points)) != len(points):
        raise TuneError("duplicate scenario_matrix concurrency")
    requests = raw["requests"]
    if not isinstance(requests, list) or len(requests) != 2:
        raise TuneError("scenario_matrix.requests must be [search_requests, double_check_requests]")
    if any(type(n) is not int or not 2 <= n <= 1_000_000 for n in requests):
        raise TuneError("scenario_matrix.requests must contain two integer request counts >= 2")
    phases = ("search", "double_check")
    if min(requests) < max(points):
        raise TuneError("each scenario_matrix request count must cover the largest concurrency")
    result = {phase: [scenario(phase, name, c, requests=count)
                      for c in points for name in names]
              for phase, count in zip(phases, requests)}
    for rows in result.values():
        for row in rows:
            Workload.parse(row, base, "rsinfer")
    index = names.index("text-generation") if "text-generation" in names else 0
    return result, {phase: result[phase][index]["id"] for phase in phases}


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


def relocate_template(raw, cfg):
    """Keep paths usable after moving a prepared template to a new directory."""
    raw.update(engine=cfg.engine, source_repo=str(cfg.source_repo), source_commit=cfg.source_commit,
               python=str(cfg.python), model_path=str(cfg.model_path), output_dir=str(cfg.output_dir),
               lock_dir=str(cfg.lock_dir))
    if cfg.rsinfer and cfg.rsinfer.tokenizer_path:
        raw.setdefault("rsinfer", {})["tokenizer_path"] = str(cfg.rsinfer.tokenizer_path)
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
    return raw


def prepare(template, dataset, output, search_concurrency, check_concurrencies, check=None):
    template = template.resolve()
    cfg = Config.load(template, default_engine="rsinfer")
    model_file, tokenizer = qwen9b(cfg)
    if cfg.scenario_matrix is None:
        concurrency = 10 if search_concurrency is None else search_concurrency
        check_points = (20,) if check_concurrencies is None else check_concurrencies
        workload_plan = matrix(concurrency, check_points)
        primary = f"text-generation-c{concurrency}"
        profile_cases = [primary, f"summarization-c{concurrency}"]
    else:
        if search_concurrency is not None or check_concurrencies is not None:
            raise TuneError("scenario_matrix cannot be combined with scenario CLI overrides")
        workload_plan, _ = configured_matrix(cfg.scenario_matrix, cfg.config_dir)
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

    raw = relocate_template(strict_json(template.read_bytes()), cfg)
    raw["benchmark_manifest"] = "scenario_manifest.json"
    if cfg.scenario_matrix is None:
        raw.pop("final_workloads", None)
        raw.update(workloads=workload_plan["search"], double_check_workloads=workload_plan["double_check"],
                   double_check_primary=f"check-text-generation-c{check_points[0]}")
        raw.setdefault("policy", {})["primary"] = primary
        raw.setdefault("profile", {})["workloads"] = profile_cases
    else:
        for key in ("workloads", "final_workloads", "double_check_workloads", "double_check_primary"):
            raw.pop(key, None)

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
            "search_cases": len(workload_plan["search"]),
            "double_check_cases": len(workload_plan["double_check"])}


def _checked_workloads(cfg, manifest):
    root = cfg.benchmark_manifest.parent
    workload_plan = obj(manifest.get("benchmark"), "scenario workload manifest",
                        ("search", "double_check", "holdout"), ("search",))
    corpora = obj(manifest.get("corpora"), "scenario corpora")
    help_text = "rerun prepare-scenarios with the current config and a new --out directory"
    for name, workloads in (("search", cfg.workloads), ("double_check", cfg.double_check_workloads),
                            ("holdout", cfg.final_workloads)):
        entries = workload_plan.get(name, [])
        if not isinstance(entries, list) or len(entries) != len(workloads):
            raise TuneError(f"{name} scenarios differ from the prepared plan in "
                            f"{cfg.benchmark_manifest}; {help_text}")
        for entry, w in zip(entries, workloads):
            obj(entry, "scenario", required=(*FROZEN_KEYS, "prompts_path"))
            frozen = (root / entry["prompts_path"]).resolve()
            if w.prompts != frozen or any(entry[k] != getattr(w, k) for k in FROZEN_KEYS):
                raise TuneError(f"{w.id}: workload differs from the prepared plan in "
                                f"{cfg.benchmark_manifest}; {help_text}")
            record = obj(corpora.get(entry["prompts_path"]), "scenario corpus",
                         required=("sha256", "count"))
            need = w.requests + w.warmup
            if type(record["count"]) is not int:
                raise TuneError(f"{w.id}: invalid prepared prompt count; {help_text}")
            if record["count"] < need:
                raise TuneError(f"{w.id}: prepared prompt corpus has {record['count']} samples; "
                                f"needs {need} ({w.requests} requests + {w.warmup} warmup); {help_text}")
            yield w, frozen, record


def verify_workload_plan(cfg):
    """Check frozen workload metadata before probing the model API or reserving GPUs."""
    manifest = obj(strict_json(cfg.benchmark_manifest.read_bytes()), "scenario manifest")
    for _ in _checked_workloads(cfg, manifest):
        pass


def verify_corpus(cfg, signature, check=None):
    """Bind the prepared protocol to the actual model, tokenizer and frozen prompt files."""
    _, tokenizer = qwen9b(cfg)
    manifest = obj(strict_json(cfg.benchmark_manifest.read_bytes()), "scenario manifest")
    if (manifest.get("format") != FORMAT or manifest.get("source_commit") != cfg.source_commit
            or manifest.get("model_config_sha256") != signature["model_config_sha256"]
            or manifest.get("tokenizer_json_sha256") != digest(tokenizer / "tokenizer.json", check)):
        raise TuneError("scenario manifest does not match the source/model/tokenizer; prepare it again")
    versions = signature["versions"]["packages"]
    if manifest.get("tokenizer_versions") != {k: versions.get(k) for k in ("transformers", "tokenizers")}:
        raise TuneError("serving tokenizer dependencies differ from preparation; prepare again in this environment")
    for workload, frozen, record in _checked_workloads(cfg, manifest):
        if record["sha256"] != signature["files"].get(str(frozen), {}).get("sha256"):
            raise TuneError(f"{workload.id}: prompt corpus differs from the prepared manifest")
    return manifest
