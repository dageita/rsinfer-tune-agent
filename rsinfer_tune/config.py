from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from .common import TuneError, boolean, number, obj, seq, slug, strict_json, string

from .tuning_skills import skill_names

# Direction convention: +1 is higher-is-better, -1 lower-is-better.
METRICS = {
    "output_throughput": 1, "request_throughput": 1,
    "mean_ttft_ms": -1, "p99_ttft_ms": -1, "mean_tpot_ms": -1, "p99_tpot_ms": -1,
    "p99_e2e_latency_ms": -1,
}
MLPERF_METRICS = {
    "mlperf_samples_per_s": 1, "mlperf_tokens_per_s": 1,
    "mlperf_p99_ttft_ms": -1, "mlperf_p99_tpot_ms": -1, "mlperf_p99_e2e_ms": -1,
    "mlperf_mean_ttft_ms": -1, "mlperf_mean_tpot_ms": -1,
}
OBJECTIVES = {**METRICS, **MLPERF_METRICS}
MUTABLE_FLAGS = {
    "--chunked-prefill-size", "--max-prefill-tokens", "--max-running-requests",
    "--schedule-policy", "--schedule-conservativeness", "--cuda-graph-max-bs",
    "--mem-fraction-static", "--attention-backend", "--prefill-attention-backend",
    "--decode-attention-backend", "--disable-radix-cache", "--disable-overlap-schedule",
    "--disable-cuda-graph",
}
OWNED_FLAGS = {
    "--host", "--port", "--model-path", "--model", "--tokenizer-path", "--served-model-name",
    "--api-key", "--admin-api-key", "--device", "--base-gpu-id", "--gpu-id-step",
    "--tp", "--tp-size", "--tensor-parallel-size", "--nnodes", "--node-rank",
    "--dist-init-addr", "--config", "--config-file", "--grpc-mode",
    "--enable-multi-tokenizer", "--load-balance-method", "--dp", "--dp-size",
    "--data-parallel-size", "--pp", "--pp-size", "--pipeline-parallel-size",
    "--skip-server-warmup", "--disaggregation-mode",
}


def _p(base, value):
    p = Path(string(value, "path")).expanduser()
    return (base / p).resolve()


def _argv(value, label, minimum=1):
    args = tuple(string(x, label) for x in seq(value, label, minimum=minimum, maximum=None))
    allowed = {"{python}", "{project}", "{worktree}", "{out}", "{base_url}", "{model}", "{config_dir}"}
    for arg in args:
        # Only interpolate whole argv elements or prefixes of paths; never call a shell.
        for name in re.findall(r"\{[a-z_]+\}", arg):
            if name not in allowed:
                raise TuneError(f"{label}: unknown command placeholder {name}")
    return args


def _regex(value, label):
    value = string(value, label, 300)
    try:
        re.compile(value)
    except re.error as exc:
        raise TuneError(f"{label}: invalid pattern: {exc}") from exc
    return value


def relative(value):
    path = PurePosixPath(string(value, "relative path", 250))
    if (path.is_absolute() or "." == str(path) or ".." in path.parts or ".git" in path.parts
            or str(path) != value or not re.fullmatch(r"[A-Za-z0-9_./-]+", value)):
        raise TuneError(f"invalid checkout-relative path: {value!r}")
    return value


def editable(value, engine="sglang"):
    value = relative(value)
    prefixes = ("engine/kernels/",) if engine == "rsinfer" else (
        "python/sglang/srt/layers/", "python/sglang/jit_kernel/", "sgl-kernel/")
    if not value.startswith(prefixes):
        raise TuneError(f"not an editable kernel source path: {value}")
    if PurePosixPath(value).suffix not in {".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp"}:
        raise TuneError(f"not a supported kernel source extension: {value}")
    return value


RSINFER_KEYS = {
    "sched.overlap", "sched.overlap_lead_s", "sched.max_batch", "sched.token_budget",
    "alloc.radix_cache", "plan.graph_buckets", "plan.graph_memory_bytes",
}


def flag_map(value, label, *, mutable=False, engine="sglang"):
    if engine == "rsinfer":
        for name, value_ in obj(value, label, RSINFER_KEYS).items():
            if name in ("sched.overlap", "alloc.radix_cache"):
                boolean(value_, name)
            elif name == "plan.graph_buckets":
                items = seq(value_, name, maximum=None)
                for item in items:
                    _int(item, name, 1)
                if sorted(set(items)) != items:
                    raise TuneError("graph buckets must be unique and ascending")
            elif name == "sched.overlap_lead_s":
                _lim(value_, name, high=10)
            else:
                _int(value_, name, 1)
        return dict(value)
    for flag, setting in obj(value, label).items():
        if not re.fullmatch(r"--[a-z][a-z0-9-]*", flag) or flag in OWNED_FLAGS:
            raise TuneError(f"{label}: prohibited flag {flag!r}")
        if mutable and flag not in MUTABLE_FLAGS:
            raise TuneError(f"{label}: flag not in tuning allowlist: {flag}")
        # True emits a bare flag, False/null remove it. Use scalar values with = to avoid flag injection.
        if setting is not None and type(setting) is not bool:
            if isinstance(setting, str):
                string(setting, label, 512)
            else:
                number(setting, label, low=-1e12, high=1e12)
    return {k: v for k, v in value.items()}


def validate_rsinfer_sweep(mapping, baseline, max_rows):
    if set(mapping) - set(baseline):
        raise TuneError("RSInfer requires every swept key to have an explicit baseline flag")
    if mapping.get("sched.max_batch", 1) > max_rows or any(
            n > max_rows for n in mapping.get("plan.graph_buckets", [])):
        raise TuneError("RSInfer sched.max_batch/graph buckets exceed rsinfer.max_rows")


def _lim(value, label, *, low=0, high=None):
    return float(number(value, label, low=low, high=high))


def _int(value, label, low, high=None):
    return number(value, label, low=low, high=high, integer=True)


def _metrics(value, label, low=0, high=None, *, metrics=OBJECTIVES):
    return {k: _lim(v, f"{label}.{k}", low=low, high=high)
            for k, v in obj(value, label, metrics).items()}


def _distinct(values, label):
    if len(values) != len(set(values)):
        raise TuneError(f"duplicate {label}")


def gpu_selectors(value, label="gpus"):
    selectors = tuple(str(x) if type(x) is int else x for x in seq(value, label, maximum=None))
    for selector in selectors:
        if not isinstance(selector, str) or not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", selector):
            raise TuneError(f"{label}: expected an nvidia-smi GPU index or full UUID, got {selector!r}")
    _distinct(selectors, "GPU selectors")
    return selectors


@dataclass(frozen=True)
class MLPerf:
    argv: tuple
    scenario: str
    inputs: tuple
    confirmation_argv: tuple
    profile_argv: tuple

    @classmethod
    def parse(cls, raw, base):
        obj(raw, "mlperf", cls.__dataclass_fields__, ("argv", "scenario", "inputs"))
        scenario = raw["scenario"]
        if scenario not in ("Server", "Offline"):
            raise TuneError("MLPerf supports Server and Offline PerformanceOnly")
        argv = _argv(raw["argv"], "mlperf.argv")
        short = _argv(raw.get("confirmation_argv", []), "mlperf.confirmation_argv", minimum=0)
        profile = _argv(raw.get("profile_argv", []), "mlperf.profile_argv", minimum=0)
        for command in (argv, short, profile):
            if command and any(not any(key in x for x in command) for key in ("{base_url}", "{out}")):
                raise TuneError("MLPerf command must use {base_url} and {out}")
        inputs = tuple(_p(base, p) for p in seq(raw["inputs"], "mlperf.inputs", minimum=1, maximum=None))
        _distinct(inputs, "MLPerf input")
        return cls(argv, scenario, inputs, short, profile)


@dataclass(frozen=True)
class Workload:
    id: str
    role: str
    requests: int
    concurrency: int
    rate: object
    seed: int
    input_len: int
    output_len: int
    dataset: Path | None
    warmup: int
    flush_cache: bool
    slo: dict
    mlperf: MLPerf | None = None
    prompts: Path | None = None
    exact_input_len: bool = False

    @classmethod
    def parse(cls, raw, base, engine="sglang"):
        obj(raw, "workload", ("id", "role", "requests", "concurrency", "rate", "seed",
                             "input_len", "output_len", "sharegpt_path", "warmup", "flush_cache",
                             "slo", "mlperf", "prompts_path", "exact_input_len"), ("id",))
        mlperf = MLPerf.parse(raw["mlperf"], base) if "mlperf" in raw else None
        if engine == "rsinfer" and ("sharegpt_path" in raw or raw.get("flush_cache", False)):
            raise TuneError("RSInfer uses prompts_path (JSON strings) and independent cold legs, not SGLang cache flush")
        if "prompts_path" in raw and (engine != "rsinfer" or mlperf):
            raise TuneError("prompts_path is for RSInfer serving, not for LoadGen or SGLang")
        exact = boolean(raw.get("exact_input_len", False), "exact_input_len")
        if exact and (engine != "rsinfer" or mlperf or "prompts_path" not in raw or "input_len" not in raw):
            raise TuneError("exact_input_len requires RSInfer serving, prompts_path and an input_len in tokens")
        if mlperf is None:
            obj(raw, "serving workload", required=("requests", "concurrency", "output_len"))
        requests = _int(raw.get("requests", 64), "requests", 2)
        rate = raw.get("rate", "inf")
        role = raw.get("role", "mixed")
        if role not in ("mixed", "prefill", "decode"):
            raise TuneError("workload role must be mixed/prefill/decode")
        return cls(slug(raw["id"]), role, requests,
                   _int(raw.get("concurrency", min(8, requests)), "concurrency", 1, requests),
                   rate if rate == "inf" else _lim(rate, "request rate", low=0.001),
                   _int(raw.get("seed", 42), "seed", 0, 2**32 - 1),
                   _int(raw.get("input_len", 1024), "input_len", 1),
                   _int(raw.get("output_len", 128), "output_len", 2),
                   _p(base, raw["sharegpt_path"]) if "sharegpt_path" in raw else None,
                   _int(raw.get("warmup", 8), "warmup", 1),
                   boolean(raw.get("flush_cache", engine == "sglang"), "flush_cache"),
                   _metrics(raw.get("slo", {}), "slo", low=1e-6,
                            metrics=MLPERF_METRICS if mlperf else METRICS), mlperf,
                   _p(base, raw["prompts_path"]) if "prompts_path" in raw else None, exact)


@dataclass(frozen=True)
class Policy:
    primary: str
    objective: str
    min_gain_pct: float
    max_regression_pct: dict
    must_improve_pct: dict
    final_must_improve_pct: dict
    max_noise_pct: float
    blocks: int
    final_blocks: int
    max_trials: int
    config_trials: int
    patience: int
    aba_requests: int
    adaptive_config: bool
    optimization_goal: str = ""

    @classmethod
    def parse(cls, raw, ids):
        obj(raw, "policy", cls.__dataclass_fields__, ())
        primary, metric = raw.get("primary", ids[0]), raw.get("objective", "output_throughput")
        if primary not in ids or metric not in tuple(OBJECTIVES):
            raise TuneError("policy primary or objective does not exist")
        trials = _int(raw.get("max_trials", 8), "max_trials", 1)
        defaults = {k: 2.0 if sign == 1 else 3.0 for k, sign in OBJECTIVES.items()}
        return cls(primary, metric, _lim(raw.get("min_gain_pct", 1), "min_gain_pct", low=0.001),
                   {**defaults, **_metrics(raw.get("max_regression_pct", {}),
                                          "max_regression_pct", high=None)},
                   _metrics(raw.get("must_improve_pct", {}), "must_improve_pct", high=None),
                   _metrics(raw.get("final_must_improve_pct", {}), "final_must_improve_pct", high=None),
                   _lim(raw.get("max_noise_pct", 5), "max_noise_pct", low=0.001),
                   _int(raw.get("blocks", 1), "blocks", 1),
                   _int(raw.get("final_blocks", 2), "final_blocks", 1),
                   trials, _int(raw.get("config_trials", min(4, trials)), "config_trials", 0),
                   _int(raw.get("patience", trials), "patience", 1),
                   _int(raw.get("aba_requests", 96), "aba_requests", 2),
                   boolean(raw.get("adaptive_config", False), "policy.adaptive_config"),
                   string(raw["optimization_goal"], "policy.optimization_goal", 1400)
                   if "optimization_goal" in raw else "")


@dataclass(frozen=True)
class Profile:
    enabled: bool
    workloads: tuple
    requests: int
    warm_requests: int
    top: int
    min_headroom_pct: float
    min_share_pct: float
    min_calls: int
    diagnose_rejections: bool
    reprofile_each_round: bool
    retention_days: int = 0
    objective_routing: bool = False

    @classmethod
    def parse(cls, raw, ids, primary):
        obj(raw, "profile", cls.__dataclass_fields__, ())
        cases = seq(raw.get("workloads", [primary]), "profile.workloads", minimum=1, maximum=None)
        if any(x not in ids for x in cases):
            raise TuneError("unknown profile workload")
        _distinct(cases, "profile workloads")
        return cls(boolean(raw.get("enabled", True), "profile.enabled"), tuple(cases),
                   _int(raw.get("requests", 64), "profile.requests", 2),
                   _int(raw.get("warm_requests", 16), "profile.warm_requests", 2),
                   _int(raw.get("top", 20), "profile.top", 5),
                   _lim(raw.get("min_headroom_pct", 0.5), "profile.min_headroom_pct"),
                   _lim(raw.get("min_share_pct", 2), "profile.min_share_pct"),
                   _int(raw.get("min_calls", 8), "profile.min_calls", 1),
                   boolean(raw.get("diagnose_rejections", True), "profile.diagnose_rejections"),
                   boolean(raw.get("reprofile_each_round", True), "profile.reprofile_each_round"),
                   _int(raw.get("retention_days", 0), "profile.retention_days", 0),
                   boolean(raw.get("objective_routing", False), "profile.objective_routing"))


@dataclass(frozen=True)
class GPUWatch:
    poll_s: float
    clean_polls: int
    query_timeout_s: float
    wait_timeout_s: float
    max_retries: int
    unattributed_memory_mib: int = 512

    @classmethod
    def parse(cls, raw):
        obj(raw, "gpu_watch", cls.__dataclass_fields__)
        return cls(_lim(raw.get("poll_s", 1), "poll_s", low=0.05),
                   _int(raw.get("clean_polls", 3), "clean_polls", 1),
                   _lim(raw.get("query_timeout_s", 5), "query_timeout_s", low=0.1),
                   _lim(raw.get("wait_timeout_s", 0), "wait_timeout_s"),
                   _int(raw.get("max_retries", 0), "max_retries", 0),
                   _int(raw.get("unattributed_memory_mib", 512), "unattributed_memory_mib", 0))


@dataclass(frozen=True)
class KnowledgeSettings:
    directory: Path
    refresh_on_run: bool
    learn: bool

    @classmethod
    def parse(cls, raw, base, out):
        obj(raw, "knowledge", cls.__dataclass_fields__)
        return cls(_p(base, raw["directory"]) if "directory" in raw else out / "knowledge",
                   boolean(raw.get("refresh_on_run", False), "knowledge.refresh_on_run"),
                   boolean(raw.get("learn", True), "knowledge.learn"))


@dataclass(frozen=True)
class LLM:
    provider: str = "off"
    base_url: str = ""
    model: str = ""
    key_env: str = ""
    max_calls: int = 6
    max_output_tokens: int = 6000
    timeout_s: int = 120
    allow_patches: bool = False
    token_field: str = "max_tokens"
    required: bool = False
    allow_insecure_http: bool = False
    skills: tuple = ()
    phase_guidance: bool = False
    anthropic_auth: str = "api_key"
    edit_scope: str = "task"

    @classmethod
    def parse(cls, raw):
        obj(raw, "llm", cls.__dataclass_fields__, ())
        skills = tuple(string(name, "llm.skills entry", 80) for name in
                       seq(raw.get("skills", []), "llm.skills", maximum=len(skill_names())))
        _distinct(skills, "llm skill")
        if set(skills) - skill_names():
            raise TuneError("unknown llm.skills entry: " + ", ".join(sorted(set(skills) - skill_names())))
        provider = raw.get("provider", "off")
        allow = boolean(raw.get("allow_patches", False), "llm.allow_patches")
        required = boolean(raw.get("required", False), "llm.required")
        allow_http = boolean(raw.get("allow_insecure_http", False), "llm.allow_insecure_http")
        phase_guidance = boolean(raw.get("phase_guidance", False), "llm.phase_guidance")
        edit_scope = raw.get("edit_scope", "task")
        if edit_scope not in ("task", "repository"):
            raise TuneError("llm.edit_scope must be task or repository")
        if edit_scope == "repository" and not allow:
            raise TuneError("llm.edit_scope=repository requires llm.allow_patches=true")
        if provider == "off":
            if allow or required or phase_guidance:
                raise TuneError("llm.allow_patches, llm.required and llm.phase_guidance need an API provider")
            return cls(skills=skills)
        if provider not in ("openai_compatible", "anthropic"):
            raise TuneError("invalid llm.provider")
        base = string(raw.get("base_url"), "llm.base_url").rstrip("/")
        try:
            url = urlsplit(base)
            host, port = url.hostname, url.port
        except ValueError as exc:
            raise TuneError("invalid llm.base_url") from exc
        if (url.scheme not in ("http", "https") or not host or port == 0
                or url.username is not None
                or any(c in "\\?#\x7f" or c < "\x20" or c.isspace() for c in base)):
            raise TuneError("llm.base_url must be a valid HTTP(S) URL without embedded credentials, query, or fragment")
        if url.scheme == "http" and host not in ("localhost", "127.0.0.1", "::1") and not allow_http:
            raise TuneError("llm.base_url uses non-loopback HTTP; use HTTPS or set "
                            "llm.allow_insecure_http=true on a trusted network (plaintext)")
        key = raw.get("key_env", "ANTHROPIC_API_KEY" if provider == "anthropic" else "TUNE_LLM_API_KEY")
        if not isinstance(key, str) or (key and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key)):
            raise TuneError("llm.key_env must be an environment variable name or empty")
        if not key and provider == "anthropic":
            raise TuneError("Anthropic provider requires key_env")
        field = raw.get("token_field", "max_tokens")
        if field not in ("max_tokens", "max_completion_tokens"):
            raise TuneError("invalid llm.token_field")
        auth = raw.get("anthropic_auth", "api_key")
        if auth not in ("api_key", "bearer") or (provider != "anthropic" and auth != "api_key"):
            raise TuneError("llm.anthropic_auth must be api_key or bearer for Anthropic Messages")
        return cls(provider, base, string(raw.get("model"), "llm.model", 200), key,
                   _int(raw.get("max_calls", 6), "llm.max_calls", 1),
                   _int(raw.get("max_output_tokens", 6000), "llm.max_output_tokens", 128),
                   _int(raw.get("timeout_s", 120), "llm.timeout_s", 1), allow, field, required, allow_http, skills, phase_guidance, auth, edit_scope)


@dataclass(frozen=True)
class Task:
    id: str
    kernel_regex: str
    files: tuple
    evaluator: tuple
    shapes: dict
    required_flags: dict
    expected_speedup: float
    min_gain_pct: float
    max_shape_regression_pct: float
    ncu_command: tuple
    ncu_kernel_regex: str
    manual_actions: tuple
    shape_spec: Path | None
    unit: str | None = None
    focus: str = ""
    gpu_marker_required: bool = False
    priority: int = 0

    @classmethod
    def parse(cls, raw, base, engine="sglang", edit_scope="task"):
        obj(raw, "kernel task", (*cls.__dataclass_fields__, "max_attempts"),  # ignored legacy key
            ("id", "kernel_regex", "files", "evaluator", "shapes"))
        repository = edit_scope == "repository"
        files = tuple(relative(x) if repository else editable(x, engine)
                      for x in seq(raw["files"], "files", minimum=1, maximum=None))
        unit = raw.get("unit")
        if engine == "rsinfer":
            if repository:
                if unit is not None and (not isinstance(unit, str) or not re.fullmatch(r"[a-zA-Z0-9_.]+", unit)):
                    raise TuneError("invalid RSInfer Unit id")
            elif not isinstance(unit, str) or not re.fullmatch(r"kernels\.[a-zA-Z0-9_.]+", unit):
                raise TuneError("RSInfer kernel task requires its declared kernels.* Unit id")
        elif unit is not None:
            raise TuneError("unit is an RSInfer kernel task field")
        _distinct(files, "editable files")
        regex = _regex(raw["kernel_regex"], "kernel_regex")
        shapes = {slug(k, "shape id"): _lim(v, "shape weight", low=1e-6)
                  for k, v in obj(raw["shapes"], "shapes").items()}
        if not shapes:
            raise TuneError("kernel task needs at least one weighted shape")
        return cls(slug(raw["id"]), regex, files, _argv(raw["evaluator"], "evaluator"), shapes,
                   flag_map(raw.get("required_flags", {}), "required_flags", engine=engine),
                   _lim(raw.get("expected_speedup", 1.3), "expected_speedup", low=1.01),
                   _lim(raw.get("min_gain_pct", 3), "kernel min_gain_pct", low=0.001),
                   _lim(raw.get("max_shape_regression_pct", 3), "max_shape_regression_pct"),
                   _argv(raw.get("ncu_command", []), "ncu_command", minimum=0),
                   _regex(raw.get("ncu_kernel_regex", regex), "ncu_kernel_regex"),
                   tuple(_p(base, x) for x in seq(raw.get("manual_actions", []), "manual_actions",
                                                   maximum=None)),
                   _p(base, raw["shape_spec"]) if "shape_spec" in raw else None, unit,
                   string(raw["focus"], "kernel task focus", 1000) if "focus" in raw else "",
                   boolean(raw.get("gpu_marker_required", False), "kernel task gpu_marker_required"),
                   _int(raw.get("priority", 0), "task priority", 0))


@dataclass(frozen=True)
class RSInferSettings:
    served_model_name: str
    dtype: str
    cuda_graph: str
    max_rows: int
    max_context: int
    mem_fraction: float
    live_probe: bool
    tokenizer_path: Path | None

    @classmethod
    def parse(cls, raw, base):
        obj(raw, "rsinfer", cls.__dataclass_fields__)
        dtype, graph = raw.get("dtype", "bf16"), raw.get("cuda_graph", "auto")
        if dtype not in ("bf16", "f32") or graph not in ("off", "auto", "required"):
            raise TuneError("RSInfer dtype must be bf16/f32 and cuda_graph off/auto/required")
        return cls(string(raw.get("served_model_name", "tune-rsinfer"), "model name", 120), dtype, graph,
                   _int(raw.get("max_rows", 32), "rsinfer.max_rows", 1),
                   _int(raw.get("max_context", 4096), "rsinfer.max_context", 8),
                   _lim(raw.get("mem_fraction", 0.80), "rsinfer.mem_fraction", low=0.05, high=0.99),
                   boolean(raw.get("live_probe", True), "rsinfer.live_probe"),
                   _p(base, raw["tokenizer_path"]) if "tokenizer_path" in raw else None)


@dataclass(frozen=True)
class Config:
    source_repo: Path
    source_commit: str
    python: Path
    model_path: Path
    gpu_product: str
    gpus: tuple
    port: int
    bench_module: str
    flags: dict
    sweeps: dict
    workloads: tuple
    parity_prompts: tuple
    parity_tokens: int
    policy: Policy
    profile: Profile
    llm: LLM
    tasks: tuple
    output_dir: Path
    lock_dir: Path
    build: tuple
    built_pythonpaths: tuple
    timeouts: dict
    require_idle: bool
    gpu_count: int
    gpu_watch: GPUWatch
    knowledge: KnowledgeSettings
    config_dir: Path
    engine: str
    rsinfer: RSInferSettings | None
    final_workloads: tuple = ()
    benchmark_manifest: Path | None = None
    scenario_matrix: dict | None = None
    double_check_workloads: tuple = ()
    double_check_primary: str | None = None
    port_search_span: int = 20

    @classmethod
    def load(cls, path: Path, *, base_dir=None, pinned_commit=None, project=None, default_engine=None):
        path = path.resolve()
        return cls.parse(strict_json(path.read_text(encoding="utf-8")),
                         base_dir=path.parent if base_dir is None else base_dir,
                         pinned_commit=pinned_commit, project=project, default_engine=default_engine)

    @classmethod
    def parse(cls, raw, *, base_dir, pinned_commit=None, project=None, default_engine=None):
        obj(raw, "config", cls.__dataclass_fields__.keys() - {"config_dir"},
            ("python", "model_path", "gpu_product", "parity_prompts"))
        base = Path(base_dir)
        engine = raw.get("engine", default_engine or "sglang")
        if engine not in ("rsinfer", "sglang"):
            raise TuneError("engine must be rsinfer or sglang")
        settings = RSInferSettings.parse(raw.get("rsinfer", {}), base) if engine == "rsinfer" else None
        if engine == "sglang" and "rsinfer" in raw:
            raise TuneError("RSInfer settings require engine=rsinfer")
        if "scenario_matrix" in raw:
            if not settings:
                raise TuneError("scenario_matrix requires engine=rsinfer")
            from .scenarios import configured_matrix

            plan, primaries = configured_matrix(raw["scenario_matrix"], base)
            policy = obj(raw.get("policy", {}), "policy")
            primary = policy.get("primary", primaries["search"])
            check_primary = next((checked["id"] for search, checked in zip(plan["search"], plan["double_check"])
                                  if search["id"] == primary), None)
            if check_primary is None:
                raise TuneError("policy.primary must name a search workload in scenario_matrix")
            profile = obj(raw.get("profile", {}), "profile")
            profile_default = [row["id"] for row in plan["search"]
                               if row["concurrency"] == plan["search"][0]["concurrency"]]
            raw = {**raw, "workloads": plan["search"], "final_workloads": [],
                   "double_check_workloads": plan["double_check"], "double_check_primary": check_primary,
                   "policy": {**policy, "primary": primary}, "profile": {"workloads": profile_default, **profile}}
        else:
            obj(raw, "config", required=("workloads",))
        from .vendor import PATH as RSINFER_PATH, pinned, project_root

        project = project or project_root(base)
        vendor = project / RSINFER_PATH
        commit = raw.get("source_commit", "pinned" if settings else None)
        source = _p(base, raw["source_repo"]) if "source_repo" in raw else vendor
        if engine == "sglang" and "source_repo" not in raw:
            raise TuneError("SGLang requires source_repo")
        if engine == "rsinfer" and commit == "pinned":
            if source != vendor:
                raise TuneError("source_commit=pinned uses the project's RSInfer submodule; custom source_repo needs full SHA")
            commit = pinned_commit or pinned(project)
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            raise TuneError("source_commit must be a full, lowercase Git commit hash")
        product = raw["gpu_product"]
        if product not in ("L20", "H20"):
            raise TuneError("gpu_product must be L20 or H20")
        gpus = gpu_selectors(raw.get("gpus", []))
        gpu_count = _int(raw.get("gpu_count", len(gpus)), "gpu_count", 1)
        if gpus and len(gpus) != gpu_count:
            raise TuneError("gpu_count must equal the number of explicit gpus")
        module = raw.get("bench_module", "sglang.bench_serving")
        if module not in ("sglang.bench_serving", "sglang.benchmark.serving"):
            raise TuneError("unsupported SGLang bench module")
        if settings and "bench_module" in raw:
            raise TuneError("RSInfer has a dedicated HTTP bench client; remove bench_module")
        workloads = tuple(Workload.parse(x, base, engine) for x in
                          seq(raw["workloads"], "workloads", minimum=1,
                              maximum=None))
        final_workloads = tuple(Workload.parse(x, base, engine) for x in
                                seq(raw.get("final_workloads", []), "final_workloads", maximum=None))
        double_check = tuple(Workload.parse(x, base, engine) for x in
                             seq(raw.get("double_check_workloads", []), "double_check_workloads", maximum=None))
        check_primary = raw.get("double_check_primary")
        if double_check or check_primary is not None:
            if not settings or any(w.mlperf for w in double_check) or check_primary not in {w.id for w in double_check}:
                raise TuneError("double_check_primary must name an RSInfer serving double-check workload")
        manifest = _p(base, raw["benchmark_manifest"]) if "benchmark_manifest" in raw else None
        if manifest and not settings:
            raise TuneError("benchmark_manifest is for a prepared RSInfer scenario suite")
        parity_tokens = _int(raw.get("parity_tokens", 16), "parity_tokens", 2)
        if settings and (parity_tokens >= settings.max_context or any(
                not w.mlperf and (w.output_len >= settings.max_context or
                                  (w.exact_input_len and w.input_len + w.output_len > settings.max_context))
                for w in (*workloads, *double_check, *final_workloads))):
            raise TuneError("RSInfer max_context must leave room for prompt tokens")
        ids = [w.id for w in workloads]
        _distinct(ids + [w.id for w in (*double_check, *final_workloads)], "workload id")
        p_raw = obj(raw.get("policy", {}), "policy")
        primary = next((w for w in workloads if w.id == p_raw.get("primary", ids[0])), None)
        if primary is None:
            raise TuneError("unknown primary workload")
        policy = Policy.parse({"objective": "mlperf_samples_per_s" if primary.mlperf else "output_throughput",
                               **p_raw}, ids)
        available = MLPERF_METRICS if primary.mlperf else METRICS
        if any(k not in available for k in (policy.objective, *policy.must_improve_pct, *policy.final_must_improve_pct)):
            raise TuneError("primary metric does not belong to its benchmark backend")
        offline_unsupported = set(MLPERF_METRICS) - {"mlperf_samples_per_s", "mlperf_tokens_per_s"}
        if primary.mlperf and primary.mlperf.scenario == "Offline" and offline_unsupported.intersection(
                (policy.objective, *policy.must_improve_pct, *policy.final_must_improve_pct)):
            raise TuneError("MLPerf Offline has no configured latency gate; use Server for TTFT/TPOT")
        if any(w.mlperf and w.mlperf.scenario == "Offline" and offline_unsupported.intersection(w.slo)
               for w in (*workloads, *double_check, *final_workloads)):
            raise TuneError("MLPerf Offline cannot use latency SLOs")
        flags = flag_map(raw.get("flags", {}), "flags", engine=engine)
        sweeps = {slug(k, "sweep id"): flag_map(v, f"sweep {k}", mutable=True, engine=engine)
                  for k, v in obj(raw.get("sweeps", {}), "sweeps").items()}
        if any(not v for v in sweeps.values()):
            raise TuneError("sweeps require 1+ flags per entry")
        if settings:
            for mapping in (flags, *sweeps.values()):
                validate_rsinfer_sweep(mapping, flags, settings.max_rows)
        llm = LLM.parse(raw.get("llm", {}))
        if llm.edit_scope == "repository" and engine != "rsinfer":
            raise TuneError("llm.edit_scope=repository is supported for RSInfer")
        tasks = tuple(Task.parse(x, base, engine, llm.edit_scope) for x in seq(raw.get("tasks", []), "tasks", maximum=None))
        _distinct([t.id for t in tasks], "kernel task id")
        build = _argv(raw.get("build", []), "build", minimum=0)
        built_paths = tuple(relative(x) for x in
                            seq(raw.get("built_pythonpaths", []), "built_pythonpaths", maximum=None))
        if any(p.startswith("sgl-kernel/") for t in tasks for p in t.files) and not (build and built_paths):
            raise TuneError("sgl-kernel sources require build and built_pythonpaths (no installed-wheel fallback)")
        if settings and (build or built_paths):
            raise TuneError("RSInfer builds native Units with its declared build hooks, not build/built_pythonpaths")
        defaults = {"startup": 900, "shutdown": 120, "bench": 2400, "http": 60, "profile": 300,
                    "build": 1800, "kernel": 600, "ncu": 300, "doctor": 180, "mutation": 600}
        times = {**defaults, **obj(raw.get("timeouts", {}), "timeouts", defaults)}
        # Preserve the venv path (resolving its python symlink can silently bypass the venv).
        python = (base / Path(string(raw["python"], "python")).expanduser()).absolute()
        out = _p(base, raw.get("output_dir", "../runs"))
        idle = boolean(raw.get("require_idle", True), "require_idle")
        if not idle:
            raise TuneError("require_idle=false is no longer supported: measurements must be isolated")
        return cls(source, commit, python, _p(base, raw["model_path"]),
                   product, gpus, _int(raw.get("port", 30000), "port", 1024, 65535),
                   module, flags, sweeps, workloads,
                   tuple(string(p, "parity prompt", 2000) for p in
                         seq(raw["parity_prompts"], "parity_prompts", minimum=1, maximum=None)),
                   parity_tokens, policy,
                   Profile.parse(raw.get("profile", {}), ids, policy.primary),
                   llm, tasks, out,
                   _p(base, raw.get("lock_dir", "/tmp/sglang-tune-locks")),
                   build, built_paths, {k: _int(v, f"timeout {k}", 1)
                                        for k, v in times.items()},
                   idle, gpu_count, GPUWatch.parse(raw.get("gpu_watch", {})),
                   KnowledgeSettings.parse(raw.get("knowledge", {}), base, out), base, engine, settings,
                   final_workloads, manifest,
                   obj(raw["scenario_matrix"], "scenario_matrix")
                   if "scenario_matrix" in raw else None, double_check, check_primary,
                   _int(raw.get("port_search_span", 20), "port_search_span", 0, 65535))

    def workload(self, name):
        return next(w for w in (*self.workloads, *self.double_check_workloads) if w.id == name)


def all_cases(cfg):
    """All inputs to freeze during preflight, regardless of validation phase."""
    return (*cfg.workloads, *getattr(cfg, "double_check_workloads", ()), *getattr(cfg, "final_workloads", ()))


def double_check_only_final(cfg):
    return bool(getattr(cfg, "double_check_workloads", ()) and not getattr(cfg, "final_workloads", ()))


def cases(cfg, *, final=False, short=False):
    """Select serving workloads for AB, candidate ABA, or final acceptance."""
    double_check = getattr(cfg, "double_check_workloads", ())
    if final:
        return double_check if double_check_only_final(cfg) else all_cases(cfg)
    return double_check if short and double_check else cfg.workloads


def case_primary(cfg, *, final=False, short=False):
    if short or (final and double_check_only_final(cfg)):
        return getattr(cfg, "double_check_primary", None) or cfg.policy.primary
    return cfg.policy.primary
