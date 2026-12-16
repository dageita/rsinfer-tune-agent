# rsinfer_tune v0.5.0 · NVIDIA L20 / H20

把原 SGLang 调优控制器改造成 **以 RSInfer 作为实际 serving 引擎** 的调优仓库。它使用 RSInfer 的 Unit、控制面与 runtime Identity 做热变更校验，仍用独立、干净的 serving 实例决定是否晋升候选。RSInfer 上游在 **`third_party/RSInfer` Git submodule**，不在该目录直接生成调优补丁。

```text
按型号/卡数选卡 + GPU 持续监控 → 固定源 SHA / 配置 / 工作负载
  → 冷起基线 + warm Nsight Systems → Top-N / Unit 权重 / Amdahl 方向
  → 系统参数试验 → 候选 Unit 的多 shape 正确性、GPU 计时和 dispatch
  → RSInfer 私有实例：check → dry-run → apply → parity → reverse apply
  → clean A/B → independent A–B → candidate_pool
       └─ 无收益：A/B 诊断 trace → 反馈下一轮 → 每轮重采 incumbent hotspots
  → 完整负载复验原始基线 → 交付补丁与配置，或返回原版
```

[按实测反馈调优与 AKA 接入](docs/adaptive-search-aka.md) · [架构分析和上游契约](docs/rsinfer-integration.md) · [控制面设计](docs/control-plane-v2.md) · [旧 SGLang 兼容使用说明](docs/legacy-sglang.md)

## Qwen3.5-9B / 单卡 L20 场景实验

用 [专项配置](configs/rsinfer-qwen35-9b-l20.example.json) 和
[实验手册](docs/qwen35-9b-l20-experiment.md) 将 `test-inference-scenario.sh` 的六场景迁移到
RSInfer 原生 serving。先用 `prepare-scenarios` 冻结 ShareGPT 精确 token 长度负载；
search 粗筛和 double-check 验证使用同一组场景和并发，各自使用独立的 ShareGPT 样本。可用 `model-check` 提前验证外部模型 API，
不需要 Claude Code 或 GPU。真实 CUDA 性能须在目标 L20 实测。

## 1. 上手：准备上游、模型和环境

解压交付包（保留 `.git`）或克隆 `rsinfer_tune` 仓库后，从其根目录：

```bash
git submodule update --init -- third_party/RSInfer
python3 -m rsinfer_tune upstream status
```

默认 pin 为 `f4227d713cebedd4a58822e07836e9708210d9ca`。只需要初始化直接子模块；RSInfer 自带的 AKA 子模块对本控制器是可选的。使用已兼容、可在单张目标 GPU 上加载的 **RSInfer qwen38 recipe** 模型快照（配置识别 Qwen3.5 家族布局），提供真实 `*.safetensors` 与本地 fast tokenizer，不接受 dummy fallback。若 tokenizer 单独存放，配置 `rsinfer.tokenizer_path`。固定的 DS1017 / SM100 专有路径不作为 L20/H20 默认目标。

- **控制器**只需 Python ≥3.9、Git。**RSInfer 服务环境**需要 Python ≥3.12，使用上游该 commit 的 `uv.lock`、CUDA/NVIDIA 依赖、FlashInfer 构建工具等。目标服务器上可参考：
  ```bash
  cd "$PWD/third_party/RSInfer"
  uv sync --locked --python 3.12 --extra gpu --extra frontend
  ```
  把这个环境的绝对 `bin/python` 写到配置 `python`。准备与该 CUDA/PyTorch 组合相容的驱动、工具链、ninja、`nvidia-smi` 和支持交互会话的 `nsys`；手动检查 L20/H20 backend fallback 与显存。仅接入 MLPerf 时，再将固定版本 LoadGen 装入同一 Python 环境。控制器不会自动下载模型、更新 pin 或安装 GPU 依赖。
- **部署范围**：一台 Linux 机器，同型号单卡或每卡一个 data-parallel worker；不是 SGLang TP，也不自动切分权重。禁止跨节点、MIG、MPS 和接管线上实例。控制面和 HTTP 都绑定回环地址；同机其他用户仍可能连接，须在私有实验节点/容器运行。
- `gpu_product` 和 `gpu_count` 负责选择；可在配置中写 `gpus`，也可给 `doctor` / `run` 传 `--gpu 2`（`nvidia-smi` index）或 `--gpu GPU-…`（完整 UUID，推荐）。多卡可用 `--gpus 2,5`，数量须等于 `gpu_count`。命令行只覆盖 `gpus`，不改源配置或调度器的可见设备范围；指定卡忙时等待，不会换卡。实际 UUID 记录在运行目录的 `gpus.json`，`resume` 沿用原卡。RSInfer NodeAgent 会按拓扑重写可见设备，因此 `doctor` 还会用 CUDA driver 在**不创建计算上下文**的情况下核验 PCI ordinal→UUID；映射不一致不启动。

### 启动和恢复

```bash
cp configs/rsinfer-l20.example.json configs/rsinfer-l20.local.json
# 修改 python、model_path、gpu_count、workloads 和必要的上下文/显存参数
python3 -m rsinfer_tune doctor configs/rsinfer-l20.local.json
# 可选：用目标 GPU 真实起停一次、检查 HTTP Identity 和完整返回；不产出晋升数据。
python3 -m rsinfer_tune doctor configs/rsinfer-l20.local.json --smoke
python3 -m rsinfer_tune run configs/rsinfer-l20.local.json
```

另有 `configs/rsinfer-h20.example.json` 和 `configs/rsinfer-mlperf-h20.example.json`。后者示范 Serving + LoadGen Server 放在同一矩阵，吞吐和延迟门禁分别起作用。模型目录、seed、数据、依赖、UUID 等在 run 级冻结；默认 `doctor` 只验证配置、source/unit 和拓扑。`--smoke` 在私有实例上额外跑贪心探针和两条短 streaming 请求。每条腿结束后先停掉该私有实例；`timeouts.shutdown` 默认 120 秒（RSInfer GPU worker 的退出可能较慢）。不能确认清理时暂停，而不是继续采纳下一腿。

```bash
python3 -m rsinfer_tune status /path/to/run-dir --watch
python3 -m rsinfer_tune stop /path/to/run-dir
python3 -m rsinfer_tune resume /path/to/run-dir
```

`status.json`、`gpu_status.json` 和 `events.jsonl` 记录阶段、bench 腿、GPU 等待和已复用的测量。外部进程占卡时，agent 停止本轮服务，作废正在测的单项，等待连续干净的 GPU 采样后重测该项。Serving 基线、AB 和 double-check 以及最终验收以每条腿上的单个 workload 为断点，kernel ABBA 以每条腿为断点。已验证单项的结果保存在各腿的 `.checkpoints/` 中。服务进程意外退出时最多自动重试两次，超过后暂停。Ctrl-C、SIGTERM 或 `stop` 后，可用上面的 `resume` 命令继续原运行目录并沿用原 GPU 和源码 pin。

## 2. 测量与晋升

- **Serving**：客户端直接使用 RSInfer `/v1/completions`。接受带预期 identity header/终态、真实 token usage、固定生成长度的完整 SSE；没有结束包、出现跨 identity 响应或请求数减少就拒绝。可用固定 seed 合成文本（`input_len` 是目标词数，不是输入 token 数）或 `prompts_path` 的 JSON 字符串数组。对比还核对有序 prompt 与每条请求 token 数的指纹，避免仅靠总数判定等价。记录吞吐、mean/P99 TTFT、mean/P99 TPOT 与 P99 E2E。TTFT/TPOT 从 streaming 事件观察，非内部 kernel 指标。
- **粗筛 A 侧复用**：RSInfer 在同一 run 内，按工作负载复用相同提交和生效 flags 的干净测量。先前的基线、粗筛 A 侧和已晋升版本的粗筛 B 侧都能提供数据。缺失的工作负载按原流程补测。复用时日志发出 `measurement-reused`，检查点保存原测量收据路径。新候选 B、double-check、最终验收和 MLPerf 使用各自的验证流程。
- **MLPerf**：RSInfer 版内置 LoadGen SUT 适配或可信外部 harness；`Server` / `Offline` 的 `PerformanceOnly` CPU 客户端。正式测量只读同设置、无错误的 VALID 原生 summary/detail；profile 抓取可以保存 INVALID 噪声/耗时证据，但不计收益。MLPerf Server 可重点看 TTFT/TPOT，Offline 可看 samples/tokens/s。用自己的 prompts、到达率、长短复试与 SLO；示例不是官方提交、准确率或合规认证。
- **Search AB / double-check AB**：粗筛通过后用独立负载做 double-check，每块各测一次 A 和 B，同时通过 SLO、负载等价、parity 和波动守门。最终按 `final_blocks` 用完整负载与原始 baseline 复测，不达标就回原版。不要用太少请求推断 P99。RSInfer parity 比较 greedy **text、usage 和结束原因**，不宣称 token-id 同一（现有 HTTP API 不返回 token ids）；算子数值合同独立执行。
- **热变更与冷基准**：开启 `rsinfer.live_probe` 时，用私有引擎静态检查并预览 action ladder；只有不涉及进程/框架重启、控制面替换、拓扑或显式状态操作的计划进入 live apply。要求新 identity 收据、live parity、反向 apply 恢复原 identity 与 parity。不能安全热改时留下 `cold-only` 原因，仍可在干净实例继续验证。热变更数据永不晋升，冷测前后检查 identity 与进程 roster。

## 3. 算子探索和诊断

启动后以 **Nsight Systems interactive `launch → start → stop`** 包住已预热 RSInfer 的负载窗口；不用 SGLang 专用 `/start_profile`。从 SQLite 按卡和负载产生 Top-N、kernel/Unit 权重和 Amdahl headroom。没有可信的全 rank capture、符号–Unit 映射和 shape 合约，就不自动路由该算子。失败的可运行候选追加成对 CUDA/NVTX/OSRT 诊断，报告空隙及同进程 launch/host wait 线索；不是已经证明的端到端请求依赖 DAG。每次重采 incumbent，默认由阈值和预算决定是否继续。从 NCU 提取的 counters 只用于建议，不拿 replay timing 当性能。

每个 RSInfer task 指定 `unit`、`kernel_regex`、`files`、`shapes` 和可信 evaluator。只修改声明的 `engine/kernels/**` tracked 文件；Worker Logic Unit 归属由该 pin 的 `unit.toml` 验证。不能改 framework、frontend、harness、model 权重或验收阈值。附带实际 `kernels.triton` 的 **attn.kv_indices@1** 方向，含 ragged/stride/边界 oracle、微基准、NCU、256 tile 假设与实际符号命中。它是可评估候选而非已知提速，可能不命中或被否决。

可继续配置 `llm.provider=openai_compatible` / `anthropic`，直连模型 API，不调用 Claude Code。排序和受限修改只在可用证据之上工作；`--allow-model-code` 和配置 `allow_patches: true` 同时开启才执行生成补丁。默认拒绝 root 执行模型补丁；必须以 root 在隔离、可丢弃的 GPU 容器内运行时，`run` 和 `resume` 要另外传 `--allow-root-model-code`。这只是授权，不检查容器是否安全，也不是沙箱。优先使用非 root，隔离文件、凭据和网络，不使用特权容器或挂载宿主机 Docker socket。已有 AKA 输出可在人工审查后转换为 `manual_actions` 并走相同正确性、dispatch、Identity 和 AB 门禁；不默认调用远程研究代理。

模型 API 默认要求 HTTPS（回环地址可用 HTTP）。若受信任的网关只提供 HTTP，在同一个 `llm` 对象里填实际的 `http://…` API 前缀并显式设置 `"allow_insecure_http": true`。这不会加密 API Key 或模型请求；不要在公网开启，仍须用环境变量注入 Key。

## 4. 更新上游而不污染实验

```bash
python3 -m rsinfer_tune upstream status
python3 -m rsinfer_tune upstream sync --ref master           # fetch 并报告，不切换
python3 -m rsinfer_tune upstream sync --ref master --apply   # 显式 checkout 并 stage 新 gitlink
git diff --cached --submodule=short
git commit -m "Update RSInfer pin"
```

`source_commit: "pinned"` 使用**父仓库已提交** gitlink；stage 后未提交时继续使用旧 pin。要在提交前验新 revision，使用一份测试配置显式填新 SHA（可配 `source_repo` 指向可信 fork）；升级后重跑 `doctor`、回归和 CPU smoke，检查模板 `manual_actions` 锚点。工作区有未保留改动时同步拒绝覆盖。RSInfer 的 Git link 不跟随实验中模型的动作，无自动提交或推送。

## 5. Git、型号知识库和交付

每次实验 `repo/` 是独立 Git 对象库，记录 `refs/heads/tune/<型号>/base`、`bases/<trial>`、`attempts/<trial>`、`candidates/<trial>` 与 `winner`；commit、配置和 RSInfer Identity 关联到具体腿。补丁仅针对实验的 pinned source，默认不改第三方目录。型号 `branches/L20` 和 `branches/H20` 从同引擎、同实验范围的最终实证检索经验，不能复用另一个型号的提速结论。

```bash
python3 -m rsinfer_tune knowledge sync runs/knowledge
python3 -m rsinfer_tune knowledge watch runs/knowledge  # 常驻：按 Asia/Shanghai 日期增量查
```

可设 `knowledge.refresh_on_run: true` 让长任务后台刷新；默认离线。公共源包括 RSInfer、社区库和 Atrex GPU Wiki，保留 revision/来源但只作为未验证提案线索。run 固定知识库快照，每轮写入候选证据，通过完整最终 A/B 验收后另行写入胜出配置。

关键产物：`checkpoint.json`、`repo/`、`profiles/`、`trials/`（含 `live/`、`ab/`、独立 `serving/`）、`candidate_pool/`、`report.json` / `report.md`。用新 checkout 切到 `base_commit`，若有 `winner.patch` 则 `git apply --index`，然后以 `delivery/launch.sh /path/to/checkout /path/to/empty-runtime-dir` 复验原 GPU 分配。脚本检查源码树和 CUDA ordinals，不部署生产。

### 本地验证

```bash
python3 -m unittest discover -s tests -v
# 可选：在上游 CPU+frontend 依赖环境中，用真实上游和小型模型跑协议验证：
/path/to/rsinfer-cpu-venv/bin/python scripts/smoke_rsinfer_cpu.py
```

`rsinfer_tune` 是主包；`python3 -m sglang_tune` 和旧 SGLang 示例只作为迁移入口。旧配置若直接引用原 evaluator 路径，需把路径前缀改为 `rsinfer_tune/evaluators/`。checkpoint 校验控制器代码与格式，旧版实验应使用原版控制器恢复，不自动迁移。**本机没有 L20/H20：真实 GPU 上的 FlashInfer/Triton 路径、Nsight 捕获、LoadGen SLO 与最终收益必须实测。** CPU smoke 只验证真实上游启动、HTTP/Identity、源码/配置热更新与回退协议。

### 自定义 ShareGPT 负载和提案 skill

在传给 prepare-scenarios 的模板中合并以下字段，保留 llm 中已有的 provider 和模型设置。

    "scenario_matrix": {
      "scenarios": ["qa", "text-generation", "summarization", "translation", "document", "longcontext"],
      "concurrencies": [6, 40, 80],
      "requests": [80, 80]
    }

Both phases allow every scenario at every listed concurrency. The two request
counts apply per case, in search (AB) and double-check (AB) order. Each count
must cover the largest concurrency. The primary objective uses the first
listed concurrency. Double-check uses its own ShareGPT split and also supplies
final acceptance against the original baseline. Matching AB blocks are reused
when they already compare the delivered candidate against the original.

The generated campaign keeps only scenario_matrix for workload configuration.
scenario_manifest.json freezes both workload plans and their corpus hashes.
Use prepare-scenarios with a new output directory when updating a prepared
bundle with the old three-count format.

Generate a new template from a completed RSInfer scenario run:

    python3 -m rsinfer_tune continue-config RUN_DIR --out configs/next.local.json

This carries the delivered commit and flags, removes no-op initial sweeps, and
leaves the completed run available for review. For older expanded runs it
derives a compact matrix from the recorded workload names and load points.
Use prepare-scenarios to freeze the new template before starting the new run.

Built-in skills guide config ranking and kernel proposals. New runs record the
actual guidance in preflight/tuning_skills.json and the external kernel proposal
before semantic validation in model_action.json.
The run also stores each external API exchange under model-dialogues/<session>/.
The per-call JSON records the round, call purpose, request payload and response
body, including replies that fail validation. Authentication headers are omitted.
Read the dialogue with config_rounds/ and trials/*/decision.json to see which
suggestions were used and how they performed.

Set `"phase_guidance": true` in `llm` for model-guided workload plans.
Before a baseline or serving comparison, the model may select a subset of the
frozen scenarios and concurrency points, then choose which of those workloads
to start first. The configured primary and explicit SLO cases always run. Both
arms use the same saved `bench_plan.json`. For regular profiling the model
can select up to two frozen search workloads. The selection is saved in
`profile_plan.json`. The model can also choose a failed benchmark case for
diagnostic tracing and suggest additional traces when no operator route is
eligible. If guidance is unavailable, serving uses the full configured
matrix and regular profiling uses its configured workloads. These calls
count against `llm.max_calls`.

For a gateway compatible with Claude, use `llm.provider: "anthropic"`,
a versioned base URL ending in `/v1`, and `llm.anthropic_auth: "bearer"`
when the gateway expects an Authorization token. Run `model-check` before
starting. Campaigns retry transient transport failures with backoff in the
same pending trial. HTTP errors that require configuration changes pause the
campaign. Failed requests do not consume a candidate or a successful-model-call slot.

For a focused campaign, set the search workload in `policy.primary`. Compact
matrices automatically pair it with the matching double-check case. Profiling
plans include that primary workload, and candidate serving plans include the
engaged workload when present in the current phase.

With phase guidance enabled, RSInfer can ask the model for new config trials
when the seed `sweeps` are exhausted and the config-trial budget has room.
A proposal uses the trace summaries, measured candidate results and selected
`llm.skills`. Newly proposed deltas are logged in `config_rounds/` and go through
the same search and double-check AB gates as seed sweeps. Only keys present in baseline
`flags` are eligible. An empty `sweeps` object allows model proposals from the
first config trial.

For kernel trials, `tasks` defines the evaluator, editable files and observed
kernel. Set optional `tasks[].focus` to describe a task-specific hypothesis
or priority. The model combines that focus, `llm.skills`, and measured profiles
to choose from eligible task / workload / device routes. The selected
direction is recorded with the trial and passed to the patch proposal.

Set `policy.optimization_goal` to guide proposals and keep trying viable
directions up to `max_trials` without the patience cutoff. In RSInfer, once
configured operator routes are exhausted, the agent can match profiled symbols
to tracked Python kernel definitions in worker Units and ask the model to
optimize a newly observed operator. Discovered trials verify dispatch markers
and serving parity, search and double-check AB. A standalone kernel evaluator
is available when a task supplies one. Discovery still needs observable
operators, an authorized model and enough model call budget.

With RSInfer objective routing, an optimization goal, paired traces and an
authorized patch planner in repository mode, exhausting local tasks triggers
`kernel-pivot`. The agent uses `rsinfer_tune/exploration.py` to seed hypotheses
across serving paths. With phase guidance the model ranks the least explored
directions and can invent alternatives. A declined patch rotates the direction
without consuming a trial. The checkpoint stores visits and outcomes under
`serving_exploration`. Promotion starts a fresh review on the new revision.
Cross-unit experiments still require serving parity, search A/B and double-check
A/B. Estimates are not evidence of a gain. Both `policy.max_trials` and
`llm.max_calls` remain hard limits.


### 合入已验收的胜出版本

在 RSInfer 集成分支检出 delivery/winner.json 中的 base_commit。若有 delivery/winner.patch，
先用 git apply --check --index 预检，再用 git apply --index 应用。
用 delivery/launch.sh 和新运行目录复验，然后提交通过复验的代码和 kernel diff。
按 winner.json 的 argv 与 flags 把启动参数保存在对应模型和硬件的部署脚本。
若主项目要固定该集成版本，先把 RSInfer commit 发布到可获取的远端，再提交新的子模块 gitlink。

### Objective-driven operator search

Enable `profile.objective_routing` to profile the primary search case and its
matching double-check case. Configured and discovered operators compete on the
weaker headroom estimate of the pair. For throughput goals the estimate must
meet the configured minimum gain. An estimate guides which experiment to run;
promotion still depends on measured serving A/B and dispatch on both workloads.

An empty recommendation or an untested proposal decline triggers
`kernel-search`. A decline keeps other implementations of the route eligible
and leaves the measured trial budget intact. The planner uses the allowed
source files to screen out ideas that require another Unit. If more evidence
can help, the agent captures only the missing members of up to two additional
search/double-check pairs per incumbent. It can try a different workload role
after reviewing a nearby concurrency, then ask the patch planner to inspect
a fresh traced route. The primary serving workload and promotion thresholds
still apply. A task can require a named Triton entrypoint with
`gpu_marker_required`.

For Qwen3.5-9B on L20, the v5 campaign includes a BF16 projection evaluator
for `gemm.linear@1`. CUTLASS-family share is a routing signal. The candidate
must prove that its changed kernel is dispatched and improves serving.

Clean trace summaries are cached within a run by source commit, complete
effective flags, workload ID and capture mode. Rejection reuses incumbent
traces, marker checks can rematch cached kernel counts, and promotion collects
only missing traces for the new incumbent. Extra diagnostic captures are
reserved for measured regressions outside configured limits.

### Experiment experience and hot updates

Each concluded trial updates `experience.md` and the configured knowledge
directory's per-run evidence card. Future runs read measured outcomes into
model context. Automatic config exclusion is limited to nonpositive measured
results with an exact experiment scope, parent revision and parent flags.
Transport, startup and proposal failures do not exclude a direction.

Re-index existing runs and refresh the report:

    python3 -m rsinfer_tune history --runs-dir runs --out docs/experiment-history.md

See [the local experiment analysis](docs/experiment-lessons.md) for the
transferable findings and the RSInfer live-update evidence.

### Repository-wide RSInfer edits

Set `llm.edit_scope` to `"repository"` together with `llm.allow_patches=true`
to let the model read and edit the private RSInfer checkout. Task files are
routing hints in this mode. A patch can add, modify or delete regular UTF-8
files across Units, including models, layers, kernels, manifests, deployment
and build files. The model can request tracked source before proposing a patch.

Changes outside the isolated kernel task are judged by cold serving
search and double-check, greedy parity and the normal promotion gates.
An expressly configured `gpu_marker_required` still requires dispatch proof.
Use `--allow-model-code` to run generated code. When already running as root
in the container, `--allow-root-model-code` authorizes execution as that user.
The flags do not add operating-system privileges or isolate the child process.

### Baseline reuse across runs

An RSInfer run can reuse individual cold baseline measurements from earlier
runs in the same output directory. The engine commit, effective settings,
physical GPU, software versions, model, tokenizer, benchmark client and
workload fingerprints must match. The primary sample must include a valid
greedy parity probe. The new run measures missing workloads and records the
original receipts for reused ones. Candidate B measurements, double-check,
final validation and profiling continue through their own paths.

### Profile retention

Baseline, rejected candidates, and diagnostic probes keep the extracted trace
summaries. A promoted candidate's profile also keeps the original Nsight
capture. The intermediate SQLite export is deleted after analysis.

Preview expired raw profiles, then add `--apply` to remove them:

    python3 -m rsinfer_tune prune-profiles --runs-dir runs --older-than-days 14
    python3 -m rsinfer_tune prune-profiles --runs-dir runs --older-than-days 14 --apply

Pruning uses each file's modification time. Completed, failed and paused runs
are eligible when their run lock is free. The command reports why a locked run
or a run with an unverified state was skipped. Reports, trace summaries and
benchmark checkpoints are preserved. Set `"profile": {"retention_days": 14}`
(in the existing profile object) to prune automatically at run or resume.
A value of 0 (default) disables automatic pruning.

### Port and GPU recovery

The local serving launcher tries port through port + port_search_span, inclusive
(default span 20, clamped at 65535). It retries binding conflicts before the
benchmark starts. After a successful startup, later legs reuse that port and
only search higher ports if it becomes occupied. endpoint.json records the
actual URL and startup log location
for each leg. An exhausted range pauses the campaign so the run can be resumed
after a port in the range is free.

The agent waits on the selected GPUs while another workload or tuning lock
holds them. If a foreign process appears during measurement, the agent stops
its own server, discards the affected workload or kernel sample, and retries it
after the configured clean polls. Completed samples are reused on resume.
Serving process exits are retried twice per incomplete workload before pausing
the campaign. Profiling and live probes still retry as a unit.

GPU snapshots distinguish foreign processes from allocations attributed to an
exiting worker. The next measurement waits for those allocations to clear. A
live foreign PID or framebuffer usage outside the recorded allocation budget
still counts as occupancy. gpu_status.json records `retiring_allocations` and
unexplained memory per GPU. gpu_watch.unattributed_memory_mib sets the driver
overhead tolerance (default 512 MiB). gpu_watch.wait_timeout_s and
gpu_watch.max_retries cap failures of the occupancy monitor itself,
without imposing a deadline on a known foreign process.
