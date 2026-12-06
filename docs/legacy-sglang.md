# SGLang Tune Agent v2 · NVIDIA L20 / H20

这是一个在专用 Linux GPU 节点上运行的 SGLang 性能实验控制器。它用**固定源码、模型、GPU、负载和可追溯的测量**选择候选，不会把 profiler 或微基准的单次提升当成线上吞吐提升。外部模型仍是可选的 API 调用；不依赖 Claude Code。

```text
型号 / 卡数 / 部署参数 → L20 或 H20 分支 + run-private Git 实验库
        → 锁定 GPU UUID + 后台监控 → 基线 serving / MLPerf
        → Nsight Systems：Top-N、算子权重、GPU 空隙 → Amdahl 排序
        → serving 参数优先 → 有验证合约的热点才进入算子 lane
        → A/B 初筛 → 短 A–B–A 确认 → 候选区
           └── 无收益 → 成对 trace 诊断 → 反馈下一轮
        → 每轮重新判断剩余热点 → 对原始基线做全量 A–B–A
        → 最终交付，或返回原版；任意阶段可请求中止 / resume
```

## 1. 首次运行

前提：一台 Linux NVIDIA 节点、Git、Agent Python ≥3.9、与目标 commit 匹配的 SGLang/CUDA/PyTorch 环境、完整本地模型快照、一致的 Nsight Systems CLI（`nsys`）。`ncu` 和 GPU 性能计数器权限可选。运行器不下载模型、不自动安装依赖、不接管生产。支持同型号单机单卡或 TP 多卡；不支持跨机 TP、PD 分离、MIG/MPS。可由外部调度器事先分配节点和卡。

在项目根目录选用一份配置：

| 配置模板 | 用途 |
|---|---|
| `configs/l20.example.json` | L20 / serving |
| `configs/h20.example.json` | H20 / serving |
| `configs/mlperf-h20.example.json` | H20 / MLPerf LoadGen Server；也可改为 L20 |

```bash
cp configs/l20.example.json configs/l20.local.json
# 修改 source_repo、source_commit、python、model_path、gpu_product、gpu_count 和负载
python3 -m sglang_tune doctor configs/l20.local.json
python3 -m sglang_tune run configs/l20.local.json
```

模板的 commit 是 SGLang v0.5.8，模型示例是 Qwen2.5-7B-Instruct，并不是版本或性能推荐。换 commit 时核对 CLI flags、bench module 和 kernel 合约。新 commit 如无 `sglang.bench_serving`，可配置 `sglang.benchmark.serving`。基线环境保持只读；Agent 从固定 commit 创建自己的对象库和工作树，不使用用户未提交的改动。

### GPU 占用隔离

- `gpu_product` + `gpu_count` 自动选卡，优先空闲且可锁的同型号卡；`gpus` 可显式提供 `nvidia-smi` index 或完整 UUID。TP 等于卡数。初次确定后，运行中及 resume **不换卡**。不会扩大当前 `CUDA_VISIBLE_DEVICES`；建议调度器用完整 UUID mask，数字 mask 必须明确使用 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- `gpu_watch` 支持 `poll_s`、`clean_polls`、`query_timeout_s`、`wait_timeout_s` 和 `max_retries`。默认每秒轮询，连续 3 次清洁才开始；`wait_timeout_s: 0`、`max_retries: 0` 表示不限。锁只协调共用锁目录的 Agent；选定 GPU 被其它进程占用时，不终止外部进程。刚启动的测量组若被污染，则终止本 Agent 的工具/服务，保存 `discarded` 证据，等待清洁后**从该组第一腿重测**。
- 监控用 NVIDIA 驱动进程表与 Linux PID 归属判断，不按用户名或进程名放行。监控未知、失去心跳或无法辨认所有者时不放行。请用独占分配、能映射 NVIDIA PID 的命名空间；轮询无法保证捕捉短于采样间隔的占用，不能代替调度层的独占。

### 两种 benchmark 与晋升规则

`workloads` 可以混合两种 backend；每个场景单独启动和预热服务、用固定基线客户端。性能对比不挂 profiler。

- **Serving**：不带 `mlperf` 的场景走 SGLang serving bench。固定 seed、到达率、并发、长度和输出 token 数，可使用本地 ShareGPT 文件。支持 output/request throughput、mean/P99 TTFT、mean/P99 TPOT、P99 E2E。冷起后预热并测量；不把服务启动时间计进吞吐。
- **MLPerf**：支持 LoadGen `Server` 和 `Offline` 的 **PerformanceOnly** 模式。设置 `mlperf.argv`、`scenario`、`inputs`；可选 `confirmation_argv` 缩短 ABA，`profile_argv` 用于 trace。argv 必须含 `{base_url}` 与 `{out}`，并写原生 `mlperf_log_summary.txt` / `mlperf_log_detail.txt`。数据、配置、可信 harness 文件都列进 `inputs`，方便冻结和续跑校验。模板使用 `rsinfer_tune/evaluators/mlperf_http.py`，需在目标 Python 环境安装一个固定版本的 MLCommons LoadGen（本地 CPU smoke 用了 `mlcommons-loadgen==6.0.17`）。示例 prompts、QPS、时长只是本地回归起点；正式数据/合规、模型准确率需独立验证。性能腿只接受同设置、无错误的 VALID 结果；profiler 期间 LoadGen INVALID 只写为诊断，绝不会用于判定收益。
- **指标**：`policy.primary` 确定主场景，`objective` 选择其指标（如 `output_throughput` 或 `mlperf_p99_tpot_ms`），各场景 `slo` 可添加上/下限。LoadGen Server 固定目标到达率时，直接优化 TTFT/TPOT 往往比优化完成 QPS 更有辨别力；Offline 模板可用 `mlperf_samples_per_s` 或实测 `mlperf_tokens_per_s`，不会把缺失的 TTFT/TPOT 填零。
- **A/B → A–B–A**：A/B 用完整配置初筛，只有过门才进行独立 ABA。每组必须满足主目标最小收益且 **B 分别胜过两个 A**，还要通过尾延迟、SLO、请求/工作量、贪心输出和 A 波动限制。默认 serving 确认最多保留 `aba_requests` 请求，但不压低配置并发；不要将请求数调到 P99 失真。MLPerf 未配置短 argv 就原样复测。最终回到**初始**基线用 `final_blocks` 个全量 ABA；不达标就交付原版，不从短测直接宣称提速。`final_must_improve_pct` 可以要求吞吐、P99 TTFT、P99 TPOT 一起改善。

每次 A/B 是 2×场景数次服务启动，ABA 是 3×场景数×block 数，另有基线、诊断和 profiler。先用少量 sweeps 验证环境；正式实验保留足够请求和至少两个最终 ABA block。

## 2. 运行时进度、停止和恢复

```bash
python3 -m sglang_tune status /path/to/run-dir --watch
python3 -m sglang_tune stop /path/to/run-dir
python3 -m sglang_tune resume /path/to/run-dir
```

控制器实时输出阶段、候选、bench 腿和 workload，也维护 `status.json`、`gpu_status.json`、`events.jsonl`。独立终端可 watch；终端内 Ctrl-C、SIGTERM 或 `stop` 都请求协作中止。中止会结束自有备测进程、释放锁并保留 checkpoint。恢复使用原配置快照、原 UUID、同一框架代码、同模型/驱动/依赖版本与数据指纹；现有已提交候选和完整测量子组不重跑，未完成的组从头测。手动 `kill -9` 或主机重启不能保证杀掉残余后代进程：旧输出不会被使用，恢复前如果设备仍被占用需先清理本次运行遗留进程。不要把旧 v1 目录当 v2 checkpoint，或者在一个运行目录中并行启动两个控制器。

## 3. Profiling、算子和模型

- 先用 Nsight Systems 的 warm trace 生成 Top-N、`operator_weights.json` 和 Amdahl 排序；权重是**按卡、按场景**的观察量。Amdahl 使用假设的单算子加速比，不是承诺。只有观测到有足够权重的实际 dispatch、完整 GPU rank 和允许的源码/验证合约才路由 kernel lane。
- 无收益的可运行候选会捕获 A/B 的 CUDA/NVTX/OSRT 诊断 trace。报告连起明显 GPU 空隙、前后 kernel、同进程 CUDA launch，以及可用的 NVTX 或 OS runtime 等待证据，并将摘要反馈给后续提案；没有跨进程请求依赖数据时**不**声称还原了精确的 request critical path。默认每轮重采 incumbent 画像，热点消失、尝试耗尽或 patience 达限则停止。这不意味着每个失败都有明确根因或能自动修复。
- `tasks` 定义 kernel 正则、允许修改的 SGLang 源文件、shape 权重和 evaluator。示例包含 Triton GQA decode 的固定 FP32 参考、两组 seed、ragged/stride shapes、同步 GPU timing、可选 NCU 和一个 tile 32→64 假设。使用前按模型、TP、dtype 和实测形状改造。候选需先通过微基准、数值和尾 shape 检查，随后在运行 SGLang trace 中证明新 marker 命中，才可进入 A/B。对于 native 扩展需配置可信 `build` 与 `built_pythonpaths`；不允许旧 wheel 冒充候选。更多合约见 `docs/design.md`。
- 外部 API：`llm.provider` 支持 `openai_compatible` 和 `anthropic`，设置 `base_url`（含 `/v1`）、`model`、`key_env`；真实密钥只通过环境。默认 provider 为 `off`，手工候选仍可走闭环；模型排序只允许预定义参数。自动补丁需要 `allow_patches: true` 和 `run/resume --allow-model-code` 双开关。默认拒绝 root 执行模型补丁；若隔离的可丢弃 GPU 容器必须用 root，在每次启动和恢复时还需加 `--allow-root-model-code`。文件白名单和授权开关都不是沙箱；仍需隔离宿主机、凭据和网络，优先用非 root。

## 4. Git 溯源和按型号沉淀

- `repo/`：独立 Git 对象库；`refs/heads/tune/<GPU>/base` 固定初始基线，`bases/<trial>` 固定每轮对照，`attempts/<trial>` 保留尝试，`candidates/<trial>` 仅在 ABA 过门后创建，`winner` 指向最终交付。配置试验可能共用 commit，完整身份由 commit **和 flags**共同定义。
- `<knowledge.directory>/branches/L20/` 和 `H20/` 独立存放最终实证卡；运行只读取同型号、同实验范围的记录，另有设备专家假设，可用于排序而非绕过验证。
- 公共检索分层：`community.json` 存社区、参考项目与 GPU 库的 commit 元数据；`gpu_wiki.json` 存固定上游 revision 的 NVIDIA 架构/算子摘要和来源。每日按 Asia/Shanghai 日期增量检查，单源失败保留细节和最后成功数据。不执行外部代码，不把社区观点混入已验证分支；当前 run 在开始时固定 `knowledge_snapshot.json`，下一 run 才消费新快照。

```bash
# 单次同步；也可由自己的调度器每天执行
python3 -m sglang_tune knowledge sync runs/knowledge
# 常驻 daily worker（启动即检查，运行中定期检查是否跨日）
python3 -m sglang_tune knowledge watch runs/knowledge
```

在 `knowledge.refresh_on_run: true` 时长实验可边跑边后台刷新；缺省不联网。需要即刻让一次实验使用已刷新内容，可先单独 sync。

## 5. 产物与验证

| 路径 | 内容 |
|---|---|
| `checkpoint.json`、`run_meta.json` | 输入/环境身份、当前阶段、候选对象、预算与证据索引 |
| `baseline/`、`profiles/`、`trials/`、`final*/` | 每腿命令、原始日志、profile SQLite、前后关键路径线索、`evidence.json` |
| `candidates.jsonl`、`candidate_pool/` | 全量候选/失败日志；独立确认通过的候选 |
| `report.md`、`report.json` | 最终对照、拒绝原因与实际指标；分支学习仅用最终复验通过的结论 |
| `delivery/winner.json`、`launch.sh`、可选 `winner.patch` | 可逆交付；在新 checkout 切到基线，用 `git apply --index` 复现补丁后运行 `launch.sh /path/to/checkout` |

```bash
python3 -m unittest discover -s tests -v
python3 -m sglang_tune analyze-trace /path/to/trace.sqlite --top 15
```

本地验证覆盖真实进程、HTTP、Git、SQLite 的替身闭环，以及真实 LoadGen 对模拟 SSE 服务的 Server/Offline smoke。这里没有 L20/H20 或 CUDA，因此不声明 GPU 性能收益；真实 NVML PID 可见性、Nsight 多 rank 捕获和尾延迟收益需在目标节点验证。

参考对照见 `docs/control-plane-v2.md`：GEAK（系统→算子 / Amdahl）、Atrex（exact commit / 知识准入）、KDA（任务合约）、Meta PyTorch KernelAgent（硬件诊断、分轮证据）、Helion（有限参数与实测选择）、KernelOPT（dispatch / 端到端验收）、CUDA Agent（独立验证和同步计时）。
