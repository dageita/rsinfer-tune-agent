# 单张 L20：Qwen3.5-9B 的 RSInfer RSI 实验

目标是比较**同一份 RSInfer 基线、同一份 Qwen3.5-9B BF16 权重**在调优前后的输出吞吐、TTFT、TPOT 和尾延迟，不是拿原脚本里的 Qwen3-32B-FP8/SGLang 分数作基线。以下命令在分配到 L20 的 Linux worker 上运行；控制器不需要 SSH 管理器，也不需要在本机有 GPU。

## 1. 压测转接：按脚本执行逻辑，不按帮助文字

| 脚本场景 | ISL（输入 token） | OSL（输出 token） | 主要压力 |
|---|---:|---:|---|
| QA | 128 | 256 | 短请求/调度 |
| Text-generation | 128 | 1024 | Decode |
| Translation | 512 | 512 | 混合 |
| Summarization | 1024 | 256 | Prefill/TTFT |
| Document | 2048 | 512 | Prefill + KV |
| Longcontext | 4096 | 1024 | 长上下文 + Decode |

原脚本硬编码并发：`1,10,20,…,150,200`，请求速率 `20 req/s`，默认每点请求数 `10 × concurrency`。`--start-concurrency` / `--multiplier` / `--end-concurrency` 所对应的生成循环实际被注释掉了。上表使用脚本的关联数组，不使用过时的 `--help` 场景描述。场景名称是负载比例标签，不代表分别具备翻译或问答质量数据集。

本仓库**不执行该 shell**：其中 `sglang.bench_serving --backend sglang` 面向 SGLang 的 HTTP 协议和原模型。RSInfer 使用原生 `/v1/completions` SSE，并校验响应 Identity、结束原因、每条请求的真实 token usage、完整请求数和固定到达种子。负载仍是 ShareGPT 文本，使用首轮 user 消息裁切/重复；因为 RSInfer 的接口收的是字符串，准备阶段会重新编码，**只保留实际编码恰好等于目标 ISL 的样本**。真实终态 usage 不符就拒绝整腿，从不补写或截短数据。两边不同 tokenizer、样本抽样实现和计时语义不可直接比较，除非另行统一客户端与输入。

## 2. 准备一次，冻结输入

在仓库根目录：

```bash
git submodule update --init -- third_party/RSInfer
cp configs/rsinfer-qwen35-9b-l20.example.json configs/rsinfer-qwen35-9b-l20.local.json
```

编辑本地 JSON 中的 `python`、`model_path`、`port` 和 `llm`（可选）。`python` 指 RSInfer 上游依赖环境内的 Python；用固定的 RSInfer submodule/uv.lock、CUDA 和 Nsight Systems。模型目录必须是完整本地权重和 fast tokenizer；此实验锁定 dense Qwen3.5-9B 的 HF 结构、BF16 和一张 L20。不支持量化权重替代。模型的最长场景总长为 5120 tokens，模板给 6144；`max_rows` 是 engine 运行批容量，不等于客户端并发。首次建议不要直接上满并发矩阵。

```bash
CFG="$PWD/configs/rsinfer-qwen35-9b-l20.local.json"
BUNDLE="$PWD/local-bench/qwen35-9b-l20"
python3 -m rsinfer_tune prepare-scenarios "$CFG" \
  --dataset /models/ShareGPT_V3_unfiltered_cleaned_split.json --out "$BUNDLE"
```

- 默认搜索三个点：QA、Text-generation、Summarization，均为 C=10。 速率 20、每点 100 个实测请求；`--search-concurrency` 可另选。
- 最终额外跑六个**独立留出**点，默认 C=20（每点 200 个实测请求）。`--final-concurrencies 1,20` 为 12 个留出点，`--full-sweep` 为完整 6 × 17 = 102 个留出点。完整矩阵加上搜索集、冷起和重复 A–B–A，成本很高，宜先做小范围实验。
- 每份 `campaign.json` 锁定实际 RSInfer SHA、模型、固定参数与 `scenario_manifest.json`。后者包含数据文件、模型配置、tokenizer 文件、快 tokenizer 版本及生成集哈希；搜索、留出之间不共享同一源文本。预热来自同一分区但不借用实测行。生成目录已忽略，不要把原始 ShareGPT/准备的 prompts 或模型凭据提交到 Git。
- 上游 pin、tokenizer、并发、seed 或 corpus 改变，重新准备到**新目录**。可以在生成的配置修改非负载字段（如模型 API、SLO 和预算）；不要手改已冻结的负载或 prompt 文件。

## 3. 运行与判定

```bash
RUN_CFG="$BUNDLE/campaign.json"
python3 -m rsinfer_tune doctor "$RUN_CFG" --smoke
python3 -m rsinfer_tune run "$RUN_CFG"
```

如果有多张 L20，可先用 `nvidia-smi -L` 核对，在 smoke 和正式实验中指定同一张卡。例如选 `nvidia-smi` 的 GPU 2（不是进程内的 CUDA ordinal）：

```bash
python3 -m rsinfer_tune doctor "$RUN_CFG" --smoke --gpu 2
python3 -m rsinfer_tune run "$RUN_CFG" --gpu 2
```

也可把 `2` 换成该卡的完整 `GPU-…` UUID。`--gpu` 不修改 `campaign.json`，不需要重新生成数据，也不会绕过 `CUDA_VISIBLE_DEVICES`、GPU 锁或占用检查。确认日志 `[gpu-reserved]` 的 index/UUID，或查看本次运行目录的 `gpus.json`。恢复时不要传 `--gpu`；更换 GPU 要新建 run。

1. 单卡空闲/身份检查 → search 基线；完成探针后从 text-generation 和 summarization 窗口 profile，并生成系统和算子方向。
2. 比较同机同负载的当前 A / 候选 B。通过独立短 A–B–A 后才保留；完整请求数、Identity、输入/输出 token、greedy parity、收益和尾延迟护栏缺一不可。短 ABA 只减少请求数，不改变受控并发/速率/ISL/OSL。若 GPU 被占用，按现有 guard 作废该组重测。
3. 每轮将搜索场景的实测变化写进候选记录，重新 profile，并重新排序尚未尝试的预批准配置。发现 TTFT 或 TPOT 回退时，分别优先调查 prefill/排队 或 decode/调度；失败候选在最受影响的搜索场景补 A/B trace。它们只是定位线索，不是已证实根因。模型开启时，下一轮可获得这些指标和 trace 摘要。
4. GPU trace 命中任务且有可用的正确性合约，才试算子。除原有 KV index 外，模板新增 Qwen3.5-9B 的 `gdn.packed_decode@1`：用固定 BF16 激活、FP32 状态池，测试多步状态变化、跨行 stride 和 padding。未路由到这一实现时不强改，也不把单算子加速写成线上提速。
5. 对晋升的组合与**原始**基线执行全量 A–B–A（搜索集 + 留出集），留出回退同样可否决候选。无候选通过初筛/确认时保留 baseline，报告不宣称测了留出。查看 `report.md`、`report.json`、`config_rounds/`、`trials/*/decision.json`、`profiles/` 与 `final/`。小样本的 P99 只能当实验观察，应看重复稳定性；若固定到达率使吞吐已到上限，可在运行前把主目标换为 `p99_ttft_ms` 或 `p99_tpot_ms`，不可事后挑成绩。

若要区分收益来自配置扫参、手工实现还是模型生成补丁，检查每轮的 `ranker` / `proposal_origin` 和最终 Git diff；可在同一准备集上再跑 `llm.provider=off` 的对照。单次赢过 baseline 不能单独证明外部模型的贡献。

排查 Nsight：在 `preflight/nsys.log` 查看版本；在失败 workload 的 `profiles/` 子目录查看 `nsys-launch.log`、`nsys-start.log`、`nsys-stop.log` 或 `export.log`。RSInfer 在 `nsys launch` 设置 CUDA/NVTX tracing 和 CUDA Graph 粒度；预热后才在 `nsys start` 用 `--sample=none --cpuctxsw=none` 关闭 CPU 采样和上下文切换采集，并在压测窗口结束后显式 `nsys stop`。有些版本的 `launch --help` 仍提到这两个开关，但执行 `launch` 时会拒绝它们。`doctor --smoke` 不采集 trace，不能代替实际 profiling 验证。

`nsys launch` 可能在 RSInfer 服务存活时一直不退出。控制器托管它的生命周期，按 `timeouts.startup` 等待本次引擎的启动回执与 `/health`，而不是按 `timeouts.doctor` 等 `launch` 退出。预热、采集和导出仍需要真实引擎和 trace；不会因为 launcher 退出码为 0 而跳过就绪检查。

## 4. 外部模型接入：不需要 Claude Code

控制器本身就是 Agent 编排。支持 OpenAI-compatible **Chat Completions** 或 Anthropic **Messages** API 直连。Qwen3.5-9B 是**被测服务**；外部模型是**优化提案者**，不要把被测 RSInfer HTTP 端口配置成模型网关。示例（填入实际 endpoint、model ID；不是固定推荐）：

```json
"llm": {
  "provider": "openai_compatible",
  "base_url": "https://your-model-gateway.example/v1",
  "allow_insecure_http": false,
  "model": "your-model-id",
  "key_env": "TUNE_LLM_API_KEY",
  "required": true,
  "max_calls": 12,
  "allow_patches": true
}
```

若用 Claude 模型，改用 `provider: "anthropic"`，设置 Messages API 网关和 `ANTHROPIC_API_KEY` 或自己的变量名。`base_url` 填 API 前缀（通常以 `/v1` 结尾）；控制器会追加 `/chat/completions` 或 `/messages`。API Key 通过目标 worker 环境注入，不写配置。

如果网关只提供内网 HTTP，在现有 `llm` 对象里设置 `"base_url": "http://10.20.30.40:8080/v1"`（换成实际 API 前缀）和 `"allow_insecure_http": true`。若已生成 `campaign.json`，直接修改该文件即可，不需要重做数据集。该开关默认关闭；URL 仍不得包含内嵌凭据、查询参数或片段。API Key 和请求内容会以明文传输，仅在可信网络使用。

配置好后先验证模型端点：

```bash
python3 -m rsinfer_tune model-check "$RUN_CFG"
python3 -m rsinfer_tune doctor "$RUN_CFG" --smoke
python3 -m rsinfer_tune run "$RUN_CFG" --allow-model-code
```

`model-check` 无需 GPU，只发送最小 JSON 探针，不发送源码、权重、ShareGPT 样本或实测数据。开启 `llm.required` 时进入 GPU 租约之前也必须通过模型检查；后续个别排序请求失败会记录 fallback。后续模型调用有预算，搜索端点会收到受控的指标、trace 和 kernel 文件片段，不接收原始压测 prompt 或权重。若只做配置排序，设 `allow_patches: false` 且不用 `--allow-model-code`；无模型仍可扫预批准配置和已有手工候选。

默认不允许以 root 执行模型补丁。若试验容器必须以 root 运行，且已隔离宿主机、凭据和网络，可显式添加第二个授权参数：

```bash
python3 -m rsinfer_tune run "$RUN_CFG" --gpu 2 \
  --allow-model-code --allow-root-model-code
```

仍要求非空 `tasks` 和启用 profiling，允许编辑的文件、正确性和性能验收条件不变。Agent 会记录 `root-model-code-authorized` 事件。选项不检查容器隔离，也不是沙箱；仅用于不挂载宿主机敏感目录或 Docker socket 的非特权、可丢弃容器，优先使用非 root。恢复必须用启动该 run 的控制器版本；仍以 root 恢复时需要再次传两个授权参数，无需传 `--gpu`。

本机 CPU 能校验生成集、API 协议、候选门禁和 RSInfer 原生启动/回退；真实 Qwen3.5-9B CUDA dispatch、Nsight、吞吐与延迟需在目标 L20 实测。
