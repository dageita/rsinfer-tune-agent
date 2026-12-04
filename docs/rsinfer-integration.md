# RSInfer 仓库分析与适配边界

审阅版本为 upstream `f4227d713cebedd4a58822e07836e9708210d9ca`，2026-12-03 提交。上游按 Apache-2.0 分发，保留它的 LICENSE、内部第三方声明和原始源码。RSInfer 作为 Git 子模块，不复制/融合到控制器包。

关键区别是**调优边界跟 Unit，而不是任意 Python 文件；运行证据跟 RSInfer Identity，而不只跟 commit**。一次试验由调优控制器持有源码基线和候选工作树。RSInfer 控制面再根据其拓扑、配置和源码快照，判定状态是否能保留、是否需要重录 CUDA Graph。我们只在私有实例内测试可逆更新；性能晋升继续用独立新起的对照实例，避免依赖先前热更或缓存状态。

## 和 SGLang 前版的关键差异

| 上游事实/入口 | 本仓库选型 |
|---|---|
| `deploy/rsinfer.py` 是独立 serving launcher，有 `serve`、`status`、`stop`，运行目录含拓扑、配置、事务与快照。 | Backend 使用真实 launcher 的 `--source` 指定独立 Git checkout；快照只允许 Git 追踪内容。禁止把 SGLang flags 和 kernel 路径注入 RSInfer。 |
| GPU 实例的停止可能比小型 CPU 实例慢。 | 配置独立的 `timeouts.shutdown`，测量结束验证、清理均在 GPU 租约内进行。`doctor --smoke` 可先验证目标机的冷起/响应/清理，而不是把 Python import 成功当作服务可用。 |
| `engine/framework.toml` 定义框架与 Unit 边界；`core.deps` 根据 config binding、Unit 依赖等推导 reload、图刷新、状态操作及重启。 | 候选只动声明的 worker kernel Logic Unit 和预批准的配置。持久状态保留不是 Agent 猜测：dry-run 判断能否做可逆 live probe，调用 `--wait-empty`，不用 `--force`。 |
| `control check/apply/status/logs` 提供可观测候选 Identity、事务收据和部署状态。 | 在单独私有实验实例按“check → plan → commit → reverse commit”验证一致性。复验对照却从独立冷启动开始，规避 allocator/cache 迁移历史。源码 Git SHA 与引擎 Identity 都保存，二者不能互相替代。 |
| HTTP frontend 的 `/v1/completions` 提供 `x-engine-identity`、终态 `engine_identities`、`usage`；没有 SGLang 版 `/generate` 或 GPU profile 的 start/stop HTTP。 | 原生 SSE client 和 MLPerf SUT 绑定 Identity；Nsight 用交互会话捕获预热后的实际 workload。不伪造缺失 token ids 或 profiler 端点。 |
| `deploy/models/` 的示例 recipe 是 Qwen3.5 family（内部名 qwen38）和 DS1017。Qwen 多卡 launch 以 `dp` 域划分；上游报告以 SM100 性能为主，另有 4090 D 部分权重记录。 | L20/H20 首版只选择 qwen38 单机/每卡复制。预检校验硬件与真实权重，保留 fallback 可观测；不把 RTX 4090 D 或 SM100 的结果作为 L20/H20 验收。 |
| `third_party/aka` 是上游可选 Atrex 插件，研究与合并是分开的。 | 控制器没有依赖它或上游 Claude skill。可复用已审查的候选产物，但只允许通过本仓库 gate 交付。 |

上游可在子模块中核对：`README_zh.md`、`doc/quickstart.md`、`deploy/README.md`、`doc/specs/control-plane.md`、`doc/specs/unit-runtime.md`、`engine/core/control/client.py`、`engine/frontend/http/api.py`、`doc/evaluations/real-kernels-4090d.md`。Upstream API 可能变动：升级 gitlink 必须重跑 preflight 和 smoke；不默默忽略 shape、CLI 语义和 worker lifecycle 的差异。

## 参考项目与本实现的取舍

| 参考 | 采用点 |
|---|---|
| AMD GEAK v4 | 从系统工作负载 profiler 出发，低成本 config lane，然后按 Amdahl 和 dispatch 收缩到少量热点；拒绝后的双侧 trace 进入下一轮背景。 |
| Alibaba Atrex | exact commit、per-shape evidence、工作区和候选 refs、只让最终验证结果进知识库。 |
| NVlabs KDA | 每个 kernel 的 I/O、被测 shape、正确性判定、预算写成独立 task 合约。 |
| Meta PyTorch KernelAgent | 按阶段保存可复核文件，以 profiler/瓶颈证据而非单次回答驱动提案。 |
| PyTorch Helion | 以硬件约束下少量离散配置做确定性筛选；不把 Helion 作为 RSInfer 运行依赖。 |
| KernelOPT | 隔离 worktree、实际 dispatch/marker、数值验证后才做完整 E2E promotion。 |
| CUDA Agent | 独立 oracle、固定多 seed 和同步计时；不采纳 RL 训练或让模型执行开放 shell。 |

新控制器保留基础依赖极少的 Python CLI，Agent 提案仍可独立接入 API。此版本没有实现通用模型 onboarding、在线生产热更新、官方 MLPerf 提交、精确的跨请求 critical-path DAG 或无人审核的上游升级。交付的范围是可复现且有晋升门禁的 RSInfer 调优控制器。
