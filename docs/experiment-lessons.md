# RSInfer 本地探索复盘

[逐 run、逐候选证据](experiment-history.md)覆盖本次盘点的 16 个 run 和 71 个候选记录。报告包含未进入候选阶段的 run 级错误。每轮新增结论写入对应运行目录的 `experience.md`，同步写到配置的知识目录 `experiments/<GPU 产品>/`。

## 可以继承的经验

- **调度 overlap 有一组完整的正向证据。** `run-L20-20261206T130222Z-ky4aqb00` 的 t002 打开 `sched.overlap`。最终验收中 `text-generation-c10` 输出吞吐提升 12.508%，各场景提升约 7.51%–13.86%。这是对应 L20、模型和负载的结果。
- **另一组 overlap 晋升尚未做最终对照。** `run-L20-20261209T021940Z-0ks4jr8v` 的 t001 在 `check-text-generation-c6` 提升 12.634%。原 run 暂停，后续从该配置起跑的 run 没有晋升新的候选。
- **优先避免在相同条件下重复失败组合。** 历史上的 `batch_8`、`batch_24`、`prefill_budget_1024/4096` 和 `graph_buckets_16` 都没有在各自的原始主场景越过门槛。改变父参数、并发或目标后，这些记录用于排序和提出新假设。
- **单算子加速不能直接当成 serving 收益。** `hlnauwm1` 的 GDN t001 单算子提升 8.23%，但 C6 主场景仅提升约 0.052%。配对验证必须看到实际 dispatch 和端到端指标。
- **GEMM 占比只是定位信号。** `259j9062` 的 t001 用 `torch.mm + bias` 包装，单算子加权收益为 −0.74%，有 bias 的小形状最差一组为 −9.42%。保留小形状的原路径，只有新的 GPU 实现和真实 dispatch 才值得继续测。
- **先区分执行中断和明确的优化失败。** 网关拒连、缺少采样、启动权限、端口冲突、缺失 Git pin、prompt 数不足或磁盘不足都不能作为性能负证据。生成的补丁未通过格式、源码定位或 marker 验证，也不能用来推断性能。

## 热更新与冷启动

- run `ky4aqb00` 的 t002 在原有服务内提交了 overlap 配置，并回滚到精确的原始 Identity。
- run `hlnauwm1` 的 t014 实际提交了 Triton 源码改动。事务计划标记 `restart_engine=false`，`restarted=[]`，只在 worker 上重载了 `kernels.triton` 及依赖它的 `core.plan`；frontend 和 scheduler 接收模块快照信息。提交和回滚前后的进程 PID 维持一致。
- `rsinfer.live_probe=true` 时，agent 会做 control check、dry-run、等在途请求清空、apply、输出校验和回滚。涉及进程重启、拓扑变化或状态操作的计划会标记为 cold-only。
- 正式的 serving 对比使用从零启动的 A/B 进程，单独核验候选源码、启动参数、引擎 Identity 和输出。t014 的冷启动记录确认同一个候选 commit 独立就绪。该候选最终仍在 serving 性能门禁被拒。

- 2026-12-14 在 L20 上重放 t014，热提交、回滚、进程归属和 greedy 输出校验通过。同次复测的独立冷启动在构建 CUDA 扩展时因 worker 收到 SIGKILL 中止。冷启动成功的证据来自原 run 的 `trials/t014-kernel/ab/block-01/b1/qa-c80/`。
