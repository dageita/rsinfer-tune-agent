# 算子合约与扩展

控制面契约见 `control-plane-v2.md`。Agent 不自动生成通用算子的 correctness oracle；新方向需要显式添加下列合约：

1. 用该部署的 `trace.json` 找到实际的 CUDA 符号，设置 `tasks[].kernel_regex`，并用 `required_flags` 限定 dispatch。名称重命名应保留原符号前缀，候选需增加新 `tune_...` 后缀（若父版本已含旧 marker，则两者保留）。
2. `files` 指向 kernel 白名单中精确的源文件。自带 evaluator 在 checkout 外，不允许补丁修改。可信的 `manual_actions` 也受同样的修改和验证约束。
3. `shapes` 是每个 shape 的加权份额，`shape_spec` 是同一批 ID 的可选参数对象。使用原始 version 的参考或独立实现验证多 seed、掩码/不规则边界、stride、dtype 与图重放；使用 GPU 同步计时。输出：
   ```json
   {"revision":"<TUNE_REVISION>","shapes":{"short":{"correct":true,"latency_us":12.3}}}
   ```
   环境变量：`TUNE_RESULT_PATH`、`TUNE_REVISION`、`TUNE_TASK`、`TUNE_SHAPES`，如果有 spec 则另有 `TUNE_SHAPE_SPEC`。只接受 exact commit、全部 shape、正延迟；比较各 shape 回退和加权几何平均。
4. `ncu_command` 可配置用代表性 shape 指定 CUDA 进程入口；NCU replay 用于 counters 诊断，不作晋升性能数据。
5. 触及 `sgl-kernel/` 需 `build` 及 `built_pythonpaths`，保证目标进程加载该候选的产物。生成到 checkout 内，禁止使用全局覆盖安装。模型权重、dtype、数据、工具和验收阈值不属于候选的改动空间。
6. 可信命令是 argv 列表，而非 shell；支持 `{python}`、`{project}`、`{worktree}`、`{out}`、`{base_url}`、`{model}`、`{config_dir}` 占位符。构建、SUT、evaluator 的外部依赖由部署者固定；不要从模型输出接受命令。

缺失的真实 workload / shape / profiler 证据是运行约束，不应伪造成已找到或已经验证的优化结果。
