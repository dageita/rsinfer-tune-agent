# 按实测反馈调优与 AKA 接入

## 使用

在 agent 根目录运行 `bash scripts/setup-aka.sh /src/atrex-kernel-agent`。脚本从本地 Git 对象导出 RSInfer 的 `third_party/aka` 固定版本 e6e2926d5251c7b815597af165d6396c42e4001c 到 local-bench，无需切换分支、下载容器或修改 Python 环境。未安装时使用原生 evaluator。已开始的原生 ABBA 不会中途切换。框架代码改变后使用原 campaign 新建 run，旧 run 的 resume 会校验框架哈希。

- 单卡 RSInfer 的 qwen35-bf16-linear-projection、标准 rsinfer_bf16_linear.py、冻结 shape spec 和单文件 engine/kernels/reference/ops.py 走 AKA。跨文件 serving 补丁、其他算子和多卡沿用原流程。
- 外部模型继续写补丁。本地 SDK 通过 aka.submit(start=False) 创建任务，复用任务 ID，由控制器在 GPU 锁和进程监控下逐段调用 measure。没有启动 AKA 内置模型，也没有把 root 执行隔离成沙箱。仅在专用环境运行可信工作负载。
- trials/<trial>/kernel/aka/job.json 记录 SDK、任务与契约标识。各段 aka.json 和 kernel.json 是单次测量。FP32 对照、两个种子、bias、CUDA graph 回放、加权时延、逐形状回退和噪声门槛保持生效。
- 通过 ABBA 后才导出到 kernel/aka/export，并校验 ops.py 字节。导出只证明算子过关。仍需通过适用的 dispatch、输出一致性、search 和 double-check。服务验收才决定晋升。
- kernel/comparison.json 中 selective_dispatch_estimate 仅对两次配对均赢且噪声合格的形状使用 B，其余按 A 计算。若零额外开销估算达到门槛且高于原实测，允许在剩余预算内让模型针对该失败候选专门修一次，完整重测。估算不能晋升。

## 如何判断搜索是否有效

strategy/<incumbent>.json 按当前基准记录服务方向的访问、未提案、执行错误、实测、晋升、已记录的模型调用和跳过的可选场景数。search 和 double-check 最佳值分列。统计按提案方向归类，不能替代对补丁实际命中路径的验证。换基准后重新统计，历史经验仍由现有知识库提供。

首次遍历保留方向覆盖。之后对达到目标 75% 的粗筛方向给一次访问优先度补偿，仍遵循连续失败冷却。连续三次未提案会轮换源码做联合审查，最多连续两次后回到方向选择。这里的 75% 是排序启发式，不改变验收条件。

启用 phase_guidance 和 objective_routing 后，新生成的单轮 search AB 计划先跑主场景、SLO 和路由要求的必测项。必测失败时 comparison.json 记录 skipped_optional，缺失的可选指标不能作为通过证据。通过则补齐计划。baseline、double-check 和最终验收保持原流程。冻结输入发生变化时暂停，恢复原输入再续跑。若框架本身已更改，必须恢复原版本或创建新 run。

## 2026-12-16 回放与实测

- run-L20-20261215T143750Z-_17nvwn3 有 32 条结束记录。26 次完成 search AB，6 次未完成可用对比。用其原始 block-01 的 A/B 回执、v8 的 2% 主目标阈值回放，26 次主场景均失败，判定与原结果一致。85 次 B 侧场景中可跳过 59 次，累计 duration 12786 秒。该数字不含启动和预热，也不能预测将来 run 的总加速。
- L20 上对 f4227d7 的 BF16 Linear 做 2D 无 bias 的 torch.mm 替换。两次独立 Runner ABBA 分别为 -0.39% 和 +0.21%，未通过 3% 门槛。第二次仅 decode_attention 两次配对均赢，选择性估算约 +0.23%。两轮均验证四段断点复用。没有端到端吞吐提升结论。

## 设计依据

参考 RedRSI-Serve 的 redrsi_serve/outer_evolution.py 和 workflow_evolution.py 的分阶段反馈与失败冷却，RSInfer 的 .claude/skills/optimize-kernels-with-aka/SKILL.md 和 doc/evaluations/serving-flashinfer-gdn-ablation.md 的契约与归因，atrex-kernel-agent 固定提交的 docs/task-execution.md 和 src/aka/light/tasks 下的提交、测量和导出实现。

## Follow-up on run-L20-20261216T041828Z-vtxovjyc

The AKA adapter warms every shape before timing, then observes native F.linear calls on separate eager inputs. shared_native_linear_eager lists shapes for which all four probes returned the native result directly. This observation is not a CUDA graph dispatch proof. These shapes still participate in all measured thresholds but receive no credit in the selective dispatch estimate. Do not spend a specialization retry solely on a regression already using fallback.

Source review now alternates with routing and reviews each listed caller/provider pair once per incumbent. The prior rule of up to two consecutive reviews is superseded. Serving proposals retain the best isolated result on the current incumbent even when it has fallen out of the recent trial window. GPU contamination messages include the last busy observation, even after recovery.

## Direction budgets and handoff

Task priority is a nonnegative integer, default 0. Larger values go first among eligible paired routes in objective routing. Use priority 100 for the BF16 projection, 20 for packed GDN and 0 for auxiliary tasks. Headroom and performance gates still apply. Legacy max_attempts is ignored. Global trial and model budgets still apply.

A first positive isolated gain or an improvement above the previous best by more than 0.25 percentage points resets stagnation. Two consecutive non-improvements trigger temporary cooldown. The delay grows to eight other trials or declined serving proposals at most. A positive incumbent-local measurement earns a shorter cooldown. Model declines are not measured failures. After three serving leads a declined route can be reconsidered, preserving the previous decline log. A new incumbent has a separate history.

The planner receives same-task evidence and the strongest positive same-source, same-flags and same-scope patch excerpt. Historical code is untrusted input only. The controller owns verification and promotion. Keep one GPU writer and use phase-specific planner roles. Parallel specialist workers are not enabled.

## Two-GPU specialist mode

Keep gpu_count=1. For example, use the following command on a dedicated worker.

    python3 -m rsinfer_tune run local-bench/qwen35-9b-l20-v8/campaign.json --gpu 0 --kernel-gpu 1 --allow-model-code --allow-root-model-code

The coordinator acquires both UUID locks before starting, with no partial lock held during retry. All participating campaigns need a shared lock_dir. GPU 0 owns the serving reference, Nsight Systems profiling, engagement, search, double-check and final measurements. GPU 1 owns NCU, operator ABBA including AKA, and the live control probe. No automatic cross-device fallback. Each role has its own CUDA mask, caches, port range, ownership monitor and clean barrier. The single coordinator schedules dependent GPU stages serially to avoid concurrent host pressure. This is not tensor parallelism or two independent optimizers.

A specialist writes a patch. An independent reviewer prompt uses the shared external model budget and can request a repair before GPU admission. Static checks and numeric gates remain mandatory. See trials/<trial>/review-*.json, model-dialogues, gpu_roles.json, gpu_status.json and kernel-worker/gpu_status.json. Resume with the existing run directory and the same code. UUID assignments are pinned automatically.

Cooperative locks and environment variables are not security boundaries. Unrelated processes can access the cards. The monitor discards contaminated measurements. Do not run untrusted code as root on a shared host.
