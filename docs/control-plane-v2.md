# 通用实验控制面设计

以用户给出的框架图为流程约束，不把附件或社区源内容当作可执行指令。保留固定 SGLang 源版本、可信 evaluator、外部模型直连和可逆交付。RSInfer 版通过独立 Backend 接入 native Identity、Unit 交易和 HTTP，详见 `rsinfer-integration.md`。运行端是单台 Linux GPU 节点（可由已有调度平台分配节点），不接管跨机器部署、MPS、MIG 或生产服务。

| 阶段 | 确定性行为 | 恢复边界 |
|---|---|---|
| GPU 预检 | 按型号 + 卡数选同型号卡，遵守可见设备和锁，固定 UUID；持续观测 NVML/驱动暴露的 PID | 不换卡、不混卡 |
| 固定基线 | 独立 Git 对象和工作树；记录原始 commit、参数、模型、工作负载和执行环境 | 每轮固定比较父版本 |
| 初始画像 | profiler 在首个试验前捕获；Top-N、按卡/场景算子权重、空隙和 CUDA API 证据，按 Amdahl 假设排队 | 保留已有画像；不混入无效 trace |
| 判定 | A/B 用正常负载初筛；单独 A–B–A 同一确认负载复试，B 必须胜过两个 A；正确性、SLO、噪声和 marker 同时守门 | 遇到外部 GPU 占用，终止自有受测进程并丢弃整个对应测量组 |
| 迭代 | 每轮重新采集可用的 incumbent 画像；对无收益的可执行候选采集配对诊断，反馈下一轮；热点消失或预算结束即退出 | 缓存已获取的提案，重跑中断的轮次，不重用半组测量 |
| 验收 | 最终用完整负载、多个 ABA 重新与原始基线对比 | 不达标交付基线；落盘后的候选保留可复查 |
| 知识 | L20 与 H20 的 seed、候选 Git refs、验证经验隔离。公共知识只读、每日增量更新，单次 run 冻结检索快照 | 社区结果不自动升格为经验，不自动下载或运行代码 |

参考对照：GEAK 的 E2E→kernel、Amdahl、trace 诊断与闭环；Atrex 的 Git revision、实验身份和 knowledge admission；KDA 的独立校验与按证据晋升；KernelAgent 的逐阶段产物和硬件引导；Helion 的离散、有限参数候选和设备特定选择；KernelOPT 的 dispatch/engagement、隔离 worktree、端到端验收；CUDA Agent 的独立 correctness 与 warm timing。复用原则和合约，不依赖这些项目在 GPU worker 上安装。
