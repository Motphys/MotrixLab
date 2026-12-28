---
name: optimize-motrixlab-training
description: 诊断和优化 MotrixLab 端到端训练性能时使用。异步训练先判断 collector/learner 瓶颈，collector 优先使用 mxlab bench env.step 分阶段定位并检查 Manager 编译图，learner 检查 torch.compile 与 CUDA Graph 的覆盖和效率；NVIDIA GPU 使用 Nsight 分析实际计算热点。通过正确性验证和真实训练 A/B 验收，不预设固定任务、硬件或最佳参数。
---

# Optimize MotrixLab Training

核心原则：**先定位当前 pipeline 瓶颈，再优化关键路径；编译或局部提速不等于端到端提速。每轮显著优化后重新判断瓶颈。**

先读适用的 `AGENTS.md`。算法改动遵循 `extend-motrix-rl`，Python 实现遵循 `motrixlab-code-style`；涉及仿真 API 或模型时使用 `motrixsim`。

## 1. 建立基线，判断优化哪一侧

- 记录实际源码、硬件/软件版本、有效配置和竞争负载；固定环境数、batch、horizon、UTD、更新次数及物理设置。
- **异步训练**：先通过同次运行的供给/消费速率、learner 等数据、collector 等空位和队列积压，判断瓶颈在 collector、learner，还是共享资源/同步争用；优先优化瓶颈侧。
- **同步训练**：采样和学习通常都贡献迭代耗时，两侧都可优化，按实际耗时和潜在收益排序。
- 不凭队列深度或 GPU utilization 单独判断。存在背压时，collector 成功发布速率不是它的独立供给上限。
- 默认使用框架自动线程预算；只有匹配实测证明更快，才手动覆盖线程数或 affinity。

## 2. Collector：先测 env.step，再检查热点编译图

- 优先使用 **`mxlab bench env.step`**，启用 `--breakdown` 查看阶段开销分布；运行前查看当前 CLI 帮助，使用实际任务、backend 和环境数。
- 区分 physics、状态读写、transition、reset、observation 等成本。孤立 env benchmark 用于定位，真实 collector 还包含 policy 推理、传输和队列等待，需回到训练中验证。
- **推荐任务优先使用 Manager API 开发**，复用框架的生命周期、阶段计时和数值 kernel 编译机制；不要为优化而另造 step/reset 流程。
- 对 Manager API，重点检查热点对应的 action/prephysics、evaluate、observe、reset 等编译 kernel：是否有 graph break、反复重编译、GPU 标量回读/数据依赖 Python 分支，以及重复计算、临时张量或低效融合。
- “已开启 compile”不代表图高效；结合实际 FX/AOT、生成代码和运行时间验证。把图内数值计算与图外 simulator 读写、reset 调用分开。
- 若 physics 占主导，先核实模型、接触、solver、dt/substeps 和后端调度。降低物理精度属于取舍实验，不计作等价代码优化。

## 3. Learner：检查编译/图捕获，再用 GPU trace 定位

- 拆分 ingest/replay、WM、actor forward/backward、critic、优化器及同步等待，确认热点是否充分利用 **`torch.compile` 和 CUDA Graph**。
- 不只看是否启用：检查编译边界、graph break/重编译、图外小算子、重复计算、host-device 同步和 stream 依赖；避免为了 capture 改变更新顺序或模型版本。
- **NVIDIA GPU 推荐使用 Nsight Systems 分析实际 GPU 计算和调度瓶颈**。先看 pipeline/整图，再按需要短时间采集 graph node 级活动，定位具体 kernel；必要时进一步分析单 kernel。
- 区分 CPU 提交、GPU 排队/依赖等待与 GPU 执行。长 host scope 不等于该函数的 GPU 计算昂贵；留意 autograd 工作线程及异步 graph replay，无法可靠归属时明确未知。
- 嵌套 scope、重叠 streams、graph/kernel 区间不可直接相加；活动覆盖率不是 SM occupancy，profiler 下的吞吐不代替正常训练吞吐。其他 GPU 后端使用适用的分析工具，不套用未经验证的 NVIDIA 结论。

## 4. 最小改动，保护正确性

每个候选写清：**瓶颈证据 → 优化假设 → 最小改动 → 必须保持的不变量 → 验证方法**。

- 优先消除无消费者的工作、不必要同步、重复计算/搬运和低效梯度组装；复用框架机制，不先添加配置变体或自定义 kernel。
- 数值改动检查输出、loss 和相关参数/输入梯度；状态改动检查更新顺序、冻结/reset 和 checkpoint 恢复；异步改动检查存储所有权、复用/释放与 stream/event 顺序。
- 随机实现按需求保护序列或分布，不为旧 RNG 兼容保留无用计算。遇到浮点差异，保留失败证据并用高精度 reference/完整路径诊断，不只放宽容差。

## 5. 端到端验收与收敛

- 正确性通过后做局部测量和相同预算的真实训练 A/B；有希望的结果交错/反向顺序复测。集成后用普通生产入口再验，不依赖 study patch。
- 分开报告启动、稳态和总耗时，不混用冷/热缓存或外部/训练器时钟。不同阶段的收益不累加；改 batch、物理精度或数据/policy lag 的实验单独标注。
- 效果可能受影响时，用固定评估协议验证；单 seed 结果不等于统计无退化。
- 结合收益、启动/内存和维护成本决定是否保留。清理无收益候选、重复实现和临时开关，保留负面结果证据；随后重新定位 pipeline 瓶颈。

## 结果输出

| 候选 | 瓶颈证据 | 正确性验证 | 局部结果 | 端到端结果 | 结论/限制 |
|---|---|---|---|---|---|

明确当前生产基线、实际落地改动和未验证边界。不把分析完成表述为优化已落地，不宣称证明了全局最优。
