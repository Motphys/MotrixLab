# Collector CPU placement 实施计划

## 摘要

按 [调度设计](../design/benchmark-cpu-placement.md) 将已测候选落地到本地源码。当前是显式 fail-fast 实验功能，不开启生产默认。

- [x] 将拓扑选择/进程配置迁到 RL，等待默认与启动入口统一在 RL。
- [x] 接入 FastSAC collector 生命周期与 benchmark 共享工具，修复 spawn 导入顺序。
- [x] collector 首次真实采样成功后通知共享调度激活，无任意步数门槛，退出恢复；env无调度包装。
- [x] spawn role仅传collector，learner不建立collector布局。
- [x] 框架 Worker 持有调度会话并兜底清理；算法仅报告采样生命周期事件。
- [x] 针对性测试、真实 benchmark smoke、独立审查。
- [ ] 在不重复 physics/RNG 的条件下支持后续 reset shape 的安全编译，解除 fail-fast 训练限制。
- [x] 通用 Worker 在 Torch 导入前应用 CPU/NUMA 有效交集，topology 在同一集合内选核。
- [ ] 多 collector/learner 布局验收；当前仍明确拒绝该组合。
