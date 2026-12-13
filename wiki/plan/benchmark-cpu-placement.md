# Collector CPU placement 实施计划

## 摘要

按 [调度设计](../design/benchmark-cpu-placement.md) 将已测候选落地到本地源码。满足32物理核与运行时准入时自动采用紧凑布局和Manager CPU wrapper；不满足条件或存在显式设置则保留原策略。

- [x] 将拓扑选择/进程配置迁到 RL，等待默认与启动入口统一在 RL。
- [x] 接入 FastSAC collector 生命周期与 benchmark 共享工具，修复 spawn 导入顺序。
- [x] collector 首次真实采样成功后通知共享调度激活，无任意步数门槛，退出恢复；env无调度包装。
- [x] trainer显式选择Worker调度配置；调度模块无业务role，未传配置的learner不建立该布局。
- [x] 框架 Worker 持有调度会话并兜底清理；算法仅报告采样生命周期事件。
- [x] 针对性测试、真实 benchmark smoke、独立审查。
- [x] 移除compiler stance干预，新guard正常补编译并缓存，不重跑physics/RNG。
- [x] 自动32核、用户覆盖回退与Manager-only C++ wrapper；EPYC默认CLI及200步训练smoke。
- [ ] 长程评估正常补编译与其他native惰性初始化对性能和线程继承的影响。
- [x] 通用 Worker 在 Torch 导入前应用 CPU/NUMA 有效交集，topology 在同一集合内选核。
- [ ] 多 collector/learner 的布局与性能验收；支持各collector独立启用，短程运行验收不等于吞吐或长程质量验收。
