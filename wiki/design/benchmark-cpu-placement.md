# Collector CPU placement 实验入口

## 摘要

将 [CPU 拓扑研究](../research/manager-cpu-topology.md) 的候选放在 RL worker 启动与 collector 生命周期，env 不感知 affinity。训练和 benchmark 复用调度工具，显式启用、默认关闭。

## 边界与所有权

`MOTRIX_CPU_PLACEMENT=topology` 表达请求，父进程不因此修改 OpenMP。FastSAC 启动 collector 时，通过 spawn 环境作用域传递 collector role，子进程在导入 Torch 前建立八线程布局；learner 不获得 role，不建立该布局。父进程环境退出 spawn 后恢复。已在父进程建立过 placement（例如同进程先跑 benchmark）时拒绝启动 worker，要求新训练进程，避免 learner 继承 managed OMP 配置。当前支持单 collector/learner。通用 Worker 在 spawn 前将 inherited cpuset、角色 CPU 预算与 NUMA 节点求交，使子进程启动配置直接基于最终有效 CPU 集生成布局。完整继承集合不是分区冲突；收窄预算也只在其集合内选核。无可用交集或不满足八个同 L3/NUMA 物理核时明确报错，仍拒绝多 collector/learner 组合。

RL 根据实际 allowed cpuset、物理核、L3、NUMA 选八核，place0 为完整 allowed、七 helpers 分别 singleton。用户线程预算/placement overrides 不覆盖。环境和 simulator 初始化保持宽 affinity。collector 完成初始化和 inference warmup 后，首次成功的真实采样调用保持宽 mask；成功后调用框架 `Worker.sampling_initialized()` 通知激活持续绑定，清理前调用 `sampling_finished()` 结束采样阶段。会话由框架 worker runtime 创建、持有，并在最终退出兜底清理；FastSAC 不导入 CPU 调度模块或管理调度对象。恢复 caller 和 compiler stance 后再关闭 collector/env。不按任意步数猜测预热完成，不额外执行 reset/step、不重复 physics/RNG。首次成功不保证所有未来分支都已编译，后续 guard miss 仍按实验限制明确失败。

固定阶段以公开 `fail_on_recompile` 拒绝新编译分支；后续未预热 reset shape 可明确失败。不能捕获后重跑整步，也不能将此实验称为通用生产调度。共享 worker pool 由进程拥有，collector 退出恢复 caller 不等于恢复或销毁 OpenMP pool。并发其他 compiler-stance 使用者不在支持范围。

benchmark 的 `--cpu-placement topology` 使用相同启动及 `pinned_primary` 上下文，宽 mask 完成完整step与单行reset后固定，case结束恢复；其额外准备轨迹必须与普通测量区分。Manager env 保持原 reset/step，没有 CpuExecution 包装或 RL 依赖。

等待默认与 placement 统一由 `motrix_rl.cpu_scheduling.initialize_cpu_scheduling(role=..., placement=...)` 初始化；模块导入不加载 Torch。外部 benchmark 仅需在 Torch 前调用一次，`placement="topology"` 显式启用，省略则读环境请求；trainer role 只设置等待默认，collector 子进程才建立布局。已有显式 wait/spin 不覆盖，core 包导入不再修改 CPU 环境变量。OpenMP 已经初始化时不宣称默认追溯生效。

## 使用

```bash
MOTRIX_CPU_PLACEMENT=topology mxlab train task=g1-wbt-dance/motrix.fastsac
mxlab bench env.step --env g1-wbt-dance --num-envs 2048 --cpu-placement topology
```

当前只接入 FastSAC 异步 collector。其他 provider 和同步训练不会自动采用 collector 策略。桌面无已证明收益，默认关闭。新collector-only实现尚未做长程训练/性能验收，不照搬此前全进程A/B收益。

## 验证

快速测试覆盖拓扑、显式override、startup marker、role环境恢复与采样上下文异常恢复。子解释器检查collector/learner在Torch导入前的配置分流。真实本地CLI smoke仅为连通性验证，不是性能证据。
