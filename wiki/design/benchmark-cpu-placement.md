# Collector CPU 自动调度

## 摘要

[CPU 拓扑实验](../research/manager-cpu-topology.md)的32物理核紧凑布局与CPU C++ wrapper作为大型CPU的自动候选策略。RL worker拥有进程启动与采样生命周期，env不感知affinity；不满足准入条件保留原调度，用户显式设置优先。

## 自动准入

统一入口为 `motrix_rl.cpu_scheduling.initialize_cpu_scheduling(role=..., placement=...)`，模块导入不加载Torch。默认 `auto` 只对Linux、尚未导入Torch/simulator、没有显式线程或placement overrides、安装包带GNU OpenMP且进程尚未加载其他OpenMP运行时的情形尝试启用。sysfs必须能在一个NUMA节点内找到32个不同物理核；SMT siblings不重复计数，优先填充大L3以尽量减少跨L3数量。缺失拓扑、预算不足、平台不支持或已有用户设置时auto不绑核；显式topology请求则明确报错。

place0为完整有效allowed集，其余31个helpers为singleton。设置32线程预算并仅在Manager CPU `compile_options`启用 `cpp_wrapper=True`，不设置全局 `TORCHINDUCTOR_CPP_WRAPPER`，避免改变GPU policy的编译或要求额外CUDA toolkit。用户显式global wrapper取值保留。

## Worker与生命周期

父trainer只设置现有等待默认，不建立collector布局。spawn前通用Worker将inherited cpuset、角色CPU预算与NUMA约束求交；collector在导入Torch前基于该集合应用布局，learner不获得collector role。已配置placement的父进程不能再spawn worker，要求fresh训练进程。自动模式仅为单collector/learner接入，其他拓扑保留原策略；显式topology多角色请求拒绝。

collector完成初始化与inference warmup后，首次成功真实采样保持宽mask；随后通过框架生命周期事件持续固定primary。会话由Worker创建、持有、清理；退出先恢复caller和compiler stance再清理env。没有固定步数门槛，不额外执行reset/step，不重放physics/RNG。

采样期间使用公开 `eager_on_recompile`：命中缓存继续编译执行，未命中在本次调用内eager，不启动Dynamo编译或捕获后重跑整步。动态reset通常复用symbolic graph，但0/1等特化路径可能走eager。未命中分支可能长期eager并影响性能；也不能把禁止Dynamo编译理解为禁止所有第三方native惰性初始化。共享OpenMP pool不随env关闭销毁，并发切换compiler stance不在支持范围，多OpenMP库文件准入也不证明运行时隔离。

benchmark复用同一初始化与primary上下文，额外宽mask执行完整step与单行reset后固定；普通吞吐与独立profile预热口径见研究记录。

## 使用与关闭

```bash
# 自动选择；小型CPU保持原策略
mxlab train task=g1-wbt-dance/motrix.fastsac
mxlab bench env.step --env g1-wbt-dance --num-envs 2048

# 在新进程中关闭自动绑定
MOTRIX_CPU_PLACEMENT=default mxlab train task=g1-wbt-dance/motrix.fastsac
mxlab bench env.step --env g1-wbt-dance --cpu-placement default

# 要求启用，不满足条件则报错
MOTRIX_CPU_PLACEMENT=topology mxlab train task=g1-wbt-dance/motrix.fastsac
```

等待默认仍为bounded spin 10000，已有显式wait/spin不覆盖。core导入无启动配置副作用。只接入FastSAC异步collector，不能把局部env.step收益当作全部训练框架收益。

## 验证与限制

测试覆盖稀疏cpuset、SMT、多cache/NUMA、32核预算、auto回退、显式优先、spawn环境恢复和eager cache miss不编译。EPYC自动入口benchmark与200步训练smoke已执行；这不是长程训练质量或端到端性能验收。新的自动策略仍需监测后续任务/运行时兼容性。
