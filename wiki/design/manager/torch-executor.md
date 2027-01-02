# Torch Manager 执行器设计

## 摘要

本文定义 `ManagerBasedRLEnv` 的数值执行器：通用 Torch 批量执行器
（`motrix_env_core.manager.executor.TorchManagerExecutor`）。resolver
（`motrix_env_core.manager.resolver.ManagerProgramResolver`）把 manager 配置
解析为 read plan / layout / ManagerContext / typed term calls 等执行元数据，Torch 执行器
以整批张量按固定语句顺序调度 term；host 生命周期与 term 配置 API 不变。
Torch 是唯一执行器——历史上并存过的 Numba fused-kernel 路径与
`executor="numba"|"torch"` 双执行器切换已经移除。相关背景见
[Manager Runtime 设计](./runtime.md)。

执行方式默认为 `torch.compile(fullgraph=False)`：每个 kernel（evaluate/observe/reset）
编译 term 调度的数值计算；`ctx.rand` 直接调用可 trace 的 Torch 默认随机算子，
不人为建立抽样 eager 边界（observe 按组拆图；进程 OMP 池与图内线程数见下文，
图内线程数与 chunk 由 `MOTRIX_TORCH_COMPILE_THREADS`/`MOTRIX_TORCH_MIN_CHUNK` 控制；
reset 以 dynamic gather-compact 形式编译，见下文 reset 路径）。随机序列的可复现性需在
相同执行模式、Torch 版本、设备和随机调用顺序等前提下验证；不承诺 eager 与 compiled
产生相同随机序列，也不保证跨模式数值差异的固定上限。调试时在显式传入 program、权重及动作、事件、观测 manager 后设置
`compile=False`，回到逐 term eager 执行。

## 解析与执行的分工

环境统一编译 prephysics Write program 后，将 step-event 输出 buffer 一次性绑定到 EventManager；
Executor 通过 manager 的行为接口融合 action processing、step events 和观测发布，不接收散列的回调及配套 buffers。
`apply_action` 完成动作 shape 校验后，先执行到期 interval events，再运行 fused action + step 数值计算；
该 fused kernel 只填输出 buffer。`physics_step` 合并提交 step 状态与 applied controls，再推进物理。
interval 写入不隐式 refresh，action/step 的 Query 仍读取最近一次 refresh 的快照。
所有 Event mode 均禁止 `CtrlTargetsWrite`，包括嵌套参数与函数默认值；controls 仅由 ActionTerm 提供。

回合和仿真重置的数值调度由 `ResolvedResetProgram` 和 `ResetManager` 持有；普通 `ResolvedManagerProgram`
仅包含 step 求值和观测调用，不重复解析或保存 reset hooks/calls。


- `ManagerBasedRLEnv` 组装常驻 `ManagerContext`，持有状态与 manager 的生命周期；context 的 action、command、metric
  映射构建后 key 固定，数值调用只读条目或原地更新 Tensor。`ManagerContext.__post_init__` 在构造边界一次性校验 leaves。
- `ManagerProgramResolver` 借用显式传入的 read views、Query 路由与模型值绑定；build/reset 解析接收
  context、terms、配置和 action layout，不持有环境。它构造 `ManagerLayout` 与 typed call records，
  校验签名注解，不做代码生成或执行器编译。`ResolvedManagerProgram` 将有状态奖励的 `reward_updates`
  与全部奖励的 `rewards` 分开保存，均使用 `TermCall`。`TerminationTermCall` 只额外记录 `time_out`。
- `TorchManagerExecutor` 消费 program、权重及 ActionManager、EventManager、ObservationManager，不持有环境；执行 term 调度，所有写入落回
  host 持有的 Torch 张量缓冲（reward terms/masks/obs/command state/metrics），
  `ManagerBasedRLEnv` 的公共 API 与状态面保持不变。

## 执行器行为

- evaluate 按固定语句顺序调度：`post_physics` 事件（按声明顺序）→ command `update` → terminations（masks、OR）→
  全部 `RewardRuntime.update` → rewards（函数或 `compute` 返回 raw、`weighted = raw * weight * dt`、Σ）→ metrics →
  command `advance`（rewards/terminations 读 pre-advance command state）；
  observe 按 group/term 顺序写 obs 切片。回合重置按 `episode_reset` 事件 → `RewardRuntime.reset` → metrics reset 执行；
  仿真重置按 command `reset` → sim-reset terms 写 compact 行执行。奖励状态复用 evaluate 和回合重置编译入口，见[有状态奖励](./runtime.md#有状态奖励)。
- evaluate 分别按配置顺序枚举奖励和终止调用，以当前位置确定权重和输出列。`ScalarTermLayout.index` 保留列号，供布局查询。
  奖励与终止的分项结果只写入加权奖励矩阵和终止掩码矩阵；原始奖励仅用于当步加权，分项加权值累加为总奖励。
- RNG：term 使用 `ctx.rand.uniform(shape)` / `ctx.rand.uniform_like(tensor)`。
  `RandomSource()` 无构造参数、不持有 generator，分别直接封装 `torch.rand` 与
  `torch.rand_like`，消费相应设备的默认 Torch 随机流；不提供实例或用途隔离。
  训练入口负责根 seed，ManagerBasedRLEnv 构造不调用 `torch.manual_seed`。
- 随机算子编译：没有 `@torch.compiler.disable` 边界。Torch 2.7 数值实验已验证
  该入口可由 `fullgraph=True` trace，但不据此承诺整个 ManagerBasedRLEnv fullgraph 编译成功，
  也不把微基准当作整环境吞吐或 CUDA graph capture 兼容性的证明。
- 常驻 context：prephysics/evaluate/observe/reset 共用 `ManagerContext`，observe 不替换随机流。
  simulator-backed tensor 视图由 read program 原地重写 arena 保持有效，term 实例
  与标量字段即宿主对象本身（无转译层，guard 落在对象 identity 上）。观测噪声
  与 command/reset 抽样共享当前设备的默认流。
  seed 与可复现性边界见[训练随机性与 Seed 所有权](../randomness-and-seeding.md)。
- reset 路径是 **dynamic gather-compact** 设计：显式 `env_ids` 参数携带本 pass 的
  K 个原始环境行号，command reset 另接收对齐的 bool `(K,)` `episode_reset`，区分 episode 与 sim-only reset；
  context/query 输入始终为全批 N 行（通过 `mark_dynamic` 与 `dynamic=True` 请求 reset 符号批宽，
  Torch 的零/单行处理仍可能触发特化，不保证所有 K 共享一次编译）。command `reset` 钩子直接在常驻实例上按 ids
  gather/scatter；sim-reset terms 直接填 `(K, *write_shape)` staging（无
  `stage[ids]` 二次 gather）。term 直接写 backend write buffer 的前 K 行视图，不另外分配
  staging storage，也不复制一次 compact 前缀。`ResetManager.reset_sim` 在 scatter 前克隆有效前缀，
  再 scatter 到原始 `env_ids`，避免乱序行号的源/目标重叠。write buffer 是串行 reset 调用的
  可覆盖 scratch；term 必须完整写入声明输出，异常时不执行 backend，但不提供状态事务回滚。
  reset term 可直接为本 pass 的 compact 行抽样；随机流会推进，但非选中行的
  环境状态保持不变。以下 reset kernel 性能数据为既有测量（2048 envs）：
  K=1 → 0.089ms、K=16 → 0.097ms、K=2048 → 0.275ms（旧的静态全批 masked
  kernel 不随 K 变化，恒 ~0.40ms）。

## 批量 term 约定

`ManagerContext` 中按环境排列的数据保留整批环境轴，常量和共享数据按其自身布局读取：

- Query 绑定的显式 `torch.Tensor` 参数 → `(N, ...)` 张量；`ManagerContext` 无 simulator 数据映射
- `SimModelDeclaration` 常量参数 → 无环境轴的 Tensor 或合法 kernel-data（如 `HeightFieldGrid`），不是任意对象；
  由框架构建期统一解析，执行器不调用模型 resolver 或 backend
- `ctx.commands[name].field` → per-env 字段 `(N, ...)`；嵌套 kernel_data（如
  `motion.clip.joint_pos`）为 shared `(F, J)`，term 自行按 `steps[:, 0]` gather
- `ctx.actions[name]` 是常驻的 `ActionTerm`，可读取其加工状态；`current()`、`previous()` 和 `history(offset)`
  从框架注入的 `raw_history` 读取 `(N, A)` 原始策略动作，不代表执行器目标
- `ctx.metrics[name]` → `(N, 1)` 可写张量
- `ctx.dt` float、`ctx.env_id` `(N,)`、`ctx.sim_reset_requested` `(N,1)` bool

函数签名约定（第一个参数注解为 `ManagerContext`，observation 返回注解为
`torch.Tensor`（`(N, D)`），event 的第二个参数 `env_ids` 注解为 `torch.Tensor`；
显式 Mapping 参数按值类型注解，如 `Mapping[str, torch.Tensor]`——resolver 校验这些契约注解；
标量参数到达时为 Python float，数组参数为张量）：

- reward：返回 `(N,)` float32 张量
- termination：返回 `(N,)` bool 张量；metric 写 `ctx.metrics[name][:, 0] = value`
- observation：返回 `(N, D)` 张量，不接收 `out`；框架先复制结果，再处理 noise/clip/scale
- reset event：前两个运行期参数为 `(ctx: ManagerContext, env_ids: torch.Tensor)`，其余输入和输出
  从完整 args/kwargs 参数树显式绑定；ctx 与 query 参数保持全批 N 行，`env_ids` 为 K 个原始行号，读取时显式 gather；
  `episode_reset` 禁止声明 Write；`sim_reset` 的 Write 叶子为 compact `(K, *write_shape)` 张量，第 j 行对应 `env_ids[j]`，不得二次按原始行号 gather；
  `writes` 或 `sim_writes` 可为普通 Mapping 参数名，不自动注入第三参数。绑定后的映射是 key 固定的
  普通 `dict`，dispatch 原地写入 tensor，不修改映射结构

Command hooks（`update`/`advance`/`reset`）是 CommandTerm 类上的实例方法，
CommandCfg 通过 host `simbinding` property 声明实时 Query，CommandManager 在调用 cfg 前复制并校验快照；
框架绑定到 CommandTerm 的 `self.sim: dict[str, torch.Tensor]` 全批视图，绑定后 key 固定。
CommandTerm 不携带声明，kernel-data 不识别 sim 专用 metadata；共享读取与指标物化、绑定语义不变；
`update` 签名为 `(self, ctx: ManagerContext)`，不注入额外 Query 参数。
`advance` 签名为 `(self, ctx: ManagerContext)`，reset 为
`(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor)`
（resolver 按方法名解析，无标记装饰器）；`self` 就是宿主 `CommandTerm` 实例。
三个 kernel 都在常驻实例和全批 context 上执行，编译图对其 identity 建 guard；reset
直接按 `env_ids` gather/scatter，用与 `env_ids` 对齐的 bool `(K,)` `episode_reset` 限定回合级行为：
True 表示回合级重置（含初始化与显式重开），False 表示仅 sim reset、当前回合继续；
它不等于 `terminated`，也不必然表示上一回合已经结束。
`ManagerContext` 不保存 reset 选择字段。
`ActionManager.process_actions(ctx, actions)` 在 prephysics kernel 内逐项记录原始策略动作并调用 `term.process(ctx, actions)`；
回合重置时 `ActionManager.reset()` 先清空选中行的历史，再调用 `term.reset(env_ids)`。

Query 参数由 resolver 准备为 read key 引用，执行器独立持有 simulator 输入映射并调用
`TermCall.invoke(ctx, ..., sim_states=map, sim_writes=map)`。读写路由映射只用于内部参数绑定，不自动传给数值 dispatch；
command update hooks 同样通过独立输入映射绑定命名 Tensor。event 的所有 mode 都可以绑定
Query 参数，读取最近 refresh 快照且不额外 refresh，reset 仍使用全批输入和紧凑写入。

标量参数（float）以 Python float 传入；字符串参数直接传入。

## 参考 math 模块

- `motrix_envs/.../wbt/mdp/batch_math.py`（张量四元数）、
  `batch_rewards/batch_terminations/batch_observations`（WBT 项的批量数学）
  与 `motrix_env_core.sim.terrain.heightfield_lookup`（共享 float64 地形网格的批量插值，
  或水平平地常数高度）。

## 性能特性

以下为 G1 locomotion（2048 envs、zero actions、100 steps）迁移到单 Torch 执行器时的基准记录，
用于解释当前实现中的若干设计选择：

- **机器对比**。EPYC（192 logical CPUs，双方 16 线程，PASSIVE）：Numba 基线 median 12.99ms
  （157,641 steps/s），Torch 迁移后 median 14.0–14.5ms；breakdown 差距集中在 observe
  （3.31 → 1.85ms）与 reset kernel（0.80 → 0.72ms，Numba 0.19ms），evaluate 反超
  （1.94 → 1.66 vs Numba 1.78）。本机（32 核桌面）已打平：16.99 vs 16.98ms
  （evaluate 0.83 反超 Numba 0.92）。
- **`min_chunk_size` 发现**。图本身已是单融合 kernel；真正瓶颈是 Inductor `cpp.min_chunk_size`
  默认 4096——manager 批量循环（2048×3…2048×84）全部低于阈值，被生成为 `#pragma omp single`
  单线程段（observe 图约 19 段）。修复：`min_chunk_size` 默认 64（env `MOTRIX_TORCH_MIN_CHUNK`）、
  observe 改 per-term 连续缓冲 + 单 kernel 组装、输出张量改为图参数使双缓冲槽
  共享编译图、observe 按 group 拆分独立编译图。
- **进程 OMP 池与图内线程**。192 核 EPYC 上不限制进程 OMP 池时，192 线程的 fork/join 开销
  使 median 劣化到 ~34ms；进程池默认按 batch 封顶
  `min(16, max(8, num_envs // 256))` 线程（`OMP_NUM_THREADS` 显式设置时尊重调用方）。
  池宽扫描（gather-compact 后）：2048 envs 时 8 最优（11.3ms；16/32/192 依次
  11.7/12.9/33.8），4096/8192 时 16 最优（16.9/27.3ms；8 线程分别慢 1%/4%）——
  更大的 batch 摊薄宽池的调度开销。曲线浅，启发式在 2048–8192 全程距最优固定值
  ≤4%。`MIN_CHUNK=64` 在 2048–8192 全程最优。图内编译线程默认跟随进程池
  （env `MOTRIX_TORCH_COMPILE_THREADS` 覆盖）。numactl 在单 NUMA node 上无效。
- **冷惩罚测量**。物理后首个编译 kernel 存在冷缓存惩罚：同段计算重复执行 0.29ms vs 物理后执行
  0.59ms（Numba 因单小并行区天然免疫）。
- **测量适用范围**。以上基准是单 Torch 执行器迁移阶段的记录；`ctx.rand` 的数值
  trace 实验也不是整环境吞吐或 CUDA graph capture 验收，相关结论须单独测量。

## Transition reward and nested metrics

The evaluate kernel publishes the weighted transition reward to `ctx.reward` before command
`advance` hooks. It aliases `state.reward`. Nested kernel-data metrics are initialized to zero
and collected recursively so motion curricula can own their statistics.
