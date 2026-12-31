# Manager Runtime 设计

## 摘要

`ManagerBasedRLEnv` 是基于 `ArrayRLEnv` 的 Torch 张量前端，使用配置声明 action、command、observation、reward、termination 和 reset，
数值执行由通用 Torch 执行器按整批张量调度（见 [Torch 执行器设计](./torch-executor.md)）。它保持现有环境公共契约：action、
observation 和 episode 状态使用 torch 张量，仿真通过 backend-neutral 的 `SimBackend` 访问。

通用验证任务使用 `ManagerBasedEnv`，与 RL 前端共享 `ManagerRuntime`。两种上下文、控制器接口及重置规则见[环境分层](../environment-layers.md)。

本文集中说明 Manager 的运行时边界、构造与生命周期、term ownership，以及执行和性能约束。任务配置接口见
[编写 ManagerBasedRLEnv 环境](../../../docs/source/zh_CN/user_guide/tutorial/building_envs/manager_env.md)，仿真后端边界见
[SimBackend](./sim-backend.md)。

## 1. 运行时边界

```text
ArrayRLEnv lifecycle
  ├── action terms（kernel-data，prephysics 中执行 process）
  ├── SimBackend.step / read program（backend）
  ├── ManagerKernels（Torch executor，整批张量调度）
  ├── observation / reward / termination outputs
  └── partial reset（host + backend + reset kernel）
```

`ManagerBasedRLEnv` 与 Direct 环境共享 `ArrayRLEnv` 生命周期，不是新的数据 backend：

- `ManagerBasedRLEnv` 继承 `ArrayRLEnv`，registry 将其归类为 Torch 张量前端；
- `DirectRLEnv` 和 `ManagerBasedRLEnv` 都通过 registry 的 `sim` 参数选择 `SimBackend`；未指定时使用注册的默认 backend。
- `motrix_env_core` 的 Manager 代码不得 import 具体 simulator 类型；
- MotrixSim 对象、backend handle、Python 容器和 `info` 字典停留在 host 边界；
- term dispatch 只接收固定的 `ManagerContext` 视图和 flat tensor/scalar leaves（整批张量）。

`ManagerKernels` 汇集 prephysics、evaluate、全批观测发布入口及运行期 reward weights；回合和仿真重置的数值阶段由 `ResetManager` 分别执行。
`TorchManagerExecutor.kernels()` 构造该集合，环境通过 `_manager_kernels` 持有。
它不同于 resolver 输出的 `ResolvedManagerProgram`，后者描述已解析的 context、布局与 term 调度。

Manager 不是完整的 `step()` 替代品，也不编译物理推进。物理时间只由 control/training loop 推进一次，reset 不推进物理。

## 2. 配置到运行时

### 任务配置组装

内置 Manager 任务以完整配置工厂组装 actions、commands、observations、rewards、terminations 与 events。
工厂显式接收机器人、地面、足部选择及控制周期等真实共享输入，在构造配置时绑定 Selector 和模型声明，
不从终止项反向推断其他配置组的资源，也不在环境配置的 `__post_init__` 中覆盖调用方提供的 term 参数。
简单数值项使用 `FuncObservationCfg`、`FuncRewardCfg`、`FuncTerminationCfg` 与 `FuncEventCfg`，
同一工厂复用一致的目标选择；确需资源构建或自有状态的 Command / Action 配置与 runtime 保留类式实现。

任务变体在完整基础配置上只覆写实际差异。更换地形和出生范围不隐式丢弃其他随机化事件；
显式关闭的 term 使用 `None` 或从对应配置字典移除。布局、权重、观测后处理与历史、指标及数值函数的
兼容语义不因配置形式改变；涉及行为修复时使用独立的回归断言说明预期。


`ManagerBasedEnvCfg` 声明通用任务。训练时使用其子类 `ManagerBasedRLEnvCfg`，由 `RLManagerRuntime` 在通用构建流程中装配回合相关项。

```text
ManagerBasedEnvCfg / ManagerBasedRLEnvCfg
  -> normalize manager groups
  -> create concrete terms
  -> canonicalize kernel-data dataclass terms
  -> compile model/read/write/reset programs
  -> construct ManagerContext layout
  -> bind executor dependencies; specialize lazily on first execution
```

配置只描述 term 及其参数，不保存 environment-local 的运行期数组。每个 concrete term 在环境构造时创建并 canonicalize 一次；
Manager 持有该 canonical instance，host lifecycle 和 compiled kernel 共享同一份 backing arrays。

Manager group 的顺序是行为契约的一部分：action slice、observation layout 和 term 执行顺序均由配置映射顺序决定。配置字段支持普通
`dict` 或对应的 typed group，但归一化后必须得到稳定的有序映射。

### Shared Data：环境实例内的共享数据

多个 term 需要同一份任务数据、但这份数据没有独立调度需求时，用 `shared` 声明。例如，编码器零偏在构建时按环境和关节采样一次，Observation 在测量值上加偏差，Action 从控制目标中减去同一偏差。两者必须使用相同的关节顺序、单位和样本。偏差不属于原始动作历史，不需要空 Command，也不是仿真模型的名义参数。

**声明与构建**

从 `motrix_env_core.manager.shared` 导入 `SharedDataCfg` 和 `SharedData`。配置字典中值为 `None` 的条目不参与构建。

- `ManagerBasedEnvCfg.shared` 是按名称组织的 `SharedDataCfg` 配置，默认空。配置使用 `@configclass`；同一个映射可以混用两种工厂返回值：单个 `torch.Tensor`，或继承 `SharedData` 的任务自定义 frozen dataclass。具体工厂标注实际返回类型。`SharedData` 只标记结构化数据边界，没有 `update`、`advance` 或 `reset` 方法。运行时字段遵守现有 kernel-data 契约，不保存宿主、后端、配置对象或随机数生成器。
- 单个量直接用 `ctx.shared["encoder_bias"]`，相关字段按组用 `ctx.shared["physics"].kp`。名称固定对应一种返回类型，不自动包装、解包或展平。构建边界先检查条目类型：Tensor 直接作为叶子，结构化条目按现有 kernel-data 规则递归校验；不放宽通用校验器对根对象的限制。裸字典、列表、标量不作为共享条目的顶层返回值。
- `ManagerBasedRLEnv` 在模型编译后、Command 构建前，按配置名各构建一次。所有共享工厂看到的 `shared`、`commands`、`actions` 均为空；只使用显式配置和构建参数（如 `num_envs`、`seed`），不读取 `ctx.model`、不解析 Selector、不依赖其他共享项。整个集合校验成功后再交给消费者；错误定位到 `shared.<name>.<field>`。不同环境实例不得复用可变存储。
- `BuildContext.shared` 和 `ManagerContext.shared` 均为 `Mapping[str, torch.Tensor | SharedData]`，默认空。先完成 kernel-data 校验和必要的规范化，再发布同一批对象；后续绑定不能替换已借出的 Tensor。工厂可以按具体类型检查依赖并仅保存需要的 Tensor，数值回调按固定名称读取。映射不提供动态注册、懒加载或按名称隐式构造。

**存储与写入**

| 数据 | 构建时所有者 | 运行时写入者 | 读取者 |
|---|---|---|---|
| 编码器零偏 `(N, J)` | 校准配置工厂，按任务约定的关节顺序采样 | 无 | Action、Observation |
| 启动时抽取的物理参数 | 随机化配置工厂 | 无 | Reset Event 按 `env_ids` 读取并写入仿真 |

`shared` 保存的是当前值，不是每步快照。结构、字段引用和 Tensor 布局在发布后固定；frozen 只约束字段赋值，不保护 Tensor 内容。默认只读。若任务需要更新某字段，必须指定唯一写入者和既有执行阶段，原地更新，其他 term 只读。框架不推导依赖顺序、不增加调度点、不自动清零或重采样。Episode reset 和 sim-only reset 默认均保留数据；若要在回合开始时重采样，可由 `episode_reset` 事件在首次消费前原地更新相应的原始环境行。启动随机化不需要额外 reset 回调。

**范围与验收**

- `shared` 只保存任务自建的共享数据。静态常量仍用显式参数，仿真读写走 Query/Write。`ActionManager` 管理原始动作历史；滤波等加工状态由动作项持有，其他项可通过 `ctx.actions[name]` 读取。
- 验证同一实例内构建期和运行期读取同一份存储，独立实例之间不串写；用非零偏差验证观测和控制方向相反，局部回合重置和仿真重置后仍对应原样本。检查非法字段诊断、空配置兼容性，以及 eager 与整图编译下读取的一致性。
- 独立构建 Context 的执行路径不能假定真实环境的映射可直接复用。例如想象 rollout 的批量和样本来源不同；在定义采样或复制规则前，`ImaginedTask` 对非空共享配置明确报错，而不是用空映射或重新采样静默替代。

## 3. 生命周期

### 初始化

`ResetManager` 持有回合重置和仿真重置两个编译入口、持久写入 buffers 和 backend reset program。`reset_episode(episode_ids)` 执行回合事件、奖励与观测私有状态重置和指标归约，`reset_sim(env_ids, episode_reset)` 按 command hooks → 紧凑 term 输出 → scatter → backend 提交执行，不接收整个环境或外部 kernel，不负责 action/observation history 或回合计数。首次 command 派生数据更新由环境的 command 调度阶段执行，不属于 ResetManager。

观测布局不参与状态 reset 的依赖链。构造只准备 terms、与观测宽度无关的 context、command hooks 和 sim-reset calls；首次 `env.reset()` 全量重置环境、刷新 simulator reads 并更新 command 派生数据，再真实调用原始观测函数推导 `(N, D)`。布局建立后分配输出与 history、装配完整数值执行路径并发布首帧。不增加额外 reset。后续 `env.reset()` 复用观测规格、buffers 和 kernel。

首次显式初始化必须调用无参数的 `env.reset()`；若直接调用 `step()`，框架先自动全量重置。随后 `env.reset(env_ids, sim_reset_ids=...)` 返回全批 `ArrayEnvState`，仅为回合重置行清零 `episode_steps` 并发布首帧，保留 `common_steps`，其余行追加一次观测但不推进物理或回合时钟。仅重置仿真时须显式传空的 `env_ids` 张量，不发布新观测。

`observation_spec`、`observation_groups` 和公开 `state` 仅在初始化完成后可读；提前访问明确报错，不自动初始化，也不返回空规格。算法和 adapter 在 `env.reset()` 返回后构建网络、normalizer 与 replay。FastSAC/SKRL wrapper 的构造不初始化环境；其 `reset()` 调用 `env.reset()`，owner 在读取规格前显式 reset，不缓存或特殊消费首帧状态。APPO collector 则只消费 worker 已初始化的环境。ArrayRLEnv 在 reset 后、获取 state 前提供 `_finalize_initial_state()` 阶段，Manager 在其中建立首次观测布局，子类可在基类完成后绑定依赖该布局的组件；构造函数不提前调用子类生命周期钩子。

观测构建分为四步：`assemble_observation_terms()` 创建原始 `ObsTerm`；
`resolve_observation_calls()` 使用 Query 路由与 `sim_model_params` 解析参数，得到 `ObservationTermCall`，不执行 dispatch；
`sample_initial_observations()` 使用已解析 calls 和当前 `sim_states` 采样首帧，推导维度、校验 history 与后处理配置，返回条目和首帧；独立的纯布局推导使用 `create_observation_groups()`；
program resolver 根据条目生成布局并复用 `entry.call`，不重复解析参数。

环境首次采样在 `no_grad` 中进行，按实际帧消费随机数并执行 noise/clip/scale，复用该帧发布首帧。仅需推导布局的独立调用方可在保存/恢复 Torch RNG 的范围内探测无状态函数，不支持对有状态观测做纯形状探测。

1. backend 构造并完成 scene 编译，在 model 编译前读取、复制并校验一次各 `ActionCfg.simbinding` 声明快照，不构造 Action runtime；
2. 从快照与函数式 params 收集模型依赖并编译 model；
3. 构建并发布 `shared`，创建 Command terms 并物化指标，再按声明解析各动作项的模型 Tensor。
   `ActionManager` 对每项先调用 `cfg.action_space(model=model)`，再由 `build_action` 校验返回的 `Box` 非空、一维且 dtype 为 `float32`。
   `build_action` 调用一次 `cfg(ctx, model=model)`（`ctx.actions` 为空、`ctx.commands` 完整），取得 `ActionTerm`，并在发布前绑定 `raw_history`；
4. 验证动作项的 kernel-data，构建其余数值项并按声明绑定实时读写视图；
5. 环境组装并校验 `ManagerContext`；resolver（`ManagerProgramResolver`）仅接收显式依赖，构造 layout、read plan 和
   per-term-kind typed call records：term dispatch 以签名校验（`inspect` + 类型标注），不做任何
   代码生成或 dispatcher 编译；
6. Torch 执行器借用 program、权重及动作、事件、观测 manager，不持有环境，按元数据调度；首次真实调用完成惰性 specialization。

### Step

1. `apply_action()` 完成 action shape 校验后，先执行到期 interval events；随后 Manager 按 action layout 切片，
   fused pre-physics kernel 依次执行 process → step events，填入合并 write program 的 buffer；
2. `physics_step()` 在启用延迟时推进一次 control history，将 step 状态写入与 applied controls 合并提交；
3. backend 通过 `backend.step(sim_substeps)` 推进物理；process 每控制步一次，不是每 physics substep 回调；
4. read program 刷新 simulator snapshot；
5. Torch 执行器按 `post_physics 事件 → command.update → termination → 所有 RewardRuntime.update → reward 求值 → metrics.compute → command.advance` 调度；
   reward 可读本转移的 `ctx.terminated` 和 `ctx.truncated`，各数值项接收整批输入；
6. `ArrayRLEnv` 将引擎错误并入 `terminated`，更新回合步数，再处理 done/sim-only reset；
7. 切换观测 buffer，求值并发布一次整批观测；结束行发布新回合首帧。`state.metrics` 是常驻活视图（kernel 原地写），跨步持有走 `process_metrics()` 归约快照。

### 有状态观测

`ObservationTermCfg` 为每个声明独立创建冻结的 `ObservationRuntime` dataclass，返回 `ObsTerm(runtime, kwargs=...)`。`reset(ctx, env_ids)` 只清理私有状态或重采样标定值。`compute(ctx, ...)` 与普通函数项一样，只接收整批输入，采样并返回 `(N, D)`。首帧由 `reset` 初始化的私有状态识别。普通函数项仍用 `FuncObservationCfg`，不接收行号。

- 首次全量重置在仿真读回和 Command 派生更新后采样，直接用该结果推导布局并回填历史。重复读取已发布结果不再执行采样或后处理。
- `ObservationManager` 在自动重置和仿真读回之后只发布一次全批观测。新回合行用首帧回填历史，其他行追加一帧。仅重置仿真不清除私有状态或回填历史。显式局部回合重置也执行一次全批采样，未重置行的传感器状态和噪声可能改变。
- SuperMimic 的 imagined task 无法从单帧重建观测私有状态，构建时拒绝这类配置。

### Independent metrics

`MetricsManager` owns the shared export mapping and name-conflict checks for term-owned metrics, independent metric outputs, and reserved termination display names. The environment creates the container before command construction, calls `register()` / `reserve()` during manager assembly, then `build_terms()` once actions and commands are available. Registration borrows existing tensor storage; it does not copy or take over the producing term's runtime state. The environment only coordinates construction and lifecycle calls, without maintaining a second metric namespace.

`ManagerBasedRLEnvCfg.metrics` declares independent diagnostics with `FuncMetricCfg(func=..., params=..., reduce=...)`. Each function returns one `(N,)` Tensor and reads the same bound simulator snapshot and borrowed action/command state as the other numerical terms. Model and runtime query dependencies use the existing resolver; metrics do not receive an environment or advance another term. Sampling runs once per control transition after rewards and before command advancement, so target-related metrics still refer to the target evaluated by that transition. No extra simulator refresh or physics-substep callback is introduced.

`reduce` selects an episode's `mean`, `sum`, `last`, or `max`; values are not multiplied by reward weights or `dt`. The framework owns the latest-step values and per-lane accumulators. `MetricsManager.reset(env_ids)` runs on real episode resets before command state is reset: it summarizes lanes with at least one sample and clears only those lanes. Initialization and zero-step resets do not count as episodes. Explicit early episode resets summarize the sampled partial episode; simulator-only resets leave episode statistics untouched. There is no separate publication flag or second sampling pass.

The existing `state.metrics` live view exposes fixed `step/<name>` buffers. `state.episode_metrics` separately exposes this transition's ended-episode results as `EpisodeMetricBatch(total, count)` with full-batch tensors and original configuration names. Real episode reset stages the selected rows' reduced values before clearing their current-episode accumulators; no cross-environment reduction or scalar extraction occurs. These results are borrowed read-only views, valid only until the next step or reset. Each step or full `env.reset()` starts a new metrics boundary. Selected resets accumulate results at the current boundary; consume `state.episode_metrics` once after the last selected reset, before the next step or full reset.

Each collector owns a public `MetricBuffer` outside the environment. Immediately after every step, and before another step/reset can reuse the backing tensors, it calls `buffer.record(state.episode_metrics)` to copy or add into owned tensor storage. At the actual logging boundary it calls `buffer.collect(state.process_metrics())`. Only collection reduces across environments, creates `CollectedMetrics(gauges=..., episodes=...)` host snapshots and drains that buffer's completed episodes. `MetricSummary(total, count)` totals add one configured reduction result per completed episode; count counts episodes, not timesteps. Zero-count metrics produce no episode summary. Names ending in `/sum` or `/count` remain literal names, never metadata.

There is no consuming collection method on the environment. `state.process_metrics()` remains a non-consuming gauge snapshot, unfinished episode accumulators remain environment-owned, and completed-but-unlogged episodes belong to the collector buffer. The shared `merge_collected_metrics()` keeps newer gauges and adds episode totals/counts without modifying either input. Collector queue replacement must merge summaries rather than discard unconsumed episode data. Algorithm-specific code owns scheduling and transport, not episode arithmetic.

At the logging boundary, `env_metric_values()` maps environment episode names to `env/episode/<name>` and retains their `MetricSummary` values alongside ordinary gauges. The general `MetricsSink.record()` accepts scalar samples, iterables, and summaries without knowing their source. Each output window adds summary totals/counts and computes their mean only at scalar output, independently of the gauge mean/last policy. A key keeps one input kind within a window. Accumulators do not infer aggregation from key suffixes or average report means. SKRL's own write boundary follows the same episode-count weighting before passing scalar values to its third-party writer.

Collector-owned `CollectorMetrics` composes episode return/length tracking, completed environment metric buffering, and reward-term windows. One `record_step()` consumes the original transition reward, done mask, reward breakdown, and borrowed episode metrics. Reports retain independent drains for environment metrics, reward terms, and completed return/length samples: publication schedules and transport remain algorithm-owned. Reset discards unfinished return/length trajectories without consuming completed observations. No collector metrics object owns an environment or advances simulation.

Third-party backends that already track total returns and lengths use shared environment diagnostics without creating a second return tracker. Reward diagnostics preserve their existing instantaneous range and per-reset-batch episode range/mean semantics; these are distinct from equally weighted environment episode summaries. Device conversion and third-party tag formatting belong to the adapter, not the framework's accumulation arithmetic.

Term-owned `metric()` fields report state owned by commands. Independent metric functions can read action and command state without duplicating its ownership. Nonfinite samples are not silently replaced with zero: task diagnostics must explicitly define their own validity handling.

### 事件模式与参数绑定

`ManagerBasedEnvCfg.events` 支持 `dict[str, EventCfg]` 或继承 `ManagerEventsCfg` 的 typed config group，
归一化保留声明顺序。任务通过 `events` 统一声明事件，不另设重置配置组。
每个配置通过 `mode` 选择触发方式：`mode="interval"`（默认）指定严格为正且有限的
`interval_range_s=(low, high)`，按独立采样的每环境 deadline 触发；`mode="step"`
在物理推进前、`mode="post_physics"` 在物理推进并刷新快照后，每控制步各全批执行一次；`mode="startup"` 在实例首次初始化时全批执行一次。
`episode_reset` 和 `sim_reset` 分别按回合重置行和仿真重置行触发，见下文。只有 interval 使用 `interval_range_s`。
所有模式都允许仅更新任务状态；`episode_reset` 和 `post_physics` 禁止声明 `SimWrite`。重置流程本身仍执行 simulator reset。自定义配置构造
`EventTerm(dispatch, *args, kwargs={...}, mode=self.mode)`；函数式配置在 `params` 中声明依赖。
调度模式以 `EventCfg.mode` 为准，由 manager 绑定到运行期 descriptor。
不使用 Numba 或 `@dispatch`。`EventTerm` 是普通 descriptor，通过普通构造赋值
持有 dispatch、完整 args/kwargs 参数树和触发模式；有仿真写入的事件在参数树中显式声明 Write，
不保存第二套写声明。框架统一收集写入并复用编译计划。
`ManagerContext` 由环境的 resolved program 持有，每次通过
`EventManager.apply_interval(ctx, dt, sim_states=map)` 显式传入；事件管理器不保存构造或执行 context。
step 模式事件由 pre-physics fused kernel 驱动（见下节），context 同样来自 resolved program。

`FuncEventCfg(mode="post_physics", func=event, params={...})` 沿用 `event(ctx, env_ids, **params)`，
`env_ids` 为全批 `ctx.env_id`。框架按声明绑定输入，Query 读取本步物理推进后刷新的快照。
这些事件在现有 evaluate kernel 开头按声明顺序执行，可原地更新 `ctx.shared` 中由该事件负责的张量，
供同一步的 `CommandTerm.update` 和后续数值项读取。初始化、重置和额外观测均不触发这些事件。

Startup 在首次读取仿真快照后、首次 command reset 前按声明顺序 eager 执行，写入全批输出。
所有 startup 事件共用阶段开始时的仿真读取快照。事件之间不刷新快照，因此后续事件不能通过 Sim Read 读到前序事件刚写入的值。
需要共享中间结果时，可通过 `SharedData` 传递，或将相关计算合并到同一事件中。
若有仿真写入，阶段结束后统一刷新快照，供首次 reset 读取。

后续回合和 sim-only reset 不重跑 startup。reset 先将选中环境的 DOF 状态和执行器控制恢复到后端默认值，再应用声明的写入。
初始关节姿态应由 `sim_reset` 事件设置。mocap 物体的位置和旋转不会自动恢复；要恢复完整位姿，需显式写入两者。

Manager 的 reset 保留当前物理参数 override，不回放 startup，也不自动撤销 interval/step 修改。需要恢复名义值或重新采样时，由 `sim_reset` 事件显式写入；若要恢复被覆盖的启动样本，任务需自行保存基线。
直接调用 `SimBackend.compile_writes(..., reset=True)` 编译的写程序默认在执行时清除 override。`reset=False`（默认）时不执行重置，`reset_overrides` 不生效。

所有 Event mode 均禁止在参数树中声明 `CtrlTargetsWrite`，包括嵌套参数与函数默认值；
执行器 controls 仅由 ActionTerm 声明和填写。

Observation、reward、termination、event 配置由框架直接调用 `cfg(ctx)` 创建数值 term，不经过
`build_term`，也不提供 `model_inputs()`。模型 Input 在函数式 `params` 或 native term 数值参数中
声明，由框架收集、解析并绑定为 Tensor 或合法 kernel-data。模型编译查询唯一来自函数式
`params`（含嵌套 Mapping 与函数默认参数）和 Action `simbinding` 构建快照中直接声明的
`ModelQuery`，由框架在环境构建时收集并按声明值去重。普通 `SimModelDeclaration` 只读取已编译 metadata，
不通过方法隐藏查询依赖；框架不提前执行数值工厂探测依赖，也不增加第二套查询声明或 alias。
`ActionCfg.simbinding` 是动作项声明仿真依赖的唯一入口，默认返回 `{}`。框架在模型编译前读取、复制并校验一次声明快照，要求非空字符串键和合法声明；收集与绑定复用同一份快照。
`ActionCfg.action_space` 和 `ActionCfg.__call__` 接收同一份只读 `model` 映射，只包含该项按键声明的模型输入，无模型依赖时为空映射。工厂将运行期需要的值显式保存在项上。
`ActionTerm.sim` 只绑定实时 Query 和显式 Write 的全批 Tensor，绑定后 key 固定。动作空间由宿主处理，不进入 kernel-data。
`CommandManager` 直接调用一次 `cfg(ctx) -> CommandTerm`，随后物化指标并验证 kernel-data，不通过 Input resolver 或 identity cache 构造 command，也不向配置注入 kwargs。`EventManager` 直接调用 `cfg(ctx)`，不提前执行自定义事件工厂。
环境持有唯一的已解析模型输入表，Action 与后续数值 term 共用按声明值去重的绑定结果；BuildContext 仅传递构建信息，不持有解析缓存或提供 resolver。
MDP 不手动解析 Input/Selector；实时信号直接声明 Query。
具体类型与边界见[构建期实体选择与 Sim Query](./typed-sim-inputs.md)。
静态地形通过 `sim.model.TerrainHeightQuery(selection=GeomSelector(entity=None, names=...))` 绑定 `sim.terrain.HeightFieldGrid`，
同一声明同时承担 ModelQuery 编译依赖与 SimModelDeclaration 解析；不进入实时 read program。
reward 与 walk state reset 均在 `params["heightfield"]` 中直接声明同一 Query，
不通过任务专用整体参数 Input 中转。共享 float64 网格、常数平地与 `heightfield_lookup` 都属于只读 sim
事实，reset/reward 只负责消费。backend 自动识别水平 plane 或 world-aligned height field；
模型配置声明 ground geom，数值层不读取模型。MotrixSim 仅按静态根地形 local pose 提取坐标，
不合成父级世界变换或支持任意旋转 height field，见[地形高度数据](./terrain-data.md)。

无需自定义配置 factory 时，可使用
`FuncEventCfg(func=event, params={...}, mode="sim_reset")`；也支持其他事件模式。
函数签名为 `event(ctx, env_ids, **params)`，前两个运行期参数由框架提供，不可在 `params` 中覆写。
命名参数、keyword-only 参数及省略的默认值均在构造 runtime term 时绑定。参数支持标量、标量
tuple、tensor、kernel-data dataclass 与嵌套字符串 key Mapping；Input、Query 与仅 event 允许的
SimWrite 叶子由框架绑定。Mapping 参数需按值类型注解，如 `Mapping[str, torch.Tensor]`；更深层
Mapping 同样逐层注解。Query 绑定最近 refresh 的全批 N 行快照，`sim_reset`/interval Write 叶子绑定紧凑
K 行输出，step Write 叶子为全批 N 行。事件不额外 refresh，也不把执行用的输入／输出路由映射
整体透传给数值函数；函数只接收其参数树指定的叶子。
执行阶段直接调用原函数，`sim_reset`/step 不增加独立 dispatch
wrapper 或后端提交，继续参与原有融合 kernel。

```text
apply_action（shape 校验 → due interval events → fused process + step events，只填 buffers）
  → physics_step（merged step-state + applied-controls submit → physics）
  → read → evaluate → done reset → observe
```

`EventManager` 不依赖 control manager，直接通过 `SimBackend.compile_writes` 为每个 interval term
独立编译原生 `WriteProgram(reset=False)`，不提供事件专用读取。
所有 event dispatch 的前两个运行期参数均为 `ctx: ManagerContext` 与 `env_ids: torch.Tensor`，
其余输入和输出按完整参数树显式绑定。例如：

```python
def event(ctx: ManagerContext, env_ids: torch.Tensor, *,
          delta: torch.Tensor, writes: Mapping[str, torch.Tensor]) -> None: ...
```

`writes` 或 `sim_writes` 可以是普通 Mapping 参数名，但名称不会触发任何特殊注入。
`ctx` 保持 N 行布局；Query 参数是最近一次 refresh 的全批任务快照，不会因事件写入刷新。interval 事件的
Write 叶子为独立的紧凑 K 行 scratch，第 j 行对应 `env_ids[j]`，term 必须填满所有声明的输出。
runtime 按原始行号 scatter 到 backend-owned write buffers，再执行选中行。事件按声明顺序写入；
两个同时到期的原生增量 velocity kick 会累加，不需要读取中间状态。下一次普通 physics 后读取
自然刷新 reward/termination/observation，无需额外刷新整个任务 read arena。

每个环境独立保存 float64 绝对 deadline；控制时钟按 `ctrl_dt` 推进。在首个达到 deadline
的 pre-physics 边界触发，每个 term 每控制步至多执行一次，随后从当前边界重新采样间隔，
不追赶执行历史事件。初始化、显式 episode reset 与自动 episode reset 只重采样对应行；
sim-only reset 不改变 deadline。随机数沿用 Torch 默认随机流，由训练入口播种，
环境构造不重设进程 seed。关闭 events 不消耗事件随机数。

### 回合重置与仿真重置事件

两种事件的前两个运行期参数均为 `(ctx, env_ids)`，不接收 command hook 的 `episode_reset` 掩码。
`ctx` 和绑定的 Query 保持全批 N 行，`env_ids` 给出本阶段选中的原始行号。各阶段内按 `events` 声明顺序执行。

1. `mode="episode_reset"` 仅在初始化、显式或自动回合重置时执行，排除仅重置仿真的行。
   它先于各 Manager 的重置和 command reset hooks，可读取清零前的 `ctx.episode_steps[env_ids]` 与绑定输入，
   原地更新共享状态供后续阶段使用，不得声明 `SimWrite`。
2. `mode="sim_reset"` 在 command reset hooks 之后执行，覆盖所有重置行，包括仅重置仿真的行。
   仿真写入按 `env_ids` 顺序绑定紧凑 K 行输出，K 为本次仿真重置行数。

配置了回合事件或有状态奖励、观测时，回合事件 → `RewardRuntime.reset` → `ObservationRuntime.reset` → 指标归约与清零
共用一个 `torch.compile(dynamic=True)` 函数，只接收回合行号，不含 sim-only 行。没有回合回调时直接执行指标重置。
Interval 时钟重采样和动作重置在两个编译阶段之间执行。观测私有状态重置时尚未写入新仿真状态；首帧采样在仿真读回后执行，根据回合重置掩码回填历史。

`sim_reset` 事件在构造时由 runtime lowering 转换为内部 `SimResetTerm`，并入 `ResetManager`；
command reset hooks 与全部 `sim_reset` 事件共用一个 `torch.compile(dynamic=True)` kernel 和一个 `WriteProgram(reset=True)`，
由 `ResetManager` 直接通过 `SimBackend.compile_writes(..., reset=True, reset_overrides=False)` 编译原生 plan，
统一 scatter 紧凑输出后只提交一次后端 reset。执行后 `controls.reset(ids)` 只读取 actual controls，
回填内部 requested/applied/history 并重采样所选行 lag，不推进控制时钟，绝不再次 native 提交。
若未来其他合法来源提供显式 reset controls，必须与状态写入放在同一个原生 reset plan 中；
Manager reset Events 仍禁止 controls。所有 reset 写路由必须互不重叠，由 write compiler
校验；不能通过事件声明顺序覆盖同一路由。dispatch 的 Query 参数始终是 reset 前最近一次 refresh 的快照，
不会看到前一 reset 事件尚未提交的输出；写入完成后才按选中行刷新 simulator reads。

### Pre-physics fused kernel（action + step events）

`mode="step"` 事件没有 deadline 与 per-lane 时钟：每控制步对全部环境触发一次。环境把
action 显式 `SimWrite` 输出
与全部 step 事件的状态写声明合并，通过 `ActuatorControlManager.bind_prephysics_writes(merged)`
一次性绑定为**一个** `WriteProgram(reset=False)`。此入口仅负责该 pre-physics plan，
control manager 不提供通用 `compile_writes`，也不编译 interval/reset programs。Action 的 local key
映射为 `actions[<term name>].<local key>`；step 事件统一映射为
`events[<term name>].<local key>`。合并后的 key 必须全局唯一，
重复时在编译前报错。interval 事件使用独立 program，不受此全局唯一约束。
环境将 program-owned 全批输出 views 绑定到各 ActionTerm 的 `self.sim`；
`ActionManager.process_actions(ctx, actions)` 逐项处理：先将该项的原始动作切片写入历史，再调用 `term.process(ctx, actions)` 填写声明的 `self.sim` Write views。
环境通过 `EventManager.bind_step_buffers(...)` 一次性绑定 program-owned step 输出；EventManager 借用该映射，
执行时调用 `apply_step(ctx, sim_states=map)`，不再逐步传递或重新绑定 buffer。
step 事件的 dispatch 使用 `ctx.env_id` 作为全批环境索引，直接写传入的 buffer
（K=N 恒定，无紧凑 scratch、无 scatter）；
reset 不触发 step 更新，调度本身不消耗事件随机数，dispatch 内部仍可使用 `ctx.rand`。

需要跨步保存私有状态时，自定义 `EventCfg.__call__` 为每个事件构造独立的 frozen dataclass
`EventRuntime`，返回 `EventTerm(runtime, mode="step", reset_mode="sim_reset", kwargs=...)`。
`update(ctx, env_ids, ...)` 与函数式事件使用相同的 Query / Write 绑定，原地更新自有张量。
`reset(ctx, env_ids)` 只收到全批 context 和原始行号，不绑定 step 的输入输出。
`reset_mode` 必须显式选择一种：`episode_reset` 仅处理回合重置行；`sim_reset` 处理回合重置与
仅仿真重置的并集。两者均在初始化时覆盖全批，按事件声明顺序进入对应重置内核，每行只重置一次。
禁用该配置即不构造状态和钩子；多个 term 共享的状态仍使用 `SharedData`。

执行点在 `apply_action` 生命周期阶段（`_post_action` hook 之前）：动作 shape 校验通过后，
先执行到期 interval events，各自通过独立 write program 提交，再运行 Torch executor 的
prephysics kernel，将 `ActionManager.process_actions(ctx, actions)`（环推指针张量化，无 host 标量同步）
→ `EventManager.apply_step`（按声明顺序逐事件 dispatch）合入**一个**
`torch.compile(dynamic=False)` 图，只填输出 buffer，不提交 simulator 写入。
interval 写入不隐式 refresh；action 与 step 事件的 Query 仍读取最近 refresh 的快照，
不会看到刚提交的 interval 状态。`_post_action` hook 可读更新后的 action state，
此时 backend 已接收本步到期 interval 写入，但尚未接收 action/step 输出。
合并 program 在 `physics_step()` 中将 step 状态与 applied controls 一次全批写回，再推进物理。
初始化前单独调用 `apply_action()` 只处理 action，不派发事件，也不执行 simulator 写入。
由此每控制步的 action + step-events 输出只需一次 simulator 提交，而不是 action
一次加每 step 事件一次；到期 interval 事件仍各自执行独立 write program。
interval 事件先于 action process 与 step 事件执行，与二者在 `events` 字典中的声明顺序无关。
所有事件模式均禁止 actuator ctrl 写，controls 仅由 ActionTerm 提供。
合并 program 遵循 backend 的 DOF 写路由互斥规则：多个 step 事件不能
在同一 program 中重叠写入相同位置或速度 DOF（含 additive velocity 写）；需要顺序累加的
interval 事件仍使用各自独立的 program。

性能边界：未配置事件时不构造 event programs；interval 事件启用但尚无到期行时，仅比较缓存的最早
到期时间与 host 时钟，不扫描 N 行、不创建临时张量、不采样、不执行 simulator I/O。
仅触发或 episode reset 时进行批量 deadline 筛选/最小值归约；该路径的设备到 host 同步
不发生在未到期热路径。interval 事件的数值 dispatch 保持 eager：稀疏小批事件避免首次编译
及动态 K specialization 成本，是否编译应由具体负载测量决定，不与每步 evaluate/observe 图
融合；step 事件形状静态（全批、每步一次），已并入 fused kernel。

`motrix_env_core.mdp.events.root_velocity_kick` 通过 `FuncEventCfg.params` 显式声明
`max_velocity` 和 `AddBodyLinearVelocityWrite`，由 `mode` 与 `interval_range_s` 配置触发方式。
`max_velocity` 接受浮点数三元组或绑定到仿真设备的张量，按世界坐标 XYZ 顺序给出各轴的速度增量幅度。
幅度为零的轴保持不变。G1 行走任务使用张量，每隔 5–10 秒触发一次 push，XY 两轴幅度各为 1 m/s，Z 轴幅度为零。
设置 `cfg.events["push"] = None` 可单独关闭 push，保留 reset 事件。其他 humanoid preset 不隐式启用 push。
该 term 仅采样 delta，使用 backend-neutral `AddBodyLinearVelocityWrite` 映射到 MotrixSim
原生 `AddBodyLinearVelocity`，直接在当前线速度 DOF 上累加，不读取 root velocity 或
link kinematics；Z 增量为零即保留当前 Z 速度。buffer 不自动清零，重复执行继续累加；
每次触发都完整填写本次 delta。此处是 additive 扰动，不等同 Holosoma locomotion 的
绝对 XY 速度覆盖语义，也不宣称两者训练 parity。

### Partial reset

reset 只处理指定的原始 `env_ids`：

- action terms/reset 事件只修改目标 rows；
- backend reset program 只写目标 rows；
- read program 只刷新目标 rows；
- reset 路径按原始 environment id gather lane 状态，不把 reset batch row 当作环境 id；
- `ArrayRLEnv` 负责 episode steps 和 auto-reset。

### 终止与截断

`TerminationTermCfg.time_out` 默认为 `False`。执行器将普通条件按行取并集写入 `ctx.terminated`，
将 `time_out=True` 的条件按行取并集写入 `ctx.truncated`。两个信号独立，同一行可以同时触发；
任一信号触发都会结束回合。`state.metrics` 按配置名保留每个条件本步的原始掩码。

Manager 任务需要步数上限时，从 `motrix_env_core.rl.manager.terminations` 导入 `FuncTerminationCfg` 和 `time_out`，
在 `terminations` 中显式声明 `"time_out": FuncTerminationCfg(func=time_out, time_out=True)`。
仅设置 `max_episode_seconds` 不会自动截断。`ctx.max_episode_steps` 在构建时由配置换算，0 表示无上限；
求值时 `ctx.episode_steps` 是本次转移前已完成的步数，因此达到上限的当步就会截断。
参考轨迹结束等条件可另设 `time_out=True` 的独立项。`ArrayRLEnv` 只负责回合计数和重置，不强制步数上限。

`ArrayRLEnv.has_truncation` 只查询环境是否可能产生截断，不参与存储或传输规划。基类默认返回 `False`，
`DirectRLEnv` 检查步数上限，
`ManagerBasedRLEnv` 检查已构建的 term 是否包含 `time_out=True`；自定义截断来源的环境应同步覆写该属性。
仅 `state.truncated & ~state.terminated` 的行允许截断补值，见 [ArrayRLEnv 回合边界与截断补值](../array-env-episode-boundaries.md)。

### Command reset（单一 `reset` kernel hook）

Command term 只有三个 kernel hooks（`update`/`advance`/`reset`），没有 host 侧 reset 钩子。
reset kernel 对 episode-reset lanes 与 mid-episode sim-reset lanes 的并集跑一次，显式传入：

- `env_ids: torch.Tensor`：本 pass 的 K 个原始环境行号（动态长度）；
- `episode_reset: torch.Tensor`：与 `env_ids` 对齐的 bool `(K,)`，True 表示回合级重置（含初始化与显式重开），
  False 表示仅 sim reset、当前回合继续；它不等于 `terminated`，也不必然表示上一回合已经结束。

`RLManagerContext` 始终保持全批 N 行，不承载 reset 选择字段；`ctx.terminated` 是
本 transition 的全批 termination 并集：evaluate kernel 中，
终止并集在 reward 求值前写回，reward term 因此读到本转移的终止；
command update hooks 先于 terminations 执行；普通 `step()` 在进入这些 hook 前
已将共享终止缓冲区清零为 `False`，因此不能从中读取上一转移的并集。
需要跨转移保留的标记应显式存入 command 自有状态。
reset 钩子在 evaluate 完成后运行、读到终值，按 `env_ids` 读取本次目标行。
reset 以 dynamic gather-compact 形式编译，钩子按 `env_ids` 在常驻全批状态上 gather/scatter，
episode 边界统计（自适应采样、课程 EMA）以 `episode_reset` 限定，
以 compact 张量表达（`scatter_add` 直方图、`torch.where` 分支），
batch 级 gauge 通过 0-d scalar metric（`metric(scalar=True)`）发布——kernel
原地写，日志消费端经 `process_metrics()` 归约。
写法约束：hook 内不要做 `tensor[item()]`、数据依赖 Python 分支或对张量下标取标量
（如 `probabilities[top_bin]`）——这些是数据依赖图断点，会拆碎 reset 图并触发
recompile；用 `gather`/`where`/masked reduction 表达。


CommandManager 在模型编译后先读取 `CommandCfg.simbinding` property，复制并校验本次构建的实时 Query 声明快照，再正常调用一次 `cfg(ctx) -> CommandTerm`，随后物化指标并验证
kernel-data。property 默认返回空字典，是 Command 查询的唯一声明入口；快照在调用工厂之前固定，不受工厂对配置字典的修改影响。配置直接返回完整 runtime，不返回 SimModelDeclaration，不通过 Input resolver 或 identity cache
构造 command；不向配置注入 kwargs，也不递归绑定 term 的 Tensor 字段。model-free 构建照常工作。
框架不在编译前调用 command cfg 探测依赖，也不自动补编译；需要的 ModelQuery 必须已在真实消费者的
函数式 params 或 Action simbinding 中直接预声明。普通 SimModelDeclaration 仍只读取模型事实。

WBT cfg 先检查 `self.joint_names` 等于 `robot.key_pose.joint_names` 按配置顺序经
`robot.resolve_name` 得到的 engine 名，再加载 MotionLibrary、创建 sampler，并分配
`(N, 2 * motion_J)` command 及其他状态缓冲。该配置轴不要求等于 compiled body joint 轴；
reset 的 Query/Input/Write 使用同一显式名称选择和 `preserve_order=True`，保持 motion 声明顺序。
构造不读取 `ctx.model`，不手工 resolve，不新增 BuildContext API、lifecycle 或依赖注入。
实时查询由 WBT cfg 的 `simbinding` property 根据 `tracked_body_names` 创建 `LinkSelector` 声明，导航 cfg 对应声明 root 查询；框架绑定到 `self.sim` 的全批视图，
`update(self, ctx)` 直接读取；构建职责不移入 update。

## 4. Term 协议

Action 与 Command 都是常驻的 frozen dataclass，遵循 kernel-data 契约。下面列出主要字段和数值接口（省略框架注入字段的初始化细节）：

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field


class ActionCfg(ABC):
    history_length: int = 2

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        return {}

    @abstractmethod
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box: ...

    @abstractmethod
    def __call__(
        self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]
    ) -> ActionTerm: ...


@dataclass(frozen=True)
class ActionHistory:
    action_queue: torch.Tensor
    action_ptr: torch.Tensor


@dataclass(frozen=True)
class ActionTerm(ABC):
    raw_history: ActionHistory = field(init=False, repr=False, compare=False)
    sim: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False, compare=False)

    def current(self) -> torch.Tensor: ...
    def previous(self) -> torch.Tensor: ...
    def history(self, offset: int) -> torch.Tensor: ...

    @abstractmethod
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None: ...
    def reset(self, env_ids: torch.Tensor) -> None: ...


class ManagerContext:
    env_id: torch.Tensor
    common_steps: torch.Tensor
    shared: Mapping[str, torch.Tensor | SharedData]
    actions: Mapping[str, ActionTerm]
    commands: Mapping[str, CommandTerm]
    metrics: Mapping[str, torch.Tensor]


class RLManagerContext(ManagerContext):
    episode_steps: torch.Tensor
    max_episode_steps: int
    terminated: torch.Tensor
    truncated: torch.Tensor
    reward: torch.Tensor


class ObsTerm:
    dispatch: Callable[..., torch.Tensor]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    # dispatch(ctx, *args, **kwargs) -> (N, D) tensor


@dataclass(frozen=True)
class RewardRuntime(ABC):
    @abstractmethod
    def update(self, ctx: ManagerContext, *args, **kwargs) -> None: ...
    @abstractmethod
    def compute(self, ctx: ManagerContext) -> torch.Tensor: ...
    @abstractmethod
    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None: ...


class RewardTerm:
    dispatch: Callable[..., torch.Tensor] | RewardRuntime
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class TerminationTerm:
    dispatch: Callable[..., torch.Tensor]
    args: tuple[Any, ...]
    metrics: dict[str, torch.Tensor]

    # dispatch(ctx, *args) -> (N,) bool tensor; metrics written via ctx.metrics


class CommandCfg:
    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return {}

    def __call__(self, ctx: BuildContext) -> CommandTerm: ...


@dataclass(frozen=True)
class CommandTerm:
    sim: dict[str, torch.Tensor]

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor,
              episode_reset: torch.Tensor) -> None: ...
    def advance(self, ctx: ManagerContext) -> None: ...
    def update(self, ctx: ManagerContext) -> None: ...


# Explicit parameter-tree bindings: ctx/query inputs stay whole-batch; writes are compact K rows.
def sim_reset(ctx: ManagerContext, env_ids: torch.Tensor, *,
              default_position: torch.Tensor, writes: Mapping[str, torch.Tensor]) -> None: ...
```

`ManagerContext` 的上述映射与绑定后的 Mapping 参数运行时均为普通 `dict`，构造后 key 固定；
term 只读取条目或原地更新 tensor，不修改映射结构。

Command term 的三个 hooks 都是常驻实例上的数值实例方法，无 host reset 钩子。
配置通过 `CommandCfg.simbinding` property 唯一声明实时查询，默认返回 `{}`，可根据配置字段生成。
Manager 在调用 `cfg(ctx)` 前复制并校验字典快照，只接受非空字符串 key 和 `SimDataQuery`；不从 term 读取声明。
Term 仅保存 kw-only `sim: dict[str, torch.Tensor]` 绑定结果。metrics 物化保留同一个 sim 字典，
read program 编译后向其中填入全批稳定视图，共享读取去重不变；`sim` 是普通 kernel-data 字段，绑定后 key 固定。
kernel-data 对所有字段统一校验，不提供 sim 声明专用 metadata 或跳过规则。
`update(self, ctx)` 只通过 `self.sim` 读取查询；`advance`/`reset` 也不增加查询参数。
Command 在模型编译后由 cfg 直接构造完整 runtime，绑定仅支持实时 Query；紧凑 reset 写入由 `sim_reset` 事件声明。
`ManagerContext` 不含 simulator 数据映射。resolver 把 Query 参数准备为 read key 引用；
执行器调用 `TermCall.invoke(ctx, ..., sim_states=map, sim_writes=map)` 时独立传入执行读写映射，
仅显式参数树绑定出的值到达数值 dispatch，内部路由映射本身不自动传入用户函数。
`advance(self, ctx)` 在 evaluate 末尾推进整批状态，
`reset(self, ctx, env_ids, episode_reset)` 在 `episode_reset` 事件之后、`sim_reset` 事件之前按原始行号重采样状态。
lane 在 `advance` 中置 `ctx.sim_reset_requested`（Manager 常驻 buffer，每次 physics step 前清零）
即可请求 sim-only reset：该 lane 与当步的 episode reset 合并进**同一次** reset 运行
（command `reset` 重采样 → `sim_reset` 事件重写仿真状态 → 按行重读 kernel inputs），但不会
触发 episode bookkeeping（`episode_steps`、truncation）或 action reset，也不清 action history。
WBT 在 motion clip wrap 时使用该机制。sim-reset dispatch 通过 `env_ids` 从全批 context/query 输入 gather，
直接填参数树中紧凑 `(K, *write_shape)` 的 Write 叶子；第 j 个写入行对应 `env_ids[j]`，不能再按原始行号索引写入缓冲。
per-step 统计折叠（如 WBT 的失败计数 EMA）由 term 自行内联进 `advance` 图内。

`ctx.actions[name]` 与 `env.action_terms[name]` 指向同一个 `ActionTerm`。数值消费者可以读取项上的加工结果和原始动作历史，不调用其他项的生命周期方法。`ActionManager` 与 SuperMimic 的无仿真器任务构建共用 `build_action`，由框架按动作维度和 `history_length` 分配并绑定 `ActionHistory`，工厂不传入历史。历史中的 `action_queue` 为 `(N, H, A)`，`action_ptr` 为所有环境行共享的游标。

- `ActionManager.process_actions(ctx, actions)` 在物理推进前每控制步推进一次该项的游标并记录原始动作，再调用 `term.process(ctx, actions)`。此时 `self.current()` 已是本步原始动作，但不能假设其他动作项已完成本步处理。
- `ctx` 是回调期间借用的实时 `ManagerContext`，不保存在动作项中。读取回合字段的动作项应标注 `RLManagerContext`。`ctx.episode_steps` 和 `ctx.common_steps` 分别表示各行当前回合和整个环境实例此前已完成的控制步数，不含本步。
- 借用的策略动作切片和历史只读。每个输出必须在 `simbinding` 中声明 `SimWrite`，回调原地填写 `self.sim[key]` 并返回 `None`，不从返回值或路由推断输出。Query 读取最近刷新快照，不隐式刷新。
- `H = ActionCfg.history_length` 包含当前帧，必须为不小于 2 的整数，默认 2。`history(offset)` 按控制步回看，整数偏移满足 `0 <= offset < H`；0 和 1 分别对应 `current()` 和 `previous()`。未填满的有效历史槽返回零。
- 回合重置时，`ActionManager.reset()` 先清空选中行的历史，再调用可选的 `term.reset(env_ids)` 重置加工状态；共享游标和其他行不变。仅重置仿真时不重置动作项或原始历史。

执行器目标延迟独立于原始策略动作历史，通过 `ActuatorCfg.delay_min_lag/delay_max_lag` 声明。Manager 的 control 组件路由动作项的控制请求，所有 Event mode 禁止 `CtrlTargetsWrite`。`ResetManager` 执行原生 reset write program 后，`controls.reset(ids)` 读取实际原生 controls 回填内部 requested/applied/history 并采样 lag，不从关节姿态推导、不再次提交。Action 不提供特殊的 reset-controls 接口，DirectRLEnv 不接入。详见[执行器命令延迟](./actuator-delay.md)。

内置 `JointPositionActionCfg` 在构建时从 `model` 读取名义控制范围和按配置声明的默认姿态、增益与力范围，计算 `action_offsets`、`action_scales` 和动作空间。`JointPositionActionTerm.process` 将 `actions * action_scales + action_offsets` 按执行器名义控制范围裁剪，原地写入 `self.sim["ctrl"]`。关节限位由需要它们的 reward/reset 自行声明。具体声明和公式见[构建期实体选择与 Sim Query](./typed-sim-inputs.md)。

Observation terms use the host-side ``ObsTerm(dispatch, *args, kwargs=...)`` form and return an ``(N, D)`` Tensor. During the first ``env.reset()``, after the real reset, simulator refresh and command update, a raw invocation infers the fixed width ``D`` and stores it in the internal layout; users do not declare a size. Observation metadata and public state are unavailable before initialization. The manager reuses the first real sample for publication without a second draw. Functional observations are pure tensor computations with a ``torch.Tensor`` return annotation. The executor copies returned values into owned output buffers before applying noise, clip and scale, so borrowed input views remain unchanged. Termination terms use ``TerminationTerm(dispatch, *args, metrics=...)``; metrics are optional per-environment outputs exposed to the dispatch through ``ctx.metrics``. The resolver validates these values into the static execution metadata, and the Torch executor calls ``dispatch(ctx, *args, **kwargs)`` for observations, functional rewards and terminations.

### 有状态奖励

无状态奖励使用 `FuncRewardCfg`。需要跨步记忆时，自定义 `RewardTermCfg` 构造
`motrix_env_core.rl.manager.rewards.RewardRuntime` 的具体实例，返回 `RewardTerm(runtime, *args, kwargs={...})`。
`term.dispatch` 就是该实例；其私有状态遵守 kernel-data 契约，不发布到 `ManagerContext`。

- `update` 在 `ctx` 后按函数式奖励的规则显式声明带类型的参数。框架只向 `update` 传入绑定后的参数树，每控制步全批调用一次，原地推进状态。
- 所有更新完成后，执行器按配置顺序调用奖励函数或只读的 `compute(ctx)`，均返回 `(N,)` float32 张量。权重为零也照常更新和求值。
- `reset(ctx, env_ids)` 在初始化、显式和自动回合重置时按原始行号重置私有状态，保留其他行。SuperMimic 的 `ImaginedTask` 不重建这份状态，拒绝有状态奖励。

## 5. 执行与性能边界

- 只有纯张量计算进入 term dispatch；不得传入 `SceneModel`、`SceneData`、环境状态对象、`EnvObs`、config 或 `info`；
- term 一次调用处理整批张量，写入预分配 output 和 term-owned buffers；
- Torch 执行器默认以 `torch.compile` 编译整段 term 调度（可回退 eager），不自动转换任意 Python/NumPy 环境方法；
- 单个环境实例不修改进程级 Torch 线程数，线程策略由训练 runtime 管理；
- 首次调用（惰性 specialization）、warm-up 和稳态 step latency 分开统计；绝对性能门槛属于 benchmark，不属于环境行为测试；
- CI 验证数值行为、reset/step 生命周期和 buffer identity。

观测 raw term、后处理与历史发布属于同一数值执行边界；current-only 输出直接发布已有 frame，不二次拼接复制。带 history 的正常 step 发布与观测计算共同编译；显式回合 reset 复用同一发布路径，按掩码回填新回合行。reset term 的 compact 输出写入独立持久 scratch，按原始行号 scatter 到 native 输出缓冲；数值生成与 scatter 纳入同一 reset 内核，避免动态 compact view 与 native arena 别名进入 AOT。native reset/write/FK 在图外执行。

执行器目标延迟由 Manager 控制时钟拥有；纯 Tensor 的请求路由、history 推进与输出准备采用局部编译边界，原生提交仍在图外。cursor 使用稳定 Tensor 状态，避免按 Python 环形位置反复 specialization。动态行选择、host 分支与 native simulator I/O 不强行纳入整步图。覆盖率以实际 fullgraph/graph-break/recompile 验证为证据，不以配置 compile=True 代替。

## 6. 不变量

- Manager kernel 只为当前环境配置构建，runtime 不重建另一份 manager 配置；
- config 不持有 runtime state，concrete term 是其 persistent state 的唯一 owner；
- action policy layout 与 actuator route 分离，route 非空且不重叠；
- sim snapshot 只来自编译后的 read program；
- `ctx.env_id` 和所有 lane 形状 leaves 使用同一原始 environment id；
- Manager 不引入 generic `ManagerValue` registry 或独立 Hydra backend 维度。

## Transition reward and nested metrics

`ctx.sim_failed` is a borrowed, read-only boolean tensor of shape `(num_envs,)`. It reports
nonzero backend status codes from the latest physics step, not task-defined failures or an independent
finite-value check. Command updates, metrics and reset hooks can use it to exclude failed rows.
The executor masks the total reward for these rows before metrics and `command.advance` read
`ctx.reward`, which aliases `state.reward`. The environment also clears the affected reward breakdown
before auto-reset. A task termination or time limit alone does not clear rewards.

Nested kernel-data metrics are initialized to zero
and collected recursively so motion curricula can own their statistics.
