# Manager Runtime 设计

## 摘要

`ManagerEnv` 是基于 `ArrayEnv` 的 Torch 张量前端，使用配置声明 action、command、observation、reward、termination 和 reset，
数值执行由通用 Torch 执行器按整批张量调度（见 [Torch 执行器设计](./torch-executor.md)）。它保持现有环境公共契约：action、
observation 和 episode 状态使用 torch 张量，仿真通过 backend-neutral 的 `SimBackend` 访问。

本文集中说明 Manager 的运行时边界、构造与生命周期、term ownership，以及执行和性能约束。任务配置接口见
[Manager Task API](./task-authoring.md)，仿真后端边界见
[SimBackend](./sim-backend.md)。

## 1. 运行时边界

```text
ArrayEnv lifecycle
  ├── action terms（host）
  ├── SimBackend.step / read program（backend）
  ├── ManagerKernels（Torch executor，整批张量调度）
  ├── observation / reward / termination outputs
  └── partial reset（host + backend + reset kernel）
```

`ManagerEnv` 与 Direct 环境共享 `ArrayEnv` 生命周期，不是新的数据 backend：

- `ManagerEnv` 继承 `ArrayEnv`，registry 将其归类为 Torch 张量前端；
- `DirectEnv` 和 `ManagerEnv` 都通过 registry 的 `sim` 参数选择 `SimBackend`；未指定时使用注册的默认 backend。
- `motrix_env_core` 的 Manager 代码不得 import 具体 simulator 类型；
- MotrixSim 对象、backend handle、Python 容器和 `info` 字典停留在 host 边界；
- term dispatch 只接收固定的 `ManagerContext` 视图和 flat tensor/scalar leaves（整批张量）。

`ManagerKernels` 汇集 prephysics、evaluate、observe 和 reset 执行入口及运行期 reward weights；
`TorchManagerRuntime.kernels()` 构造该集合，环境通过 `_manager_kernels` 持有。
它不同于 resolver 输出的 `ResolvedManagerProgram`，后者描述已解析的 context、布局与 term 调度。

Manager 不是完整的 `step()` 替代品，也不编译物理推进。物理时间只由 control/training loop 推进一次，reset 不推进物理。

## 2. 配置到运行时

构造阶段由 `ManagerBasedEnvCfg` 完成：

```text
ManagerBasedEnvCfg
  -> normalize manager groups
  -> create concrete terms
  -> canonicalize kernel-data dataclass terms
  -> compile model/read/write/reset programs
  -> construct ManagerContext layout
  -> warm up generated kernels
```

配置只描述 term 及其参数，不保存 environment-local 的运行期数组。每个 concrete term 在环境构造时创建并 canonicalize 一次；
Manager 持有该 canonical instance，host lifecycle 和 compiled kernel 共享同一份 backing arrays。

Manager group 的顺序是行为契约的一部分：action slice、observation layout 和 term 执行顺序均由配置映射顺序决定。配置字段支持普通
`dict` 或对应的 typed group，但归一化后必须得到稳定的有序映射。

## 3. 生命周期

### 初始化

`ResetManager` 独立持有 command reset hooks、sim-reset calls、编译 kernel 缓存、持久写入 buffers 和 backend reset program；一次 `reset(env_ids, episode_reset)` 按 command hooks → 紧凑 term 输出 → scatter → backend 提交执行，不接收整个环境或外部 kernel，不负责 action/observation history 或回合计数。首次 command 派生数据更新由环境的 command 调度阶段执行，不属于 ResetManager。

观测布局不参与状态 reset 的依赖链。构造只准备 terms、与观测宽度无关的 context、command hooks 和 sim-reset calls；首次 `initialize()` 完成正式初始状态 reset、刷新 simulator reads 并更新 command 派生数据，再真实调用原始观测函数推导 `(N, D)`。布局建立后分配输出与 history、装配完整数值执行路径并发布首帧。不增加额外 reset。再次 `initialize()` 仍执行正常 reset，但复用观测规格、buffers 和 kernel。

`observation_spec`、`observation_groups` 和公开 `state` 仅在初始化完成后可读；提前访问明确报错，不自动初始化，也不返回空规格。算法和 adapter 在 `initialize()` 返回后构建网络、normalizer 与 replay。FastSAC/SKRL wrapper 的构造不初始化环境；其 `reset()` 调用 `env.initialize()`，owner 在读取规格前显式 reset，不缓存或特殊消费首帧状态。APPO collector 则只消费 worker 已初始化的环境。ArrayEnv 在 reset 后、获取 state 前提供 `_finalize_initial_state()` 阶段，Manager 在其中建立首次观测布局，子类可在基类完成后绑定依赖该布局的组件；构造函数不提前调用子类生命周期钩子。

形状探测在 `no_grad` 和 Torch RNG 保存/恢复范围内执行，不运行公共 noise/clip/scale，不推进 history。观测函数必须只读输入、返回固定 `(N, D)`，其 Python 或外部副作用不由框架回滚；不要求 FakeTensor 支持。正常 step、auto-reset 和已构建 kernel 的调度、buffer 身份保持不变。

1. backend 构造并完成 scene 编译；
2. 解析并编译 model、read、write 和 reset declarations；
3. 创建 action、command、observation、reward 和 termination terms；
4. 为每个 term 执行一次 `canonicalize_kernel_data`；
5. resolver（`ManagerProgramResolver`）构造 `ManagerContext` layout、read plan 和
   per-term-kind typed call records：term dispatch 以签名校验（`inspect` + 类型标注），不做任何
   代码生成或 dispatcher 编译；
6. Torch 执行器按元数据调度；首次真实调用完成惰性 specialization，`warmup()` 用克隆
   输入执行一次 evaluate/observe 预热。

### Step

1. Manager 按 action layout 切片并分发给 action terms（fused pre-physics kernel，
   含 step events 的 dispatch），按 actuator route 填入合并 write program 的 buffer；
2. `physics_step()` 开始时，合并 write program 单次 `execute()` 写入 backend（一次 simulator 跨界），
   随后处理到期的 interval events；
3. backend 推进 `sim_substeps`；
4. command term 在 host 侧更新 persistent state；
5. read program 刷新 simulator snapshot；
6. Torch 执行器执行 command evaluation、observation、termination 和 reward（一次整批调用/term；
   termination 先于 reward 求值，reward 可读 `ctx.terminated` 本转移终止）；
7. `ArrayEnv` 处理 truncation 和 done reset；`state.metrics` 是常驻活视图（kernel 原地写），跨步持有走 `process_metrics()` 归约快照。

### Interval events（pre-physics）

`ManagerBasedEnvCfg.events` 支持 `dict[str, EventCfg]` 或继承 `ManagerEventsCfg` 的 typed config group，
归一化保留声明顺序。任务通过 `events` 统一声明 simulator reset、step 和 interval 行为，
不另设 `sim_reset` 配置组。`ResetTerm` 仅是 runtime lowering 的内部 descriptor，不是用户配置接口。
每个配置通过 `mode` 选择触发方式：`mode="interval"`（默认）指定严格为正且有限的
`interval_range_s=(low, high)`，按独立采样的每环境 deadline 触发；`mode="step"`
在每个控制步对全部环境触发；`mode="reset"` 在初始化、显式/自动回合重置以及 sim-only
reset 时对选中行触发。step/reset 不使用 `interval_range_s`。配置构造
`EventTerm(dispatch, *static, mode=self.mode, sim_writes=...)`；reset 事件的 mode 为 `"reset"`。
调度模式以 `EventCfg.mode` 为准，由 manager
绑定到运行期 descriptor。interval/step 不参与 evaluate/observe/reset 数值调度；reset 事件
复用现有 reset 数值调度。不使用 Numba 或 `@dispatch`。`EventTerm` 是普通 descriptor，通过普通构造赋值
持有 dispatch、静态参数、触发模式和独立复制的写声明映射，不以 frozen 机制绕过初始化。
`ManagerContext` 由环境的 resolved program 持有，每次通过
`EventManager.apply_interval(ctx, dt)` 显式传入；事件管理器不保存构造或执行 context。
step 模式事件由 pre-physics fused kernel 驱动（见下节），context 同样来自 resolved program。

无需自定义配置 factory 时，可使用
`FuncEventCfg(func=event, params={...}, sim_writes={...}, mode="reset")`；也支持 step/interval 模式。
函数签名为 `event(ctx, env_ids, sim_writes, **params)`，前三个运行期参数由框架提供，不可在
`params` 中覆写。命名参数、keyword-only 参数及省略的默认值均在构造 runtime term 时绑定；
静态参数支持标量、标量 tuple、tensor 和 kernel-data dataclass；事件不自动绑定 `SimDataQuery`，
读取仿真 tensor 应通过 `ctx.sim`，直接传 query 参数会在 manager 构造期报错。
执行阶段直接调用原函数，reset/step 不增加独立 dispatch
wrapper 或后端提交，继续参与原有融合 kernel。

```text
apply_action（action 处理 + step events，fused kernel，只填 buffers）
  → physics_step（合并写执行 → interval events → physics）
  → read → evaluate → done reset → observe
```

`EventManager` 为每个 interval term 独立编译 `WriteProgram(reset=False)`，不提供事件专用读取。
到期时调用以下普通 Torch 函数：

```python
def event(ctx: ManagerContext, env_ids: torch.Tensor,
          sim_writes: Mapping[str, torch.Tensor], *static) -> None: ...
```

`ctx` 保持 N 行布局；`ctx.sim` 是普通任务快照，不会因事件写入刷新。interval 事件的
`sim_writes` 为独立的紧凑 K 行 scratch，第 j 行对应 `env_ids[j]`，term 必须填满所有声明的输出。
runtime 按原始行号 scatter 到 backend-owned write buffers，再执行选中行。事件按声明顺序写入；
两个同时到期的原生增量 velocity kick 会累加，不需要读取中间状态。下一次普通 physics 后读取
自然刷新 reward/termination/observation，无需额外刷新整个任务 read arena。

每个环境独立保存 float64 绝对 deadline；控制时钟按 `ctrl_dt` 推进。在首个达到 deadline
的 pre-physics 边界触发，每个 term 每控制步至多执行一次，随后从当前边界重新采样间隔，
不追赶执行历史事件。初始化、显式 episode reset 与自动 episode reset 只重采样对应行；
sim-only reset 不改变 deadline。随机数沿用 Torch 默认随机流，由训练入口播种，
环境构造不重设进程 seed。关闭 events 不消耗事件随机数。

### Reset events（fused reset kernel）

reset 事件沿用相同 dispatch 签名：`ctx` 仍为完整 N 行，`env_ids` 为 K 个原始行号，
`sim_writes` 为按 ids 顺序排列的紧凑 K 行输出。执行顺序为 command reset hooks → reset events；
reset 事件按 `events` 声明顺序执行。reset 事件不接收 `episode_reset`，
对回合级和仅 simulator 重置均执行，也不改变 interval deadline 的重采样规则。

事件在构造时由 runtime lowering 转换为内部 `ResetTerm`，并入 `ResetManager`；
command reset hooks 与全部 reset 事件共用一个 `torch.compile(dynamic=True)` kernel 和一个 `WriteProgram(reset=True)`，
统一 scatter 紧凑输出后只提交一次后端 reset。所有 reset 写路由必须互不重叠，由 write compiler
校验；不能通过事件声明顺序覆盖同一路由。dispatch 读取的 `ctx.sim` 始终是 reset 前的快照，
不会看到前一 reset 事件尚未提交的输出；写入完成后才按选中行刷新 simulator reads。

### Pre-physics fused kernel（action + step events）

`mode="step"` 事件没有 deadline 与 per-lane 时钟：每控制步对全部环境触发一次。环境把
action ctrl 写（`ActionManager` 不再自行编译 WriteProgram，只声明 `CtrlTargetsWrite`）
与全部 step 事件的写声明合并为**一个** `WriteProgram(reset=False)`，直接使用声明的 write key，
不添加命名空间前缀。action 写键（action term 名）与所有 step 事件的 write key 必须全局唯一，
重复时在编译前报错。interval 事件使用独立 program，不受此全局唯一约束。
环境持有 action 的 program-owned 全批 buffer 映射，调用
`ActionManager.process(actions, buffers)` 时显式传入；action manager 不保存 buffer，也不需要事后绑定。
环境同样持有 step 事件的 buffer 映射，通过 `EventManager.apply_step(ctx, buffers)` 显式传入。
step 事件的 dispatch 使用 `ctx.env_id` 作为全批环境索引，直接写传入的 buffer
（K=N 恒定，无紧凑 scratch、无 scatter）；
reset 对 step 事件不做任何事，调度本身不消耗事件随机数，dispatch 内部仍可使用 `ctx.rand`。

执行点在 `apply_action` 生命周期阶段（`_post_action` hook 之前）：Torch executor 的
prephysics kernel 将 `ActionManager.process(actions, buffers)`（环推指针张量化，无 host 标量同步）
与 `EventManager.apply_step`（按声明顺序逐事件 dispatch）合入**一个**
`torch.compile(dynamic=False)` 图，只填输出 buffer，不提交 simulator 写入。
`_post_action` hook 可读更新后的 action state，此时 backend 尚未接收本步写入；
合并 program 在 `physics_step()` 开始时单次 `execute()` 全批写回，随后执行 interval events。
初始化前单独调用 `apply_action()` 只处理 action，不派发 step events，也不执行 simulator 写入。
由此每控制步的
action + step-events 阶段的 simulator 跨界与 sim 侧线程 dispatch 都只有一次，而不是 action
一次加每 step 事件一次；随后到期的 interval 事件仍各自执行独立的 write program。
step 事件先于 interval 事件执行（分属 apply_action 与 physics_step 两个阶段），
与二者在 `events` 字典中的声明顺序无关。step 事件的 actuator ctrl 写不得与 action term
拥有的路由重叠：合并 program 在编译期拒绝重复 ctrl 路由；未被 action term 占用的路由可以由
step 事件写入。合并 program 同样遵循 backend 的 DOF 写路由互斥规则：多个 step 事件不能
在同一 program 中重叠写入相同位置或速度 DOF（含 additive velocity 写）；需要顺序累加的
interval 事件仍使用各自独立的 program。

性能边界：未配置事件时不构造 event programs；interval 事件启用但尚无到期行时，仅比较缓存的最早
到期时间与 host 时钟，不扫描 N 行、不创建临时张量、不采样、不执行 simulator I/O。
仅触发或 episode reset 时进行批量 deadline 筛选/最小值归约；该路径的设备到 host 同步
不发生在未到期热路径。interval 事件的数值 dispatch 保持 eager：稀疏小批事件避免首次编译
及动态 K specialization 成本，是否编译应由具体负载测量决定，不与每步 evaluate/observe 图
融合；step 事件形状静态（全批、每步一次），已并入 fused kernel。

`motrix_env_core.mdp.events.RootVelocityKickCfg` 提供世界坐标 XYZ 速度增量，
不是力或冲量；幅度为零的轴保持不变。G1 walk preset 启用 5–10 秒间隔、XY 各 1 m/s
幅度的 push；设置 `cfg.events.push = None` 可单独关闭 push，保留 reset 事件。其他 humanoid preset 不隐式启用 push。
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
- `ArrayEnv` 继续负责 auto-reset、episode steps 和 truncation 语义。

### Command reset（单一 `reset` kernel hook）

Command term 只有三个 kernel hooks（`update`/`advance`/`reset`），没有 host 侧 reset 钩子。
reset kernel 对 episode-reset lanes 与 mid-episode sim-reset lanes 的并集跑一次，显式传入：

- `env_ids: torch.Tensor`：本 pass 的 K 个原始环境行号（动态长度）；
- `episode_reset: torch.Tensor`：与 `env_ids` 对齐的 bool `(K,)`，True 表示回合级重置（含初始化与显式重开），
  False 表示仅 sim reset、当前回合继续；它不等于 `terminated`，也不必然表示上一回合已经结束。

`ManagerContext` 始终保持全批 N 行，不承载 reset 选择字段；`ctx.terminated` 是
本 transition 的全批 termination 并集：evaluate kernel 的阶段序为
command update hooks → **terminations → rewards** → command advance hooks，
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

## 4. Term 协议

Term 不要求继承统一实现基类，但必须遵循对应 protocol：

```python
from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class BaseActionState:
    action_queue: torch.Tensor  # host (N, W, A), lane (W, A); W >= 2
    action_ptr: torch.Tensor    # one shared cursor, advanced once per control step


@dataclass(frozen=True)
class ActionTerm:
    action_space: gym.spaces.Box
    state: BaseActionState
    process: Callable  # process(state, actions_batch) -> controls_batch | None
    reset: Callable    # reset(state, env_ids) -> None


class ManagerContext:
    env_id: torch.Tensor
    actions: Mapping[str, ActionState]
    commands: Mapping[str, CommandTerm]
    sim: Mapping[str, torch.Tensor]
    metrics: Mapping[str, torch.Tensor]


class ObsTerm:
    dispatch: Callable[..., torch.Tensor]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    # dispatch(ctx, *args, **kwargs) -> (N, D) tensor


class RewardTerm:
    dispatch: Callable[..., torch.Tensor]
    args: tuple[Any, ...]

    # dispatch(ctx, *args) -> (N,) float32 tensor


class TerminationTerm:
    dispatch: Callable[..., torch.Tensor]
    args: tuple[Any, ...]
    metrics: dict[str, torch.Tensor]

    # dispatch(ctx, *args) -> (N,) bool tensor; metrics written via ctx.metrics


class CommandTerm:
    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor,
              episode_reset: torch.Tensor) -> None: ...
    def advance(self, ctx: ManagerContext) -> None: ...
    def update(self, ctx: ManagerContext) -> None: ...


# Simulator reset dispatch: ctx/query inputs stay whole-batch; writes are compact K rows.
def sim_reset(ctx: ManagerContext, env_ids: torch.Tensor,
              sim_writes: Mapping[str, torch.Tensor], *static) -> None: ...
```

`ManagerContext` 的上述映射与 `sim_writes` 运行时均为普通 `dict`，构造后 key 固定；
term 只读取条目或原地更新 tensor，不修改映射结构。

Command term 的三个 hooks 都是常驻实例上的数值实例方法，无 host reset 钩子。
`advance(self, ctx)` 在 evaluate 末尾推进整批状态，
`reset(self, ctx, env_ids, episode_reset)` 在 reset 路径开头、reset 事件之前按原始行号重采样状态。
lane 在 `advance` 中置 `ctx.sim_reset_requested`（Manager 常驻 buffer，每次 physics step 前清零）
即可请求 sim-only reset：该 lane 与当步的 episode reset 合并进**同一次** reset 运行
（command `reset` 重采样 → reset 事件重写仿真状态 → 按行重读 kernel inputs），但不会
触发 episode bookkeeping（`episode_steps`、truncation）或 action reset，也不清 action history。
WBT 在 motion clip wrap 时使用该机制。sim-reset dispatch 通过 `env_ids` 从全批 context/query 输入 gather，
直接填紧凑 `(K, *write_shape)` 的 `sim_writes`；第 j 个写入行对应 `env_ids[j]`，不能再按原始行号索引写入缓冲。
per-step 统计折叠（如 WBT 的失败计数 EMA）由 term 自行内联进 `advance` 图内。

ActionTerm 是 host 侧描述对象：静态 action space、canonicalized state 和批量 process/reset callback。
只有 `term.state` 进入 kernel ABI，`ctx.actions[name]` 直接取得 lane-scoped state；host 通过
`env.action_terms[name].state` 访问同一份 backing。callback 不进入 kernel data，不要求 `@dispatch`。

Manager 在调用 `process(state, actions)` 前推进共享 cursor 一次并写入 raw policy actions；处理回调只计算
route-local controls，不重复推进 history，也不直接写 simulator state。每个 state 的 queue 至少保留两帧，
当前和上一帧分别为 `queue[ptr]` 与 `queue[(ptr - 1) % W]`，observation 和 action-rate reward 均读取 raw history。
延迟 action 可增加 queue 宽度。episode reset 时 Manager 先清空选中 lanes 的整个 queue，再调用
`reset(state, env_ids)`；共享 cursor 和其他 lanes 的 history 不变，sim-only reset 不清 action history。
Manager 根据 actuator route 合并 controls 后写入 backend。Term 不应调用其他 term 的行为方法，跨 term
依赖通过 `ManagerContext` 的数据 store 表达。

Observation terms use the host-side ``ObsTerm(dispatch, *args, kwargs=...)`` form and return an ``(N, D)`` Tensor. During the first ``initialize()``, after the real reset, simulator refresh and command update, a raw invocation infers the fixed width ``D`` and stores it in the internal layout; users do not declare a size. Observation metadata and public state are unavailable before initialization. The probe runs without autograd and preserves Torch RNG, but functions remain responsible for avoiding input mutation and external side effects. Observation functions are pure tensor computations with a ``torch.Tensor`` return annotation. The executor copies returned values into owned output buffers before applying noise, clip and scale, so borrowed input views remain unchanged. Reward terms use the analogous ``RewardTerm(dispatch, *args)`` form and return one float32 tensor per environment batch. Termination terms use ``TerminationTerm(dispatch, *args, metrics=...)``; metrics are optional per-environment outputs exposed to the dispatch through ``ctx.metrics``. The resolver validates these values into the static execution metadata, and the Torch executor calls ``dispatch(ctx, *args, **kwargs)`` for observations, rewards and terminations.

## 5. 执行与性能边界

- 只有纯张量计算进入 term dispatch；不得传入 `SceneModel`、`SceneData`、环境状态对象、`EnvObs`、config 或 `info`；
- term 一次调用处理整批张量，写入预分配 output 和 term-owned buffers；
- Torch 执行器默认以 `torch.compile` 编译整段 term 调度（可回退 eager），不自动转换任意 Python/NumPy 环境方法；
- 单个环境实例不修改进程级 Torch 线程数，线程策略由训练 runtime 管理；
- 首次调用（惰性 specialization）、warm-up 和稳态 step latency 分开统计；绝对性能门槛属于 benchmark，不属于环境行为测试；
- CI 验证数值行为、reset/step 生命周期和 buffer identity。

## 6. 不变量

- Manager kernel 只为当前环境配置构建，runtime 不重建另一份 manager 配置；
- config 不持有 runtime state，concrete term 是其 persistent state 的唯一 owner；
- action policy layout 与 actuator route 分离，route 非空且不重叠；
- sim snapshot 只来自编译后的 read program；
- `ctx.env_id` 和所有 lane 形状 leaves 使用同一原始 environment id；
- Manager 不引入 generic `ManagerValue` registry 或独立 Hydra backend 维度。

## Transition reward and nested metrics

The evaluate kernel publishes the weighted transition reward to `ctx.reward` before command
`advance` hooks. It aliases `state.reward`. Nested kernel-data metrics are initialized to zero
and collected recursively so motion curricula can own their statistics.
