# 纯仿真、任务环境与 RL 环境分层

## 摘要

[Issue #58](https://github.com/Motphys/MotrixLab/issues/58) 将环境分成纯仿真、通用任务和强化学习三个层次。具体执行契约见 [Manager Runtime](./manager/runtime.md) 和 [ArrayRLEnv 回合边界](./array-env-episode-boundaries.md)。

同一个仿真任务应能用固定动作回放验证物理行为，用反馈控制器验证跟踪精度，也能用学习策略跑闭环 Bench。**环境定义可观测量和动作的物理含义，控制器决定下一步动作，实验循环决定如何运行和评价。** 环境类决定生命周期。清空奖励和终止项、切换到 `play`、关闭窗口都不会改变环境类型。

| 使用方 | 入口 | 一次调用的结果 | 谁决定重置 |
| --- | --- | --- | --- |
| 静态查看、手动推进场景 | `SimApp` | `render()` 呈现一帧，`step(n)` 推进物理 | 应用 |
| 仿真验证、闭环 Bench、遥操作、采集 | `ManagerBasedEnv` | `step(actions) -> EnvObs` | 实验循环决定任务边界，命令可请求仅重置仿真 |
| Manager 训练和策略评估 | `ManagerBasedRLEnv` | `step(actions) -> ArrayEnvState` | RL 生命周期处理结束行 |
| 直接编写转移逻辑的 RL 任务 | `DirectRLEnv` | 同上 | 同上 |

## 1. 对象关系与所有权

```mermaid
classDiagram
    ABEnv <|-- ManagerBasedEnv
    ABEnv <|-- ArrayRLEnv
    ArrayRLEnv <|-- ManagerBasedRLEnv
    ArrayRLEnv <|-- DirectRLEnv
    ManagerBasedEnv *-- ManagerRuntime
    ManagerBasedRLEnv *-- RLManagerRuntime
    ManagerRuntime <|-- RLManagerRuntime
    ManagerRuntime --> SimBackend
    DirectRLEnv --> SimBackend
    SimApp --> SimBackend
    SimApp --> SimRenderer
```

空心三角表示继承，实心菱形表示组合。每个实例独立构造一个 backend。两个 Manager 环境共享实现，分别持有自己的 runtime。环境通过 `create_renderer` 为调用者创建 renderer，窗口循环留在应用侧。训练无须构造 `SimApp`。

- `ABEnv` 保留配置、批宽、动作空间和观测规格的描述契约。两个前端的 `step/reset` 返回类型不同，不在该基类定义联合返回值。
- `ArrayRLEnv` 独占回合时钟、终止与截断合并规则、自动重置和状态发布时序。Direct 沿用自己的仿真写入与转移逻辑。
- `ManagerBasedEnv` 与 `ManagerBasedRLEnv` 各自编排生命周期。前者无 `state`、`done`、回合计数或隐式超时。后者继承 `ArrayRLEnv`，保留现有模板方法和子类钩子。
- `ManagerRuntime` 是 `manager/runtime.py` 内部组件。它装配并执行任务阶段，不公开环境级 `step/reset`，不持有宿主环境，也不判断一次采集何时结束。

### 控制器接入

机械臂规划和轨迹跟踪的组合方式见[机械臂运动规划与传统控制](./motion-control.md)。

![ControlLoop 把选定观测组交给控制器，并把完整观测返回给调用方](./environment-control.svg)

`motrix_env_core.control.ControlLoop` 负责组织一次重置或控制步。`control_groups` 只决定控制器可见的观测组。`loop.reset()` 和 `loop.step()` 都把全批、全部组的 `EnvObs` 返回给调用方。

实验代码根据任务需要计算指标，决定继续、重置或停止。比较不同控制器时，可以固定环境配置和误差计算方式，只替换控制器。

`PolicyController` 可以组合 `OnnxPolicy`。前者将选定组传入无状态的批量推理函数，后者只负责模型推理。现有部署侧 `OnnxPolicy.infer` 处理单样本 NumPy 向量，接入此处需要适配批量 Torch 输入输出。

`motrix_env_core.controller` 定义了 `EnvController` 协议和 `PolicyController` 实现。轨迹回放、PID、学习策略都可以直接实现该协议。控制器独立于环境注册、配置和编译。调用者也可以直接向环境传入动作。

```python
class EnvController(Protocol):
    def reset(self, obs: EnvObs, env_ids: torch.Tensor | None = None) -> None: ...

    def act(self, obs: EnvObs) -> torch.Tensor: ...
```

首次 `env.reset()` 后，调用者可用 `observation_spec`、`action_space`、设备和 `cfg.ctrl_dt` 构造控制器，复用这次返回的首帧。控制器只读借用具名观测，返回符合环境动作空间、批宽和设备约定的动作。一个控制步调用一次 `act`。积分器使用控制周期，轨迹回放用每行采样索引，均不依赖墙钟或物理子步数。控制器持有自己的积分、滤波、回放游标或网络隐状态。

| 边界 | 实验循环的职责 |
| --- | --- |
| 全量初始化或重新开始 | 先取 `obs = env.reset()`，再 `controller.reset(control_inputs(obs))` |
| 局部重新开始 | 先取 `obs = env.reset(ids)`，再 `controller.reset(control_inputs(obs), ids)`。观测全批，控制器只清选中行 |
| 仅仿真复位 | 保持控制器状态连续，与环境动作历史一致 |
| 在 RL 环境评估有状态控制器 | 从 `state.obs` 选取控制输入，自动重置后用本步 `state.done` 选出行号，下一次 act 前只重置这些行，不再次 reset 环境 |
| 仿真失败 | 中断本次验证并记录原因。恢复时同时全量重置环境和控制器 |

控制器可接收任务目标或由调用者注入的 `CommandBinding`。环境内的 CommandTerm 负责任务的目标演化，ActionTerm 负责把环境动作转换为执行器目标。每个目标只有一个来源，避免外部轨迹和环境内随机命令同时改写同一目标。控制器不持有 simulator handle，不直接写执行器，不负责推进仿真。

现有 [部署 Controller](./motrix-deploy.md) 消费单机 `RobotState` 与控制上下文，产生 `RobotCommand` 并参与停止流程。环境侧接口面向批量 Torch 张量。两侧可以复用纯推理函数或控制律，测量转换、动作标定与硬件时序留在各自边界。

### 仿真验证与 Bench

在 [Go2 闭环示例](../../examples/go2_policy_control.py) 中，控制器只读取 `policy`。调用方保存动作对应的目标，再从步进后的 `truth` 读取机身速度，计算每行的水平速度误差。

```python
with env.device_context():
    loop = ControlLoop(env, controller, control_groups=("policy",))
    obs = loop.reset()
    for _ in range(steps):
        target_xy = obs["target"][:, :2].clone()
        obs = loop.step()
        error = torch.linalg.vector_norm(target_xy - obs["truth"][:, :2], dim=1)
```

需要跨步保存的数据在借用期内复制。若命令会触发仅仿真复位，返回值可能已经是复位后的观测，验证原始物理终点的案例应关闭此类请求，或显式使用复位前捕获点。控制器对比固定初始条件、扰动和目标序列，控制器随机源与场景随机源隔离。

性能测试复用 `motrix_bench.PreparedCase` 的预热、同步与计时。`motrixlab.benchmark.workload.prepare_control_case(loop)` 在计时前重置环境和控制器，将 `loop.step` 作为被测调用。调用方管理设备上下文和环境生命周期。各口径独立报告。

| 测量对象 | 计时区间 | 解释 |
| --- | --- | --- |
| 现有 `physics.step` | 原生物理步 | 保留当前场景准备和复位方式 |
| 现有 `env.step` | 预生成动作下的 `env.step(actions)` | 保留当前基线，不计入推理 |
| 闭环控制 | 选取控制输入、`controller.act`、`env.step`、保存下一帧引用 | 标明控制器、批宽、设备和控制周期。计时外完成验证汇总与文件写入 |

GPU 闭环沿用每样本末尾同步。若将异步推理放到 `before_step`，还须在计时开始前完成同步，否则推理耗时会进入环境样本。预热会改变控制器和仿真状态，要求同一起点的对比应在预热后共同复位，并恢复相同的输入序列和随机条件。

## 2. SimApp 与机器人查看

`motrix_env_core.sim.app.SimApp` 接收 `scene`、可选 `sim`、`num_envs`、`backend`、`sim_device`、`render_spacing` 和可选 `render`。省略 `sim` 时每实例创建 `SimCfg()`。将现有 `resolve_sim_placement` 的实现归到 `sim.registry`，保留环境 registry 的公开导入路径，使纯仿真层无需加载环境注册逻辑。通过该函数选定设备，在 `execution_device_context` 内调用 `resolve_env_backend` 检查运行能力。构造与后续仿真、窗口操作都在该设备上下文内完成。

1. 构造时校验场景和仿真配置，确定渲染模式，创建一次 backend。执行一次 `compile_writes({}, reset=True, forward_kinematics=True)` 返回的程序，使首帧有默认姿态和有效运动学。该操作不推进时间。
2. `render=None` 表示暂不开窗。传入窗口 `RenderConfig` 则立即打开。首版只支持交互窗口，显式拒绝 headless 和 record。离屏输出涉及模型编译期配置，继续由已有渲染接口负责。
3. `open()` 在原 backend 上创建或替换窗口，先释放旧 renderer，保留物理状态。`render()` 仅呈现当前快照。`step(substeps=1)` 只推进正整数个物理步，使用 backend 无结果缓冲时的异常契约。未开窗也可以手动推进。
4. `run(substeps=1, fps=60)` 要求窗口已打开。每帧推进指定步数再呈现，`substeps=0` 专指循环只呈现，不调用 `step(0)`。按单调时钟限帧，慢帧不补步。物理时间由步数与 `SimCfg.dt` 决定，帧率只约束墙钟时间。无须给所有 backend 增加 `dt`。
5. 窗口关闭时循环退出。后端 renderer 负责将原生关闭竞态归一到已有 `is_closed`，其他异常透传。`close()` 幂等，先释放 renderer 再释放对 backend 的引用，实例关闭后不能重用。支持上下文管理，退出时调用 `close()`。

`mxlab view robot=...` 的 MotrixSim 路径保留现有场景、相机、单环境和 CPU 约束。静态展示的调用形态为

```python
with SimApp(scene, backend="motrixsim", render=RenderConfig()) as app:
    app.run(substeps=0, fps=ROBOT_VIEW_FPS)
```

MuJoCo 的 core backend 只编译场景，保留应用侧 passive viewer。直接请求用它构造 `SimApp` 时按 backend 能力报错。具体引擎 import、窗口异常和 GPU 数据同步均留在插件或对应的应用适配路径。

## 3. 两种 Manager 环境共用什么

### 构建和数值依赖

任务环境的公开操作为 `reset(env_ids: torch.Tensor | None = None) -> EnvObs` 和 `step(actions: torch.Tensor) -> EnvObs`。两者都返回全批观测。动作是同设备、形状为 `(num_envs, action_dim)` 的只读借用张量。首次显式重置不接受行号，随后可用一维整数张量指定互异、有效的原始行号。

`ManagerBasedEnvCfg` 声明动作、命令、事件、观测和共享数据。`ManagerBasedRLEnvCfg` 继承这些声明，增加奖励、终止条件、回合指标和回合时限。`ManagerBasedEnv` 复用训练配置时需要先清空奖励、终止和回合指标，并移除依赖回合重置的事件。命令自身的 `metric()` 张量仍可用。只有 RL 工作流使用 `max_episode_seconds`，Manager 的超时仍需显式配置 `time_out`。

通用层不导入 `motrix_env_core.rl`。`RLManagerRuntime` 继承 `ManagerRuntime`，复用模型查询、读写绑定、动作、命令、事件和观测，在同一组绑定上装配回合计算。RL 计算内核在命令更新之后、命令推进之前依次计算终止、奖励和回合指标。

`ManagerRuntime` 按 [查询与绑定规则](./manager/typed-sim-inputs.md) 分两段构建。

1. **构造期**收集 action 依赖快照与模型查询，编译一次模型。依次组装 shared、command、action、event，按环境类型装配 RL 项，再装配 observation terms。合并额外查询，编译并绑定读写程序、命令和动作，解析 reset program。此时动作空间可用。
2. **首次全量重置后**使用真实观测样本推导规格并建立 `ObservationManager`，构造完整 program 和执行器，直接用首帧填充历史。此前读取 `observation_spec` 明确报错。禁止为推导维度多跑一次工厂、reset 或带噪采样。

| 状态 | 唯一所有者 | 其他组件的访问方式 |
| --- | --- | --- |
| 模型事实、读快照、写入目标 | backend 及其编译程序 | runtime 持有程序和绑定关系，term 借用读视图、原地填写声明的写缓冲 |
| 原始动作、执行器延迟、命令状态、事件时钟 | 对应 manager 或 term | 按既有阶段推进，[动作延迟](./manager/actuator-delay.md) 与原始动作历史独立 |
| 观测双缓冲、历史、待发布标记 | `ObservationManager` | 两个环境借用同一类 `EnvObs`，不增加第二套观测页 |
| 全局控制步、引擎结果与失败掩码 | 各自的环境前端 | runtime 借用引用，RL 继续使用基类已有张量 |
| 回合步数、截断 | `ArrayRLEnv` | 仅 RL 上下文借用 |
| 奖励、终止、回合指标 | RL 路径的 Reward、Termination、Metrics managers | `ArrayEnvState` 投影视图，不复制 |

### 上下文与执行器

公共 `ManagerContext` 保留行号、shared、actions、commands、实时指标、控制周期、随机源、公共步数与预算、物理失败掩码和 `sim_reset_requested`。`RLManagerContext` 扩展 `reward`、`terminated`、`truncated`、`episode_steps`、`max_episode_steps`。每个实例只创建一种上下文。任务路径不分配占位奖励、终止掩码、回合归约缓冲或 `EvaluationOutputs`。

- 通用回调标注 `ManagerContext`。需要回合数据的回调显式标注 `RLManagerContext`，例如 `time_out`、读取终止掩码的奖励和使用回报采样的 WBT 命令。构建时按实际上下文校验声明，RL 可接收两种签名，任务环境只接收通用签名。校验覆盖 resolver、事件、命令和有状态回调，错误给出 term 名和 hook。不能靠扫描函数体推断依赖。
- 两种上下文都满足 kernel-data 叶子约束。继承字段必须对受支持的 Torch Dynamo 可见，避免依赖子类 `__slots__` 含有父类字段。SuperMimic 的想象环境显式构造 RL 上下文。
- 保留一个 `ManagerProgramResolver` 和一个 `TorchManagerExecutor`。前端选择对应的物理后计算体，复用已绑定的事件和命令。在同一个编译图内静态展开所选阶段，无每步模式分支，不把每个阶段拆成独立的 `torch.compile` 调用。RL 仍按原顺序计算，空奖励组也保留清零语义。

### Runtime 与环境的调用边界

环境持有阶段之间的控制流。runtime 内部按以下粒度提供操作，以便 RL 子类能在正确时点观察转移。

| 操作 | runtime 执行的工作 | 环境负责的决定 |
| --- | --- | --- |
| `_apply_actions(actions)` | 处理到期事件，运行物理前计算，填充写缓冲 | 捕获起点和处理后的动作 |
| `_advance_physics(result)` | 提交合并写入，推进控制目标与物理，填入逐行状态 | 失败时中断采集或交由 RL 处理 |
| `_refresh_sim_reads(env_ids=None)` | 执行已编译的读程序 | 选择整批读回或重置行读回，捕获物理终点 |
| `advance_task()` 或 `evaluate(truncated)` | 执行构建时选定的任务或 RL 计算图 | RL 环境先执行自己的 `_post_physics(state)` 捕获钩子 |
| `_reset_task_rows(ids)`、`_reset_sim_rows(ids, episode_reset)` | 分别处理任务私有状态和仿真复位 | 选择行集、合并请求、在重写前保存终点 |
| `ObservationManager.commit()` | 提交待发布观测，供前端读取当前 `EnvObs` | 选择 step 换页或显式 reset 原页更新，决定返回观测还是转移 |

执行器保留公共的物理前与观测入口。任务计算体不接收转移输出，按序执行物理后事件、命令更新、命令推进。RL 计算体沿用 `evaluate(weights, buffers, outputs)`，在命令更新和推进之间插入 RL 求值。每个前端只调用对应的执行入口。两者复用同一组已解析的事件和命令调用记录。这样即使 RL 任务的奖励和终止组都为空，仍会写入本步转移输出，任务环境则完全不需要这些参数。

## 4. 控制步与重置

### 控制步

| 阶段 | 两条路径共有 | 仅 RL |
| --- | --- | --- |
| 开始 | 未初始化则先全量重置，清本步仿真复位请求 | 开启指标边界，清转移输出 |
| 物理前 | interval 事件 → action process → step 事件 → 合并写入 → 执行器推进 | 保留动作前后捕获点 |
| 物理 | 一次批量 `sim.step(sim_substeps, result=...)`，更新失败掩码，刷新读快照 | 读回后、求值前保留物理终点捕获点 |
| 物理后 | post_physics 事件 → command.update | 随后依次求终止与截断、RewardRuntime.update、奖励、回合指标 |
| 命令推进 | command.advance 每控制步一次 | 可读本次转移奖励 |
| 边界 | 公共步数加一，命令请求的仿真复位在发布前完成 | 先将引擎错误并入终止，再递增回合与公共步数，执行截断更新，合并处理 done 和仿真复位请求 |
| 发布 | 选定下一观测页，整批采样并提交一次 | 将观测与转移字段投影成 `ArrayEnvState` |

任务环境遇到非零引擎状态时，在物理步后立即停止，不运行后续回调、计步或发布观测。异常报告失败行和原始状态码。物理可能已部分推进，实例须经一次无参数 `reset()` 恢复，不能继续 step 或只重置部分行。该策略对采集明确暴露中断，代价是 GPU 判断失败时可能同步。RL 热路径沿用原有的错误合并逻辑。

### 重置的两个独立决定

先确定哪些行要重置任务状态，再确定哪些行要重写仿真。后者包含前者。一次合并只提交一次 backend reset。命令 `reset(ctx, env_ids, episode_reset)` 的最后一个位置参数是对齐本次 K 行的布尔掩码，沿用 RL 接口的参数名。它表示是否从任务起点重新开始，不能据此推断上一回合结束。

| 触发来源 | 重置任务状态 | 重写仿真并调用 command.reset | 观测发布 |
| --- | --- | --- | --- |
| 首次或后续 `reset()` | 所有行 | 所有行 | 全批首帧，回填历史 |
| 初始化后 `reset(ids)` | 选中行 | 选中行 | 全批采样一次，选中行回填，其余行追加 |
| command.advance 请求 | 无 | 请求行 | 随本次 step 发布一次，保留连续历史 |
| RL 自动重置 | done 行 | done 与请求行的并集 | 随本次 step 发布一次，done 行回填 |
| RL 显式仅重置仿真 | 无 | 选中行 | 不发布 |

- 首次 `reset()` 先刷新读快照，运行一次 startup，有写入才再刷新。每次无参数重置在仿真读回后运行一次 command.update。部分重置沿用现行语义，由 command.reset 写齐选中行派生值，不额外推进全批命令。显式空行集在初始化后直接返回当前观测。重置不推进时间。
- `ResetManager` 把任务私有状态重置与回合专用工作分开。两条路径都重置选中行的有状态观测、interval 时钟、原始动作和历史标记。RL 保持回合事件、奖励私有状态、观测私有状态、指标结算的既有相对顺序，回调读完旧步数再清零。首版非 RL 拒绝声明 `reset_mode="episode_reset"` 的有状态事件，支持 `sim_reset`。
- 仿真复位统一清选中行控制目标，调用 command.reset，再执行 sim_reset 项、提交写入、复位执行器延迟并刷新所选行。保留未显式改写的物理参数覆盖。上下文和读取始终为全批，按原始行号 gather，输出为紧凑 K 行，向目标只 scatter 一次。
- 观测沿用 [history 契约](./manager/observation-history.md)。通用 `EnvObs`、`ObservationSpec` 和 Manager 观测组装要求至少一个有效具名组。把 `policy` 必填校验移到 RL 前端发布首帧和规格的边界，保留 RL 的 `.policy` 和 `.value_or_policy` 访问约定。任务环境允许只定义传感器与参考量，按名字读取，缺失组不回退到第一组。局部 reset 也可能改变未选中行的噪声和传感器状态。

## 5. 接入与兼容边界

**注册和调用。** 复用 `registry.envcfg`、`registry.env` 和 `EnvBuildSpec`。注册与构造均接受 Direct RL、Manager RL 和 Manager 任务三类。按注册类分派，`registry.make` 与 `EnvBuildSpec.make` 返回 `ArrayRLEnv | ManagerBasedEnv`。`mode="play"` 仍只选择配置变体。两种 Manager 使用相同的设备上下文和 renderer 创建契约。

- `mxlab view env=<env-id>` 只使用动作空间、设备、步进和渲染。训练、恢复运行、`TrainerContext.resolve_env` 和部署源 rollout 均检查 RL 环境类型。
- [Go2 闭环示例](../../examples/go2_policy_control.py) 用 `make_go2_control_cfg()` 直接创建非 RL 环境。它与 `go2-walk-flat` 共享场景、关节动作、步态和策略观测编码，额外提供未缩放的 `target` 和 `truth` 供评估使用。部署侧的 `motrix_deploy.policy.torch_adapter.load_onnx_inference` 从已读取的 [APPO 部署产物](../../artifacts/go2-walk-flat.deploy/manifest.json) 加载一次策略，把单环境的 Torch 观测转换成 NumPy 向量传给 `OnnxPolicy.infer`，再将动作还原为原设备上带批维度的 Torch 张量。多环境控制需要支持相应批宽的推理函数。

从仓库根目录运行以下命令打开 MotrixSim 交互窗口，无需先训练。按住 W/S 前进或后退，A/D 左右平移，Q/E 转向，松开按键站立。R 重置，F 切换相机跟随，Esc 或关闭窗口退出。

键盘输入更新任务的速度指令，策略只读取 `policy` 观测。终端实时显示实测机身速度、目标速度和水平速度误差。机器人跌倒时，实验循环重置环境和控制器。

```bash
python examples/go2_policy_control.py
```

**SuperMimic。** `SuperMimicEnv` 继续作为 Manager RL 子类。把它依赖的私有成员访问收敛到真实扩展点。

1. 公共 term 构造完成后，子类用已有 `BuildContext` 构造 world state/context 并在读程序编译前声明附加查询。首次规格可用后，用现有 `observation_groups`、动作布局、绑定好的 query 视图和 term resolver 装配 capture，避免二次编译。
2. 保留 `_pre_action`、`_post_action`、`_post_physics` 的相对位置。所有将重写仿真的行，含仅重置仿真的行，在写入前复制终点传感器值。发布后按行合并 `next_*`。训练转移的终点与返回给策略的新起点可以不同。

**导入路径。** 通用观测 `EnvObs` 位于 `motrix_env_core.observations`。`motrix_env_core.rl.env` 定义 `ArrayRLEnv` 与 `ArrayEnvState`。`rl.direct` 和 `rl.manager.env` 分别定义 Direct 与 Manager 的 RL 前端和配置。`RLManagerContext` 位于 `rl.manager.context`。通用 term 继续使用 `manager.context.ManagerContext`。

## 6. 验收边界

| 范围 | 可观察结果 |
| --- | --- |
| 查看机器人 | 首帧姿态有效，静态循环零物理步，替换窗口不改物理状态，关闭与异常退出释放窗口。MuJoCo 仍走原路径 |
| 闭环验证 | 只有具名传感器组的任务能接入回放与反馈控制器。局部重置只清对应行积分，仿真复位保持积分，RL 自动重置不重复复位。验证真值与控制输入分离，计时标明是否含推理 |
| 任务采集 | 固定 seed 与动作，在无失败且无回合边界的相同任务上，与空 RL 项的 Manager 对照逐帧观测、命令相位与动作历史。首帧只消费一次随机数 |
| 重置 | 非连续、乱序行选择，混合任务与仿真复位，历史、动作、延迟与控制目标按表变化。引擎失败无伪造样本，全量重置后可恢复 |
| RL 回归 | 同版本依赖、设备、seed 和输入对照改造前后的观测、奖励分项、终止、截断、metrics 和回合长度。覆盖显式局部重置、超时与引擎错误 |
| 扩展与性能 | SuperMimic 捕获复位前终点，训练入口拒绝任务环境。Direct 和 Manager 各跑训练 smoke，检查 Torch 编译图复用、动态 K 行复位与 GPU 同步开销 |

确定性的生命周期行为进入长期测试。全仓改名扫描、代表任务逐位对照、真实窗口、训练与硬件性能属于迁移或集成验收。首版不引入场景快照恢复、采集文件格式、非 RL Direct 工作流或新的仿真后端。
