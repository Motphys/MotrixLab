# 编写 ManagerEnv 环境

`ManagerEnv` 是 Manager 工作流前端：动作、命令、重置、观测、奖励与终止不在环境类中手写，
而是作为逐项（term）的声明式配置写入 `ManagerBasedEnvCfg` 的各个配置组，由 manager 运行时
以批量 torch kernel 的方式执行。它适合项数量多、需要组合复用 mdp 项的任务
（如 locomotion、whole-body tracking）。

与 DirectEnv 的选型对比见[环境构建总览](index.md)。本页先用一个最小骨架展示全貌，
再逐组介绍每一项的职责与定义方式。

## 最小骨架

Manager 工作流不需要子类化 `ManagerEnv`：写好一个 `ManagerBasedEnvCfg` 配置，
再把通用环境类注册到环境名上即可：

```python
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager import (
    ManagerBasedEnvCfg,
    ManagerEnv,
)

# —— 各配置组的声明见下文，这里先省略 ——

@registry.envcfg("my-task")
@configclass
class MyTaskEnvCfg(ManagerBasedEnvCfg):
    scene: SceneCfg = SceneCfg(file="my_model.xml")
    actions: ActionsCfg = ActionsCfg()          # 必须至少有一个动作项
    observations: ObservationsCfg = ObservationsCfg()  # 必须有 policy 观测组
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


registry.env("my-task")(ManagerEnv)
```

配置组补齐并注册后，先初始化环境，再按观测规格创建网络：

```python
import torch


env = registry.make("my-task", num_envs=64)
state = env.initialize()
spec = env.observation_spec
policy = torch.nn.Linear(spec.policy.space.shape[0], env.action_space.shape[0])
obs = state.obs["policy"]
```

`initialize()` 返回首帧状态。在调用它之前读取 `env.observation_spec` 或 `env.state`
会抛出 `RuntimeError`；读取这些属性不会自动初始化环境。

配置里的每个组是一个 `@configclass` 数据类，字段名即项名，字段值是项配置对象。
构造方法接收 `BuildContext`，通过 `ctx.cfg`、`ctx.model`、`ctx.num_envs`、
`ctx.actions` 和 `ctx.commands` 读取配置、模型与已创建的项，不接收整个环境。
数值回调接收的是 `ManagerContext`，不要混用两者。
其中 `ctx.actions` 的类型为 `Mapping[str, ActionState]`，`ctx.commands` 为
`Mapping[str, CommandTerm]`，`ctx.sim` 与 `ctx.metrics` 为 `Mapping[str, torch.Tensor]`。
这些映射运行时是普通 `dict`，构造后 key 固定；回调只读取条目或原地更新 tensor，不修改映射结构。
`Mapping` 从 `collections.abc` 导入。下文按组介绍各项的职责与定义。

## 生命周期

`ManagerEnv` 同样继承 `ArrayEnv`，step 时序与 auto-reset / truncation 语义与 DirectEnv 一致。
Manager 前端的公开接口统一使用 torch：`step(actions)` 接收浮点动作张量；`reset(env_ids)`
（含 `sim_reset_ids`）接收整数 `torch.Tensor`，例如 `env.reset(torch.tensor([0, 2], dtype=torch.long))`；
传入 numpy 数组会抛出 `TypeError`。
下图把各回调整合进流水线：绿色是 manager kernel 执行的部分——普通函数，
由 manager 运行时按签名解析并批量调度；紫色是 manager 的主机侧 Python 回调，
蓝色是框架——编排各阶段的宿主与其自身的数据通路：

```{image} /_static/images/tutorial/manager-env-lifecycle-light.svg
:alt: ManagerEnv 单个控制步流水线，包含 done 行分支：apply_action → physics_step → compute_transition → 截断判定 → done? 将 done 行送入 auto-reset 微流程、存活行送往 compute_observation
:class: only-light
```

```{image} /_static/images/tutorial/manager-env-lifecycle-dark.svg
:alt: ManagerEnv 单个控制步流水线，包含 done 行分支：apply_action → physics_step → compute_transition → 截断判定 → done? 将 done 行送入 auto-reset 微流程、存活行送往 compute_observation
:class: only-dark
```

与 DirectEnv 的两点区别：各项回调不在环境类里手写，而由配置组声明、manager 运行时
以批量 torch kernel 执行；运行时在首次使用时编译并缓存数值 kernel。动态 reset 批宽等变化仍可能触发编译特化，
不应假定启动后永远不会再编译。

## 动作项（actions）

**做什么**：每个控制步把策略输出的动作批次变换为执行器控制量并写入仿真器。
各项的动作空间（一维 `Box`、float32）按声明顺序拼接成整个环境的 `action_space`，
策略动作也按同样切分分发给各项。

**如何定义**：一个动作项由两部分组成——

1. `ActionCfg` 子类：声明静态参数与执行器路由，`__call__(ctx, actuators)` 返回运行时 term。
   `actuator_names=None` 时控制全部执行器，写显式名称时只控制列出的执行器；
   一个执行器只能归属一项。空元组 `()` 表示本项不写执行器目标。
2. plain frozen dataclass 的 `ActionState` 子类：持有持久状态（`torch.Tensor` 字段，
   按环境行）与静态模型数据（标量或无 batch 维的 tensor 字段）；manager 会附加共享的
   原始动作历史（`action_queue`、`action_ptr`）。`ActionTerm` 子类在 `__init__` 中接收
   `(action_space, state)` 并实现两个方法：`_process(actions)` 把动作批次变换为本项
   路由执行器的控制量，`_reset(env_ids)` 清理选中行的持久状态。基类持有原始动作
   历史：它的 `process()` / `reset()` 会包一层调用你实现的方法。

```python
@dataclass(frozen=True, slots=True)
class MyJointActionState(ActionState):
    default_angles: torch.Tensor     # 静态模型数据：各执行器默认角 (A,)
    action_scales: torch.Tensor      # 静态模型数据：各执行器缩放 (A,)


class MyJointAction(ActionTerm):
    state: MyJointActionState

    def _process(self, actions: torch.Tensor) -> torch.Tensor:
        return actions * self.state.action_scales + self.state.default_angles

    def _reset(self, env_ids: torch.Tensor) -> None:
        ...  # 为重置行重采样每回合随机化


@configclass(kw_only=True)
class MyJointActionCfg(ActionCfg):
    actuator_names: tuple[str, ...] | None = None
    scale: float = 0.5

    def __call__(self, ctx: BuildContext, actuators) -> ActionTerm:
        default_angles = ...  # (A,) 从机器人默认 key pose 解析
        state = MyJointActionState(
            action_queue=torch.zeros((ctx.num_envs, 2, len(actuators)), dtype=torch.float32),
            action_ptr=torch.zeros(1, dtype=torch.int64),
            default_angles=default_angles,
            action_scales=torch.full((len(actuators),), self.scale),
        )
        space = joint_position_action_space(actuators, default_angles, self.scale)
        return MyJointAction(space, state)
```

## 观测项（observations）

**做什么**：把仿真状态与命令拼装成命名观测组。`policy` 必须存在，`value` 可选，
用于提供独立的 critic 观测。任务可以声明 `goal` 等其他组。每组内部按声明顺序拼接各项输出，
各组分别配置自己的历史长度。组名与空间由 `env.observation_spec.groups` 描述，
数值通过 `state.obs["policy"]`、`state.obs["goal"]` 等方式读取。

RL provider 显式选择要消费的组，再决定拼接还是分别传给网络。发布 `goal` 组并不会自动
把它加入所有 provider 的 actor 输入。目标的更新与重置仍由 command 负责，goal 观测项
只读取当前目标表示；goal 内的未来参考帧不属于观测历史。

**如何定义**：编写返回观测张量的普通函数，再用 `FuncObservationCfg` 配置它，
无需为简单观测单独定义配置子类。例如，下面的函数计算机器人基座坐标系下的重力方向：

```python
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.math.quaternion import rotate_inverse


def projected_gravity_obs(ctx: ManagerContext) -> torch.Tensor:
    base_quat = ctx.sim["robot_base_quat"]  # (N, 4)，在 queries 中声明
    gravity = base_quat.new_zeros((base_quat.shape[0], 3))
    gravity[:, 2] = -1.0
    return rotate_inverse(base_quat, gravity)  # (N, 3)


gravity = FuncObservationCfg(func=projected_gravity_obs)
```

函数首参数注解为 `ManagerContext`，返回注解为 `torch.Tensor`，输出是二维 `(N, D)`
张量：`N` 为环境数，`D > 0` 为固定的单帧宽度，无需声明 `size`。
首次 `initialize()` 先正式重置所有环境、读取仿真数据并更新命令，再用真实张量调用原始观测函数，
从 `(N, D)` 输出推导宽度。随后框架分配观测与历史缓冲、构建完整数值 kernel，并计算首帧；
后续 `reset()` 复用已有规格和 kernel，不重复探测宽度或重新构建完整数值程序。

函数只读取状态，不修改输入或推进命令；可以返回输入的视图，框架会先复制再处理。
输出形状不能依赖张量数值。真实张量探测本身允许 `.item()`，但观测函数仍须满足
`torch.compile` 的执行约束：`.item()` 和依赖数据的 Python 分支可能导致图中断或编译失败，
不能据此假定任意 Python 逻辑都能编译。函数的其他参数可通过
`FuncObservationCfg(params={...})` 按名称传入。

需要在创建观测项时解析模型或组装静态参数，可定义 `ObservationTermCfg` 子类，
在 `__call__(ctx: BuildContext)` 中返回 `ObsTerm(dispatch, *args)`：

```python
from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm


@configclass(kw_only=True)
class ProjectedGravityObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(projected_gravity_obs)
```

通过配置的 `noise` 字段添加噪声，不在观测函数内手动添加。
`UniformNoiseCfg(amplitude=a)` 仅在组的 `enable_corruption=True` 时添加 `[-a, a)`
对称均匀噪声；组开关默认为 `False`，即使项已配置 `noise` 也不会加噪。
后处理依次执行噪声、`clip`、`scale`：`clip=(min, max)` 限制观测范围，
`scale` 调整网络输入幅度，大于 1 放大、小于 1 的正值缩小。噪声幅度和裁剪边界均以
缩放前的信号单位表示。这些处理不改变仿真状态，也不会修改返回的源张量。
下面将噪声与历史配置在同一个 policy 组中。

### 配置观测历史

在 `ManagerObservationGroupCfg` 上设置 `history_length`，每组独立生效：

```python
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ManagerObservationsCfg


@configclass
class PolicyObsCfg(ManagerObservationGroupCfg):
    history_length: int = 3
    enable_corruption: bool = True
    gravity: ProjectedGravityObsCfg = ProjectedGravityObsCfg(noise=UniformNoiseCfg(amplitude=0.05))


@configclass
class ObservationsCfg(ManagerObservationsCfg):
    policy: PolicyObsCfg = PolicyObsCfg()
```

默认只返回当前帧（组的 `history_length=None`，项的 `history_length=0`）；正的历史长度
包含当前帧。上例只有一个项，单帧宽度为 3，返回的 policy 观测宽度为 9，按旧到新顺序展开；`env.observation_spec.policy.frame_space`
描述单帧，`.space` 描述最终窗口。回合开始或重置后，用实际首帧重复填满窗口，
不会混入上一回合的历史。

观测依赖的仿真数据通过环境 `queries` 组声明，也可以把 `SimDataQuery` 作为 term 参数传入，
见下文「查询（queries）」一节。

## 奖励项（rewards）

**做什么**：每个控制步对当前状态给出一个标量评价，总奖励为 `ctrl_dt * sum(weight * term_value)`：
正 `weight` 是奖励，负 `weight` 是惩罚。

**如何定义**：一个奖励 term 是 `RewardTermCfg` 子类（自带 `weight: float` 字段），
`__call__(ctx)` 返回 `RewardTerm(dispatch, *args)`。dispatch 形如
`def xxx_reward(ctx, *args) -> torch.Tensor`（每环境一个评价值），
从 `ctx.sim["key"]` 读取 `queries` 声明的数据。

```python
def base_height_reward(ctx: ManagerContext, target_z: float,
                       sigma: float) -> torch.Tensor:
    error = ctx.sim["robot_base_pos"][:, 2] - target_z
    return torch.exp(-(error * error) / (sigma * sigma))


@configclass(kw_only=True)
class BaseHeightRewardCfg(RewardTermCfg):
    target_z: float
    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(base_height_reward, self.target_z, self.sigma)
```

## 终止项（terminations）

**做什么**：每个控制步对每个环境输出一个布尔值，任一项为真即回合 `terminated`
（区别于超时 `truncated`）。

**如何定义**：一个终止 term 是 `TerminationTermCfg` 子类，`__call__(ctx)` 返回
`TerminationTerm(dispatch, *args, metric_names=(...))`。dispatch 形如
`def xxx_termination(ctx, *args) -> torch.Tensor`（每环境一个布尔掩码）；
`metric_names` 可选，把 dispatch 写入 `ctx.metrics` 的每环境量登记为可读指标。

```python
def bad_orientation_termination(ctx: ManagerContext, threshold: float) -> torch.Tensor:
    tilt_sq = ...  # 各环境基座倾斜角的平方
    ctx.metrics["base_tilt"][:, 0] = tilt_sq
    return tilt_sq > threshold * threshold


@configclass(kw_only=True)
class BadOrientationTerminationCfg(TerminationTermCfg):
    threshold: float

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(bad_orientation_termination,
                               self.threshold,
                               metric_names=("base_tilt",))
```

## 重置事件（events）

**做什么**：初始化、显式或自动回合重置、命令项请求的 sim-only reset 时，重置事件改写
选中环境行的仿真器状态——初始位姿、速度、关节角等。先执行 command reset hooks，
再按 `events` 声明顺序执行 reset 事件；它们共用一个 compiled reset kernel 和一个 reset
write program，只向 backend 提交一次 reset。

**如何定义**：继承 `EventCfg` 并设置 `mode="reset"`，`__call__(ctx)` 返回
`EventTerm(dispatch, *args, mode="reset", sim_writes={...})`。`sim_writes` 声明本事件要写的
仿真状态（`BodyPositionWrite`、`JointVelocityWrite` 等，键名即 dispatch 里的写入通道）。
dispatch 计算写入值，签名为
`(ctx: ManagerContext, env_ids: torch.Tensor, sim_writes: Mapping[str, torch.Tensor], *static)`。
`ctx` 与 query 参数始终保持全批 N 个环境；`env_ids` 是本次 reset 的 K 个原始环境行号，
读取全批输入时按这些行号 gather。只有 `sim_writes` 是紧凑布局：第 j 行对应环境
`env_ids[j]`，不要再用 `env_ids` 索引写入缓冲。
`sim_writes` 运行时也是普通 `dict`，key 固定；dispatch 原地写入 tensor，不修改映射结构。

```python
from collections.abc import Mapping

from motrix_env_core.manager.events import EventCfg, EventTerm, ManagerEventsCfg


def _reset_body_pos(ctx: ManagerContext, env_ids: torch.Tensor,
                    sim_writes: Mapping[str, torch.Tensor],
                    spawn: tuple[float, float, float],
                    noise: tuple[float, float, float]) -> None:
    position = sim_writes["position"]  # 本次 reset 的紧凑 (K, ...) 行
    ...  # 写入带随机化的初始位置


@configclass(kw_only=True)
class BodyPosResetCfg(EventCfg):
    mode: str = "reset"
    spawn: tuple[float, float, float]
    noise: tuple[float, float, float] = (0.02, 0.02, 0.005)

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _reset_body_pos,
            self.spawn,
            self.noise,
            mode=self.mode,
            sim_writes={"position": BodyPositionWrite((base_link,))},
        )


@configclass
class EventsCfg(ManagerEventsCfg):
    body_position: BodyPosResetCfg = BodyPosResetCfg(spawn=(0.0, 0.0, 0.5))
```

上例使用 `ManagerEventsCfg` typed group，也支持普通字典：
`cfg.events = {"body_position": BodyPosResetCfg(spawn=(0.0, 0.0, 0.5))}`。
同一 `events` 组还接受每控制步触发的 `mode="step"` 事件，以及设置
`interval_range_s=(low, high)` 的 `mode="interval"` 事件（边界有限且满足
`0 < low <= high`）；reset 事件不使用该间隔设置。
所有 reset 写路由必须互不重叠，声明顺序不允许后一个事件覆盖前一个事件的路由。
dispatch 中的 `ctx.sim` 保持 reset 前的快照；共享 write program 提交后才刷新读取。

## 命令项（commands）

**做什么**：维护命令状态并在每个周期推进——速度指令采样、curriculum、参考动作推进等。
命令项还产出指标：用 `metric(name=...)` 声明 tensor 字段（批级指标用
`metric(name=..., scalar=True)`），即可通过 `env.state.metrics` / `env.metrics` 读取。
大多数任务直接复用内置命令即可，不需要自定义。

**如何定义**：一个命令 term 是 `CommandCfg` 子类，`__call__(ctx)` 返回
plain frozen dataclass 的 `CommandTerm` 子类，实现三个实例方法回调：

| 回调                     | 执行位置          | 职责                                       |
| ------------------------ | ----------------- | ------------------------------------------ |
| `update(ctx)`            | evaluate kernel   | 更新本周期派生命令数据                     |
| `advance(ctx)`           | transition kernel | 推进持久命令状态；置 `ctx.sim_reset_requested` 可请求该行在步骤末尾重算仿真状态 |
| `reset(ctx, env_ids, episode_reset)` | reset kernel | 重置 `env_ids` 指定的 K 个原始环境行的持久命令状态；对齐的 bool `(K,)` `episode_reset` 为 True 表示回合重置，为 False 表示 sim-only reset |

实例方法的完整签名为
`reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None`。
三个 hook 都接收同一个全批 `ManagerContext`（N 行）；reset 范围通过显式参数传入，不存放在 context 上。
按 `env_ids` 对常驻命令状态 gather/scatter，用 `episode_reset` 限定回合级统计。
`episode_reset` 是与 `env_ids` 对齐的 bool `(K,)` 张量：`True` 表示回合级重置（含初始化与显式重开），
`False` 表示仅重置仿真器、当前回合继续。它不等于 `terminated`，也不必然表示上一回合已经结束。
`ctx.terminated[env_ids]` 给出本转移的终止并集在选中行上的值（evaluate kernel
在 reward 求值前写回该并集，因此 reward term 可以直接读取本步终止；command
`update` hook 执行更早，在普通 `step()` 中读到的是已清零为 `False` 的缓冲区，
而不是上一转移的并集）。若需要上一转移的标记，应显式保存在 command 自有状态中。
sim-only reset 不重启回合 bookkeeping，也不清空动作历史。

## 查询（queries）

**做什么**：声明各项需要的仿真数据与结构信息，由框架编译成批量读取程序。
`queries.data` 是仿真数据查询（`JointPositionQuery`、`LinkPositionQuery` 等），
`queries.model` 是模型查询（`ActuatorKpQuery`、`BodyJointPositionLimitsQuery` 等）。

**如何声明**：通常在配置的 `__post_init__` 中根据机器人配置填充：

```python
def __post_init__(self) -> None:
    joint_names = ...  # 由 scene.objs.robot 解析
    base_link = ...    # 基座 link 名
    self.queries.data["robot_dof_pos"] = JointPositionQuery(joints=joint_names)
    self.queries.model["robot_joint_position_limits"] = BodyJointPositionLimitsQuery(body=base_link)
```

项也可以把 `SimDataQuery` 作为 `ObsTerm`、`RewardTerm` 等的参数传入；框架收集这些查询，
并在数值调用时传入对应的张量。环境显式查询按 key 合并，同名 key 必须完全一致，否则配置失败。
查询的编译与执行机制见
[SimBackend：与仿真器解耦](sim_backend.md)。

## 注册与变体

- **配置先于环境类注册**；registry 校验环境类继承 `ArrayEnv` 前端基类
  （`ManagerEnv` 或 `DirectEnv`），不要手动指定前端类型。
- 配置 docstring 首行与 `zh_CN:` 行分别作为环境的英文、中文描述。
- 同一环境的多个 preset 通过配置 factory 派生：子变体只覆写与共享配置的差异项
  （例如调低某个奖励权重）。

以内置 `microduck-ball-balance` 为例（源码见
`motrix_envs/src/motrix_envs/locomotion/ball_balance/microduck.py`）：

```python
@registry.envcfg("microduck-ball-balance")
def make_microduck_ball_balance_cfg() -> MicroduckBallBalanceEnvCfg:
    """Balance on top of a basketball with Microduck.

    zh_CN: 让 Microduck 双脚站在篮球上并保持平衡。
    """
    return MicroduckBallBalanceEnvCfg()


registry.env("microduck-ball-balance")(ManagerEnv)
```

注册完成后，`mxlab view env=<name>` 可以预览，按
[Task 配置](../training/task_config.md)创建训练 Task 即可开始训练。
