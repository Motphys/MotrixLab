# 编写 ManagerBasedRLEnv 环境

`ManagerBasedRLEnv` 是 Manager 工作流前端：动作、命令、重置、观测、奖励与终止不在环境类中手写，
而是作为逐项（term）的声明式配置写入 `ManagerBasedRLEnvCfg` 的各个配置组，由 manager 运行时
以批量 torch kernel 的方式执行。它适合项数量多、需要组合复用 mdp 项的任务
（如 locomotion、whole-body tracking）。

与 DirectRLEnv 的选型对比见[环境构建总览](index.md)。本页先用一个最小骨架展示全貌，
再逐组介绍每一项的职责与定义方式。

## 最小骨架

定义一个继承 `ManagerBasedRLEnvCfg` 的配置类，再把 `ManagerBasedRLEnv` 注册到同一个环境名下。

```python
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg

# —— 各配置组的声明见下文，这里先省略 ——

@registry.envcfg("my-task")
@configclass
class MyTaskEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(file="my_model.xml")
    actions: ActionsCfg = ActionsCfg()          # 必须至少有一个动作项
    observations: ObservationsCfg = ObservationsCfg()  # 必须有 policy 观测组
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


registry.env("my-task")(ManagerBasedRLEnv)
```

配置组补齐并注册后，先初始化环境，再按观测规格创建网络：

```python
import torch


env = registry.make("my-task", num_envs=64)
state = env.reset()
spec = env.observation_spec
policy = torch.nn.Linear(spec.policy.space.shape[0], env.action_space.shape[0])
obs = state.obs["policy"]
```

`env.reset()` 返回首帧状态。环境尚未初始化时，读取 `env.observation_spec` 或 `env.state`
会抛出 `RuntimeError`；读取这些属性不会自动初始化环境。

观测配置的外层通过 `@configclass` 字段声明组名，每个观测组仅在 `terms` 字典中声明项，
字典 key 即项名；历史、噪声开关等组级选项与 `terms` 分开配置。
其他 manager 配置组可通过 `@configclass` 字段声明项，字段名即项名，字段值是项配置对象。
配置工厂接收 `BuildContext`，通过 `ctx.cfg`、`ctx.num_envs`、`ctx.actions`
和 `ctx.commands` 读取配置与已创建的项，不接收整个环境。模型 Input、实时 Query 和显式 Write
在函数式 `params` 中声明；Action 通过配置的 `simbinding` property 声明仿真依赖，
Command 的同名 property 只声明实时 Query。数值项可绑定 Tensor 或合法 kernel-data 类型的
`SimModelDeclaration`；结构元数据留在构建层，详见下文「构建期模型依赖」。
通用数值回调的首参数标注为 `ManagerContext`。如果回调读取奖励、终止、截断或回合步数，请从 `motrix_env_core.rl.manager.context` 导入 `RLManagerContext` 并用它标注首参数。
其中 `ctx.actions` 的类型为 `Mapping[str, ActionTerm]`，`ctx.commands` 为
`Mapping[str, CommandTerm]`，`ctx.metrics` 为 `Mapping[str, torch.Tensor]`。
`ManagerContext` 不提供 simulator 数据映射；通过 Query 声明绑定显式 Tensor 参数。
这些映射运行时是普通 `dict`，构造后 key 固定；回调只读取条目或原地更新 tensor，不修改映射结构。
环境的 `action_terms`、`command_terms`、`observation_groups` 返回结构只读的映射视图，
可读取其中同一 runtime 对象，但不能增删或替换条目；term/Tensor 自身的状态仍遵循各自的读写契约。
`Mapping` 从 `collections.abc` 导入。下文按组介绍各项的职责与定义。

## 生命周期

`ManagerBasedRLEnv` 和 `DirectRLEnv` 共享 `ArrayRLEnv` 的步进和自动重置流程。
Direct 默认按配置的时限截断。Manager 需要在 `terminations` 中显式配置
`FuncTerminationCfg(func=time_out, time_out=True)` 才会按 `max_episode_seconds` 截断。
Manager 前端的公开接口统一使用 torch：`step(actions)` 接收浮点动作张量；`reset(env_ids)`
（含 `sim_reset_ids`）接收整数 `torch.Tensor`，例如 `env.reset(torch.tensor([0, 2], dtype=torch.long))`；
传入 numpy 数组会抛出 `TypeError`。
初始化后，若只想重置仿真而不结束回合，请显式传入空的回合行号：
`env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=ids)`，其中 `ids` 为目标行号张量。
仅重置仿真的行保留回合步数，不发布新观测。

下图把各回调整合进流水线：绿色是 manager kernel 执行的部分——普通函数，
由 manager 运行时按签名解析并批量调度；紫色是 manager 的主机侧 Python 回调，
蓝色是框架——编排各阶段的宿主与其自身的数据通路：

```{image} /_static/images/tutorial/manager-env-lifecycle-light.svg
:alt: ManagerBasedRLEnv 控制步：回合结束行先重置回合，再与仅请求仿真重置的行一起重置仿真，最后为所有行计算观测。
:class: only-light
```

```{image} /_static/images/tutorial/manager-env-lifecycle-dark.svg
:alt: ManagerBasedRLEnv 控制步：回合结束行先重置回合，再与仅请求仿真重置的行一起重置仿真，最后为所有行计算观测。
:class: only-dark
```

与 DirectRLEnv 的两点区别：各项回调不在环境类里手写，而由配置组声明、manager 运行时
以批量 torch kernel 执行；运行时在首次使用时编译并缓存数值 kernel。动态 reset 批宽等变化仍可能触发编译特化，
不应假定启动后永远不会再编译。

## 动作项（actions）

**做什么**：每个控制步把策略输出的动作批次变换为执行器控制量并写入仿真器。
各项的动作空间（一维 `Box`、float32）按声明顺序拼接成整个环境的 `action_space`，
策略动作也按同样切分分发给各项。

**如何定义**：优先使用已有动作配置。下面选择 robot 的全部执行器，围绕默认姿态输出关节位置目标；
`action_scale` 控制策略动作到目标位置偏移的缩放，输出按执行器名义控制范围裁剪；未定义范围时不限制上下界。

```python
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.sim.selection.actuator import ActuatorSelector

joint_action = JointPositionActionCfg(
    actuators=ActuatorSelector("robot"),
    action_scale=0.5,
    use_default_offset=True,
)
```

**自定义动作**：例如，让策略在 `[-1, 1]` 内直接给出控制量，再按每个执行器的名义控制范围裁剪。
配置负责构建动作空间和动作项，动作项只负责每步计算。这里用 `bounds` 确定动作维度，并把它保存在项上供每步裁剪：

```python
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True)
class ClippedControl(ActionTerm):
    bounds: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        targets = actions.clamp(min=self.bounds[:, 0], max=self.bounds[:, 1])
        self.sim["ctrl"].copy_(targets)


@configclass(kw_only=True)
class ClippedControlCfg(ActionCfg):
    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("ClippedControl requires actuators")
        return {"bounds": self.actuators.default_range, "ctrl": self.actuators.write.ctrl}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(model["bounds"].shape[0],))

    def __call__(
        self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]
    ) -> ClippedControl:
        return ClippedControl(bounds=model["bounds"])
```

在 `ActionCfg.simbinding` 中声明全部仿真依赖。`action_space()` 和 `__call__()` 接收同一份只读的 `model` 映射，
映射只包含按声明键提供的模型输入（本例为 `bounds` Tensor）；没有模型依赖时映射为空。
Manager 先调用 `action_space()` 并校验返回的 `Box`，再调用 `__call__()` 构造动作项。
框架在动作项可用前为其绑定 `raw_history`，无需自行分配、传入或更新历史。
只将运行时需要的模型值或派生量保存为动作项字段，不要保存整个映射或动作空间。

动作项是 `@dataclass(frozen=True)`。`self.sim` 只含实时 Query 和 Write，不含 `bounds` 这样的模型值。
Query 读取最近一次刷新的全批只读快照。实现 `process(ctx, actions)` 时，将借用的动作切片视为只读，
原地填写声明的 Write，不替换映射条目。框架不从返回值或执行器路由推断输出。
有滤波等加工状态时，在项上保存对应 Tensor，可实现 `reset(env_ids: torch.Tensor) -> None` 重置选中行。

`ctx` 是回调期间借用的实时上下文，不要保存在动作项上。动作处理发生在物理推进前，
此时 `ctx.episode_steps` 表示各环境在当前回合已完成的控制步数，`ctx.common_steps` 表示整个环境实例
累计完成的控制步数，两者都不包含本步。

**读取原始动作**：`ctx.actions[name]` 就是 `env.action_terms[name]` 中的动作项。观测和奖励可读取其加工结果，
也可用 `current()`、`previous()`、`history(offset)` 读取未经加工的策略动作。`ActionCfg.history_length`
包含当前帧，默认 2，最小为 2。例如设为 3 后，`history(2)` 返回两个控制步前的动作；
偏移必须是满足 `0 <= offset < history_length` 的整数，尚未填满的有效历史槽返回零。

`ActionManager.process_actions(ctx, actions)` 逐项记录该项的原始动作，再调用该项的 `process(ctx, actions)`。
不要假设 `ctx.actions` 中的其他项已处理完本步动作。
回合重置时，`ActionManager.reset()` 先清空选中行的历史，再调用项的 `reset()`；
共享游标与其他行不变。仅重置仿真时，不清空动作历史，也不重置动作项。

每个控制步在 `apply_action` 完成动作 shape 校验后，先执行到期的 interval 事件，
再在 fused pre-physics kernel 内依次运行 **process → step events**，只计算并填写输出 buffer。
`physics_step()` 将 step 状态写入与 applied controls 合并提交，再推进物理；
启用延迟时，在提交前推进一次控制历史。interval 写入不隐式 refresh，
因此后续 action 与 step 事件的 Query 仍读取最近一次 refresh 的快照，而不是 interval 写入后的状态。
动作处理按整批环境每控制步执行一次，不是每个 physics substep 的回调。

执行器目标延迟是 Manager 控制设置，不是 simulator 或物理 actuator 属性，也不配置在动作项中：

```python
from motrix_env_core.config.scene.actuator import RefActuatorCfg

cfg.scene.objs.robot.actuators = {
    "all": RefActuatorCfg(delay_min_lag=0, delay_max_lag=1),
}
```

`BodyCfg.actuators: dict[str, ActuatorCfg] | None` 统一声明新建执行器与 imported actuator 引用。
`JointActuatorCfg` 为新建的
`MotorActuatorCfg` 和 `PositionActuatorCfg` 提供 `joint_name`、`ctrl_range` 与 `force_range`。
`RefActuatorCfg` 引用所属 body 的 imported actuator，不含 `entity` 字段，不复制或改写其增益、阻尼、
限幅。可选的 `names` 与 `patterns` 互斥，使用 entity-local **actuator** 名，不是 target joint 名；
均省略时选择全部 imported actuator。未知名称、无匹配的 pattern 或选择重叠均报错。

字典同时决定模型包含哪些执行器：

- `None` 原样保留 imported actuator；`{}` 清空全部 imported actuator。
- 非空字典若只有新建声明，则替换 imported actuator；字典 key 成为新建执行器的 entity-local 名称。
- 只要含有 `RefActuatorCfg`，就保留全部 imported actuator。
  新建声明追加到其后，名称与 joint target 不得与 imported actuator 或其他新建声明碰撞。
  wrapper 的字典 key 标识引用组及其独立延迟组，不重命名执行器。

只有 wrapper 时保留 keyframe controls 与 activation state；移除、替换或追加执行器时清空
keyframe controls 与 activation state，保留关节位置和速度。

`ActuatorCfg.delay_min_lag/delay_max_lag` 是包含两端的非负整数 **control step** 范围。
每个 actuator 声明为独立组，RefActuatorCfg 可引用一组 imported actuator，组间目标不得重叠；不要求 actuator 绑定 joint，也不根据 actuator 类型解释 controls。
每个环境在 reset 时为每组独立采样 lag，组内共享，固定至下一次 reset。
执行器 controls 仅由 ActionTerm 声明和填写；所有事件模式均禁止 `CtrlTargetsWrite`。
Manager 在 action 请求计算后、物理推进前推进一次 history；全部 physics substeps 使用同一 applied target。
延迟不影响 raw action history、反馈或增益。DirectRLEnv 对非零延迟配置明确报不支持；直接 backend 写入仍立即生效。

重置完成后，Manager 读取实际 actuator controls，作为所选行的延迟历史初值，并重采样 lag；
不从关节位置推导 position target，也不将 motor 目标强制置零。原生 reset controls 不保证保持
最终 reset 姿态，任务需要的控制目标仍由 Action 负责，包括必要的 actuator 坐标与传动转换。
延迟不会随 XML export/deploy 自动传播。

`JointPositionActionCfg.action_space()` 按控制范围、偏移和缩放构建 `Box`，表达各执行器的策略动作边界。

`ActionCfg.actuators: ActuatorSelector | None` 默认为 `ActuatorSelector("robot")`，
选择该场景实体内全部 actuator。可传入 `ActuatorSelector(entity="robot", names=(...))`
选择 entity-local actuator 名，不是 target joint 名。`None` 表示不保留执行器路由，
配置不提供 `actuator_names` 字段。一个执行器路由只能属于一个动作项；位置控制示例需要非空选择，
其 Write 与模型 Input 使用同一选择。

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
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.link import RootLinkSelector


def projected_gravity_obs(ctx: ManagerContext, *, base_quat: torch.Tensor) -> torch.Tensor:
    gravity = base_quat.new_zeros((base_quat.shape[0], 3))
    gravity[:, 2] = -1.0
    return rotate_inverse(base_quat, gravity)  # (N, 3)


gravity = FuncObservationCfg(
    func=projected_gravity_obs,
    params={"base_quat": RootLinkSelector(entity="robot").quaternion},
)
```

函数首参数注解为 `ManagerContext`，返回注解为 `torch.Tensor`，输出是二维 `(N, D)`
张量：`N` 为环境数，`D > 0` 为固定的单帧宽度，无需声明 `size`。
首次 `reset()` 先正式重置所有环境、读取仿真数据并更新命令，再用真实张量调用原始观测函数，
从 `(N, D)` 输出推导宽度。随后框架分配观测与历史缓冲、构建完整数值 kernel，并计算首帧；
后续 `reset()` 复用已有规格和 kernel，不重复探测宽度或重新构建完整数值程序。

函数只读取状态，不修改输入或推进命令；可以返回输入的视图，框架会先复制再处理。
输出形状不能依赖张量数值。真实张量探测本身允许 `.item()`，但观测函数仍须满足
`torch.compile` 的执行约束：`.item()` 和依赖数据的 Python 分支可能导致图中断或编译失败，
不能据此假定任意 Python 逻辑都能编译。函数的其他参数可通过
`FuncObservationCfg(params={...})` 按名称传入。

所有输入都能在 `params` 中表达时，直接使用 `FuncObservationCfg`。
需要任务特有的构建期组装时，可定义 `ObservationTermCfg` 子类，
在 `__call__(ctx: BuildContext)` 中返回 `ObsTerm(dispatch, *args, kwargs={...})`。
backend ModelQuery 须在模型编译前直接通过函数式 `params` 或真实消费者的 Action `simbinding` 声明，
具体边界见下文；不在数值函数中解析 Input 或 Selector。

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
class ObservationsCfg(ManagerObservationsCfg):
    policy: ManagerObservationGroupCfg = ManagerObservationGroupCfg(
        terms={
            "gravity": FuncObservationCfg(
                func=projected_gravity_obs,
                params={"base_quat": RootLinkSelector(entity="robot").quaternion},
                noise=UniformNoiseCfg(amplitude=0.05),
            ),
        },
        history_length=3,
        enable_corruption=True,
    )
```

默认只返回当前帧（组的 `history_length=None`，项的 `history_length=0`）；正的历史长度
包含当前帧。上例只有一个项，单帧宽度为 3，返回的 policy 观测宽度为 9，按旧到新顺序展开；`env.observation_spec.policy.frame_space`
描述单帧，`.space` 描述最终窗口。回合开始或重置后，用实际首帧重复填满窗口，
不会混入上一回合的历史。

观测依赖的仿真数据通过 `SimDataQuery` term 参数绑定为 Tensor；上述 `entity` 须对应场景对象 key，
见下文「查询（queries）」一节。

## 奖励项（rewards）

**做什么**：每个控制步对当前状态给出一个标量评价，总奖励为 `ctrl_dt * sum(weight * term_value)`：
正 `weight` 是奖励，负 `weight` 是惩罚。

**如何定义**：编写返回 `(N,)` 评价张量的普通函数，再用 `FuncRewardCfg` 绑定输入。
Query 数据通过显式 `torch.Tensor` 参数传入；静态值和模型 Input 在 `params` 中声明。

```python
from motrix_env_core.rl.manager.rewards import FuncRewardCfg


def base_height_reward(ctx: ManagerContext, base_pos: torch.Tensor,
                       target_z: float, sigma: float) -> torch.Tensor:
    error = base_pos[:, 2] - target_z
    return torch.exp(-(error * error) / (sigma * sigma))


height = FuncRewardCfg(
    func=base_height_reward,
    params={
        "base_pos": RootLinkSelector(entity="robot").position,
        "target_z": 0.8,
        "sigma": 0.1,
    },
    weight=1.0,
)
```

需要任务特有的构建期组装时，`RewardTermCfg` 子类可在
`__call__(ctx: BuildContext)` 中返回 `RewardTerm(dispatch, *args, kwargs={...})`。
仅转发同一组函数参数时无需定义配置子类。

### 跨步保存奖励状态

如果只关心当前高度，沿用上面的 `FuncRewardCfg`。如果要求机器人连续两步达到目标高度，
就需要为每个环境记录连续达标的步数。下面的奖励项从连续达标的第二步起每步返回 1，
一旦低于目标就清零计数并返回 0。

```python
from dataclasses import dataclass

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.rl.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg
from motrix_env_core.sim.selection.link import RootLinkSelector


@dataclass(frozen=True)
class HoldHeight(RewardRuntime):
    streak: torch.Tensor

    def update(self, ctx: ManagerContext, *, base_pos: torch.Tensor, target_z: float) -> None:
        reached = base_pos[:, 2] >= target_z
        self.streak.copy_(torch.where(reached, self.streak + 1, 0))

    def compute(self, ctx: ManagerContext) -> torch.Tensor:
        return (self.streak >= 2).float()

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.streak[env_ids] = 0


@configclass(kw_only=True)
class HoldHeightCfg(RewardTermCfg):
    target_z: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        runtime = HoldHeight(streak=torch.zeros(ctx.num_envs, dtype=torch.long))
        return RewardTerm(runtime, kwargs={
            "base_pos": RootLinkSelector(entity="robot").position,
            "target_z": self.target_z,
        })


hold_height = HoldHeightCfg(target_z=0.8, weight=1.0)
```

把 `hold_height` 加入 `rewards` 配置组。`RewardTerm` 接收 `RewardRuntime` 子类的**实例**，
不能传类本身。用 `@dataclass(frozen=True)` 固定字段，原地更新私有张量，不把状态放进 `ctx`。

- **更新**：每个控制步判定终止后，框架先调用每个有状态奖励项的 `update` 一次，再计算任何奖励。
  示例用 `RewardTerm` 的 `kwargs` 绑定实时查询和常量，这些参数只传给 `update`。
- **计分**：`compute` 只读，返回 `(N,)` 原始分数。即使 `weight=0`，框架仍执行该项。
- **重置**：初始化及后续回合重置时，框架在 `episode_reset` 事件之后、指标重置之前调用 `reset`。
  `ctx` 保持全批，只清除 `env_ids` 指定的原始环境行。仅重置仿真时不调用 `reset`。

SuperMimic 的想象任务（imagined task）不支持 `RewardRuntime`。

## 终止项（terminations）

**做什么**：每个控制步对每个环境输出一个布尔值，任一项为真即回合 `terminated`
（区别于超时 `truncated`）。

**如何定义**：使用 `FuncTerminationCfg(func=..., params=..., metric_names=...)`，
绑定返回 `(N,)` 布尔张量的普通函数。可选的 `metric_names` 把 dispatch 写入 `ctx.metrics`
的每环境量登记为可读指标。需要任务特有的构建期组装时，`TerminationTermCfg` 子类可在
`__call__(ctx)` 中返回 `TerminationTerm(dispatch, *args, metric_names=(...))`。
下面的 ball-balance 示例从机器人原始语义属性直接绑定双脚，
不在创建 Selector 前调用 `resolve_name()`：

```python
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_envs.locomotion.ball_balance.mdp.terminations import ball_escaped_termination


# 在接收 robot 配置的配置工厂中：
feet = LinkSelector(
    entity="robot", names=(robot.left_foot_link_name, robot.right_foot_link_name)
)
ball_escaped = FuncTerminationCfg(
    func=ball_escaped_termination,
    params={"feet_pos": feet.position, "ball_pos": RootLinkSelector("ball").position, "threshold": 0.20},
    metric_names=("ball_feet_distance",),
)
```

其中 `feet_pos` 保留双脚的 link 轴；函数将球心与双脚中点的水平距离平方同
`threshold ** 2` 比较，并通过 `ball_feet_distance` 持续发布该距离平方。

## 事件（events）

**做什么**：在 `events` 中用 `mode` 选择触发时机。同一模式的事件按声明顺序执行。

- `mode="step"` 在每个控制步处理动作后、推进物理前执行。
- `mode="post_physics"` 每个控制步执行一次。物理推进并刷新仿真数据后，evaluate kernel
  先执行这些事件，再调用 `CommandTerm.update(ctx)`。用 `FuncEventCfg` 的 `params` 绑定输入，回调
  `func(ctx, env_ids, **params)` 的 `env_ids` 包含全部环境行号。可根据最新快照原地更新
  `ctx.shared` 中的张量，供本步命令和奖励读取，但不能声明 `SimWrite`。
  初始化、重置和额外计算观测都不会触发该事件。
- `mode="episode_reset"` 只处理开始新回合的行（初始化、显式或自动回合重置），跳过仅重置仿真的行。
  事件在各 Manager 和命令项重置前执行，可读取清零前的 `ctx.episode_steps[env_ids]` 和绑定的输入，
  更新任务共享状态，但不能声明仿真写入（`SimWrite`）。
- `mode="sim_reset"` 在命令项的 `reset` 钩子之后执行，处理所有重置行，包括仅重置仿真的行。
  用它写入初始位姿、速度或关节角等。命令重置钩子和这些事件共用一个编译后的重置 kernel，
  所有仿真写入通过同一个写入程序一次提交给后端。

两类重置事件分阶段编译。回调应使用批量 Tensor 运算，避免 `.item()` 和依赖 Tensor 数值的 Python 分支。
既没有 `episode_reset` 事件也没有有状态奖励项时，框架直接结算回合指标，不额外编译回合重置阶段。

**按回合更新难度**：将下面的 `shared` 和 `events` 条目加入环境配置。`DifficultyCfg` 为每个环境分配一个难度值。
首次初始化时步数为零，难度为 0；此后用上一回合的步数更新难度，示例中达到 500 步时取 1。
命令项可以在随后的 `reset` 中读取 `ctx.shared["difficulty"]`。仅重置仿真不会改变难度。

```python
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.shared import SharedDataCfg


@configclass
class DifficultyCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        return torch.zeros(ctx.num_envs)


def update_difficulty(ctx: RLManagerContext, env_ids: torch.Tensor, *, target_steps: int) -> None:
    steps = ctx.episode_steps[env_ids].float()
    ctx.shared["difficulty"][env_ids] = (steps / target_steps).clamp(0.0, 1.0)


shared = {"difficulty": DifficultyCfg()}
events = {
    "difficulty": FuncEventCfg(
        mode="episode_reset", func=update_difficulty, params={"target_steps": 500}
    )
}
```

**重置仿真状态**：下面的 `sim_reset` 事件恢复默认位置。
在 `params` 中显式声明模型常量、实时查询和写入目标，可使用字符串键的嵌套 Mapping：

```python
from collections.abc import Mapping

from motrix_env_core.manager.events import FuncEventCfg, ManagerEventsCfg
from motrix_env_core.sim.selection.body import BodySelector


def reset_body_position(ctx: ManagerContext, env_ids: torch.Tensor, *,
                        default_position: torch.Tensor,
                        writes: Mapping[str, torch.Tensor]) -> None:
    writes["position"].copy_(default_position)


body = BodySelector("robot")


@configclass
class EventsCfg(ManagerEventsCfg):
    body_position: FuncEventCfg = FuncEventCfg(
        func=reset_body_position,
        mode="sim_reset",
        params={
            "default_position": body.default_position,
            "writes": {"position": body.write.position},
        },
    )
```

`ctx` 与 Query 参数保持全批 N 行；`env_ids` 是选中的 K 个原始环境行号，读取全批输入时按它 gather。
`sim_reset` 的 Write 叶子是紧凑 K 行，第 j 行对应 `env_ids[j]`，不要再按 `env_ids` 索引。
上例写入形状为 `(K, 3)`；无环境轴的默认位置 `(3,)` 广播到选中行。
`writes` 与 `sim_writes` 都是普通参数名，不会自动注入映射，也不要求位于第三参数。
输入与输出均须显式声明；Mapping key 固定，只原地写入输出 Tensor。
框架从完整 params 树（包括函数默认参数）递归收集 Input、Query 与 Write 声明。
自定义 `EventCfg` 可返回 `EventTerm(dispatch, *args, kwargs={...}, mode=self.mode)`，
同样使用前两个运行期参数 `(ctx, env_ids)` 和显式参数树绑定，Write 放在 args/kwargs 中，
不另设一份写入映射。

上例使用 `ManagerEventsCfg` typed group，也支持普通字典，例如
`cfg.events = {"body_position": EventsCfg().body_position}`。
只有 `mode="interval"` 事件使用 `interval_range_s=(low, high)`（边界有限且满足 `0 < low <= high`）。
所有 `sim_reset` 写路由必须互不重叠，声明顺序不允许后一个事件覆盖前一个事件的路由。
所有 event mode 均禁止 `CtrlTargetsWrite`（包括嵌套参数与函数默认值），controls 仅由 ActionTerm 提供。
所有 event mode 均可通过 Query 参数读取最近一次 refresh 的全批快照，事件执行不额外 refresh。
同一次重置中的事件读取重置前的仿真快照，看不到其他事件尚未提交的仿真写入。

简单内置 reset 与物理随机化用普通 `make_*_cfg(...)` 工厂返回 `FuncEventCfg`。
关节 reset 显式声明同序的参考位置、一个 `position_limits` Tensor 与位置/速度 Write，不从 action 取得限位。
关节 scale、执行器力范围和 contact response 随机化直接绑定对应 `ModelQuery`（继承
`SimModelDeclaration`），使用模型编译时取得的名义值，而非实时 effective 参数读回。
`SimModelDeclaration` 只读模型事实，不修改模型或名义 Tensor；随机化专用的派生数据由组件自己持有。

要在重置时随机化惯量，使用 `FuncEventCfg(func=randomize_link_inertia, mode="sim_reset", params=...)`。
在 `params` 中绑定 `nominal=links.default_inertia`、`moments=links.write.principal_moments` 和
`axes=links.write.principal_axes`，并设置 `log_range` 和 `shear_range`。
即使只选一个 link，也要用元组保留目标轴，例如 `LinkSelector(names=("pelvis",))`。
每次事件触发时，函数将只读名义惯量转换为二阶矩，校验物理有效性和采样范围，再为本次重置的 `K` 个环境和选中的 `T` 个 link 采样。
`moments` 写入主惯量，形状为 `(K, T, 3)`；`axes` 写入主轴方向四元数，形状为 `(K, T, 4)`，分量顺序为 `xyzw`。

其他随机化的采样范围与 contact impedance 跨分量物理约束仍在工厂中校验。
关节 armature、damping 和 friction-loss 随机化的 `operation="scale"` 用 `ranges` 采样倍率，
`operation="abs"` 直接采样绝对值；惯量则使用专用 `log_range` / `shear_range`。

## 命令项（commands）

**做什么**：维护命令状态并在每个周期推进——速度指令采样、curriculum、参考动作推进等。
命令项还产出指标：用 `metric(name=...)` 声明 tensor 字段（批级指标用
`metric(name=..., scalar=True)`），即可通过 `env.state.metrics` 读取已发布指标；数值项通过 `ctx.metrics` 访问声明的逐环境指标。
大多数任务直接复用内置命令即可，不需要自定义。

**如何定义**：继承 `CommandCfg`，在 `__call__(ctx: BuildContext)` 中直接返回
plain frozen dataclass 的 `CommandTerm` 子类实例。配置负责资源构造和缓冲分配，
创建 term 时准备好其字段。term 实现三个实例方法回调：

| 回调                     | 执行位置          | 职责                                       |
| ------------------------ | ----------------- | ------------------------------------------ |
| `update(ctx)`            | evaluate kernel   | 更新本周期派生命令数据                     |
| `advance(ctx)`           | transition kernel | 推进持久命令状态；置 `ctx.sim_reset_requested` 可请求该行在步骤末尾重算仿真状态 |
| `reset(ctx, env_ids, episode_reset)` | reset kernel | 重置 `env_ids` 指定的 K 个原始环境行的持久命令状态；对齐的 bool `(K,)` `episode_reset` 为 True 表示回合重置，为 False 表示 sim-only reset |

需要实时仿真数据时，在配置上覆写 `simbinding` property：

```python
@property
def simbinding(self) -> dict[str, SimDataQuery]:
    return {"base_pos": RootLinkSelector("robot").position}
```

`CommandCfg.simbinding` 默认返回 `{}`，可根据配置字段生成 Query；它是 command 唯一的 host 实时输入声明。
框架收集、解析这些 `SimDataQuery`，将最近 refresh 的全批 Tensor 视图绑定到 `self.sim["base_pos"]`；
`update(self, ctx: ManagerContext) -> None` 直接读取该视图，不接收额外查询参数。
`CommandTerm` 通过 `sim: dict[str, torch.Tensor]` 访问绑定结果。
配置声明只接受实时 Query，不接受模型 Input 或 Write；模型事实继续在数值参数中显式声明，写入仍由 action 或 event 声明。
绑定后的 `sim` 是 key 固定的普通字典，command 不修改映射结构，也不写入查询张量。

实例方法的完整签名为
`reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None`。
RL 环境的三个 hook 都接收同一个全批 `RLManagerContext`（N 行）；reset 范围通过显式参数传入，不存放在 context 上。
按 `env_ids` 对常驻命令状态 gather/scatter，用 `episode_reset` 限定回合级统计。
`episode_reset` 是与 `env_ids` 对齐的 bool `(K,)` 张量：`True` 表示回合级重置（含初始化与显式重开），
`False` 表示仅重置仿真器、当前回合继续。它不等于 `terminated`，也不必然表示上一回合已经结束。
`ctx.terminated[env_ids]` 给出本转移的终止并集在选中行上的值（evaluate kernel
在 reward 求值前写回该并集，因此 reward term 可以直接读取本步终止；command
`update` hook 执行更早，在普通 `step()` 中读到的是已清零为 `False` 的缓冲区，
而不是上一转移的并集）。若需要上一转移的标记，应显式保存在 command 自有状态中。
sim-only reset 不重启回合 bookkeeping，也不清空动作历史。

## 查询（queries）

**做什么**：声明各消费者需要的实时仿真输入和模型常量，由框架自动收集，
不维护环境级查询登记表。

**如何声明**：在函数式 term 的 `params`（或 native term 的 args/kwargs）中直接绑定 Query。
Action 在配置的 `simbinding` property 中声明输入；Command 在配置的 `CommandCfg.simbinding` property 中声明实时 Query，
其配置直接构造完整 term，不返回构建 Input。例如，观测可以直接使用关节选择器：

```python
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.sim.selection.joint import JointSelector


def joint_positions(ctx: ManagerContext, *, position: torch.Tensor) -> torch.Tensor:
    return position


joint_position = FuncObservationCfg(
    func=joint_positions,
    params={"position": JointSelector(entity="robot").position},
)
```

Selector 的实时读取 property 返回 Query 声明，不会在访问 property 时读取仿真器；
将声明放入上述参数后，框架绑定最近 refresh 的借用、只读 Tensor 快照，term 执行不会隐式刷新。

`entity` 是 `scene.objs` 中的对象 key，不是模型内部的 body 名。`JointSelector`、`LinkSelector`、
`GeomSelector` 和 `SiteSelector` 的 `names` 与 `patterns` 均使用 entity-local 原名，不含 scene prefix/suffix。
例如 prefix 为 `robot/` 时，选择 `left_knee`，不要写 `robot/left_knee`。框架通过
backend 持有的 `SceneEntityMap.entities[entity]` 的 `EntityNames.joints`、`.links`、`.geoms`、`.sites`
按 backend 模型顺序保存的 local→engine 映射解析。`SimModel.entity_map` 引用同一映射；
Selector 和实时 Read/Write 解析不依赖数值模型编译。不接受 resolved-name fallback。
MotrixSim 严格反解所属对象配置的
scene affixes；装饰不匹配即报错，不猜测 local 名。

`JointSelector` 默认选取该对象内全部关节；
使用 `names=("left_knee", "right_knee")` 按精确名称和声明顺序选择，或使用 `patterns=(".*_knee",)`
进行正则完整匹配，二者互斥。正则默认保持模型顺序，`preserve_order=True` 则按 pattern 分组顺序选择。
同一个 Selector 可以用于位置和速度 Query，目标名称及归属在构建期解析，不在 step 中匹配。
所有带目标的实时 Query 与所有 Write 都必须显式提供 `selection`；精确 engine 关节使用
`JointSelector(entity=None, names=(engine_name, ...))`，不提供原始目标参数或隐式目标默认值。
实时 Query 与 Write 保留原始声明，不提供 `.resolve()` 或 resolved 状态。
框架在构建期通过 backend 的 `entity_map` 统一解析实时 Query 的目标，不改变原始声明。
单 link Selector 返回字符串；集合返回有序 tuple，即使只有一个目标也保留集合语义，
不按目标数量推断输出 rank。

`RootLinkSelector(entity="robot")` 选择对象的单个基座 link；其 `.position`、`.quaternion`、
`.linear_velocity`、`.angular_velocity` 分别声明单 link 信号，形状为 `(N, 3)` 或 `(N, 4)`。
`LinkSelector(entity="robot", names=("left_foot", "right_foot"))` 使用同名属性声明批量 link 信号，
保留 link 轴，形状为 `(N, L, 3)` 或 `(N, L, 4)`；其名称与 pattern 规则和 `JointSelector` 相同。
`JointSelector` 仍通过 `.position` / `.velocity` 声明关节信号。只需要实时状态时直接使用这些声明，
不为取得名称额外声明构建期输入。
file-only 场景或精确 engine 目标使用 `JointSelector(entity=None, names=(...))`、
`GeomSelector(entity=None, names=(...))` 或 `SiteSelector(entity=None, names=(...))`；
必须指定精确名称，不支持全场发现或 patterns。
`LinkSelector(entity=None, names="base")` 声明单个 engine link 信号，rank 与根 link 信号相同；
`LinkSelector(entity=None, names=("base",))` 即使仅选一个 link 也保留 link 轴。
`RootLinkSelector(entity)` 始终只选择实体根。

`BodySelector(entity="robot")` 选择单个实体根，默认实体为 `"robot"`；指定实体时不能同时指定 `names`。
精确 engine 根使用 `entity=None`：`names="base"` 为标量，`names=("base", "object")` 为有序集合，
名称必须非空、唯一，不支持正则或全场发现。只有 `resolve()` 一个解析入口，str 不带 body 轴，tuple 保留 body 轴。
实体选择的 `.root` 返回 `RootLinkSelector`；engine 选择的 `.root` 返回保持同一 str/tuple 形式的 `LinkSelector`，
不隐式取第一项。`body.default_position` 与 `body.default_quaternion` 的标量结果为 `(3,)` / `(4,)`（xyzw），
集合结果为 `(B, 3)` / `(B, 4)`。body joint 数值查询在集合模式保留 body 轴，所选 body 的坐标宽度必须一致，
否则编译报错；关节名和运动学树这类单 body 结构查询只接受标量选择。
`body.write.position`、`.quaternion`、`.linear_velocity`、`.angular_velocity` 声明 floating body 写入；
`.kinematic_position` 与 `.kinematic_quaternion` 声明 kinematic body 写入。
所有 `Body*Write` 使用 `BodySelector`，标量 reset buffer 为 `(K, 3)` / `(K, 4)`，集合为
`(K, B, 3)` / `(K, B, 4)`，单项 tuple 也不压轴。
`BodyJoint*Query(selection=body)` 选择 body 的 articulated joints，使用 `BodySelector`，不是根 link 选择器。
单自由度关节 reset 使用 `JointPositionWrite(selection=JointSelector(entity="robot"))`
和同一选择的 `JointVelocityWrite`，与参考位置、限位保持同序。
这些具名标量写入不同于 `BodyJoint*Query`；后者保留包括多自由度关节在内的完整 articulated 坐标。

其他目标类型同样通过对应 Selector 声明：

- `LinkSelector` 和 `GeomSelector` 的 `names` 形式在模型 Query、实时 Query 与 Write 中保持一致：
  字符串选择单目标且不带目标轴，tuple 保留目标轴，即使只有一项也不压缩。例如 geom 位置在
  `names="foot"` 时为 `(N, 3)`，在 `names=("foot",)` 时为 `(N, 1, 3)`；名义 link 质量在
  字符串选择时为标量 Tensor，在 tuple 选择时为 `(L,)`。Write buffer 遵循相同规则。
  `GeomSelector(...).position`、`.quaternion`、`.linear_velocity` 分别声明
  `GeomPositionQuery`、`GeomQuaternionQuery`、`GeomLinearVelocityQuery`，等价于显式传入同一
  `selection`；它们表示世界位置、xyzw 四元数与线速度。`SiteSelector(...).position`、`.quaternion`
  分别声明 `SitePositionQuery`、`SiteQuaternionQuery`，表示世界位置与 xyzw 四元数；site 仍仅支持集合，
  形状分别为 `(N, S, 3)`、`(N, S, 4)`。geom 与 site 选择器均默认 `entity="robot"`，local 名、pattern 与
  `preserve_order` 规则和 `JointSelector` 相同；显式 `entity=None` 时必须提供精确 engine 名。
- `SensorSelector(names=(...)).values` 声明 `SensorValuesQuery(selection=...)`，按声明的精确
  engine 名顺序拼接 sensor 通道，形状为 `(N, channels)`；`names` 为单个字符串时也保留通道轴。
  `RaycastCameraImageQuery(selection=SensorSelector(names="cam"), field="depth")`
  选择单个 sensor；`field` 选择其输出，不是目标字段。
- `LinkNetContactForceQuery(selection=...)` 与其他 link 信号使用相同的单项或集合 Selector，
  形状分别为 `(N, 6)` 或 `(N, L, 6)`。`LinkSelector` 的 `exclude` 在实体选择时按精确名或 regex
  过滤 entity-local link 名；仅在显式 `entity=None` 的精确 engine 名模式下过滤 engine 名。
  含 regex 元字符的项按 regex `search` 子串匹配，过滤后为空则报错；
  也可直接使用 `LinkSelector(...).net_contact_force` 声明属性。
- `GeomPairSelector(pairs=((a, b), ...)).colliding` 声明 `GeomPairCollidingQuery(selection=...)`，
  保留精确 engine geom 配对的声明顺序。
  `GeomCartesianSelector(first=GeomSelector(...), second=GeomSelector(...)).colliding` 声明同一 Query，
  使用 first 外层的笛卡尔积。两者均绑定 `(N, P)` 张量，碰撞为 `1.0`，否则为 `0.0`。
- `DofPositionQuery()` 与 `DofVelocityQuery()` 读取全场 canonical DOF 空间，不带 selection。

控制读写都必须提供 `selection=ActuatorSelector(...)`：`.ctrl` 声明 `ActuatorCtrlQuery`，
读取最近 refresh 的实际控制量；`.write.ctrl` 声明 `CtrlTargetsWrite`，提供显式控制输出缓冲。
启用 Manager 延迟时，Action 写入的是 requested target，实际 controls 可能仍是较早的目标。
显式 `ActuatorSelector(entity=None)` 按 engine 顺序选择全场 actuator；零执行器场景的控制 buffer
仍为 `(N, 0)`，但这不允许任意空精确名称选择（`names=()`）。

对同一组关节做阻尼随机化时，用 `joints.default_damping` 作为每次采样的基准，
用 `joints.write.damping` 写入结果。若要在观测中读取各环境实际使用的阻尼，
用 `joints.damping`。不要用上次随机化的结果作为下一次缩放的基准，否则缩放会累积。

下列物理参数都遵循同一规则：`default_` 声明只读模型名义值，不含环境轴；
无前缀的属性声明最近一次刷新的有效值，包含各环境的覆盖值。以阻尼为例，
名义值形状是 `(J,)`，有效值形状是 `(N, J)`。

| 选择器 | 模型名义值 | 各环境有效值 |
| --- | --- | --- |
| `ActuatorSelector` | `.default_kp` | `.kp` |
| `ActuatorSelector` | `.default_damping` | `.damping` |
| `ActuatorSelector` | `.default_force_range` | `.force_range` |
| `JointSelector` | `.default_armature` | `.armature` |
| `JointSelector` | `.default_damping` | `.damping` |
| `JointSelector` | `.default_friction_loss` | `.friction_loss` |
| `LinkSelector` | `.default_mass` | `.mass` |
| `LinkSelector` | `.default_center_of_mass` | `.center_of_mass` |
| `LinkSelector` | `.default_inertia` | `.inertia` |
| `GeomSelector` | `.default_friction` | `.friction` |
| `GeomSelector` | `.default_contact_response` | `.contact_response` |
| `GeomSelector` | `.default_contact_impedance` | `.contact_impedance` |

通过 `.write` 声明写入，例如 `links.write.mass`。惯量用 `links.inertia` 读取，写入时则分别使用
`links.write.principal_moments` 和 `links.write.principal_axes`。访问属性只会创建声明；
在 `FuncEventCfg` 的 `params` 中绑定后，由数值回调原地填写输出张量。写入不会修改模型名义值。

几何体的 `geoms.default_size` 和 `geoms.default_local_pose` 分别提供可调整尺寸的基本几何体的名义尺寸
和相对父 link 的名义位姿，写入用 `geoms.write.size` 和 `geoms.write.pose`。
`geoms.position` 和 `geoms.quaternion` 读取的是世界坐标系下的实时位姿。

项也可以把 `SimDataQuery` 作为 `ObsTerm`、`RewardTerm` 等的参数传入；框架收集这些查询，
并在数值调用时传入对应的张量。Manager 只按相等的原始声明去重；backend compiler 可在
数据源、有序目标与 logical shape 相同时共享物理读取，同时保留所有逻辑 key。
这些 key 是外层绑定名称，与 Query 的目标选择分开；`ReadProgram.query(key)` 返回该 key 的原始声明，
`ReadProgram.view(key)` 读取对应的 Tensor 视图。生成的读取名称和 Query→key 映射
仅供内部绑定，不是消费者按名查找的稳定契约。数值函数通过声明的参数接收 Tensor。
查询的编译与执行机制见
[SimBackend：与仿真器解耦](sim_backend.md)。

## 构建期模型依赖

数值函数使用的 backend 模型事实在编译前直接声明于函数式 `params`，
由框架统一收集和绑定，无需自定义工厂注入。例如，下面的奖励以模型的初始高度为目标：

```python
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.sim.selection.body import BodySelector


def initial_height_reward(ctx: ManagerContext, *, initial_position: torch.Tensor,
                          base_pos: torch.Tensor, sigma: float) -> torch.Tensor:
    error = base_pos[:, 2] - initial_position[2]
    return torch.exp(-(error * error) / (sigma * sigma))


initial_height = FuncRewardCfg(
    func=initial_height_reward,
    weight=1.0,
    params={
        "initial_position": BodySelector("robot").default_position,
        "base_pos": RootLinkSelector("robot").position,
        "sigma": 0.2,
    },
)
```

`initial_position` 是实际的无环境轴 `(3,)` 模型输入，`base_pos` 是实时 `(N, 3)` 快照。
在函数式 `params`（含嵌套 Mapping 与函数默认参数）或 Action 配置的 `simbinding` 中
直接声明所需的 `ModelQuery`，框架在模型编译前收集，并按相等的原始声明共享结果。
普通 `SimModelDeclaration` 只读取已编译事实，不能隐藏额外的模型查询依赖。
数值输入仅接受 Tensor 或合法 kernel-data；模型输入与名义 Tensor 只读，组件自行持有
操作所需的派生数据。不在 term 工厂或数值回调中读取 `ctx.model` 或手动调用 Input/Selector 的 `resolve()`。

内置 `JointPositionActionCfg` 的 `__call__()` 返回 `JointPositionActionTerm`。
普通模式下，`simbinding` 声明以下依赖；`default_position` 仅在启用默认姿态时声明：

| `simbinding` 键 | 声明 | 形状与含义 |
| --- | --- | --- |
| `ctrl_range` | `self.actuators.default_range`（`ActuatorControlRangeQuery`） | `(A, 2)`，名义控制范围 |
| `ctrl` | `CtrlTargetsWrite` | `(N, A)`，显式控制输出缓冲 |
| `default_position` | `ActuatorJointPositionQuery(selection=..., key_pose="default")` | `(A,)`，仅 `use_default_offset=True` 时读取命名默认姿态 |

`ActuatorControlRangeQuery`（也可通过 `ActuatorSelector.default_range` 声明）读取任意 actuator 类型的
原始名义控制范围；范围缺失（`None`）时使用 `(-inf, inf)`。位置动作在两种模式下都直接绑定
`self.actuators.default_range`，不增加 POSITION 类型或范围已定义的限制。

`action_scale` 必须有限且为正；普通模式直接使用该静态配置。启用
`JointPositionActionCfg.action_scales_by_effort_limit_over_p_gain` 时，额外声明
`kp`（`self.actuators.default_kp`，`(A,)`）与 `force_range`（`self.actuators.default_force_range`，`(A, 2)`），
并使用 `action_scale * max(abs(force_range)) / kp`，要求 force range 有限且最大绝对值为正；名义 kp 为零时 scale 为零。
工厂在构建时计算偏移和缩放，项上的 `action_offsets` 和 `action_scales` 是两个 `(A,)` Tensor。
动作计算 `actions * action_scales + action_offsets`，按 actuator `ctrl_range` 裁剪并写入 `self.sim["ctrl"]`。

`JointPositionActionCfg.use_default_offset=True` 时，`ActuatorJointPositionQuery(key_pose="default")`
提供命名的 `"default"` key pose。工厂用 `model["default_position"]` 作为动作偏移，
忽略标量 `offset` 配置。backend 直接按所选 actuator 顺序编译请求的命名姿态。
它不同于初始状态 Query：为 reset 选择其他 `init_key_pose` 不改变 action offset。
此模式缺少 pose、目标，或 named joint 不能一一对应标量时，均在构建期报错。
`use_default_offset=False` 时不声明姿态 Input，也不要求或读取 default key pose；
标量 `offset: float = 0.0` 广播为 `(A,)` 的偏移。例如，
`JointPositionActionCfg(use_default_offset=False, offset=0.1)` 使用常量 0.1 偏移。

Actuator 名义属性使用 `motrix_env_core.sim.model` 中的 `ActuatorKpQuery`、
`ActuatorDampingQuery`、`ActuatorControlRangeQuery`、`ActuatorForceRangeQuery` 和
`ActuatorTypeQuery`，每项实现 `ModelQuery` 并继承 `SimModelDeclaration`，只接受
`selection=ActuatorSelector(...)`，默认 `ActuatorSelector()` 选择 `robot` 实体。
实体内使用 local actuator 名；显式 `ActuatorSelector(entity=None)` 按 engine actuator 顺序
选择全 scene，也可用 engine 名 `names` 或 `patterns` 选择子集。全部名义字段支持此显式
全场选择；公开 Query 不接受 `actuators` tuple。
Query 直接在函数式 `params` 或 Action `simbinding` 快照中声明；Direct 环境在模型编译查询
列表中显式列出，不隐藏查询依赖，也不自动补编译。
`ActuatorTypeQuery` 返回结构元数据 `tuple[ActuatorType, ...]`，不作为数值回调输入。
`ActuatorJointPositionQuery` 显式请求所选 actuator joint target 的命名姿态，
同样必须在编译前声明。`SceneEntityMap.actuator_joint_targets` 仅保存 engine actuator 到
engine JOINT 目标的映射，不登记非关节 transmission。
位置动作输出按 `ctrl_range` 裁剪，不按 joint limits 裁剪。
需要关节限位的 reward 和 reset 自行声明 `JointPositionLimitsQuery(selection=joints)`
（或 `joints.default_position_limits`），绑定一个 `(J, 2)` 的 `position_limits` Tensor。
第 0 列为下限、第 1 列为上限；数值函数使用 `position_limits[:, 0]` 与 `position_limits[:, 1]`，
不从动作项或其 `sim` 映射读取限位。

G1 walk deploy exporter 仍要求解析后的 action offset 等于
`RobotSpec.default_joint_position`；artifact schema 不增加任意 offset 字段。

`ActuatorSelector` 还提供 `.ctrl`、`.write.ctrl`，以及独立名义模型 Query
`.default_kp`、`.default_damping`、`.default_range`、`.default_force_range`，不提供 `.specs` 大包。
名义属性返回对应的 canonical 模型 Query。增益形状为 `(A,)`，范围为 `(A, 2)`，无环境轴；未设置的范围界限使用 `(-inf, inf)`。
名义值是构建期常量，不是物理 override 后的实际参数读回；仅选中 actuator 缺少增益时明确报错，不隐式填零，未选中目标不要求该增益。
Action 路由保存有序 engine 名 tuple，不持有 actuator specs。
关节 armature、damping、friction loss，link inertia 与 geom contact response / impedance
名义 Query 同样只接受对应的 `selection`（`JointSelector`、`LinkSelector` 或 `GeomSelector`），
不接受原始目标 tuple。各模型 Query 的 `compile_with` 直接解析 Selector，
再将具体参数交给 typed hook，结果仍按原始声明关联。消费者仅使用 backend 的 `compile_model`、`compile_reads` 与
`compile_writes`；compiler hooks 为 backend 私有接口，不是公开 compiler property。

模型事实使用 `motrix_env_core.sim.model` 的 canonical Query，在编译前显式声明：

| Query | 构建解析结果类型与含义 |
| --- | --- |
| `InitialBasePositionQuery(selection=BodySelector(...))` | `torch.Tensor`，初始位置：标量 `(3,)`，tuple `(B, 3)`，均无环境轴 |
| `InitialBaseQuaternionQuery(selection=BodySelector(...))` | `torch.Tensor`，初始 xyzw 四元数：标量 `(4,)`，tuple `(B, 4)`，均无环境轴 |
| `InitialBodyJointPositionQuery(selection=BodySelector(...))` | `torch.Tensor`，不含基座的完整初始 articulated position 坐标：标量 `(D,)`，tuple `(B, D)`，保留原生多自由度默认值 |
| `InitialJointPositionQuery(selection=JointSelector(...))` | `(J,)` 所选单自由度关节初始位置，配置了 `init_key_pose` 时使用该姿态 |
| `JointPositionLimitsQuery(selection=JointSelector(...))` | 按所选关节顺序排列的 `(J, 2)` Tensor，列为下限 / 上限 |
| `BodyJointPositionLimitsQuery(selection=BodySelector(...))` | body joint-DOF 顺序的 Tensor：标量 `(D, 2)`，tuple `(B, D, 2)`，列为下限 / 上限 |
| `DofPositionLimitsQuery()` | 全场 DOF-position 顺序的 `(D, 2)` Tensor，列为下限 / 上限 |
| `InitialLinkQuaternionQuery(selection=LinkSelector(...))` | 初始世界 xyzw 四元数：str 选择为 `(4,)`，tuple 选择为 `(L, 4)` |
| `InitialDofPositionQuery()` | 原生 canonical 初始位置坐标，不叠加机器人配置的 key pose |

数值 term 的模型输入自动绑定只接受 Tensor 或满足 kernel-data 契约的结果（如 `HeightFieldGrid`），
不是任意 Python 对象。结构元数据留在配置工厂内用于组装路由、Tensor 或 kernel-data，不传入数值回调。
消费者通过 `backend.compile_model(queries: Iterable[ModelQuery])` 获取模型事实，
再用 `query.resolve(model, context="task setup")` 读取已声明结果，不直接索引模型结果存储。
编译入口可接收声明 tuple，结果以原始声明为 key，相等声明共享结果。
模型结果按声明值去重，每条 distinct 声明编译一次；`key_pose` 等静态参数是声明字段，不同声明不合并。
`KinematicTreeQuery(selection=BodySelector(...))` 返回 MotrixSim 在仿真设备上编译的树。
如需在其他设备上使用，调用 `tree.to(device)` 即可，原树保持不变。
模型 Query 的 `.resolve(model, context=...)` 仅查找该已编译值。
typed compiler hook 直接返回事实，不使用字符串 key 结果表。空查询 tuple 不提取数值事实，也不执行 FK。
初始世界位姿 Query 在每次编译内共享惰性计算的初始 FK 快照。
使用原生默认值时，单自由度位置与限位 Query 只校验所选关节，不因无关多自由度关节而失败。
配置的命名 key pose 仍要求全 body 关节逐名标量覆盖；多自由度默认值使用原生完整 body 坐标，
不使用这种姿态格式。
`sim.input` 的 `JointValuesBinding` 通过 `entity_map` 按选定的关节顺序排列本地配置中的标量，
在绑定时的默认设备上创建形状为 `(J,)` 的 float32 张量。
这个过程不依赖姿态 Query 或后端数值编译。不要将 engine 名重新作为 local Selector 的名称。

### 静态地形高度

需要地形高度的 reward 在 `params` 中直接声明模型 Query，例如内置 walk 的脚步相位奖励使用：

```python
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector

terrain_params = {"heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor"))}
```

`TerrainHeightQuery(selection=GeomSelector(entity=None, names=name: str))` 实现 `ModelQuery`，继承 `SimModelDeclaration[HeightFieldGrid]`。
模型配置负责选择 ground geom；backend 自动识别水平 plane 或 world-aligned height field，
不需要地形类型 bool 或额外 Input 包装。数值函数将参数注解为
`motrix_env_core.sim.terrain.HeightFieldGrid`，使用同模块的 `heightfield_lookup(grid, x, y)`，
不读取 `ctx.model`。网格是只读、无环境轴的 sim 模型事实；样本、原点、间距与 z 偏移为共享
float64 Tensor，水平平地使用常数高度，lookup 同样返回 float64。

当前 MotrixSim 支持静态根地形：以 geom 的 `local_pose` 解释坐标，不合成父 link 的世界变换。
plane 必须水平（可绕 z 轴旋转），height field 必须是 identity local rotation；
不支持倾斜 plane、任意旋转 height field 或带额外父变换的地形高度查询。
`motrix_envs.locomotion.humanoid.cfg.make_humanoid_walk_cfg` 返回完整的 `HumanoidVelocityTrackingManagerEnvCfg`，
包含 `commands`、`actions`、`observations`、`rewards`、`terminations`、`events` 六个配置字典；机器人 preset 只调整差异项。
walk 的 `make_walk_events_cfg(robot, *, ground_geom, spawn_xy_range, randomization)` 在任务配置中
组装独立事件。`humanoid_state` 的 `reset_walk_state` 显式接收 `initial_position`、
`initial_quaternion`、`default_joint_position`、`heightfield`、`spawn_xy_range` 与 `writes`，
其中 `heightfield` 直接绑定同一个 `TerrainHeightQuery`。状态事件只声明六项 Write：
基座位置、四元数、线速度、角速度及关节位置、速度，不接收整体参数包。
`default_joint_position` 通过 `joints.default_position`（`InitialJointPositionQuery`）读取模型的
初始关节位置，不是 action offset 使用的命名 `"default"` key pose。

`make_walk_events_cfg` 返回事件字典，通过 `cfg.event_cfgs()` 按名称访问事件配置。
其中 `randomize_kp`、`randomize_damping`、`randomize_friction`、
`randomize_link_mass`、`randomize_base_mass`、`randomize_base_com` 各自绑定所需的名义值、
采样范围和输出；可按需单独添加 `push` 事件。禁用或退化范围不声明对应事件和 Write。
kp/damping 保持全 scene actuator 轴；非基座质量乘性缩放与基座质量加性偏移的写入互不重叠，
COM 仅写基座。`LinkMassQuery(selection=LinkSelector(...))` 只提供选中 link 的名义质量事实，
不包含随机化策略或额外 body 范围。Query 与 Write 复用同一个 `LinkSelector`；str 选择返回标量 Tensor，
tuple 选择保留 `(L,)` 轴，显式 `entity=None` 使用精确 engine 名。
普通任务工厂只组装声明，数值函数不调用 resolver，也不依赖初始化钩子或替代参数大包。

## 注册与变体

- **先注册配置，再注册环境类**。训练策略时使用 `ManagerBasedRLEnv` 或 `DirectRLEnv`。验证控制器时可以注册 `ManagerBasedEnv`，由实验循环管理任务边界。
- 配置 docstring 首行与 `zh_CN:` 行分别作为环境的英文、中文描述。
- 同一环境的多个 preset 通过配置 factory 派生：子变体只覆写与共享配置的差异项
  （例如调低某个奖励权重）。

以内置 `microduck-ball-balance` 为例（源码见
`motrix_envs/src/motrix_envs/locomotion/ball_balance/microduck.py`）：

```python
from motrix_robots.microduck import Microduck

from motrix_envs.locomotion.ball_balance.microduck import (
    MicroduckBallBalanceEnvCfg,
    make_ball_balance_cfg,
)


@registry.envcfg("microduck-ball-balance")
def make_microduck_ball_balance_cfg() -> MicroduckBallBalanceEnvCfg:
    """Balance on top of a basketball with Microduck.

    zh_CN: 让 Microduck 双脚站在篮球上并保持平衡。
    """
    return make_ball_balance_cfg(Microduck())


registry.env("microduck-ball-balance")(ManagerBasedRLEnv)
```

注册完成后，`mxlab view env=<name>` 可以预览，按
[Task 配置](../training/task_config.md)创建训练 Task 即可开始训练。
