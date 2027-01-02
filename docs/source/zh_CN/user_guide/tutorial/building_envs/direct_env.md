# 编写 DirectRLEnv 环境

`DirectRLEnv` 是 MotrixLab 的直接工作流前端：环境实现直接持有仿真后端接口 `SimBackend`（通过 `self.sim` 访问），
在固定的生命周期钩子中实现动作施加、奖励、终止与观测。它适合任务逻辑高度定制、
不需要 reward/observation/termination 逐项声明式组合的环境。

本页先给出一个完整的最小示例建立整体印象，再逐层展开背后的概念；何时选择 DirectRLEnv
而不是 Manager 工作流，见[环境构建总览](index.md)。
## 最小示例

以内置 `cartpole` 环境为例（完整源码见 `motrix_envs/src/motrix_envs/basic/cartpole/`）。
一个 DirectRLEnv 环境由**配置类**和**环境类**两部分组成，分别注册后即可训练和预览：

```python
import os

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.rl.env import ArrayEnvState
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.rl.direct import DirectRLEnv, DirectRLEnvCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import DofPositionQuery, DofVelocityQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointPositionWrite, JointVelocityWrite

model_file = os.path.dirname(__file__) + "/cartpole.xml"

_SIM_DATA_QUERIES = {
    "dof_pos": DofPositionQuery(),
    "dof_vel": DofVelocityQuery(),
}


@registry.envcfg("cartpole")
@configclass
class CartPoleEnvCfg(DirectRLEnvCfg):
    """Move a cart to keep an inverted pendulum upright.

    zh_CN: 移动小车以保持倒立摆直立。
    """

    scene: SceneCfg = SceneCfg(file=model_file)
    max_episode_seconds: float = 10
    reset_noise_scale: float = 0.01


@registry.env("cartpole")
class CartPoleEnv(DirectRLEnv):
    def __init__(self, cfg: CartPoleEnvCfg, num_envs=1, backend: str | None = None):
        super().__init__(cfg, num_envs, backend=backend)
        self.sim_data = self.sim.compile_reads(_SIM_DATA_QUERIES)
        self._ctrl_writes = self.sim.compile_writes(
            {"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))}
        )
        self._reset_program = self.sim.compile_writes(
            {
                "position": JointPositionWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
                "velocity": JointVelocityWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
            },
            reset=True,
        )
        self._action_space = gym.spaces.Box(-3.0, 3.0, (1,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self):
        return self._action_space

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        rows = env_ids.numel()
        scale = self._cfg.reset_noise_scale
        self._reset_program.buffer("position")[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0
        ) * scale
        self._reset_program.buffer("velocity")[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0
        ) * scale
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState):
        self._ctrl_writes.buffer("ctrl").copy_(actions)
        self._ctrl_writes.execute()

    def compute_transition(self, state: ArrayEnvState):
        self.sim_data.execute()
        dof_pos = self.sim_data["dof_pos"]
        cart_pos, angle = dof_pos[:, 0], dof_pos[:, 1]
        state.reward[:] = 1.0
        state.terminated[:] = angle.isnan() | (angle.abs() > 0.2) | (cart_pos < -0.8) | (cart_pos > 0.8)

    def compute_observation(self, state: ArrayEnvState):
        obs = torch.cat([self.sim_data["dof_pos"], self.sim_data["dof_vel"]], dim=-1)
        state.obs.policy.copy_(obs)
```

注册完成后，`mxlab view env=cartpole` 可以预览，按
[Task 配置](../training/task_config.md)创建训练 Task 即可开始训练。

从示例可以读出 DirectRLEnv 的三个核心要素：

1. **配置**继承 `DirectRLEnvCfg`，声明场景与任务参数；
2. **环境类**在构造函数中对 `self.sim` 编译查询与读写程序——这层边界见
   [SimBackend：与仿真器解耦](sim_backend.md)；
3. **任务逻辑**写在 `_reset_idx` / `apply_action` / `compute_transition` / `compute_observation`
   四个生命周期钩子里。

下一节先用生命周期图建立整体认识，再逐节展开配置与 SimBackend 程序的细节。

## 生命周期

`DirectRLEnv` 继承 `ArrayRLEnv`，step / auto-reset / truncation 生命周期由基类管理，
子类不要重复实现。`step(actions)` 的固定时序为，橙色标注的四个阶段
就是 Direct 工作流需要填充的位置：

```{image} /_static/images/tutorial/direct-env-lifecycle-light.svg
:alt: DirectRLEnv 单个控制步流水线：apply_action（hook）→ physics_step → compute_transition（hook）→ 截断判定 → auto-reset（_reset_idx(env_ids)）→ compute_observation（hook）
:class: only-light
```

```{image} /_static/images/tutorial/direct-env-lifecycle-dark.svg
:alt: DirectRLEnv 单个控制步流水线：apply_action（hook）→ physics_step → compute_transition（hook）→ 截断判定 → auto-reset（_reset_idx(env_ids)）→ compute_observation（hook）
:class: only-dark
```

子类需要实现的钩子：

| 钩子                                 | 职责                                                                                    |
| ------------------------------------ | ---------------------------------------------------------------------------------------- |
| `_reset_idx(env_ids)`                     | 为选中的环境写入重置状态（随机化初始姿态等）；由框架调度观测发布 |
| `apply_action(actions, state)`       | 将动作写入仿真（通常是 ctrl 目标）                                                       |
| `compute_transition(state)`          | 执行读取程序并派生 `state.reward`、`state.terminated` 等；这是每步唯一的全量数据刷新点，**不得**写 `state.obs` |
| `compute_observation(state)`         | 纯粹用已刷新的仿真数据拼装 `state.obs`，不再执行读取                                     |
| `observation_spec` / `action_space` | 作为 property 定义，通常在 `__init__` 中预构造；观测使用 `ObservationSpec`，其中 `policy` 由 `ObservationGroupSpec` 描述 |

自定义 Direct 环境如果覆写了 `reset`，请将该方法改名为 `_reset_idx`，不要在钩子里发布观测。
钩子可以从 `self.state.episode_steps[env_ids]` 读取原回合长度。返回后，框架只清零选中行的步数。

在 `_reset_idx(env_ids)` 中只为选中行初始化传感器样本、延迟队列和观测历史，
在 `compute_transition(state)` 中每个控制步更新一次。

`compute_observation(state)` 只从缓存组装观测，完整写入传入的 `state.obs`。
显式重置部分环境时，框架可能重新计算全批观测，但只发布选中行。
因此，不要在这里采样噪声、更新缓存或推进历史，否则其他行也会受到影响。

语义约定：

- `terminated` 表示任务失败等回合终止条件；`truncated` 表示达到 `max_episode_steps`
  的时间截断。两者由 `ArrayRLEnv` 合成 `done` 并触发 auto-reset。
  对于自动重置的行，`step()` 返回的 `state.obs` 是新回合的初始观测，不是上一回合的终点观测。
- 动作、观测、奖励、终止标志与 reset 索引均使用 `torch.Tensor`；环境维度必须使用 Torch 批量张量操作，
  只有遍历固定数量的关节、脚或 term 时才允许普通循环。示例中的 NumPy 仅用于声明 Gym space 的 dtype 与无穷边界，
  不代表环境运行时使用 NumPy 前端。
- 常量（初始姿态、空间定义、query 名称）在 `__init__` 或配置构造阶段预计算，
  不在 step 循环中重复创建。


## 配置

`DirectRLEnvCfg` 继承 `EnvCfg`，配置写成 `class MyEnvCfg(..., DirectRLEnvCfg)`。
`EnvCfg` 提供以下公共字段：

| 字段                  | 含义                                                                 |
| --------------------- | -------------------------------------------------------------------- |
| `scene`               | `SceneCfg`，场景与模型来源；必须配置，否则 `validate()` 失败          |
| `sim`                 | `SimCfg`，仿真参数（`dt`、`solver_iterations` 等）                   |
| `ctrl_dt`             | 控制步长（秒），默认 `0.01`                                          |
| `max_episode_seconds` | 回合最长时长（秒），换算为 `max_episode_steps = max_episode_seconds / ctrl_dt`；`None` 表示不限制 |
| `render_spacing`      | 多环境网格渲染时的间距                                               |

每个控制步内仿真推进 `sim_substeps = round(ctrl_dt / sim.dt)` 个物理子步，
因此 `sim.dt` 必须小于等于 `ctrl_dt`。场景文件与仿真参数的详细说明见
[搭建物理场景](scene.md)。



## 环境注册

DirectRLEnv 和 ManagerBasedRLEnv 使用相同的注册机制：先用一致的 Env ID 注册配置与环境，
再发布注册回调，让已安装的应用能够发现它们。

### 注册配置与环境

- **配置先于环境类注册**：`@registry.env("name")` 要求同名配置已通过
  `@registry.envcfg("name")` 注册，否则报错。
- 配置注册对象可以是配置类，也可以是带返回类型标注的零参数 factory
  （适合返回经过定制的配置实例）。
- registry 根据环境类的继承关系识别 Direct/Manager 工作流；`DirectRLEnv` 与 `ManagerBasedRLEnv` 都使用 Torch 张量前端，
  不要手动指定前端类型。仿真后端通过 `sim` 选择，与前端张量类型无关。
- 配置 docstring 的首行与 `zh_CN:` 行分别作为环境的英文、中文描述，
  展示在环境概览中。

### 发布环境 package

在环境 package 的 `pyproject.toml` 中声明一个 provider 回调：

```toml
[project.entry-points."motrix_env_core.envs"]
my-project = "my_project.envs:register"
```

在 `my_project/envs/__init__.py` 中定义零参数回调：

```python
def register() -> None:
    # 先导入配置，再导入使用这些注册配置的环境模块。
    from my_project.envs import my_robot_cfg  # noqa: F401
    from my_project.envs import my_robot_env  # noqa: F401
```

在上述模块中保留 `@registry.envcfg("my-robot")` 和 `@registry.env("my-robot")`。
一个 provider 回调可以注册多个环境；Env ID 仍由装饰器声明，不需要在 entry-point 映射中重复列出。

安装 package 后，即可按名字创建环境，无需为了注册而显式导入模块：

```python
from motrix_env_core import registry

env = registry.make("my-robot", num_envs=1)
```

首次环境查询会加载所有已安装的 provider，每个进程执行一次。provider 加载或注册错误会报告给调用方；
即使请求的是另一个 Env ID，某个 provider 缺少依赖仍可能导致发现失败。请安装各 provider 所需的依赖。

环境 package 负责环境注册，不负责训练 preset。使用环境的项目通过自己的配置目录或 Hydra search path
提供 Task YAML，见[Task 配置与命令行参数覆盖](../training/task_config.md)。
