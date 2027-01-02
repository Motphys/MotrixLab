# 环境构建总览

使用同一套场景与动作配置，你可以验证控制器，也可以训练策略。先根据每步需要的结果选择环境类。

## 一个环境由什么组成

要按名称创建环境，先将以下两部分注册到同一个环境名下。

- **配置类**：一个 `@configclass` 数据类，声明场景、仿真参数与任务参数，
  通过 `@registry.envcfg("name")` 注册；
- **环境类**：实现任务逻辑，通过 `@registry.env("name")` 注册。

配置也可以由带返回类型标注的零参数工厂创建。已安装的环境包会自动发现，详见[环境注册](direct_env.md#环境注册)。

## 验证控制器

在仓库根目录运行 `python examples/go2_policy_control.py`，即可在 MotrixSim 中控制 Go2。
按住 W 前进，松开后站立。终端会显示目标速度和实测速度。

示例直接用配置创建 `ManagerBasedEnv`，无需注册环境名。下面的代码使用同一个单环境 ONNX 策略，
在仓库根目录运行即可查看第一步的水平速度误差，单位为 m/s。先保存本次动作对应的目标速度，再与步进后的机身实测速度比较。

```python
import torch

from motrix_deploy.artifact import read_artifact
from motrix_deploy.policy.torch_adapter import load_onnx_inference
from motrix_env_core.control import ControlLoop
from motrix_env_core.controller import PolicyController
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_envs.locomotion.quadruped.walk.go2 import make_go2_control_cfg

infer = load_onnx_inference(read_artifact("artifacts/go2-walk-flat.deploy"))
env = ManagerBasedEnv(make_go2_control_cfg(), num_envs=1, backend="motrixsim")
loop = ControlLoop(env, PolicyController(infer=infer), control_groups=("policy",))
with env.device_context():
    obs = loop.reset()
    target_xy = obs["target"][:, :2].clone()
    next_obs = loop.step()
    actual_xy = next_obs["truth"][:, :2]
    print(torch.linalg.vector_norm(target_xy - actual_xy, dim=1).item())
```

`loop.reset()` 和 `loop.step()` 都返回全批 `EnvObs`，包含任务定义的所有观测组。
`control_groups=("policy",)` 只限制控制器的输入。你仍可读取 `target` 和 `truth` 来计算误差。
下一次步进或重置可能复用观测缓冲区，因此要先用 `clone()` 保存本步的目标。

使用 `ManagerBasedEnv` 时，由调用方决定何时重置或停止。其他控制器可以使用不同的观测组，任务可以省略 `policy`。
配置中不要加入奖励、终止条件、回合指标或回合重置事件。
`loop.reset(env_ids)` 只重置所选行的任务和控制器状态。
仅仿真复位保留控制器状态，返回的观测反映复位后的场景。查看原始物理终点时请关闭此类复位请求。

## 生命周期总览

训练策略时，从 `motrix_env_core.rl.direct` 导入 `DirectRLEnv` 和 `DirectRLEnvCfg`，或从 `motrix_env_core.rl.manager.env` 导入 `ManagerBasedRLEnv` 和 `ManagerBasedRLEnvCfg`。
后者在 `ManagerBasedEnvCfg` 的基础上增加奖励、终止条件和回合指标。两种工作流都需要 `policy` 观测组。
两者的 `reset()` 和 `step(actions)` 都返回 `ArrayEnvState`。首次直接调用 `step` 会自动全量重置。
此后 `reset(env_ids)` 只重开所选行的回合，返回全批状态。Direct 保留其他行的观测历史，
Manager 在非空局部重置时为其他行追加一帧。重置不改变全局控制步数 `env.common_steps`。

下图展示一次 RL 控制步。

```{image} /_static/images/tutorial/env-lifecycle-light.svg
:alt: ArrayRLEnv 单个控制步流水线：apply_action → physics_step → compute_transition → 截断判定 → auto-reset → compute_observation
:class: only-light
```

```{image} /_static/images/tutorial/env-lifecycle-dark.svg
:alt: ArrayRLEnv 单个控制步流水线：apply_action → physics_step → compute_transition → 截断判定 → auto-reset → compute_observation
:class: only-dark
```

所有阶段都由 `ArrayRLEnv` 基类编排，环境实现只填充钩子，不要重复实现生命周期。语义约定：

- `terminated` 是任务失败等回合终止条件；`truncated` 是达到回合时长上限的时间截断；
- done 的环境在每步末尾被自动重置，观测在重置之后重新计算。

各阶段在两种工作流中分别由谁实现：DirectRLEnv 在
[编写 DirectRLEnv 环境](direct_env.md#生命周期)中逐钩子展开，ManagerBasedRLEnv 由
[编写 ManagerBasedRLEnv 环境](manager_env.md#生命周期)中的配置组驱动。


## 两种工作流怎么选

MotrixLab 提供两种 RL 工作流，区别在于任务逻辑写在哪里：

| 维度      | DirectRLEnv（直接工作流）             | ManagerBasedRLEnv（Manager 工作流）                    |
| --------- | ----------------------------------- | ----------------------------------------------- |
| 配置基类  | `DirectRLEnvCfg`                      | `ManagerBasedRLEnvCfg`                            |
| 任务逻辑  | 在环境类钩子中手写                  | 在配置中逐项声明，由 manager 编译为 kernel  |
| 奖励/终止 | `compute_transition` 中手写数组运算 | `rewards` / `terminations` 配置组               |
| 观测      | `compute_observation` 中手写拼接    | 命名 `observations` 配置组（`policy`、可选 `value`、任务自定义组）       |
| 重置逻辑  | 覆写 `_reset_idx(env_ids)` 手写          | `episode_reset` 事件、command 重置钩子和 `sim_reset` 事件 |
| 典型场景  | 简单或高度定制的任务                | locomotion 等组合式任务                         |

简单任务的逻辑一目了然，直接工作流最省事；当奖励、观测、终止各项的数量多、需要在多个
环境间复用时，Manager 工作流的声明式组合更易维护。


## 奖励与终止

两种工作流只影响奖励的**写法**，不影响设计思路：

- DirectRLEnv 在 `compute_transition` 中手写奖励数组运算；ManagerBasedRLEnv 在 `rewards`
  配置组逐项声明，总奖励为 `ctrl_dt * sum(weight * term_value)`。终止条件同理，
  分别对应 `compute_transition` 中的 `terminated` 掩码与 `terminations` 配置组。
- 设计上建议：每个奖励项只负责一个明确的目标；用平滑函数（如指数衰减）
  代替硬阈值；把权重放在配置中，便于逐项调试；检查是否存在"刷分"漏洞。

具体示例见各内置环境的实现与[编写 ManagerBasedRLEnv 环境](manager_env.md)的
奖励与终止一节。


## 阅读路径

1. [编写 DirectRLEnv 环境](direct_env.md)：从最小示例理解环境骨架；
2. [编写 ManagerBasedRLEnv 环境](manager_env.md)：需要声明式组合时切换到 Manager 工作流；
3. [SceneCfg：搭建物理场景](scene.md)：场景文件与仿真参数的细节；
4. [程序化地形生成](terrain.md)：用声明式生成器搭建高度场地形；
5. [SimBackend：与仿真器解耦](sim_backend.md)：环境与仿真器的边界、backend 选择与接入。

```{toctree}
:hidden:

direct_env
manager_env
scene
terrain
sim_backend
```
