# Motrix RL SuperMimic

中文 | [English](README.en.md)

`motrix-rl-supermimic` 为 MotrixLab 提供 SuperMimic 风格的模型强化学习训练：从真实仿真采样中学习物理状态的动力学模型，再通过可微的想象轨迹优化策略。它面向参考动作跟踪等任务，目前仍在开发中。

本包提供算法与训练能力，机器人、参考动作、奖励和状态表示由任务包定义。任务可以提供额外的传感器观测，世界模型会联合预测物理状态和感知编码。

## 安装与使用

本包通过 [`motrix-rl-builtin`](../motrix_rl_builtin/README.md) 集成到统一 CLI，注册为 `motrix.supermimic`。安装 MotrixLab 的 builtin 组件会同时安装本包；单独安装本包不会自动注册 CLI 算法。

安装提供 `g1-supermimic-tracking` 环境及其训练配方的任务包后，即可训练：

```bash
mxlab train task=g1-supermimic-tracking/motrix.supermimic
```

SuperMimic 训练依赖 CUDA。任务包负责环境注册与训练配置，CLI 配置、运行目录与 checkpoint 的通用用法见 [Motrix RL 使用说明](../motrix_rl/README.md)。

训练采用异步采样：collector 运行真实环境，learner 更新世界模型、策略和 critic，并向 collector 发布策略快照。模型与训练设置使用 [`SuperMimicCfg`](src/motrix_rl_supermimic/config.py)，采样进程设置位于 `algo.collector`。

训练将在运行目录中登记 `last.pt` 用于续训。启用策略指数移动平均（EMA）时，设置 `algo.trainer.save_ema_policy=true` 可在最后一轮额外保存 `policy_ema.pt`，并将其设为该次运行的默认回放策略。

对于支持 Warp 的任务，训练和回放都可以用 `sim=motrixsim-warp sim_device=cuda:0` 选择 GPU 仿真。同卡采样与学习通过 CUDA IPC 传输 transition。

## 接入自己的任务

任务以 [`SuperMimicEnvCfg`](src/motrix_rl_supermimic/env.py) 配置真实环境，复用 Manager 的观测、奖励、终止和 reset terms，并声明世界模型需要预测的物理状态及其动力学条件。真实环境由 `SuperMimicEnv` 负责记录训练转移；任务无需另写 collector。

要在想象轨迹中运行，任务还需要能够从预测状态重新计算观测、奖励和软终止信号。这些计算必须是可微的 Tensor 运算，不能依赖真实 simulator 的句柄或未声明的传感器结果。机器人运动学、坐标系和状态编码由任务自行提供，框架不预设机器人布局。

世界状态工厂返回 [`StateTerm`](src/motrix_rl_supermimic/world_state.py)，例如 `StateTerm(capture_joint, joint_query, representation=EuclideanState(size=2))`：框架预先解析输入声明，并在每次执行时从当前读取映射取得 Tensor，纯捕获函数不接收 context，返回 Tensor；`StateRepresentation` 只负责数学表示，可独立声明想象所需的 `views`，框架不会从捕获参数自动推导反向绑定。

真实环境与想象任务复用数值项，但不共享可变运行状态。`for_imagined()` 用于选择训练中的想象配置，`for_play()` 用于表达评估差异；需要参考动作上的残差策略时，可通过 `reference_action()` 提供基础动作模块。

默认任务可只使用本体观测。若能从当前预测状态直接计算额外信息，例如机器人附近的地形高度，可在 [`ImaginationTerm.dynamics_probes`](src/motrix_rl_supermimic/imagination.py) 中按顺序提供可微函数。世界模型在每步重新计算这些输入，无需存储或预测它们。

相机等传感器任务通过 `SuperMimicEnvCfg.perception` 接入采集与策略推理。策略使用当前帧的感知编码和本体观测历史，世界模型逐步预测下一帧编码。接口与示例见[感知实现](src/motrix_rl_supermimic/perception.py)和[测试](tests/test_perception.py)。

一个不依赖物理引擎的最小任务见[测试示例](tests/_supermimic_toy.py)。它用于说明任务组装与验证接口，不随运行时包分发。

## 支持范围与限制

- 使用感知输入的任务设置 `agent.wm_mirror=0`。当前镜像增强覆盖物理状态、上下文和动作。
- **参考动作条件**：目标作为观测组提供，当前参考帧按每步 `+1` 推进；任务必须能判断有效的想象起点。
- **可微任务计算**：想象轨迹在 learner 内计算，不执行真实环境的 command 推进、reset 或课程更新。
- **恢复训练**：checkpoint 保存模型、优化器和随机数状态，但 replay、仿真与任务采样状态会重新初始化，不保证轨迹级精确续训。

环境 step、自动重置和终态观测遵循 [core 环境生命周期](../wiki/design/architecture.md)；随机性与恢复边界见[随机性设计](../wiki/design/randomness-and-seeding.md)。
