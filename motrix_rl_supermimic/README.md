# Motrix RL SuperMimic

中文 | [English](README.en.md)

`motrix-rl-supermimic` 从仿真轨迹学习物理状态的变化，再用世界模型生成可微的想象轨迹来训练控制策略。默认策略根据本体观测历史和参考目标输出动作。任务包负责机器人、参考动作、奖励和状态表示，也可以接入自己的传感器模型与策略网络。

## 安装与使用

安装 MotrixLab 的 [`motrix-rl-builtin`](../motrix_rl_builtin/README.md) 组件会同时安装本包，并在统一 CLI 中注册 `motrix.supermimic`。

例如，若任务包提供 `g1-supermimic-tracking` 环境及其训练配置，安装后可运行以下命令。

```bash
mxlab train task=g1-supermimic-tracking/motrix.supermimic
```

SuperMimic 训练依赖 CUDA。任务包负责环境注册与训练配置，CLI 配置、运行目录与 checkpoint 的通用用法见 [Motrix RL 使用说明](../motrix_rl/README.md)。

采集器运行仿真环境，学习器异步更新世界模型、策略和价值网络，并向采集器发布推理所需的权重。训练和采集参数见 [`SuperMimicCfg`](src/motrix_rl_supermimic/config.py)。

续训使用 `checkpoints/last.pt`。启用策略指数移动平均（EMA）后，设置 `algo.trainer.save_ema_policy=true` 可在最后一轮额外保存 `checkpoints/policy_ema.pt`，并将它设为该次运行的默认回放策略。

对于支持 Warp 的任务，训练和回放都可以用 `sim=motrixsim-warp sim_device=cuda:0` 选择 GPU 仿真。同卡采样与学习通过 CUDA IPC 传输 transition。

## 接入自己的任务

用 [`SuperMimicEnvCfg`](src/motrix_rl_supermimic/env.py) 配置仿真环境，复用 Manager 的观测、奖励、终止和重置项。通过 [`StateTerm`](src/motrix_rl_supermimic/world_state.py) 声明要预测的物理状态及其表示，并单独声明影响动力学的上下文。`StateRepresentation` 定义状态的数学表示，也可以显式声明想象计算使用的视图。`SuperMimicEnv` 负责记录训练样本。

想象轨迹中的观测、奖励和软终止信号需要从预测状态重新计算。任务用可微的张量运算实现这些计算，避免依赖仿真器句柄。仿真和想象可以共用计算函数，各自持有运行状态。用 `for_imagined()` 和 `for_play()` 分别配置想象与回放。采用残差策略时，通过 `reference_action()` 提供基础动作。参见[最小任务示例](tests/_supermimic_toy.py)。

### 扩展世界模型的输入

- **从状态计算特征**。已知地形或回合布局时，可在 [`ImaginationTerm.dynamics_probes`](src/motrix_rl_supermimic/imagination.py) 中注册可微函数（需要读取回合上下文时用 `ContextProbe` 显式包装），例如按机器人位姿与当前回合地形查询几何特征。世界模型每步重新计算这些特征，无需为它们分配回放缓冲区或预测目标。
- **学习传感器表示**。任务通过 [`PerceptionCfg`](src/motrix_rl_supermimic/perception.py) 声明单帧观测、推理输入和编码模型，也可以提供仅用于训练的监督信号。世界模型联合预测下一步的物理状态和传感器编码。

两种方式可以组合使用。接入编码器时，任务重写 `SuperMimicEnvCfg.build_policy()`，返回 [`PolicyBase`](src/motrix_rl_supermimic/networks.py) 子类，在策略中融合当前帧编码、本体观测历史和参考目标。框架负责同步编码器与策略。参见[传感器任务示例](tests/test_perception.py)。

## 支持范围与限制

- **传感器**使用单帧观测组，本体观测可以保留多帧历史。镜像增强仅覆盖物理状态、上下文和动作，接入编码器时请设置 `algo.agent.wm_mirror=0`。
- **参考目标**由观测组提供。参考动作每步前进一帧，任务需要判断哪些帧可以作为想象起点。
- **想象轨迹**在学习器内计算，仿真环境的命令推进、重置和课程更新均由采集器处理。
- **续训**会恢复模型、优化器和随机数状态。回放缓冲区、仿真和任务采样状态会重新初始化，后续轨迹可能与连续训练不同。

环境步进、自动重置和终态观测遵循 [core 环境生命周期](../wiki/design/architecture.md)。随机性与恢复边界见[随机性设计](../wiki/design/randomness-and-seeding.md)。
