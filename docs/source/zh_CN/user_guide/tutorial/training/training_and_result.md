# 训练执行和结果分析

本节介绍如何执行强化学习训练，以及如何分析和使用训练结果。训练产物（`runs/` 目录、`metadata.json`、checkpoint）的结构与生成逻辑见[训练产物：runs 目录与 checkpoint 结构](runs_and_checkpoints.md)。

## 前置条件

训练前请先安装运行环境。根项目始终安装 SKRL Torch provider 和内置 FastSAC provider；使用 `sh install.sh --rslrl` 添加 RSL-RL，Linux 上使用 `sh install.sh --skrl-jax` 添加可选的 SKRL JAX 后端。自动探测不适用时，可使用 `--gpu` 选择 CUDA 或 ROCm，然后按[安装指南](../../getting_started/installation.md)激活 `.venv`。

Task 配方只选择 RL provider，不会替你安装 provider。如果 Task 需要尚未安装的可选后端，训练会在开始前因 provider discovery 失败而停止。

## 启动训练

### 选择 Task

训练入口必须显式指定 Hydra 的 `task=<环境>/<框架>.<算法>[.<后端>]` 选项：打包配置使用 `task: null` 占位，使 `--help` 无需选择 Task，但实际训练必须显式选择 Task。一个 Task 会把环境、RL provider、运行参数和算法超参数组合成一份可复现的训练配方：

```bash
# 显式选择 Cartpole SKRL PPO Task
mxlab train task=cartpole/skrl.ppo

# 选择其他框架或算法
mxlab train task=cartpole/rslrl.ppo
mxlab train task=g1-walk-flat/motrix.fastsac
mxlab train task=g1-walk-flat/motrix.fastsac algo.asynchronous=false
```

当前内置的 RL method 与训练后端：

| Task 后缀        | 训练后端        | 说明                                            |
| ---------------- | --------------- | ----------------------------------------------- |
| `skrl.ppo`       | `jax` / `torch` | SKRL PPO                                        |
| `rslrl.ppo`      | `torch`         | RSLRL PPO                                       |
| `motrix.fastsac` | `torch`         | FastSAC；`algo.asynchronous` 选择同步或异步拓扑 |

请在仓库根目录执行这些命令：CLI 会发现当前工作目录下存在的 `./configs`，不会向上查找父目录。运行 `mxlab train --help` 可以查看当前代码中全部可选 Task。Task 文件结构和覆盖规则见 [Task 配置与命令行参数覆盖](task_config.md)。

### 选择训练后端与仿真后端

```bash
# 覆盖训练后端（task.train_backend 为 null 时自动选择）
mxlab train task=cartpole/skrl.ppo task.train_backend=jax
mxlab train task=cartpole/skrl.ppo task.train_backend=torch

# 为 Direct/Manager 环境选择仿真后端（与训练后端独立）
mxlab train task=g1-wbt-dance/motrix.fastsac sim=motrixsim
```

CartPole 默认使用 CPU 仿真。用 `--sim-gpu` 安装 Warp 后端后，运行 `mxlab train task=cartpole/skrl.ppo sim=motrixsim-warp` 即可在 GPU 上仿真。在这个例子中，仿真默认使用当前 CUDA 设备，SKRL 默认在同一张卡上训练。如果有多张 GPU，可追加 `sim_device=cuda:1` 选择第二张卡。

回放默认使用训练记录中的仿真设备。用 `mxlab play env=cartpole sim=motrixsim` 切换到 CPU 仿真，或用 `mxlab view env=cartpole sim=motrixsim-warp` 查看 GPU 环境。

### 训练规模与随机种子

```bash
# 并行环境数量
mxlab train task=cartpole/skrl.ppo num_envs=1024

# 固定随机种子（复现）/ 运行时选择随机种子
mxlab train task=cartpole/skrl.ppo seed=42
mxlab train task=cartpole/skrl.ppo seed=null
```

```{note}
Hydra 可以直接覆盖已经声明的算法字段，例如 `algo.agent.learning_rate=5e-4`。字段路径取决于所选 Task，完整默认值位于 `motrix_rl/src/motrix_rl/configs/algo_base/`。
```

### 训练后自动回放与续训

```bash
# 训练成功结束后，用本次 run 的最佳策略自动回放
mxlab train task=g1-walk-flat/motrix.fastsac play=true

# 从某个 run 目录或 checkpoint 续训
mxlab train task=g1-walk-flat/motrix.fastsac \
  resume=/path/to/run

# 启用渲染监控训练过程
mxlab train task=cartpole/skrl.ppo render=true
```

训练和回放是两个独立操作：`play=true` 会在训练成功后回放本次 run 的最佳策略；稍后可使用 `mxlab play` 重新打开已保存的 run。使用以下命令导出训练好的策略 artifact：

```bash
mxlab export-onnx run_dir=/path/to/run output=/tmp/policy.onnx
```

### 常用 Hydra 覆盖项

| 覆盖项               | 说明                                    | 默认值来源          |
| -------------------- | --------------------------------------- | ------------------- |
| `task=...`           | 环境、框架、算法和后端差异配置          | 训练时必填       |
| `task.train_backend` | 训练后端（`jax` / `torch`）             | 所选 Task           |
| `sim`                | Direct/Manager 环境的仿真后端，与训练后端独立 | `null` / 自动选择   |
| `num_envs`           | 并行训练环境数量                        | 所选 Task           |
| `seed`               | 固定种子；`null` 表示运行时随机选择     | 所选 Task           |
| `resume`             | 续训的 run 目录或 checkpoint            | `null`              |
| `play`               | 训练结束后回放最佳策略                  | `false`             |
| `render`             | 启用交互式渲染                          | `false`             |
| `algo.*`             | provider 声明的算法配置                 | 算法基础配置 + Task |
| `algo.asynchronous`  | 选择同步或异步 FastSAC 执行拓扑         | 所选 Task           |
| `logging.*`          | 日志后端与间隔                          | 训练根配置 + Task   |
| `checkpoint.*`       | 周期 checkpoint 策略                    | 训练根配置 + Task   |

## 训练过程监控

### TensorBoard 监控

TensorBoard 日志写在 run 目录下，可按环境查看：

```bash
tensorboard --logdir runs/cartpole
```

除标准的回报、损失曲线外，若环境通过 `state.reward_terms` 暴露了各 reward 分项，训练时也会将其记录到 TensorBoard。

## 模型评估和测试

回放（play）不需要重复指定 RL method——正确的 `rllib / train_backend / algo` 会从 run 的 `metadata.json` 自动读取。

```bash
# 自动发现最新 run 的最佳策略并回放（推荐）
mxlab play env=cartpole

# 指定某个 checkpoint（需能向上找到 metadata.json）
mxlab play env=g1-walk-flat \
  policy=/path/to/run/checkpoints/latest.pt

# 指定回放环境数量
mxlab play env=cartpole num_envs=100
```

```{note}
不设置 `policy=...` 时，系统会在 `runs/{env}/` 下扫描所有 `metadata.json`，选择最新的 run，并按其 `checkpoints/manifest.json` 加载最佳策略。只有带 `metadata.json` 与 manifest 的 run 才会参与自动发现；旧 run 需要显式设置 `policy=...`。详见[训练产物：runs 目录与 checkpoint 结构](runs_and_checkpoints.md)。
```
