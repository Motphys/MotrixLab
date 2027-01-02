**语言**: [English](README.md) | [简体中文](README.zh-CN.md)

<div align="center">

# MotrixLab

[![GitHub License](https://img.shields.io/github/license/Motphys/MotrixLab)](LICENSE)
![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![Release](https://img.shields.io/github/v/release/Motphys/MotrixLab?include_prereleases)](https://github.com/Motphys/MotrixLab/releases)
[![Docs](https://img.shields.io/badge/docs-readthedocs-blue)](https://motrixlab.readthedocs.io)

**在仿真中训练机器人策略，并部署到真实硬件。**

<img src="docs/source/_static/images/microduck-walk.gif" alt="使用 MotrixLab 训练的 microduck 机器人在 MotrixRender 中行走" width="720">

_使用 MotrixLab 训练的 microduck 行走策略，由 MotrixRender 实时渲染 — [观看高清视频](https://github.com/user-attachments/assets/4bcf3122-f135-44cb-a966-d2d8e84479da)。_

**📖 用户文档**: [简体中文](https://motrixlab.readthedocs.io/zh-cn/latest/) | [English](https://motrixlab.readthedocs.io/en/latest/)

</div>

## 目录

- [MotrixLab 是什么？](#motrixlab-是什么)
- [主要特性](#主要特性)
- [快速开始](#-快速开始)
- [任务环境](#-任务环境)
- [基于 MotrixLab 的项目](#-基于-motrixlab-的项目)
- [内置机器人模型](#-内置机器人模型)
- [项目组成](#-项目组成)
- [参与贡献](#-参与贡献)
- [联系方式](#-联系方式)

## MotrixLab 是什么？

**MotrixLab** 是一个开源的机器人强化学习训练框架，构建于高性能的 [MotrixSim](https://github.com/Motphys/motrixsim-docs) 物理引擎之上。环境只需定义一次，即可通过 SKRL、RSLRL 或内置的 FastSAC 使用数千个并行环境实例进行训练，训练得到的策略可部署到 MuJoCo、原生 MotrixSim 或 Unitree 硬件 —— 全程只需一个命令行接口。

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/images/architecture-dark.svg">
    <img src="docs/source/_static/images/architecture-light.svg" alt="MotrixLab 架构：环境只需定义一次，即可用 SKRL、RSL-RL 或 FastSAC 在数千个并行 MotrixSim 环境上训练（支持 NVIDIA CUDA 与 AMD ROCm GPU），同一策略产物可部署到 MuJoCo 或 Unitree 硬件" width="100%">
  </picture>
</div>

## 主要特性

- **统一接口**: 提供简洁统一的强化学习训练和评估接口
- **多框架支持**: 支持 SKRL（JAX/PyTorch）、RSLRL（PyTorch）和内置 FastSAC 实现
- **丰富环境**: 包含基础控制、运动、操作等多种机器人仿真环境
- **Sim-to-Real 部署**: 同一套策略代码，通过部署 CLI 部署到 MuJoCo 或原生 MotrixSim 仿真，以及 Unitree Go2 真机
- **高精度高性能仿真**: 基于 [MotrixSim](https://motrixsim.readthedocs.io/) 高精度、高性能物理仿真引擎
- **可视化训练**: 支持实时渲染和训练过程可视化

## 🚀 快速开始

根据你的使用场景选择：

- **运行内置任务或参与框架开发**：按照下方步骤在仓库中开始使用。完整安装与开发选项见[仓库安装说明](https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/getting_started/installation.html#installation-repository)。
- **在自己的项目中使用 MotrixLab**：通过 pip 或 uv 添加 `motrixlab` 依赖。命令、前置条件和 GPU 配置见[项目依赖安装说明](https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/getting_started/installation.html#installation-own-project)。此方式不包含仓库内置任务和机器人资产。

以下步骤在仓库根目录中运行内置任务。

### 前置条件

| 要求 | 说明 |
| --- | --- |
| Python **3.10–3.13** | 默认 3.10 |
| [uv](https://docs.astral.sh/uv/) | Python 项目与依赖管理工具 — [安装指南](https://docs.astral.sh/uv/getting-started/installation/) |
| [Git LFS](https://git-lfs.com) | 机器人网格、运动数据与视频由 LFS 管理 |
| 操作系统 | Linux x86_64 或 Windows x86_64；JAX 训练后端仅支持 Linux |
| GPU | NVIDIA（CUDA）或 AMD（ROCm）——`sh install.sh` 自动选择对应 wheel |

### 1. 克隆仓库

```bash
git clone https://github.com/Motphys/MotrixLab
cd MotrixLab
git lfs pull
```

### 2. 安装依赖

Linux（默认 Python 3.10）：

```bash
sh install.sh
# 不含 Unitree 硬件部署插件的仿真与训练也可使用 Python 3.11–3.13（以 3.13 为例）：
sh install.sh --python 3.13
```

Unitree 硬件部署与 `--all` 仅支持 Python 3.10；Unitree 机器人模型的仿真与训练可使用 Python 3.11–3.13。

Windows（PowerShell）：

```powershell
.\install.ps1
# 若提示执行策略受限：
powershell -ExecutionPolicy Bypass -File install.ps1
```

脚本会自动探测 GPU 厂商（NVIDIA → CUDA，AMD → ROCm），安装运行环境所需的 workspace package、对应的 PyTorch wheel、必需的 SKRL Torch 和内置 FastSAC。可用 `--gpu cuda|rocm` 显式指定 GPU；`--rslrl` 追加 RSL-RL，`--skrl-jax` 追加可选的 Linux-only SKRL JAX 后端。由于 SKRL Torch 已是必需依赖，`--skrl-torch` 仍作为兼容参数接受。参数可以组合；详见 `sh install.sh --help`。

根开发环境默认安装 `motrixlab`，提供 `mxlab` CLI。

### 3. 训练第一个策略

先激活安装好的环境（Windows PowerShell：`.venv\Scripts\Activate.ps1`）：

```bash
source .venv/bin/activate
mxlab train task=microduck-walk-flat/motrix.fastsac play=true
```

训练过程中，内置面板会实时显示运行进度、回合统计、吞吐、奖励与系统健康状态：

<p align="center">
  <img src="docs/source/_static/images/train-console.png" alt="microduck-walk-flat motrix.fastsac 任务的 MotrixLab 训练面板" width="720">
</p>

训练会启动数千个并行环境实例；训练结束后会自动加载策略并在查看器中回放。checkpoint 与 TensorBoard 日志保存在 `runs/microduck-walk-flat/` 目录下，通过以下命令查看训练曲线：

```bash
tensorboard --logdir runs/microduck-walk-flat
```

microduck 的训练数分钟内即可完成：平均回报与回合长度通常在约 4,000 次迭代后收敛：

<p align="center">
  <img src="docs/source/_static/images/microduck-training-curves.png" alt="microduck-walk-flat 训练的 TensorBoard 曲线：平均回报与回合长度在约 4,000 次迭代后收敛" width="720">
</p>

### 4. 回放训练好的策略

无需重新训练即可回放最近一次训练得到的策略（例如提前 Ctrl+C 中断训练之后）：

```bash
mxlab play env=microduck-walk-flat
```

训练好的 microduck 策略在查看器中的回放效果：

https://github.com/user-attachments/assets/4bcf3122-f135-44cb-a966-d2d8e84479da

## 🌍 任务环境

MotrixLab 的内置仿真环境涵盖基础控制、四足与人形机器人运动、全身动作跟踪和物体操作。

| 预览图 | 类别 | 示例环境 |
| --- | --- | --- |
| <img src="docs/source/_static/images/poster/go2-walk-rough.jpg" alt="go2-walk-rough" width="240"> | 四足速度跟踪 | `go2-walk-flat` · `go2-walk-rough` · `go1-walk-rough` · `anymalc-walk-flat` |
| <img src="docs/source/_static/images/poster/g1-walk-flat.jpg" alt="g1-walk-flat" width="240"> | 人形速度跟踪 | `g1-walk-flat` · `k1-walk-rough` · `dex-evt-walk-flat` · `microduck-walk-flat` |
| <img src="docs/source/_static/images/poster/g1-wbt-dance.jpg" alt="g1-wbt-dance" width="240"> | 全身动作跟踪（WBT） | `g1-wbt-dance` · `k1-wbt-freekick` · `g1-29dof-wbt-largebox` |

```bash
mxlab view env=go2-walk-rough
```

完整的内置环境列表与各环境支持的训练算法见[环境概览](https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/envs/index.html)。

## 🧩 基于 MotrixLab 的项目

以下项目在独立仓库中维护环境和训练配置。运行任务前，请按对应仓库的说明安装依赖。

| 项目仓库 | 代表任务 | 演示与结果 |
| --- | --- | --- |
| [DM Control for MotrixLab](https://github.com/Motphys/dm_control_suite_mxlab) | DeepMind Control Suite 中的双足行走、四足取物、机械臂搬球等任务 | [策略回放与训练曲线](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh) |
| [Wuji MXLab](https://github.com/Motphys/wuji-mxlab) | 在仿真中用 Wuji Hand 2 灵巧手完成多轴转笔和掌中方块旋转 | [策略回放与评估结果](https://motphys.github.io/wuji-mxlab/) |

## 🤖 内置机器人模型

通过 robot registry 内置 7 个可复用机器人模型，可与任意场景和任务组合：

| 截图 | Registry 名称 | 类型 | 自由度 |
| --- | --- | --- | --- |
| <img src="docs/source/_static/images/robots/anymal_c.png" alt="anymal_c" width="180"> | `anymal_c` | 四足机器人 | 12 |
| <img src="docs/source/_static/images/robots/dex-evt.png" alt="dex-evt" width="180"> | `dex-evt` | 人形机器人 | 23 |
| <img src="docs/source/_static/images/robots/g1-29dof.png" alt="g1-29dof" width="180"> | `g1-29dof` | 人形机器人 | 29 |
| <img src="docs/source/_static/images/robots/go1.png" alt="go1" width="180"> | `go1` | 四足机器人 | 12 |
| <img src="docs/source/_static/images/robots/go2.png" alt="go2" width="180"> | `go2` | 四足机器人 | 12 |
| <img src="docs/source/_static/images/robots/k1.png" alt="k1" width="180"> | `k1` | 人形机器人 | 22 |
| <img src="docs/source/_static/images/robots/microduck.png" alt="microduck" width="180"> | `microduck` | 人形机器人 | 14 |

```bash
mxlab view robot=go2
```

通过公共配置 API 直接构造模型，用于场景组合：

```python
from motrix_robots import Microduck, UnitreeGo2Robot

microduck = Microduck()
go2 = UnitreeGo2Robot()
```

机器人配置细节与自定义新模型的方法见[支持的机器人](https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/robots.html)。

## 🏗️ 项目组成

MotrixLab 是一个 [uv](https://docs.astral.sh/uv/) workspace，包含以下 package：

| Package | PyPI 名称 | 说明 |
| --- | --- | --- |
| **motrixlab** | `motrixlab` | 提供统一 `mxlab` CLI 与环境/机器人可视化的应用集成包 |
| **motrix_deploy** | `motrix-deploy` | artifact、控制会话、运行时契约与部署 CLI |
| **motrix_deploy_mujoco** | `motrix-deploy-mujoco` | MuJoCo 部署 backend plugin |
| **motrix_deploy_motrixsim** | `motrix-deploy-motrixsim` | 原生 MotrixSim 部署 backend plugin |
| **motrix_deploy_unitree** | `motrix-deploy-unitree` | 独立于资产的 Unitree 硬件配置、sensor/actuation 接线与 SDK2 DDS backend plugin |
| **motrix_deploy_tasks** | `motrix-deploy-tasks` | 行走任务、部署场景与安装的 Hydra 配方 |
| **motrix_env_core** | `motrix-env-core` | backend 无关的环境框架、配置、registry 与渲染 |
| **motrix_env_motrixsim** | `motrix-env-motrixsim` | MotrixSim 实时仿真 backend、renderer 与 Torch frontend |
| **motrix_env_mujoco** | `motrix-env-mujoco` | 仅负责编译场景的 MuJoCo backend |
| **motrix_robots** | `motrix-robots` | 可复用机器人配置、默认姿态与模型资产 |
| **motrix_envs** | `motrix-envs` | 内置环境、任务资产、数据及部署 profile 编译实现 |
| **motrix_rl** | `motrix-rl` | RL 控制平面、provider/trainer contract、run/checkpoint 管理与 discovery |
| **motrix_rl_builtin** | `motrix-rl-builtin` | 内置 Motrix FastSAC provider |
| **motrix_rl_skrl** | `motrix-rl-skrl` | 必需的 SKRL PPO Torch provider；可选 JAX extra |
| **motrix_rl_rslrl** | `motrix-rl-rslrl` | 可选的 RSL-RL PPO Torch provider |

## 🤝 参与贡献

欢迎参与贡献！开发环境搭建、分支与提交规范、以及仓库配置的检查工具（`prek`、`ruff`、`dprint`、`mypy`）请参见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📬 联系方式

有问题或建议？欢迎通过以下方式联系我们：

- GitHub Issues: [提交问题](https://github.com/Motphys/MotrixLab/issues)
- Discussions: [加入讨论](https://github.com/Motphys/MotrixLab/discussions)

## 项目规范

- [贡献指南](CONTRIBUTING.md)
- [安全策略](SECURITY.md)
- [行为准则](CODE_OF_CONDUCT.md)
- [支持与提问](SUPPORT.md)
- [第三方声明](THIRD_PARTY_NOTICES.md)
- [更新日志](CHANGELOG.md)
- [引用信息](CITATION.cff)
- [许可证](LICENSE)
