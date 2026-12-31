---
html_theme.sidebar_secondary.remove: true
---

# Wuji MXLab

Wuji MXLab 是基于 MotrixLab 和 MotrixSim 的独立项目，用 APPO 训练 **Wuji Hand 2 灵巧手**完成转笔和方块旋转。项目仅支持仿真训练与评估，不包含实机部署。

:::{container} wuji-links

[{octicon}`mark-github` 项目仓库](https://github.com/Motphys/wuji-mxlab) [{octicon}`rocket` 快速开始](https://github.com/Motphys/wuji-mxlab#quick-start) [{octicon}`graph` 训练结果](#训练曲线与评估结果)

:::

::::{container} wuji-hand

:::{container} wuji-demo

**多轴转笔** [任务详情 {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#pen)

```{video} https://motphys.github.io/wuji-mxlab/showcase/pen.mp4
:poster: https://motphys.github.io/wuji-mxlab/showcase/pen.jpg
:alt: Wuji Hand 2 通过手指交接让笔绕不同轴连续旋转
:preload: metadata
:playsinline:
:muted:
:loop:
:width: 100%
```

半透明的笔标出目标位置和笔轴方向。观察手指交接时，笔能否跟上参考轨迹。

:::

:::{container} wuji-demo

**掌中方块旋转** [任务详情 {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#cube)

```{video} https://motphys.github.io/wuji-mxlab/showcase/cube.mp4
:poster: https://motphys.github.io/wuji-mxlab/showcase/cube.jpg
:alt: Wuji Hand 2 在掌中旋转方块，使其朝向与上方的参考方块一致
:preload: metadata
:playsinline:
:muted:
:loop:
:width: 100%
```

上方的方块标出目标朝向。对照两组色块，观察手指如何调整抓握，让掌中方块转到目标朝向。

:::

::::

## 训练曲线与评估结果

Wuji MXLab 将 MotrixLab 与 MJLab 在相同样本量和相同迭代次数下分别对比。每组实验只使用一个随机种子，算法和物理步频也有差异，因此耗时反映的是整套训练流程。

::::{container} wuji-results

```{figure} https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png
:alt: 方块旋转和多轴转笔的训练耗时、吞吐量、迭代速度和峰值显存对比
:target: https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png
:width: 100%
:align: center

Wuji Hand 2 训练效率对比 · [{octicon}`zoom-in` 查看原图](https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png)
```

:::{container} wuji-reports

[训练曲线 {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#training)\
按实际用时或迭代次数对比回合回报。

[策略评估 {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#compare)\
查看转笔的逐轨迹误差，或切换到方块任务查看完成时间分布。

[训练效率 {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#performance)\
对照训练耗时、吞吐量、峰值显存和测量方法。

:::

::::

## 从任务目标到环境配置

转笔时，目标随[参考轨迹](https://github.com/Motphys/wuji-mxlab/tree/main/data/pen_spin)逐帧变化。旋转方块时，灵巧手要让方块达到并保持指定朝向。对照 [Wuji 的环境实现](https://github.com/Motphys/wuji-mxlab#implementation)和[命令项教程](../../tutorial/building_envs/manager_env.md#命令项commands)，看看 `ManagerBasedRLEnv` 如何表达这两种目标。
