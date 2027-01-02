---
html_theme.sidebar_secondary.remove: true
---

# DM Control Suite

::::{container} project-showcase dm-suite

<video controls playsinline preload="metadata" width="100%"
       aria-label="DM Control Suite 宣传片，展示双足行走、四足取物等连续控制任务"
       src="https://github.com/user-attachments/assets/cd300fc6-4528-413f-946a-197fced64f3c"></video>

:::{container} project-summary

**连续控制基准**

DM Control for MotrixLab 是一个独立项目。它用 MotrixLab 的 Manager API 定义 DeepMind Control Suite 任务，用 APPO 训练策略。你可以从双足行走开始，训练自己的策略并回放结果。

[{octicon}`mark-github` 项目仓库](https://github.com/Motphys/dm_control_suite_mxlab) [快速开始 {octicon}`arrow-right`](https://github.com/Motphys/dm_control_suite_mxlab/blob/main/README.zh-CN.md#快速开始)

:::

::::

## 探索任务

[全部任务与训练曲线 {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh)

:::{container} dm-suite-tasks

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-walker.jpg" alt=""> **双足行走** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-walker)\
如何让双足机器人交替迈步，减少脚底打滑？

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-quadruped-fetch.jpg" alt=""> **四足取物** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-quadruped-fetch)\
机器人如何绕到球后，把球推入目标区？

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-manipulator-bring-ball.jpg" alt=""> **机械臂搬球** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-manipulator-bring-ball)\
夹爪如何抓起小球并将它稳定在目标位置？

:::

## 从行走策略到环境设计

同一个双足模型，怎样学会站立、行走和奔跑？对照 [Walker 的三种任务配置](https://github.com/Motphys/dm_control_suite_mxlab/blob/main/src/dmcontrol_mxlab/tasks/walker/cfg.py)，看看目标速度、观测和奖励如何随任务变化。要把这些设计用在自己的环境中，可以接着阅读[编写 ManagerBasedRLEnv 环境](../../tutorial/building_envs/manager_env.md)。
