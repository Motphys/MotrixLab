---
html_theme.sidebar_secondary.remove: true
---

# DM Control Suite

::::{container} project-showcase dm-suite

<video controls playsinline preload="metadata" width="100%"
       aria-label="DM Control Suite showcase featuring bipedal walking, quadruped fetch, and other continuous control tasks"
       src="https://github.com/user-attachments/assets/cd300fc6-4528-413f-946a-197fced64f3c"></video>

:::{container} project-summary

**Continuous control**

DM Control for MotrixLab is a standalone implementation of DeepMind Control Suite tasks. It uses the Manager API to define environments and APPO to train policies. Try training a biped to walk.

[{octicon}`mark-github` Repository](https://github.com/Motphys/dm_control_suite_mxlab) [Quick start {octicon}`arrow-right`](https://github.com/Motphys/dm_control_suite_mxlab#quick-start)

:::

::::

## Explore tasks

[All tasks and learning curves {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=en)

:::{container} dm-suite-tasks

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-walker.jpg" alt=""> **Biped Walk** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-walker)\
How does the biped alternate steps while keeping its feet from slipping?

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-quadruped-fetch.jpg" alt=""> **Quadruped Fetch** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-quadruped-fetch)\
How does the robot get behind the ball and push it into the target zone?

[<img src="https://motphys.github.io/dm_control_suite_mxlab/media/posters/dm-manipulator-bring-ball.jpg" alt=""> **Bring Ball** {octicon}`arrow-up-right`](https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-manipulator-bring-ball)\
How does the gripper lift the ball and hold it steady at the target?

:::

## From walking to environment design

How can the same biped learn to stand, walk, and run? Compare the [Walker configurations](https://github.com/Motphys/dm_control_suite_mxlab/blob/main/src/dmcontrol_mxlab/tasks/walker/cfg.py) to see how target speed, observations, and rewards change across tasks. To apply these ideas to your own environment, see [Writing ManagerBasedRLEnv Environments](../../tutorial/building_envs/manager_env.md).
