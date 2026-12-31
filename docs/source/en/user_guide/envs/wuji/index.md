---
html_theme.sidebar_secondary.remove: true
---

# Wuji MXLab

Wuji MXLab is a standalone project built on MotrixLab and MotrixSim. It uses APPO to train **Wuji Hand 2** to spin a pen and reorient a cube. The project covers simulation training and evaluation only, with no hardware deployment.

:::{container} wuji-links

[{octicon}`mark-github` Repository](https://github.com/Motphys/wuji-mxlab) [{octicon}`rocket` Quick start](https://github.com/Motphys/wuji-mxlab#quick-start) [{octicon}`graph` Results](#training-curves-and-evaluation)

:::

::::{container} wuji-hand

:::{container} wuji-demo

**Multi-axis pen spin** [Task details {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#pen)

```{video} https://motphys.github.io/wuji-mxlab/showcase/pen.mp4
:poster: https://motphys.github.io/wuji-mxlab/showcase/pen.jpg
:alt: Wuji Hand 2 passes a pen between fingers to spin it continuously around multiple axes.
:preload: metadata
:playsinline:
:muted:
:loop:
:width: 100%
```

The translucent pen shows the target position and shaft direction. Watch how closely the pen follows the reference as it passes between fingers.

:::

:::{container} wuji-demo

**Cube reorientation** [Task details {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#cube)

```{video} https://motphys.github.io/wuji-mxlab/showcase/cube.mp4
:poster: https://motphys.github.io/wuji-mxlab/showcase/cube.jpg
:alt: Wuji Hand 2 rotates a cube in its palm to match the orientation of the reference cube above it.
:preload: metadata
:playsinline:
:muted:
:loop:
:width: 100%
```

The upper cube shows the target orientation. Compare the colored faces as the fingers adjust their grip to turn the cube in the palm.

:::

::::

## Training curves and evaluation

Wuji MXLab compares MotrixLab with MJLab at equal sample counts and, separately, at equal iteration counts. Each run uses one seed. Algorithms and physics rates differ, so timings reflect the complete training process.

::::{container} wuji-results

```{figure} https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png
:alt: Training time, throughput, iteration speed, and peak GPU memory for cube reorientation and multi-axis pen spin
:target: https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png
:width: 100%
:align: center

Wuji Hand 2 training efficiency · [{octicon}`zoom-in` Full size](https://motphys.github.io/wuji-mxlab/showcase/training-comparison.png)
```

:::{container} wuji-reports

[Training curves {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#training)\
Compare episode returns by elapsed time or iteration.

[Policy evaluation {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#compare)\
Inspect errors for each pen trajectory or switch to the cube to see the distribution of completion times.

[Training efficiency {octicon}`arrow-up-right`](https://motphys.github.io/wuji-mxlab/#performance)\
Check training time, throughput, peak GPU memory, and how each was measured.

:::

::::

## From task goals to environment configuration

The pen’s target changes with each frame of a [reference trajectory](https://github.com/Motphys/wuji-mxlab/tree/main/data/pen_spin). The hand must turn the cube to a target orientation and hold it there. Compare [Wuji’s task implementations](https://github.com/Motphys/wuji-mxlab#implementation) with the [command terms tutorial](../../tutorial/building_envs/manager_env.md#command-terms-commands) to see how `ManagerBasedRLEnv` represents these goals.
