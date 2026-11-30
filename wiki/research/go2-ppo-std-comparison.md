# Go2 PPO 动作标准差参数化对照

## 摘要

Go2 flat 与 rough 的 RSL-RL PPO 配方使用 `noise_std_type: log`，初始动作标准差仍为 0.5；全局 PPO 默认值及其他任务不变。针对 [PR #196 评论](https://github.com/Motphys/MotrixLab/pull/196#issuecomment-7236028183)的本地单变量复核中，flat 三个训练种子的平均有限评估回报从 113.51 提高到 133.12（+17.27%），rough 一个训练种子从 31.52 提高到 40.71（+29.18%）。本轮只比较 PPO，不重跑 APPO，也不将配置收益解释为 APPO 算法收益。

## 训练与评估协议

- 训练源码：`3de5076a`。Go2 quadruped 环境、任务配方与 RSL-RL 集成相对于 PR #196 合入版本 `2f426c1` 未变。
- 硬件：RTX 5090；Torch 2.9.1+cu128、RSL-RL 4.0.1、MotrixSim core 1.0.0。
- 每个训练种子的 scalar/log 配对仅修改 `algo.actor.noise_std_type`，已核对保存的完整配置。环境奖励、DR、课程及 timeout 处理不变。
- 1024 环境、每轮 24 步。flat seeds 1/2/3，各 2000 updates（每次 49,152,000 transitions）；rough seed 1，各 1500 updates（每次 36,864,000 transitions）。共 8 次完整训练，串行执行。
- actor/critic 为 512/256/128 ELU，初始 std 0.5；Adam 初始 LR 3e-4，adaptive desired KL 0.01，entropy 0.001，gamma 0.99，GAE lambda 0.95，5 epochs / 4 minibatches。
- 固定最终 checkpoint，不根据评估挑模型；已核对 checkpoint 哈希与最终 update 预算。评估与训练不并行。
- 每个 checkpoint 使用环境 seeds 101/102/103、每条固定指令 16 lanes、1000 control steps，CPU 确定性 actor mean，恢复 checkpoint normalizer。关闭 DR 和观测噪声，不额外 clamp 动作或修正原始 reward。
- flat 使用 21 条固定指令的等权 1000 步累计回报；rough 使用 9 条合法固定指令的等权首回合累计回报。跟踪误差在 auto-reset 前采集，包含终止端点。两任务绝对回报不可横比。
- rough 保留训练高度场 generator seed 0，不是未见地形泛化测试。固定指令沿用本地 PR 评估器，与评论的指令矩阵不同，不直接比较精确百分点。
- 共 24 次评估，engine errors 均为 0。三个环境评估种子不是三个独立训练复现。

## 有限评估结果

| 任务 | 训练 seed | Scalar 回报 | Log 回报 | 增量 | 相对提升 |
|---|---:|---:|---:|---:|---:|
| Go2 flat | 1 | 108.8406 | 132.0358 | +23.1952 | +21.31% |
| Go2 flat | 2 | 116.1691 | 133.1603 | +16.9912 | +14.63% |
| Go2 flat | 3 | 115.5294 | 134.1618 | +18.6324 | +16.13% |
| **Flat 三训练种子均值** | — | **113.5130** | **133.1193** | **+19.6063** | **+17.27%** |
| Go2 rough | 1 | 31.5178 | 40.7136 | +9.1958 | +29.18% |

flat 训练种子间样本标准差：scalar 4.0591，log 1.0636。这里只报告描述统计，不宣称统计显著性。

| 任务 / 训练 seed / 参数化 | 存活率 | 最终 std 均值 | vx RMSE (m/s) | vy RMSE (m/s) | yaw RMSE (rad/s) |
|---|---:|---:|---:|---:|---:|
| Flat / 1 / scalar | 100.00% | 0.05996 | 0.10259 | 0.13321 | 0.15911 |
| Flat / 1 / log | 100.00% | 0.09883 | 0.08750 | 0.09809 | 0.06077 |
| Flat / 2 / scalar | 100.00% | 0.05448 | 0.10344 | 0.14765 | 0.13140 |
| Flat / 2 / log | 100.00% | 0.09887 | 0.08235 | 0.10548 | 0.05323 |
| Flat / 3 / scalar | 100.00% | 0.05166 | 0.10229 | 0.12724 | 0.13716 |
| Flat / 3 / log | 100.00% | 0.09795 | 0.08482 | 0.11092 | 0.06100 |
| Rough / 1 / scalar | 92.82% | 0.06510 | 0.15148 | 0.14999 | 0.09649 |
| Rough / 1 / log | 99.31% | 0.13277 | 0.09744 | 0.10655 | 0.09242 |

RMSE 为各指令单元 RMSE 的等权平均。rough 的存活率及跟踪误差按首回合计分，与[原 APPO 评测记录](./appo-evaluation.md)中部分全 horizon 辅助指标不能混用。

## 训练曲线

![Go2 scalar/log PPO 训练回报和动作标准差](./assets/go2-ppo-std-training.png)

左列为训练 logger 的回合回报，右列为动作噪声 std；每条线是独立训练种子，不做平滑。训练回报仅作诊断，效果结论以上述共同有限评估为准。所有 log 组的末期 std 均明显高于对应 scalar 组，但本实验不单独分解探索尺度、优化坐标和 KL 调度轨迹各自的贡献。

## 解释与边界

直接 std 与 log std 描述相同的高斯策略族，但优化坐标不同：`dL/dlog_std = std * dL/dstd`，与 Adam、梯度裁剪及 adaptive KL 调度共同作用会产生不同训练轨迹。scalar 并不因此成为错误的 PPO 实现；本结果说明它是这个 Go2 配方的重要对照变量。

flat 三个独立训练种子均改善，rough 仅有一个训练种子。不能外推到所有任务、训练 DR 分布的鲁棒性或真实机器人。本轮未评估 APPO，不能给出新的算法排名；原 PPO/APPO 回报差距也不能直接归因于算法本身。历史 APPO 数据和本次 PPO 数据分开保留，不将不同实验当作同时进行的新对照。

## 复现与产物

```bash
source .venv/bin/activate
# Flat：seed 依次取 1、2、3；每对仅切换 scalar/log。
mxlab train task=go2-walk-flat/rslrl.ppo seed=1 algo.max_iterations=2000 \
  algo.actor.noise_std_type=scalar render=false logging.interval=20 checkpoint.interval=500
mxlab train task=go2-walk-flat/rslrl.ppo seed=1 algo.max_iterations=2000 \
  algo.actor.noise_std_type=log render=false logging.interval=20 checkpoint.interval=500
# Rough：使用 seed 1，max_iterations=1500，其余覆盖相同。
mxlab train task=go2-walk-rough/rslrl.ppo seed=1 algo.max_iterations=1500 \
  algo.actor.noise_std_type=log render=false logging.interval=20 checkpoint.interval=500
```

机器可读的[汇总数据](./assets/go2-ppo-std-summary.json)包含每个训练组的三个环境评估 seed 回报、最终逐动作 std、checkpoint SHA256 和本地 run 路径；[环境版本记录](./assets/go2-ppo-std-provenance.json)记录源码与运行时版本。训练曲线来自这些 run 的 TensorBoard `Train/mean_reward` 和 `Policy/mean_noise_std` 标量。

原始 checkpoint、逐指令 JSON、完整日志和一次性评估器保留于本地，不提交大体积训练产物：`runs/ppo-std-recheck/`；flat 评估入口为 `runs/appo-go2-comparison/evaluate.py`，rough 为 `runs/appo-quadruped-comparison/eval.py`。first scalar seed1 因取消 APPO 队列而由新父进程接管，完成状态通过最终 checkpoint 预算核对，而非获取不到的子进程 exit code。这不影响已保存训练结果和独立评估。
