# ArrayRLEnv 回合边界与截断补值

## 摘要

`ArrayRLEnv.step(actions)` 返回本次转移的奖励和结束信号，以及**下一次决策**使用的观测。DirectRLEnv 和 ManagerBasedRLEnv 都先处理自动重置，再发布整批 `state.obs`。结束行的观测属于新回合，不能用来估计旧回合的剩余价值。截断补值由训练算法负责。

## 环境结果

`terminated` 和 `truncated` 是独立信号。`terminated | truncated` 决定回合边界；`has_truncation` 只回答环境是否可能产生截断，不代表本步结果，也不决定存储或传输布局。具体来源见 [Manager Runtime](./manager/runtime.md#终止与截断)。

| `terminated` | `truncated` | 返回的观测 | 训练目标 |
| --- | --- | --- | --- |
| 否 | 否 | 同回合下一次决策的观测 | 按算法使用后继价值 |
| 否 | 是 | 新回合首帧 | 可用截断步动作前的价值近似补值 |
| 是 | 否或是 | 新回合首帧 | 不补值 |

每个控制步只在处理完重置后求值并发布一次整批观测，不在重置前另算一批。回合重置行用新首帧填满历史，其余行正常追加；仅重置仿真不切断回合。此约束针对观测求值，不限制物理推进和重置所需的传感器刷新。见[观测历史与单帧传输](./manager/observation-history.md)。

## 采集与补值

采集器在借用的观测被覆盖前保留动作对应的输入。纯截断时，以动作前 `V(s_t)` 代替执行动作后、重置前的 `V(s_final)` 是对目标值的近似，两者一般不相等。所有结束行都要在该步奖励之后切断回报递推，不累加新回合奖励。回合统计记录原始奖励，不含训练补值。

- [APPO](./appo.md) 使用截断步动作前的完整 critic 输入和采集时的快照 critic 估值。
- SKRL Torch PPO 开启 `time_limit_bootstrap` 时，使用选动作时缓存的价值，在奖励整形后对纯截断行加上 `γ V(s_t)`。无论是否启用补值，GAE 都在终止或截断处切断。
- [FastSAC](./fastsac-async-heterogeneous-trainer.md#回放与截断补值) 在采样时重建最后一个有效转移的动作前窗口，用当前策略重新采样动作并估计软价值。
- SuperMimic 的物理转移由 recorder 单独记录。物理端点与下一次决策的观测用途不同，不能相互替代。
