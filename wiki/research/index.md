# Research

## 摘要

本目录保存研究性质文档，包括理论背景、数学推导、算法可行性探索，以及尚未形成明确方案的技术积累。

## 文档

- [Go2 PPO 动作标准差参数化对照](./go2-ppo-std-comparison.md)：scalar/log 单变量完整训练、三种子 flat 与单种子 rough 有限评估、训练曲线及复现边界。

- [APPO 训练效果与性能评测](./appo-evaluation.md)：三项四足任务、learner执行优化与数据/权重GPU传输的统一实验记录，包含负面结果和证据边界。
- [研究资料](./assets/index.md)：文档引用的训练曲线等静态资料。
- [SAC 与 FastSAC 算法原理入门](./sac-and-fastsac-primer.md)：面向初学者解释 SAC 的 soft return、critic target、actor loss、温度系数，以及当前 FastSAC 实现中的代码对应关系。
- [NumbaWbtTask.update_state 远端 96 核扩展性研究](./numba-wbt-remote-96c-scaling.md)：NumbaWbtTask 远端 EPYC 96 核瓶颈分析、融合 kernel 优化、线程调优与阶段性端到端基准。
- [FastSAC GPU 利用率分析与优化研究](./fastsac-gpu-analysis.md)：异步训练 GPU 不满问题的分层评测方法（面板统计/microbenchmark/CUDA Event/双进程 trace/真实训练 A/B）、idle 根因定位、compile 粒度与 CUDA Graph 实验结论，以及评测 KPI 选择教训。

## 使用说明

- 仅当文档仍处于探索阶段、结论未定时，才应放入本目录。
- 一旦形成明确方案，应迁移到 `design/` 并更新索引。
