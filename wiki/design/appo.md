# APPO 异步 actor–learner

## 摘要

Torch APPO 的实现保留在独立 `motrix_rl_appo` 包中，由 `motrix_rl_builtin` 注册为公开算法 `motrix.appo`；builtin 同时拥有该算法的公开 ConfigStore 名称和默认配置。APPO 实现包不是 public framework provider，也不提供自己的 entry point 或公开算法名。Go2 flat-walk 的现有 `rslrl.ppo` 配方是效果基准。算法以 PPO、IMPALA/V-trace 和 IMPACT 为依据，RLlib 与 UniLab 仅作为交叉参考，不以复刻某个项目为正确性标准。

## 算法

参考 [IMPACT](https://arxiv.org/abs/1912.00167)、[IMPALA](https://arxiv.org/abs/1802.01561) 和 RLlib APPO（参考 checkout `976013db03b0`）。令 μ 为采样策略、π̄ 为冻结 target actor、π 为当前 actor。

- 价值修正：ρ=min(ρ_max, π̄/μ)，c=min(c_max, π̄/μ)。δ=ρ(r+discount·V_next−V)，反向递推 v=V+δ+discount·c·(v_next−V_next)。
- PG advantage：A=ρ_pg(r+discount·v_next−V)，ρ_pg=min(pg_rho_max,π̄/μ)。实现可按整批标准化该 detached advantage，不能在计算 V-trace 前打乱时间轴。
- IMPACT surrogate ratio：R=min(μ/π̄,worker_target_clip)·π/μ。使用 PPO 的 min(R·A,clip(R,1−ε,1+ε)·A)。两次 importance weighting 是参考 estimator 的组成部分，不能仅因出现两次而删掉其中之一。
- target actor 的参数与 normalizer 作为整体快照按更新频率同步；第一版硬同步，保留明确频率参数，不添加未需求驱动的 soft-update 变体。
- 每次 learner update 在固定 rollout batch 上计算 detached targets，再做多轮 shuffled minibatch 优化。normalizer 每批新采样仅更新一次，放在该批优化结束的发布边界，随后同步到期的完整 target 快照，避免首次优化前改变 policy 的输入坐标；loss 缓存使用 no_grad，不向 autograd 表达式泄漏 inference tensor。

## 数据和所有权

单 collector、单 learner。collector 进程创建环境，启动握手报告 policy/value/action 维度；learner 创建网络、weight channel 和 transition ring 并回传。`transition_transport=auto` 在learner与collector inference为同一CUDA设备时使用已有CUDA-IPC ring，其余使用host shared-memory ring；`host`/`cuda_ipc`可用于显式对照，不可用的显式IPC配置报错。权重通道独立通过`weight_transport=auto|host|cuda_ipc`选择：auto同GPU用GpuIpcWeightSender，其余host，显式不可用IPC报错，不依赖transition transport选择。参数slots由learner持有到collector退出；actor/critic参数IPC时D2D，host时经host；normalizer mean/std/var与int64 count始终走既有host共享快照，与参数同一seqlock版本发布，不暴露独立统计A/B开关。GPU统计方案的收益/维护取舍及后续验证由[issue #197](https://github.com/Motphys/MotrixLab/issues/197)追踪，当前不增加独立GPU bundle类型。不把两项传输优化混为一谈。复用 `motrix_rl.worker` 与 transport，不依赖 rsl-rl 或 Ray。collector启动仅指定seed，不硬编码Torch单线程；未显式限制CPU线程时，Manager按批量规模应用默认线程上限（2048环境最多8），编译kernel默认继承当时线程预算，`MOTRIX_TORCH_COMPILE_THREADS`可单独覆盖。CPU affinity与线程预算是不同概念，未配置绑核时不宣称已固定CPU slice。

CUDA-IPC ring由父learner拥有fused float32 device slots和host cursors，collector只接收schema/slots/cursors并构造endpoint，CUDA events不跨进程pickle。producer支持CPU pinned staging的一次fused H2D，以及同GPU常驻chunk的直接D2D发布。CPU仿真观测/reward/done仍须H2D，动作仍须D2H给CPU环境，但GPU carrier避免为了保存obs/action/logp而D2H并再次H2D。push完成后poll event publication，不把未发布slot留到下一次chunk结束；这同时保证collector复用自有chunk前所有ring copy已完成。consumer按schema还原展平多维字段与bool dtype，自有D2D copy在commit event之前入流，producer仅在event完成后复用slot。owner保持device slots存活直至子进程退出。

预分配collector carrier随已解析transition transport选择：IPC使用同GPU存储，host使用CPU，不暴露独立chunk设备A/B开关。collect返回的chunk是collector自有可复用buffer的借用视图，仅到下一次collect前有效；caller必须完成publication后再复用，不承诺每次返回独立快照。

一个 slot 是固定 T 步、N 环境的 chunk。schema 接收单帧维度；`ObservationSpec` 声明的 policy/value 历史每步仅传实际采样的最新 frame，不传历史前缀，不重新生成噪声。learner 为连续 collector 流持有各环境最近 H−1 帧的自有缓存，以及上一 chunk 最后一步的 done；H=1 不保留历史帧。首个 chunk 必须从环境初始化开始，用实际首帧重复填充；后续按前一步 done（包括跨 chunk 边界）处理新回合并重建完整窗口。所有 chunk 按 FIFO 连续消费，不支持跳过 chunk 或从回合中途接入；collector 重启或恢复训练创建新环境与新历史缓存，不恢复旧流缓存。环境公开输出须遵循 ObservationSpec 的 oldest-first 堆叠和回合首帧重复填充契约；仅模拟器状态重置而回合继续不清历史。value 缺省回退 policy 时只传一份观测，在 learner 复用重建结果。缓存不借用 ring 或完整 batch 的存储；嵌在单帧字段内部、未由 spec 声明的任务自有历史不作推断压缩。

其他字段为 action、原始 action 的 behavior log-prob、reward、done，以及完整独立 endpoint value observation。单帧传输不改变截断补值与普通 chunk 端点的输入。action/log-prob/observation 保持同一时间 t，重建完成与自有复制先于 ring commit；不修改模型输入维度或checkpoint格式。

纯截断（`truncated & ~terminated`）时，collector 使用当前 chunk 的快照 critic 和截断步动作前的完整 critic 输入，将 `γ V(s_t)` 加到训练奖励中。该输入须在环境复用观测前保存，包含实际历史和噪声；不能只用尾帧或重置后的观测。此处采用[动作前价值近似](./array-env-episode-boundaries.md)，不等同于重置前的真实后继价值。终止优先，即使同一步也发生截断仍不补值。所有 done 行都切断 V-trace 递推；回合统计只使用原始奖励。

普通 chunk 尾不是回合边界。未结束行由 learner 的当前 critic 对独立的 endpoint observation 计算 `V(s_T)`，不能用最后一个动作前输入替代。

每次更新消费一个 chunk，固定训练预算 `max_iterations*T*N`，不由 queue 深度改变 batch/预算。learner 先 clone/copy 所有 ring view 到自有存储，再 commit。ring 满时 collector 有界背压；每 chunk 边界拉取一次完整 actor/critic/normalizer 快照。记录权重版本滞后、queue 深度、采样步数与耗时。

## 配置和集成

`motrix_rl_appo` 拥有带默认值的 dataclass 配置、provider 实现和训练实现；`motrix_rl_builtin` 拥有公开 provider 注册以及 ConfigStore `algo_base/motrix.appo` 节点。实现包不依赖 builtin，builtin 直接依赖实现包并统一通过自身的 `motrix_rl.frameworks` entry point 注册，依赖方向与 SuperMimic 一致。网络自包含：Gaussian actor（learnable log std，确保 std 正值）、value MLP、正确的 pooled running mean/variance。Go2 使用与 RSLRL 相同 512/256/128 ELU 网络、初始 std 0.5、1024 环境、24 步、2000 次更新作为起点，保持环境与 reward 配置不变。

默认 builtin 安装闭包包含 APPO，不使用单独的 APPO extra。cartpole/Go2 配方分别使用 `task=cartpole/motrix.appo` 和 `task=go2-walk-flat/motrix.appo`；公开算法的 framework 为 `motrix`、method 为 `appo`，训练 backend 为 Torch。play 和 ONNX 导出使用 deterministic mean。多 collector、多 GPU 不在当前范围。learner 可选编译/图执行的契约见下节。训练 render 能力不做静默忽略：若未实现则显式拒绝。

checkpoint 周期保存与最终保存均登记 manifest。保存 actor/critic/target、optimizer、normalizer、update/env-step counter、随机状态。恢复为 warm resume：learner 状态恢复，collector/environment 重新启动；不宣称轨迹级精确续接。

## ONNX policy 导出

`AppoProvider.create_policy_exporter()` 提供 APPO adapter，复用[统一 ONNX 导出契约](./onnx-export.md)与 run/checkpoint 选择流程。导出从保存的 `AppoCfg.actor` 构造网络，严格加载 `checkpoint["learner"]["actor"]`；观测与动作宽度由所选 actor 类的 `sizes_from_state` 从权重读取：前馈 `Actor` 的观测宽度来自 MLP 首层，`RecurrentActor` 的观测宽度来自 GRU 输入权重，动作宽度都来自 MLP 输出层。缺失参数、normalizer 或配置与权重不匹配均在 artifact 边界报错。完整训练 checkpoint 包含 Python/NumPy RNG pickle，因此只接受可信训练产物，使用与 playback 相同的加载方式并固定 `map_location="cpu"`，不依赖原训练设备。

`Actor` 与 `RecurrentActor` 都实现 `OnnxStepPolicy`，导出器只做恢复并交给共享 pipeline。前馈 actor 声明 `obs -> actions`，导出 `Actor.mean`：包含训练得到的 observation mean/std 与 epsilon，禁用归一化时为 identity；不包含随机采样、critic、target、optimizer 或训练计数。GRU actor 声明 `(obs, hidden) -> (actions, next_hidden)`，导出 `RecurrentActor.mean_step`，并在 metadata 中记录 `hidden_dim`；调用方把 `next_hidden` 送入下一步并在回合结束时清零。所有张量均为 float32，batch 轴动态，特征维度固定。调用方按环境声明的完整 policy observation/history 顺序提供输入，exporter 不重排、不维护 history，也不添加任务动作缩放或裁剪。完整 deploy artifact/task 接入不属于 policy 导出的能力声明。

## Actor 网络构型

Actor 的构型由 `NetworkCfg` 描述，`build_actor` 是唯一把配置映射到类的位置：`gru_hidden_dim=0` 构造前馈 `Actor`，大于 0 构造 `RecurrentActor`。两者共享归一化、输出头和动作标准差的实现与 checkpoint 键名；`RecurrentActor` 只在前端加入单层 GRU，并提供带显式记忆的三种入口：采集用 `sample_step`，回放用 `mean_step`，学习用 `sequence_params`。前馈的无记忆入口在 `RecurrentActor` 上报错。

训练通路不读取构型字段，只询问 actor：`is_recurrent` 决定是否维护记忆，`memory_size` 给出记忆宽度。循环 actor 的契约如下。

- Collector 在策略设备上为每个环境保留一份记忆，跨 rollout chunk 延续，回合结束后对应行清零；每个 chunk 通过既有的 transition ring 携带 chunk 起点的记忆，host 与 CUDA-IPC 传输相同。
- Learner 从 chunk 起点的记忆出发重放整段序列，按截断 BPTT 计算梯度；回合边界切断记忆和梯度。稀疏重置把序列重新打包成一批，密集重置沿时间切分，避免填充随 rollout 长度平方增长。
- 一个 minibatch 是若干环境的完整序列，因此 `num_mini_batches` 不能超过 `num_envs`。
- 循环 actor 的采集始终使用 `eager`。Learner 选择 `compile` 时，GRU、序列重排和 actor 输出头保持原生执行，仅将 Critic 与损失函数编译为一张图。重排后的输出恢复为 `[time, lanes, ...]`，重置数量不改变编译输入的形状。Critic 不支持循环结构。
- `cuda_graph` 要求使用 fused Adam，且环境数能被 minibatch 数整除。Learner 每个 epoch 检查各 minibatch 的内部回合边界数；边界数不超过该批环境数时，以固定容量打包并回放更新图，否则该批使用动态长度的 eager 更新。

新增构型时实现一个新的 `Actor` 子类并在 `build_actor` 中选择，不在类内部按开关分支，也不修改 collector、learner 与传输。

## Learner 与 collector 执行优化

`algorithm.execution` 选择 `eager`、`compile` 或 `cuda_graph`；通用 provider 与 CartPole 默认 eager/unfused，保持 CPU 可用。Go2 flat、Go2 rough、ANYmal-C flat 三个已完成效果验证的任务配方默认 `cuda_graph` + `fused_optimizer=true`，无需额外CLI覆写即可使用实测配置。启动时保留当前设备支持的 execution；CPU/MPS learner 收到 `cuda_graph` 请求时，统一解析为优选的 `compile`，在创建两侧执行器前输出 warning，并在 learner 持久日志记录 requested/resolved 模式与设备。collector 和 learner 使用同一份解析后配置；任务快照保留原始请求。该策略不是现场性能自动调优，也不承诺每个任务上最快；编译或运行错误继续传播，不捕获任意异常再降级。算法目标、adaptive KL 调整频率、每 epoch 随机 minibatch、梯度裁剪、normalizer/target 发布边界与 checkpoint 不因模式改变。

loss 使用解析 Gaussian log-probability、entropy、KL 的 tensor-only 核心，避免 distribution 分派与 Python 数值分支造成 graph break。对于前馈 actor，`compile` 在 CPU/CUDA/MPS 上编译 fullgraph tensor loss 与 collector 张量采样；`cuda_graph` 捕获 learner minibatch 更新，并在 CUDA collector 上捕获已编译的采样；CPU/MPS collector 仍使用编译采样，不捕获环境步进；`eager` 两侧均使用 eager。采样以 `mean + std * randn_like(mean)` 构造 detached action，再计算同一 action 的可导 Gaussian log-prob；分布与目标公式不变，但随机数消耗可与 distribution-based 采样不同。编译采样读取原位更新的参数及 normalizer，权重仍仅在 rollout 边界加载。CUDA collector 在参数完成 flat storage 绑定后惰性捕获，持有固定地址的自有 observation 输入与 action/log-prob 输出；每步先复制输入再 replay，下一次 replay 前必须完成 action 的环境设备复制与 carrier 保存。warmup/capture 后恢复 RNG，只有实际采样推进随机流；后续同流原位权重与 normalizer 更新直接对已捕获图可见，不按 rollout 重新捕获。

fused Adam 合并 optimizer kernel；MPS 支持 native fused Adam，checkpoint 恢复时 fused optimizer 的 step counter 保留在参数设备。metrics 在 device 累加，完整 update 结束后统一回传；adaptive LR 是 device tensor，通过 torch.where 实现同样逐 minibatch 调度。非 fused optimizer 的后端实现仍可能读取 host 标量，不能仅凭调度公式在 device 上就宣称没有 minibatch 同步。

CUDA Graph 捕获固定形状单 minibatch 的 forward/backward、梯度裁剪与 fused Adam，输入来自私有静态 buffer；每次 replay 前更新其内容，保持同一存储地址。graph 路径只支持 CUDA 与均分 minibatch，并要求 fused optimizer。warmup/capture 不能额外训练或污染随机流：备份并恢复参数、optimizer 状态与 RNG，捕获后 in-place 恢复所引用的存储。checkpoint load 会替换 optimizer 张量地址，因此销毁旧捕获，恢复后再建立图，并重新绑定当前模式的 LR/capturable 设置。

编译融合会改变浮点运算次序，特别是严格 `KL > 0` 的 adaptive 调度边界可能因零附近舍入产生不同分支；不引入未要求的新epsilon阈值，也不宣称跨执行模式逐位一致。固定LR模式用于严格数值parity，adaptive模式另外验证非边界分支和真实训练。

实际性能结果与端到端瓶颈见 [APPO性能评测](../research/appo-evaluation.md#4-learner执行优化)。性能验收必须分别记录初次 compile/capture 成本与同步计时的 steady-state 完整 update；用相同 Go2 batch/network/epoch 规格比较，不能只测单个 kernel 或把异步提交耗时当GPU执行耗时。CPU correctness、CUDA eager/compile/graph多步数值parity、随机排列更新与checkpoint跨模式恢复分别覆盖；实际GPU验证不以skip替代。

## 训练终端

父进程 learner 接入共享终端的方案见 [通用训练终端与 APPO 接入设计](./training-console.md)。该设计定义 consumed-transition FPS、原始 episode 窗口、并发阶段计时、独立刷新与 collector 日志隔离，不改变现有 TensorBoard/live-metrics 输出语义。

## 验证和比较

低成本测试覆盖 off-policy 手算、terminal/timeout/endpoint、pooled variance、action/logp 对齐、ring wrap-around 所有权、target snapshot、checkpoint round-trip、Hydra/provider 安装与发现。真实进程/仿真测试归 integration。

先运行现有 Go2 RSLRL 配方建立当前 checkout 的基准，历史 runs 只作参考。阶段性短跑用于成本估算和错误排查；最终对照相同环境步数、seed、环境与 reward 配置，比较 deterministic evaluation 的原始回报、回合长度/失败率和速度跟踪指标，同时报告 wall-clock 与训练曲线。单 seed 结果只报告单 seed，不宣称统计显著性；若 APPO 明显落后，应诊断和调参并如实记录，不能以有限 loss 或冒烟通过声称效果相当。

实施及运行验收结果见 [APPO训练效果与性能评测](../research/appo-evaluation.md)。
