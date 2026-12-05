# MotrixSim Warp 后端实施与验收

以 `e98888a5df951fd3c67da6cbcdfb7fc2008801e8` 为实现起点和 CPU 性能对照。设备语义和训练范围见[设计](../design/motrixsim-gpu.md)。

## 实施顺序

1. **建立 CPU 对照**。从环境 registry 枚举内置 Direct 和 Manager 任务，记录任务名、配置、seed、环境数与输入。先在独立的 CPU 安装中运行构造、初始化、step 和 reset，保存可复现命令与结果。
2. **接通首个 Warp 后端场景**。验证可选依赖能单独安装，使仿真设备选择从环境入口到达 MotrixSim 插件。用无接触任务走通批量读写、物理步和局部 reset，再用接触任务与传感器检查 SDK 能力。
3. **覆盖两类环境**。按任务实际使用的查询、写入和随机化项扩展支持。检查构造期常量、随机采样、动作和观测的设备位置，复用现有 CPU 生命周期验证。先用现有测试或一次性脚本验收；实现与提交拆分确定后，再为长期行为契约补测试。
4. **接通训练与回放**。验证单进程 provider 后再接入异步 FastSAC 分片。将实际仿真设备写入运行记录，验证回放默认选择与显式覆盖。接口确定后同步更新中英文安装、训练和回放指南。
5. **执行任务与性能矩阵**。CPU 与 Warp 后端各用独立安装环境，在同一候选提交运行。对每个任务记录通过、失败或受限及具体原因；缺少硬件的跳过项保留为待验收。

## 验收矩阵

| 项目 | 执行与判定 |
| --- | --- |
| 安装与设备 | 仅装 CPU 依赖时完成 CPU 矩阵。另在 NVIDIA 主机安装可选依赖并运行真实仿真。分别验证显式请求缺依赖、不可用卡号和缺少场景能力时的诊断。 |
| 任务与回合 | CPU 验证所有内置任务；Warp 对状态和控制任务验证构造、初始化、step 和局部 reset，对需要接触查询或物理参数覆盖的任务验证编译期拒绝。核对终止、截断及自动 reset 前的终态观测。代表性短训按后端支持范围选择任务。 |
| 局部 reset | 在多行接触场景复位部分行，对照目标行与保留行的物理状态和回合计数。分别检查复位后、下一物理步和下一次传感器采样的可观察结果。 |
| 训练与回放 | 用原有配方运行 SKRL、RSLRL 和 FastSAC 的适用组合；核对 learner 更新、记录的仿真设备、默认回放和显式 CPU 覆盖。异步 FastSAC 在 CPU 多 NUMA 和 CUDA 多卡上另验分片归属、实际推进与样本摄入。 |
| CPU 扩展 | 在同一主机用相同任务与配方对照基线和候选提交。分别增加物理核与 NUMA 节点数，比对吞吐、近线性区间及饱和点。 |
| Warp 后端扩展 | 先增加单卡环境数找出饱和区间，再增加 GPU 数。检查每卡持续推进独立分片，分别报告独立仿真、端到端训练吞吐与主机传输开销。 |

多资源对照同时测强扩展（总环境数固定）和弱扩展（每单位资源的环境数固定）。扩展效率取相对最小布局的吞吐倍数除以资源倍数。记录基线和候选 SHA、硬件、SDK 与驱动、资源绑定、环境数、预热、计时窗口和实际命令；CUDA 计时窗口须覆盖设备完成工作所用的时间。

## TODO

- [x] 记录 CPU 基线与候选的 56 项生命周期检查。
- [x] 验证单卡 Warp 后端仿真、局部接触复位、三类 Torch provider 短训与回放。
- [x] 记录逐任务通过和受限项，保留原配方的摩擦与传感器语义。
- [x] 核对 GPU 1.0.0 的碰撞查询、传感器、接触力、执行器增益与逐世界数值状态。
- [x] 修复插销任务自然截断缺少终态观测（CPU 基线上的独立缺陷，由单独的 fix PR 修复）。
- [ ] 插销场景 GPU 求解发散、逐世界状态码与发散行恢复，依赖上游引擎。
- [ ] 自碰撞人形（`k1-walk-flat`、`k1-walk-rough`、`dex-evt-walk-flat`）在随机动作下第 3–26 步出现非有限状态，CPU 全程有限，依赖上游引擎。根因已定位为 GPU 凸几何窄相接触返回不可能的深度/接触点（K1：腿部圆柱 × 手部凸包；DEX-EVT：凸包 × 凸包），原版 SDK 可复现，对应上游 `Motphys/motrixsim#43`（OPEN）；证据在 `runs/benchmarks/3090-train-ok5zCd/divergence/FINDINGS.md`。
- [x] 接入几何体对碰撞、仅含 `found` 的 ContactSensor 和执行器 kp/阻尼写入；需要 reset 位姿碰撞的查询用 `pose_fresh=True` 声明，Warp 在 `compile_reads` 期拒绝。
- [ ] 引擎：reset 位姿的按需碰撞检测、碰撞读取去同步、质量/质心/摩擦写入、TouchSensor、接触法向、净接触力。
- [ ] 为碰撞读取、增益写入和 `pose_fresh` 查询补 GPU integration 测试（提交方案确定后）。
- [ ] 完成四卡分片、跨 NUMA、强弱扩展及传输开销验收。
- [ ] 补齐受限的查询和参数覆盖后重新验证对应任务。
- [x] 对照官方文档和 1.0.0 wheel 核对 GPU 接口，应用预录物理 Graph 和 reset 路径的同步去除，见下文。
- [ ] 框架侧（需要另立设计）：核心生命周期与任务代码里剩余的逐步同步和立即模式内核启动。

## MotrixSim GPU 1.0.0 接口核对

RTX 3090 默认训练配方的 32 个构造期失败，按首个失败接口统计如下。结论来自直接调用 1.0.0 wheel 的实验，RTX 5060 Ti 与 RTX 3090 结果一致。接通一个接口不等于整个环境已支持，同一任务的其他查询和写入仍需继续检查。

| 首个缺口 | 环境数 | 核实结论 | 归属 |
| --- | ---: | --- | --- |
| 几何体对碰撞 | 12 | `get_contact_query(data).is_colliding(pairs)` 接受 int32 对表，返回逐世界、按 pair 顺序的布尔矩阵。球、盒、圆柱、胶囊、凸包网格、指垫盒对平面、凸包、高度场的 9 种组合与 CPU 逐子步一致，默认容量与 128/384 相同。读取的是上一个物理步的碰撞结果：改写位姿并执行 FK 后仍是旧值，下一物理步才更新。首次 `step` 之前创建的 ContactQuery 恒为 False。引擎在创建查询对象时才刷新碰撞表，复用的查询会一直返回旧表；该调用每次分配输出并同步设备，不能进入 CUDA Graph。 | 已接入：读程序每次整批读取新建查询并调用一次 `is_colliding`。剩余差异在引擎：读数来自上一个物理步，reset 写入的位姿不刷新它，每次调用同步设备一次 |
| ContactSensor | 7 | GPU 模型不注册 ContactSensor，读取报 `sensor not found`。六个平地/粗糙地形四足任务只读单 geom 对的 `found` 并以 `> 0` 判断；CPU 的 `found` 是接触点计数而非布尔。Go1 楼梯任务按三个分量读取 `normal`。 由 `ContactSensorCfg` 声明、只请求 `found` 的单 geom 对传感器已改由碰撞表读取，发布 0/1。 | `found`：已接入，anymalc 与 go1 的四个平地/粗糙环境可用，go2 的两个仍被参数写入挡住；`normal` 和 XML 内联声明的传感器在引擎 |
| TouchSensor | 6 | GPU 模型不注册 TouchSensor，读取报 `sensor not found`。Finger、Hopper 和 Manipulator 读取按 site 定义的 touch 标量。 | 引擎：按 CPU 相同的接触选择、单位和采样时刻发布设备端标量 |
| 刚体各 link 的净接触力 | 6 | GPU 没有接触力查询，`ContactQuery` 只有 `is_colliding`。Lab 的读取语义是选取 body 的全部 link、排除指定 link，逐 link 输出世界系下相对 link 质心的 `[fx, fy, fz, tx, ty, tz]`，不跨 link 求和，无接触为零；CPU 需开启 `reports.contact_forces`。 | 引擎：提供同语义的设备端数组 |
| 执行器增益 | 1 | `actuator_kp_overrides` 与 `actuator_damping_overrides` 是 `(N, 关节执行器数)` 设备数组，初值为模型默认值。对非连续行写入后，下一物理步只有选中行的运动改变。`SceneData.reset(model)` 保留覆盖值。列是关节执行器槽位（模型顺序中 `target_type == "joint"` 的序号），不是 `Actuator.index`：带 tendon 执行器的模型上前者才与列一致。 | 已接入：写程序直接写覆盖数组的对应列，与 CPU 写程序一样 reset 只恢复本程序声明的覆盖。`g1-walk-flat` 仍被摩擦、质量、质心写入挡住 |

接入这三项之后（2026-12-05，RTX 5060 Ti），56 个注册环境中 36 个可在 Warp 上构造、步进和局部 reset。其余 20 个的原因：净接触力 6 个，TouchSensor 6 个（含 `dm-finger` 三个，它们同时声明了 `pose_fresh=True` 的碰撞读），接触法向 1 个，reset 位姿碰撞 4 个（`dm-quadruped`），质量、质心、摩擦写入 3 个。

## 逐世界数值状态

GPU `SceneModel.step` 不返回状态，adapter 只能把通用逐环境结果缓冲区置零，因此无法按 CPU `step_n(result)` 的契约终止并复位数值失败的世界。用下节去掉机械臂的裁剪场景和记录初态做实验，两块卡结果一致：

- GPU 与 CPU 的前三个子步一致（最大速度 1.78、1.89、1.90）。第 4 个子步 GPU 给出 3.14×10⁴ 的速度，CPU 为 1.65；之后每步放大 20–100 倍，第 12 个子步才变为非有限值，CPU 全程状态码为 0。状态失效比非有限值早 8 个子步。
- 该行变为非有限值后，写回有限的 DOF 状态并执行 `forward_kinematic`，或先 `SceneData.reset(model)` 再写入，下一步仍为非有限值；只有新建 `SceneData` 才恢复。四世界批次里，其余三个世界每一步都与参考轨迹一致。
- 2,048 世界、随机动作经环境入口：第 4 步出现 1 行非有限状态和奖励，状态码全程为 0；非有限行在第 275 步累积到 12 行，第 300 步自然截断复位后仍有 7 行非有限，下一步回到 12 行。CPU 对照全程有限，2,048 行全部在第 300 步截断。

上游需要提供三项：修正下节的接触求解发散；`step` 把逐世界状态码写入调用方可直接读取的设备端 `int32 (N,)` 缓冲，语义与 CPU 一致，并在产生非法状态的那一步发布；世界报告失败后，按世界掩码清理求解器状态，使只写回 DOF 状态的复位能够恢复该行。

## 插销场景的 GPU 求解发散

`peg-insert` 与 `rm65_insert_peg` 共用 `peg_insert_scene_rm65.xml`。插销的初始采样位置可以与左手指垫盒和左支撑连杆的凸包重叠，重叠的插销随后落到桌面上。CPU 以不超过 5.3 的速度把插销推开，GPU 在三个接触同时存在时给出虚假冲量。对原始场景逐项裁剪、运行到发散或第 15 子步，两块卡判定相同：

| 变体 | CPU 最大速度 | GPU |
| --- | ---: | --- |
| 原始场景，记录的控制 | 3.76 | 第 8 子步 9.46×10⁴ |
| 原始场景，控制置零 | 5.29 | 第 4 子步 1.12×10⁵ |
| 关闭两个指垫盒，或只关左指垫 | 2.24 | 有限 |
| 关闭凸包碰撞，或只关左支撑凸包 | 3.42 | 有限 |
| 指垫 condim 3 / margin 0 | 2.96 / 2.72 | 第 4 子步发散 |
| 删除夹爪 equality | 3.23 | 第 4 子步发散 |
| 指垫 solref 0.02 | 2.49 | 有限 |
| 去掉机械臂，夹爪固定于世界 | 1.91 | 第 4 子步 3.14×10⁴ |
| 上一行再把凸包换成其 AABB 盒 | 1.93 | 有限 |
| 仅左手指两连杆、插销、桌面 | 3.27 | 第 3 子步 297.9，之后 22–25 |
| 上一行再去掉桌面、地面、插座 | 2.57 | 有限 |

触发条件是指垫盒、同一连杆的凸包网格和桌面三个接触同时存在；去掉任一接触、放宽指垫 solref，或把凸包换成盒都不再触发。condim 6、margin、equality 约束和机械臂都不是必要条件。

## 插销任务的 FastSAC 配方

| 后端 | 结果 | 依据 |
| --- | --- | --- |
| CPU，基线 `upstream/main@4998ebbd` | 第 300 步首次自然截断时失败 | `final_obs` 为 `None`，learner 抛出 `FastSAC truncation bootstrap requires pre-reset final observations` |
| CPU，补上终态观测捕获后 | 通过 | 两个注册名的默认配方在 RTX 3090 上完成 1,000 次迭代，退出码 0，loss 有限；稳态吞吐 44,723 与 44,792 env-steps/s，UTD 中位数 6.73 与 6.77（iter 312–1000 与 300–1000） |
| Warp | 保持失败 | 引擎发散使奖励非有限；learner 的分布式价值目标投影把非有限目标转成越界的原子下标，触发 device-side assert（`index out of bounds: 0 <= idx < 1646592`，即 8192×201 的支持集） |
| Warp，默认 SKRL PPO | loss 非有限 | RTX 3090 上 2,400 步跑完，从第 100 步起 `Loss / Policy loss`、`Value loss` 与 `Reward Total/ total` 为 NaN |

CPU 修复让插销环境像 QuadrupedWalkTask 一样复用观测构造函数：正常观测发布整批，`_capture_final_obs` 按原始 `env_ids` 返回独立的 reset 前快照，见 [ArrayEnv 终态观测结果契约](../design/array-env-final-observation.md)。Warp 侧不清洗奖励、不夹紧投影下标；修复点在引擎，配方保持失败直到上游解决数值状态一节的三项要求。

## 官方文档同步与逐步主机审计

2026-12-05，RTX 5060 Ti、`motrixsim-gpu` 1.0.0、Warp 1.17.0。对照 readthedocs、wheel 的 `.pyi` 和实测逐项核对：接口结论见设计文档 2.4 节，文档出入和新发现的引擎问题写在 `runs/benchmarks/3090-train-ok5zCd/peg-debug/UPSTREAM.md`。脚本与日志在 `runs/benchmarks/3090-train-ok5zCd/warp-ab/docs-sync/`。

适配器与配套声明改动（含 review 补丁）：

1. 后端构造末尾调用 `capture_step` 预录物理 Graph。
2. reset 的速度与控制清零改用 `index_fill_` / `zero_`。
3. 局部读取的世界掩码直接写进读程序已有的缓冲。
4. 行选择校验在一个控制步内对同一个未改写的张量只做一次；inference tensor 没有版本计数器，这类张量每次都校验（review 修复，supermimic 在 `inference_mode` 下调 `env.step`）。
5. reset 位姿碰撞改为查询声明 `pose_fresh=True`，由 Warp 读编译器在 `compile_reads` 期拒绝（review 后从任务类守卫收敛）。
6. 增益写入的列按关节执行器槽位计算，不用 `Actuator.index`（review 中用带 tendon 执行器的模型发现并修复越界）。

`env.step` 前后对比。改前的包是 HEAD 加原有未提交改动的影子副本，与改后的包交替各跑两遍，取中位数。quiet 为零动作 100 步，random 为随机动作 200 步，churn 为随机动作预热 1000 步后 100 步，末尾同步一次。

| 任务（世界数） | quiet，ms | random，ms | churn，ms | random 里 reset 的步数 |
| --- | ---: | ---: | ---: | ---: |
| cartpole（2048） | 1.169 → 1.161（−0.6%） | 1.053 → 0.958（−9.0%） | 1.072 → 0.971（−9.5%） | 200 / 200 |
| anymalc-walk-flat（1024） | 2.157 → 2.166（+0.4%） | 2.216 → 2.221（+0.2%） | 2.182 → 2.187（+0.2%） | 6 / 200 |
| k1-walk-flat（2048） | 12.10 → 12.09（−0.1%） | 41.20 → 40.83（−0.9%） | 35.30 → 34.84（−1.3%） | 0 / 200 |
| go1-walk-flat（1024）、g1-walk-rough（2048）、franka-lift-cube（2048）、microduck-walk-flat（1024）、dex-evt-walk-flat（1024） | −1.1% 到 −0.2% | −0.7% 到 +3.2% | −0.9% 到 +0.1% | 0 到 1 / 200 |

收益集中在 reset 步：cartpole 每步都 reset，快约 0.1 ms；不 reset 的步在 ±1% 的起伏内。此前一轮同样的对比里 cartpole 的 random、churn 分别为 −10.8% 和 −11.3%，anymalc 的 random 为 −1.9%。microduck 的 random 在最终一轮里有一次 12.76 ms 的离群值，随后三轮交替复测为 9.11–9.15 ms 对 8.99–9.05 ms。k1 与 dex-evt 的 random 状态包含非有限行，计时反映的是发散后的状态。

预录的效果（1024 世界，`p3b_capture_lab.py`）：

| | cartpole | go1-walk-flat | k1-walk-flat | franka-lift-cube | peg-insert |
| --- | ---: | ---: | ---: | ---: | ---: |
| 进程内已加载过模块时的第一步，惰性 → 预录 | 3.5 → 0.8 ms | 6.2 → 2.3 ms | 10.7 → 6.7 ms | 5.6 → 1.4 ms | 20.0 → 15.5 ms |
| 新进程里的第一步，惰性 → 预录 | 102 → 32 ms | 273 → 132 ms | 980 → 808 ms | 155 → 69 ms | 212 → 111 ms |

预录与惰性录制的 50 步轨迹在 cartpole、go1、franka 上逐位相同；k1 与 peg-insert 自身两次运行就不逐位相同（`p3b_warm_final.log`）。新进程里剩下的第一步开销来自 Torch 各内核的首次加载（`masked_fill_` 64 ms、`linalg_vector_norm` 21 ms 等），不在适配器里（`p3e_cold_profile.py`）。

逐步主机审计（`torch.profiler` 加调用点归因，`audit_step.py`；每步的阻塞调用指 `cudaStreamSynchronize`、`cudaDeviceSynchronize` 与同步拷贝）：

| 任务（世界数） | 步的类型 | 阻塞调用，改前 → 改后 | 其中适配器 | 主机等待 µs/步，改前 → 改后 | `cudaMemcpyAsync` | torch 新分配 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cartpole（2048） | 每步 reset | 8 → 5 | 4 → 1 | 72 → 26 | 13 → 9 | 35 → 32 |
| anymalc-walk-flat（1024） | 不 reset | 4 → 4 | 1 → 1 | 33 → 53 | 18 → 18 | 136 → 136 |
| anymalc-walk-flat（1024） | reset 步 | 22 → 18 | 6 → 2 | 242 → 62 | 44 → 39 | — |
| k1-walk-flat（2048） | 随机动作，含 sim-reset | 15 → 12 | 4 → 1 | 32703 → 37615 | 29 → 25 | 170 → 167 |
| k1-walk-flat（2048） | 站零动作 | 6 → 6 | 0 → 0 | 6697 → 6685 | 13 → 13 | 89 → 89 |

去掉的四类都在适配器里：reset 的两次标量清零（各一次主机上传加同步）、写程序与读程序对同一个 `env_ids` 的第二次校验、以及地形采样对同一张量的重复校验。剩下的阻塞点及其归属：

- 核心生命周期：`ArrayEnv.step` 对截断行和结束行各做一次 `torch.nonzero`（每次 3 个内核加一次同步），Manager 还有 sim-reset 行的一次。
- 核心参数缓存：`EffectiveParameterCache.invalidate` 对 `env_ids` 做两次 `torch.any`，每个 reset 步两次同步。
- 任务代码：四足 Direct 任务的 `_advance_phase` 每步用 `bool(torch.any(...))` 校验配置（等待约 17 µs）；`_reward_base_height` 每步新建 `torch.arange` 并调用 `sample_terrain_height`，适配器为它校验一次；Manager 人形的 `_resample_command` 在物理步之后立刻 `nonzero`，把整个物理时长都算作等待。
- 引擎包装：`is_colliding` 每次整批读取同步整卡一次，主机侧约 50 µs。

立即模式的内核启动里适配器只占 3 次（anymalc 每步 179 次，其余来自任务奖励和核心生命周期），另有 5 次 CUDA Graph 回放和 3 次 `physics_stream()`（各 18 µs）。小模型和四足的瓶颈在任务与核心代码的逐算子主机工作，不在适配器。
