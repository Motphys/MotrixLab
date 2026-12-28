# MotrixSim Warp 后端实施与验收

## 摘要

记录 Warp 后端的实现范围、CPU 对照与真实设备验收。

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
| 任务与回合 | CPU 验证所有内置任务；Warp 对状态和控制任务验证构造、初始化、step 和局部 reset，对缺少设备通道的查询或写入验证编译期拒绝。核对终止、截断及自动 reset 后的新回合首帧，确保截断补值不读取新回合观测。代表性短训按后端支持范围选择任务。 |
| 局部 reset | 在多行接触场景复位部分行，对照目标行与保留行的物理状态和回合计数。分别检查复位后、下一物理步和下一次传感器采样的可观察结果。 |
| 训练与回放 | 用原有配方运行 SKRL、RSLRL 和 FastSAC 的适用组合；核对 learner 更新、记录的仿真设备、默认回放和显式 CPU 覆盖。异步 FastSAC 在 CPU 多 NUMA 和 CUDA 多卡上另验分片归属、实际推进与样本摄入。 |
| CPU 扩展 | 在同一主机用相同任务与配方对照基线和候选提交。分别增加物理核与 NUMA 节点数，比对吞吐、近线性区间及饱和点。 |
| Warp 后端扩展 | 先增加单卡环境数找出饱和区间，再增加 GPU 数。检查每卡持续推进独立分片，分别报告独立仿真、端到端训练吞吐与主机传输开销。 |

多资源对照同时测强扩展（总环境数固定）和弱扩展（每单位资源的环境数固定）。扩展效率取相对最小布局的吞吐倍数除以资源倍数。记录基线和候选 SHA、硬件、SDK 与驱动、资源绑定、环境数、预热、计时窗口和实际命令；CUDA 计时窗口须覆盖设备完成工作所用的时间。

## TODO

- [x] 验收 1.1.0 三分量摩擦、接触响应与阻抗的设备读写和局部复位。
- [x] 验收逐世界重力、持续外力与力矩，以及 CPU 主惯量和主轴读回。
- [x] 复测 1.1.0 任务兼容性和短训吞吐。
- [x] 记录 CPU 基线与候选的 56 项生命周期检查。
- [x] 验证单卡 Warp 后端仿真、局部接触复位、三类 Torch provider 短训与回放。
- [x] 记录逐任务通过和受限项，保留原配方的摩擦与传感器语义。
- [x] 核对 GPU 1.0.0 的碰撞查询、传感器、接触力、执行器增益与逐世界数值状态。
- [x] 核验 CPU 基线插销任务在首次自然截断处的训练失败与对应修复。
- [x] 接入 nightly 的逐世界状态码并验证插销场景的有限步进。
- [ ] 验证高接触场景的长程训练和数值失败后的恢复。
- [ ] 自碰撞人形（`k1-walk-flat`、`k1-walk-rough`、`dex-evt-walk-flat`）在随机动作下第 3–26 步出现非有限状态，CPU 全程有限，依赖上游引擎。根因已定位为 GPU 凸几何窄相接触返回不可能的深度/接触点（K1：腿部圆柱 × 手部凸包；DEX-EVT：凸包 × 凸包），原版 SDK 可复现，对应上游 `Motphys/motrixsim#43`（OPEN）；证据在 `runs/benchmarks/3090-train-ok5zCd/divergence/FINDINGS.md`。
- [x] 接入执行器 kp/阻尼写入，在编译期拒绝当前姿态碰撞查询和接触传感器读取。
- [x] 验证浮动基座位置执行器的增益读写与局部重置，按 GPU SDK 提供的设备通道绑定传感器并核对 CPU 读数。
- [ ] 引擎：reset 位姿的按需碰撞检测、接触点计数、设备端质量和质心读写、TouchSensor、接触法向、净接触力。
- [x] 用 GPU integration 测试覆盖接触查询的能力边界与增益写入。
- [ ] 完成四卡分片、跨 NUMA、强弱扩展及传输开销验收。
- [ ] 补齐受限的查询和参数覆盖后重新验证对应任务。
- [x] 对照官方文档和 1.0.0 wheel 核对 GPU 接口，应用预录物理 Graph 和 reset 路径的同步去除，见下文。
- [ ] 框架侧（需要另立设计）：核心生命周期与任务代码里剩余的逐步同步和立即模式内核启动。

## MotrixSim 1.1.0 适配验收

任务兼容性检查覆盖 61 个内置环境。短训以 `3cfaa020` 为基线。两侧均使用 MotrixSim 1.1.0、Python 3.10、Torch 2.12.0+cu130 和 Warp 1.17。设备为共享 RTX 5060 Ti，驱动 580.178.04。

- `python -m pytest -q motrix_env_core/tests motrix_env_motrixsim/tests motrix_env_motrixsim_warp/tests -rs` 通过 1,571 项，3 项仅适用于 URDF，跳过。Torch 和 Warp 的 CUDA Graph 均覆盖整批及局部摩擦、接触参数写回与读取。另以 1,684 组接触响应对照 CPU 与 Warp 的有效值，结果在相对误差 1e-5 内一致。
- 另在两个后端用 Cartpole 场景组合启动重力随机化、复位摩擦随机化和周期外力，验证乱序局部复位及超时自动复位。球面接触场景中，改变几何体响应只改变普通接触的速度，显式接触对保持原响应。
- 内置环境使用默认训练配置、seed 42、2 个世界，关闭 Torch 编译。整批复位后执行 3 个零动作步，复位第 1 行，再执行 1 步，检查奖励有限且引擎状态正常。CPU 通过 61/61，Warp 通过 24/61。该检查不覆盖长程稳定性。

| Warp 结果或首个阻塞项 | 数量 | 环境 |
| --- | ---: | --- |
| 通过 | 24 | `acrobot`、`bounce_ball`、`cartpole`、`dm-cheetah`、`dm-humanoid-run`、`dm-humanoid-stand`、`dm-humanoid-walk`、`dm-lqr-2-1`、`dm-lqr-6-2`、`dm-reacher`、`dm-runner`、`dm-stander`、`dm-walker`、`franka-lift-cube`、`franka-open-cabinet`、`peg-insert`、`pendulum`、`point_mass`、`rm65-open-cabinet`、`rm65_insert_peg`、`shadow-hand-repose`、`stewart`、`stewart-disturb-xy`、`stewart-static` |
| 当前位姿碰撞 | 16 | `anymalc-navigation-flat`、`dex-evt-walk-flat`、`dex-evt-walk-rough`、`dm-quadruped-escape`、`dm-quadruped-fetch`、`dm-quadruped-run`、`dm-quadruped-walk`、`g1-walk-flat`、`g1-walk-rough`、`go2-navigation-flat`、`k1-walk-flat`、`k1-walk-rough`、`microduck-walk-flat`、`microduck-walk-rough`、`panda-blind-insertion`、`panda-blind-insertion-2mm` |
| 净接触力 | 7 | `dex-evt-wbt-dance`、`g1-29dof-wbt-largebox`、`g1-29dof-wbt-sbto005`、`g1-wbt-backflip`、`g1-wbt-dance`、`k1-wbt-freekick`、`microduck-ball-balance` |
| ActuatorSensor | 6 | `anymalc-walk-flat`、`anymalc-walk-rough`、`go1-walk-flat`、`go1-walk-rough`、`go2-walk-flat`、`go2-walk-rough` |
| TouchSensor | 6 | `dm-finger-spin`、`dm-finger-turn-easy`、`dm-finger-turn-hard`、`dm-hopper-hop`、`dm-hopper-stand`、`dm-manipulator-bring-ball` |
| ContactSensor | 1 | `go1-stairs-terrain-walk` |
| 仅支持 CPU | 1 | `cartpole-depth` |

### 设备读写和短训

在一个自由刚体的两个球形几何体上，执行三分量摩擦、接触响应、阻抗、重力的写入与读取，并写持续载荷。局部操作每 16 行选 1 行。预热 10 次，每组 100 次，组前后同步设备，取 7 组单次耗时中位数，单位为微秒。

| 世界数 | 整批 eager | 整批图重放 | 局部 eager | 局部图重放 |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 497.02 | 27.99 | 608.86 | 32.68 |
| 4,096 | 509.31 | 28.78 | 687.02 | 40.46 |

4,096 世界下分别记录 5 次 eager 和 5 次图重放。两种行选择均只观察到设备内拷贝，无 H2D、D2H 或逐步整卡同步。摩擦与接触响应的快照使用临时设备数组，整批和局部窗口分别出现 30 和 40 对异步分配与释放。局部写入需合并整批快照，耗时随目标几何体数变化。

`mxlab train task=cartpole/skrl.ppo sim=motrixsim-warp num_envs=1024 algo.trainer.timesteps=640 logging.interval=64 seed=42` 交替运行两轮。按 TensorBoard 第 128 到 640 步的墙钟时间计算，基线为 49,069、56,215 环境步/秒，适配后为 56,791、58,942 环境步/秒。原任务未启用新增通道，且共享卡负载有波动。这组数据仅用于检查旧路径回归。

## MotrixSim GPU 1.0.0 接口核对

RTX 3090 默认训练配方的 32 个构造期失败，按首个失败接口统计如下。结论来自直接调用 1.0.0 wheel 的实验，RTX 5060 Ti 与 RTX 3090 结果一致。接通一个接口不等于整个环境已支持，同一任务的其他查询和写入仍需继续检查。

| 首个缺口 | 环境数 | 核实结论 | 归属 |
| --- | ---: | --- | --- |
| 几何体对碰撞 | 12 | `get_contact_query(data).is_colliding(pairs)` 接受 int32 对表，返回逐世界、按 pair 顺序的布尔矩阵。球、盒、圆柱、胶囊、凸包网格、指垫盒对平面、凸包、高度场的 9 种组合与 CPU 逐子步一致，默认容量与 128/384 相同。读取的是上一个物理步的碰撞结果：改写位姿并执行 FK 后仍是旧值，下一物理步才更新。首次 `step` 之前创建的 ContactQuery 恒为 False。引擎在创建查询对象时才刷新碰撞表，复用的查询会一直返回旧表；该调用每次分配输出并同步设备，不能进入 CUDA Graph。 | Warp 在编译期拒绝当前姿态碰撞查询 |
| ContactSensor | 7 | GPU 模型未注册该传感器。CPU 的 `found` 发布匹配接触点的总数，GPU 碰撞查询仅返回布尔值。 | Warp 在编译期拒绝 ContactSensor 查询，等待引擎支持计数与接触法向。 |
| TouchSensor | 6 | GPU 模型不注册 TouchSensor，读取报 `sensor not found`。Finger、Hopper 和 Manipulator 读取按 site 定义的 touch 标量。 | 引擎：按 CPU 相同的接触选择、单位和采样时刻发布设备端标量 |
| 刚体各 link 的净接触力 | 6 | GPU 没有接触力查询，`ContactQuery` 只有 `is_colliding`。Lab 的读取语义是选取 body 的全部 link、排除指定 link，逐 link 输出世界系下相对 link 质心的 `[fx, fy, fz, tx, ty, tz]`，不跨 link 求和，无接触为零；CPU 需开启 `reports.contact_forces`。 | 引擎：提供同语义的设备端数组 |
| 执行器增益 | 1 | `actuator_kp_overrides` 与 `actuator_damping_overrides` 是 `(N, 关节执行器数)` 设备数组，初值为模型默认值。对非连续行写入后，下一物理步只有选中行的运动改变。`SceneData.reset(model)` 保留覆盖值。带 tendon 执行器的场景中，关节增益列与控制索引不同。当前槽位映射见[写入契约](../design/motrixsim-gpu.md#22-写侧与掩码-reset-契约)。 | 已接入：写程序直接写覆盖数组的对应列，reset 恢复选中世界中已启用的覆盖数组默认值，再应用本程序声明的写入。`g1-walk-flat` 仍被摩擦、质量、质心写入挡住 |

2026-12-05 的 36/56 结果来自使用碰撞布尔值的实验版本。当前后端按上述查询契约拒绝缺少引擎支持的任务，完整任务矩阵需在最终候选提交上重测。

## 逐世界数值状态

Warp 后端将 `SceneData.step_result` 复制到环境的设备端结果缓冲区，非零状态触发现有异常复位流程。

以下是 1.0.0 的历史对照。该版本缺少公开的逐世界状态。用下节去掉机械臂的裁剪场景和记录初态做实验，两块卡结果一致：

- GPU 与 CPU 的前三个子步一致（最大速度 1.78、1.89、1.90）。第 4 个子步 GPU 给出 3.14×10⁴ 的速度，CPU 为 1.65；之后每步放大 20–100 倍，第 12 个子步才变为非有限值，CPU 全程状态码为 0。状态失效比非有限值早 8 个子步。
- 该行变为非有限值后，写回有限的 DOF 状态并执行 `forward_kinematic`，或先 `SceneData.reset(model)` 再写入，下一步仍为非有限值；只有新建 `SceneData` 才恢复。四世界批次里，其余三个世界每一步都与参考轨迹一致。
- 2,048 世界、随机动作经环境入口：第 4 步出现 1 行非有限状态和奖励，状态码全程为 0；非有限行在第 275 步累积到 12 行，第 300 步自然截断复位后仍有 7 行非有限，下一步回到 12 行。CPU 对照全程有限，2,048 行全部在第 300 步截断。

对于当前 SDK，需要继续验证长程接触稳定性与复位后的求解器恢复。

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

## GPU 1.0.0 的插销任务配方验收

| 后端 | 结果 | 依据 |
| --- | --- | --- |
| CPU，基线 `upstream/main@4998ebbd` | 第 300 步首次自然截断时失败 | 当时的 FastSAC 要求环境提供重置前观测，插销任务未提供 |
| CPU，补上终态观测捕获后 | 通过 | 两个注册名的默认配方在 RTX 3090 上完成 1,000 次迭代，退出码 0，loss 有限；稳态吞吐 44,723 与 44,792 env-steps/s，UTD 中位数 6.73 与 6.77（iter 312–1000 与 300–1000） |
| Warp | 保持失败 | 引擎发散使奖励非有限；learner 的分布式价值目标投影把非有限目标转成越界的原子下标，触发 device-side assert（`index out of bounds: 0 <= idx < 1646592`，即 8192×201 的支持集） |
| Warp，默认 SKRL PPO | loss 非有限 | RTX 3090 上 2,400 步跑完，从第 100 步起 `Loss / Policy loss`、`Value loss` 与 `Reward Total/ total` 为 NaN |

表中 CPU 测量对应当时使用重置前观测的版本，不能作为[动作前价值近似](../design/array-env-episode-boundaries.md)的验收结果。Warp 侧不清洗奖励、不夹紧投影下标；修复点在引擎，配方保持失败直到上游解决数值状态一节的三项要求。

## 官方文档同步与逐步主机审计

2026-12-05，RTX 5060 Ti、`motrixsim-gpu` 1.0.0、Warp 1.17.0。对照 readthedocs、wheel 的 `.pyi` 和实测逐项核对：接口结论见设计文档 2.4 节，文档出入和新发现的引擎问题写在 `runs/benchmarks/3090-train-ok5zCd/peg-debug/UPSTREAM.md`。脚本与日志在 `runs/benchmarks/3090-train-ok5zCd/warp-ab/docs-sync/`。

以下改动与计时均对应 2026-12-05 的实验版本。当前适配器契约见[设计](../design/motrixsim-gpu.md)。

1. 后端构造末尾调用 `capture_step` 预录物理 Graph。
2. reset 的速度与控制清零改用 `index_fill_` / `zero_`。
3. 局部读取的世界掩码直接写进读程序已有的缓冲。
4. 行选择校验在一个控制步内对同一个未改写的张量只做一次；inference tensor 没有版本计数器，这类张量每次都校验（review 修复，supermimic 在 `inference_mode` 下调 `env.step`）。
5. 实验版本在编译期拒绝要求当前位姿的碰撞读取。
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

- 核心生命周期：该次审计的版本对截断行和结束行各做一次 `torch.nonzero`（每次 3 个内核加一次同步），Manager 另选 sim-reset 行。现行[行选择规则](../design/motrixsim-gpu.md)用同一掩码选择结束行。
- 核心参数缓存用于 CPU 后端。Warp 直接读设备数组。
- 任务代码：四足 Direct 任务的 `_advance_phase` 每步用 `bool(torch.any(...))` 校验配置（等待约 17 µs）；`_reward_base_height` 每步新建 `torch.arange` 并调用 `sample_terrain_height`，适配器为它校验一次；Manager 人形的 `_resample_command` 在物理步之后立刻 `nonzero`，把整个物理时长都算作等待。
- 引擎包装：`is_colliding` 每次整批读取同步整卡一次，主机侧约 50 µs。

立即模式的内核启动里适配器只占 3 次（anymalc 每步 179 次，其余来自任务奖励和核心生命周期），另有 5 次 CUDA Graph 回放和 3 次 `physics_stream()`（各 18 µs）。小模型和四足的瓶颈在任务与核心代码的逐算子主机工作，不在适配器。
