# MotrixSim Warp 后端架构设计

## 摘要

MotrixSim Warp 后端通过 `motrixsim-gpu` 在 NVIDIA CUDA 设备上执行物理仿真。环境前端的张量设备始终跟随 `sim.device`，并通过 `EnvCfg.backend` 和 `create_sim_backend(name, device)` 选择后端。CPU 路径使用主机暂存缓冲，Warp 路径使用设备常驻视图和掩码执行。单进程与异步训练均按 `sim_device` 放置仿真数据。验收范围见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

---

## 1. 单一设备模型与后端解析契约

### 1.1 单一设备不变量（Single-Device Invariant）

- `SimCfg.device: str = "cpu"` 是单个环境实例唯一的设备配置源，并在 `SimCfg.validate()` 中完成合法设备语法与设备类型（`"cpu"` / `"cuda"`）校验。
- `ArrayEnv`（含 `DirectEnv` 与 `ManagerEnv`）通过 `self.device` 暴露配置的 `torch.device`。环境生命周期张量、Manager 上下文与持久状态、动作输入、观测输出以及物理后端数据均驻留在同一 `self.device` 上，不拆分独立的“物理设备 vs 前端张量设备”双轴。
- `registry.make(..., sim=..., sim_device=...)` 与 `EnvBuildSpec.make(..., sim_device=...)` 作为运行期入口覆写 `env_cfg.sim.device`，显式参数优先于环境静态默认配置（内置任务默认 `"cpu"`）。[环境注册入口](../../motrix_env_core/src/motrix_env_core/registry.py)

### 1.2 统一后端配置与工厂派发

- `EnvCfg` 基类统一定义 `backend: str | None = None`（`DirectEnvCfg` 与 `ManagerBasedEnvCfg` 共享同一字段，子类不重复声明）。`DirectEnv` 与 `ManagerEnv` 均按 `sim_arg or cfg.backend or default_sim_backend_name()` 解析后端名称。
- `motrix_env_core.sim.registry` 提供单点后端类解析入口：

```python
def create_sim_backend(
    name: str | None = None,
    device: torch.device | str = "cpu",
) -> type[SimBackend]: ...
```

- 后端发行包通过 `motrix_env.sim_backends` entry point 调用 `register_sim_backend` 注册零参数惰性工厂。注册时省略 `device` 使用 CPU，同一注册名可以按设备类型绑定不同工厂。
  - `motrix-env-motrixsim` 默认注册 `MotrixSimBackend`，并将 `device="cuda"` 的请求交给 `MotrixSimWarpBackend`。工厂解析时校验目标卡可用性和可选依赖 `motrixsim.gpu`。
  - 仅安装 CPU 依赖时可正常导入插件并运行全部 CPU 任务；显式请求不支持的设备类型、缺少 `motrix-env-motrixsim[gpu]` 或卡号越界时在工厂解析期立即给出明确异常。[插件依赖声明](../../motrix_env_motrixsim/pyproject.toml)
- 所有 `SimBackend` 子类遵循统一构造签名 `(scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None)`。

---

## 2. CPU 与 Warp 后端执行模型

任务与前端层保持统一的声明式接口（`SimDataQuery`、`ModelQuery`、`SimWrite`、`ManagerResetCfg` 及 `DirectEnv` 生命周期钩子），底层物理后端按设备内存形态采用各自的原生执行模型：

| 维度 | CPU 后端（`MotrixSimBackend`） | Warp 后端（`MotrixSimWarpBackend`） |
| :--- | :--- | :--- |
| **底层数据形态** | C++ AoS 世界实例内存，跨语言边界访问需聚合拷贝 | Warp / CUDA SoA 批量设备数组（`gpu.SceneData`），天然与 Torch 共享显存 |
| **物理读取模型** | `mtx.query.QueryProgram` 将多字段打包拷贝至单一连续 Host NumPy Arena，暴露只读视图 | DOF、控制量、运动学和支持的传感器读数发布到设备上的持久快照。局部执行只刷新选中行 |
| **物理写入模型** | `mtx.write.WriteProgram` 持有 Host 暂存缓冲，单次 C++ 调用批量散射并归一化/刷新 FK | 普通写入使用暂存缓冲并保持行隔离。球关节四元数在设备端归一化 |
| **局部 Reset 粒度** | 主机提取 `env_ids = nonzero(done)`（`(K,)`），仅复位 `K` 个世界以节省标量开销 | Warp 后端按选中行写回这些世界的 DOF 和控制，再刷新整批运动学 |
| **流与计时边界** | `nullcontext`，CPU 单调时钟直接反映真实耗时 | 物理流由 Torch 创建再交给 Warp 使用；Warp 创建的流是 blocking stream，Torch 2.12 / CUDA 13 无法在其上捕获 CUDA Graph。`physics_stream()` 在后端操作边界与调用方 Torch 流交换事件；后端构造末尾调用 `capture_step` 预录物理 Graph，第一步不再承担录制开销。基准测试在控制步结束时同步设备，步内各阶段使用主机计时 |

### 2.1 读侧视图生命周期契约

- 读程序拥有已发布的快照。动作写入、仿真推进和复位后，已有视图保留上次发布的值，直至下一次整批或局部读取。
- 连续 DOF 位置、速度和控制量直接引用设备存储。MotrixSim GPU 1.0.0 仅支持整批 FK，一行重置即可刷新整个批次的 link、geom、site 和运动学传感器。读程序为这些查询保留已发布的张量，`execute()` 发布整批，`execute(env_ids)` 仅发布所选行，世界掩码写在读程序持有的持久缓冲里。因而同一控制步中，其他行是否重置不会改变本行交给策略的运动学读数。
- 几何体对碰撞与仅含 `found` 的 ContactSensor 由引擎碰撞表提供。一个读程序声明的所有 geom 对合并成一张 int32 对表，共用一份持久的 `(N, P)` 快照；`execute()` 调用一次 `get_contact_query(data).is_colliding(pairs)` 写入快照，`execute(env_ids)` 不调用引擎。读数是上一个物理步留下的结果，位姿写入和 FK 不会刷新；刷新时机与同步代价见 2.4。
- 碰撞读的新鲜度由查询声明：`GeomPairCollidingQuery(..., pose_fresh=True)` 要求反映刚写入的位姿，Warp 在 `compile_reads` 期拒绝，CPU 由 reset 写程序满足；默认 `False` 表示上一个物理步。`dm-finger-*` 与 `dm-quadruped-*` 的 reset 重采样查询使用 `pose_fresh=True`，见 2.5。
- 仅含 `found` 的 ContactSensor 在 Warp 上发布 0/1，CPU 的 `found` 是匹配的接触点数；消费者按 `> 0` 当布尔。其他字段、多对声明和原始 XML 里的 ContactSensor 在编译期拒绝。

### 2.2 写侧与掩码 Reset 契约

- 声明层继续使用 `SimWrite` 与 `ResetTerm` 描述写入目标。
- Manager 将复位项的紧凑输出写入对应环境行，调用 `execute(env_ids)` 提交。Warp 后端在内部按需构造世界掩码。
- 后端持有模型、批量数据和物理流，读写编译器解析任务声明并绑定执行程序。按行重置由 Warp 写程序完成：写回所选世界的 DOF 位置、速度和控制值，再刷新整批运动学。与 CPU 写程序一致，reset 只恢复本程序声明的参数覆盖，未声明的覆盖在被再次写入之前保持。
- reset 写程序按行写回 DOF 位置、清零速度和控制量；标量清零使用 `index_fill_` / `zero_`，因为 `tensor[ids] = 0.0` 会把标量经主机上传并同步设备。
- 后端在主机上校验行选择（越界与重复），每次校验是一次设备到主机的拷贝加一次同步。同一次 reset 把同一个 `env_ids` 张量依次交给地形采样、写程序和读程序；张量对象未变且版本计数未变时沿用已通过的校验。`torch.inference_mode()` 创建的 inference tensor 没有版本计数器（读 `_version` 会抛 `RuntimeError`），这类张量每次都校验、不复用；supermimic 的 collector/trainer 就在 inference 模式下调用 `env.step`。
- 执行器 kp 与阻尼覆盖直接写入 `SceneData.actuator_kp_overrides` 和 `actuator_damping_overrides` 的对应列，下一次物理步生效。列是**关节执行器槽位**——模型顺序中 `target_type == "joint"` 的序号，tendon/adhesion/floating-base 没有列——不是 `Actuator.index`（后者按全部执行器计数，前面有 tendon 执行器时会错列）。引擎内核每步读取这两个设备数组，写入不调用引擎接口；逐对象 setter 经主机内存往返并同步设备，不在热路径使用。
- 模型静态元数据（`SimModel`、`BodyModel`、`KinematicTree`、`HeightFieldGrid`）在 `SimModelCompiler` 编译期直接按目标 `device` 构造张量。

### Warp 后端的适配边界

| 功能 | 绑定或执行时的处理 |
| --- | --- |
| 局部重置、逐世界步进状态 | `step` 不返回逐世界状态，也没有按世界清理求解器状态的入口；数值发散的世界写回状态后仍不可用，Lab 把逐环境结果缓冲置零。内部有 `contact_count`、`overflow` 和 `solver_iter_count` 设备数组，读一次要同步设备，而容量溢出时 CUDA 上下文已坏。带网格自碰撞的人形（`k1-walk-flat`、`k1-walk-rough`、`dex-evt-walk-flat`）在随机动作下会发散，根因是引擎凸几何窄相接触返回不可能的深度与接触点（K1：腿部圆柱 × 手部凸包；DEX-EVT：凸包 × 凸包），对应上游 `Motphys/motrixsim#43`（OPEN），证据见 `runs/benchmarks/3090-train-ok5zCd/divergence/FINDINGS.md`。 |
| 接触与传感器读数 | 几何体对碰撞，以及只请求 `found` 的单 geom 对 ContactSensor，由碰撞表读取。link 接触力、带其他字段的 ContactSensor，以及 touch、执行器和射线相机传感器查询在 Warp 编译期抛出 `NotImplementedError`。其他原生传感器按任务声明绑定。 |
| 参数写入 | 执行器 kp 与阻尼覆盖写入引擎的设备数组。逐环境修改质量、质心、几何体摩擦或尺寸的声明在 Warp 编译期抛出 `NotImplementedError`：引擎的公开 setter 只在主机上更新这些覆盖的派生量，摩擦 setter 只接受标量。需要这些随机化操作的任务使用 CPU 后端。 |

几何体对碰撞与增益覆盖之外的能力缺口在引擎。逐项核实结论见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

### 2.3 每世界接触预算

任务通过 `SimCfg.max_contacts` 与 `SimCfg.max_contact_constraints` 配置 Warp 后端的接触缓冲容量。三维摩擦接触每个接触点会展开为 3–4 条单边约束行，因此内置任务按接触复杂度分类预留余量：四足、G1 WBT、平衡球和轻量抓取/插销任务采用 `128 / 384`，台阶四足、常规平地人形行走、柜体抽屉和灵巧手操作任务采用 `256 / 768`，G1 平地/起伏地形行走与常规起伏地形人形任务采用 `512 / 1536`，高密度网格自碰撞人形（Dex-EVT / K1 平地与 WBT）采用 `1024 / 4096`、起伏地形采用 `1536 / 6144`。未指定的配置使用 SDK 默认值。MotrixSim GPU 1.0.0 通过 `SceneModel.from_cmodel` 提供这两项公开设置，凸包候选对容量由 SDK 管理。

定标时用默认环境批量分别检查随机探索、典型跌倒和稳定策略轨迹中的逐世界引擎错误，以及峰值显存。接触预算应为瞬时接触峰值留余量，避免溢出触发异常复位并改变训练样本分布。训练吞吐按稳定训练窗口内实际采集的环境步数除以窗口墙钟时间统计。

MotrixSim GPU 1.0.0 上容量溢出不只是丢接触。被检测到的溢出（把 `k1-walk-flat` 的预算缩小后随机动作）会打印错误、把接触封在容量上，物理结果随之改变；另一些场景（30 个相互重叠的球体、默认容量）在 `step` 内部直接非法访存，之后的 CUDA 调用都返回 `AcceleratorError: CUDA error: an illegal memory access was encountered`，进程的 CUDA 上下文不再可用。`motrixsim-gpu` 1.0.0 的 wheel 是严格 AOT 发行，`_aot/release_provenance.json` 的 `arch_list` 只有 80、86、89、120，即只带 `sm_80`、`sm_86`、`sm_89`、`sm_120` 的内核。Lab 只记录这两项事实，不做架构校验。

内置任务的显式预算在站稳和随机动作下都没有触顶：1024 世界、各 300 步，单世界峰值接触点为 anymalc、go1 4 个（`max_contacts` 的 3%），franka 21 个（16%），microduck 5 个（2%），`g1-walk-rough` 46 个（9%），`k1-walk-flat` 站稳 12 个（1%）；`k1-walk-flat` 随机动作下因数值发散达到 746 个（72%）。预算本身有代价：引擎自动估算的容量比当前预算快约 10%（四足）、12%–16%（`g1-walk-rough`）、21%（franka）和 34%（`k1-walk-flat` 站稳），但容量不同时求解路径和数值都会变，且自动估算在 `k1-walk-flat` 随机动作下第 53 步就溢出，所以预算保持不变。

### 2.4 与官方文档和 1.0.0 wheel 的接口核对

下表是逐项实测的结论（RTX 5060 Ti，`motrixsim-gpu` 1.0.0，Warp 1.17.0），脚本与日志在 `runs/benchmarks/3090-train-ok5zCd/warp-ab/docs-sync/`。

| 接口 | 1.0.0 实测 | Lab 的处理 |
| --- | --- | --- |
| `SceneModel.from_cmodel` 与 `Options` | `dt`、迭代次数、容差、重力随 CPU 模型带入 GPU 模型，11 个任务逐一相同；改迭代次数会改变耗时和数值。选项在录制 Graph 时固化：录制后再改不生效，`invalidate_bindings(data)` 之后才生效。GPU `model.options` 的写入会落到它所来自的 CPU 模型上。 | `SimCfg` 已生效，无需接线。预录 Graph 把固化时刻从第一步提前到构造；Lab 不在构造后改选项 |
| `capture_step` | 自身 3.4 ms（256 世界），不推进状态；之后 50 步与惰性录制逐位相同。进程内模块已加载时第一步 0.8–6.7 ms（惰性 3.5–11.0 ms）。新进程里第一步仍有 Torch 内核首次加载的开销（32–808 ms），与引擎无关 | 已接入：构造末尾预录 |
| `step_no_capture` | 慢 22 倍，结果与录制路径逐位相同；之后 `step()` 继续复用已录制的 Graph | 调试用，不在运行路径 |
| `invalidate_bindings` | 0.37 ms；下一步重新录制（3.2 ms），结果逐位相同 | 只在改选项后需要，Lab 未调用 |
| 碰撞表刷新 | 位姿写入后 `forward_kinematic`、`compute_high_level_data`、`SceneData.reset(model)` 都不刷新，只有物理步刷新；引擎在创建 `ContactQuery` 时刷新，复用的查询返回旧表；每次调用分配输出并同步设备一次（1024 世界约 50–65 µs），不能进入 CUDA Graph | 每次整批读取新建查询；`pose_fresh=True` 的查询在 `compile_reads` 期拒绝 |
| `SceneData.reset(model)`、`apply_keyframe`、`keyframes` | 整批主机上传（3 次 memset、6 次 H2D），`reset` 额外恢复质量、质心、摩擦覆盖并保留 kp/kd；`apply_keyframe` 在关键帧没有 `qvel` 时不清速度。Lab 的 9 个场景都没有关键帧 | 不适用于按行 reset，未接 |
| 随机化 setter | 传设备数组仍走主机：质量、质心每次 1.8–1.9 ms，7 次拷贝、2 次整卡同步；kp、阻尼 0.17 ms；摩擦 0.10–0.13 ms。只接受 `(N,)`（质心 `(N, 3)`、摩擦标量或 `(N,)`），拒绝 Torch 张量 | kp、阻尼写设备数组；质量、质心、摩擦写入继续拒绝 |
| `get_sensor_values` | 每次调用新分配并逐传感器各启动一个内核，6 个传感器 155 µs；Lab 的持久视图加图内 `cat` 为 5 µs，数值逐位相同 | 不接，现有做法更快 |
| 逐世界状态 | 公开接口没有；内部 `contact_count` / `overflow` / `solver_iter_count` 读一次 6.5–14 µs 并同步 | `engine_error_codes` 继续置零 |
| 求解器选项 | 默认 `auto` + `LEGACY` 已是最快：`dense` 慢 8–48%，大容量下要 70 GB 无法分配；`ISLAND` 流水线四足慢 1.6–1.75 倍，`k1-walk-flat` 与 `g1-walk-rough` 初始化失败。`set_solver_type` 的 `PGS` 与 `Jacobian` 耗时和数值都在运行间起伏之内 | 保持默认，只报告 |
| `gpu.ik` | `DlsSolver.solve` 在 franka 场景上报形状错误 `(4,9)` 对 `(4,16)`；文档标为 GPU 不支持 | 未用 |

逐步主机审计的完整数据在[实施与验收](../plan/motrixsim-gpu.md)的“官方文档同步与逐步主机审计”一节。结论：适配器只剩必要同步（行选择校验、`physics_stream` 与碰撞读），不 reset 的步阻塞调用与适配器改造前相同；剩余同步和立即模式内核启动在核心生命周期与任务代码。

### 2.5 碰撞读数的新鲜度

同一份 `GeomPairCollidingQuery` 有两种用途：终止与观测只要求上一个物理步的答案；reset 重采样器要求刚写入位姿的答案。查询用 `pose_fresh` 声明：

- `pose_fresh=False`（默认）：上一个物理步的碰撞表，终止、观测和接触传感器使用。
- `pose_fresh=True`：答案必须反映上次物理步之后写入的位姿。CPU 由 reset 写程序的刷新满足；Warp 的碰撞表只在物理步刷新，读编译器在 `compile_reads` 期抛 `NotImplementedError`，错误点名查询与原因。

`dm-finger-*` 与 `dm-quadruped-*` 的 reset 重采样查询标为 `pose_fresh=True`，失败出现在环境构造期。检查放在查询声明而不是任务类守卫：新任务只要声明该标志就会被同样的规则拦截，也不会误伤 reset 之后用接触传感器计算观测的普通任务。

---

## 3. RL 训练控制面与异构/同构拓扑对齐

### 3.1 无同步阻塞的控制步与指标归约

- 控制步热路径不得对环境指标（`state.metrics`、`state.reward_terms`）逐项调用 `.item()` 或 `.cpu()`。
- 使用 Warp 后端时，每步指标保留为设备张量或在设备侧窗口累加器中更新，SKRL Torch 和 FastSAC 在日志窗口结束时批量归约。SKRL Torch 也在需要按回报保存 checkpoint 时读取窗口统计。
- SKRL Torch、SKRL JAX（通过 DLPack 在同卡传输动作与环境输出快照）、RSLRL 与同步 FastSAC 在用户指定索引卡 `sim_device=cuda:k` 且未显式指定算法侧 `device` 时，默认将训练设备共置到 `cuda:k`。

### 3.2 异步 FastSAC 拓扑与进程隔离

- **父进程零 CUDA 上下文不变量**：异步训练父进程在 `mp.get_context("spawn")` 前仅在 CPU 上探测环境维度并分配主机共享内存游标；所有 CUDA 上下文、Warp 流、`GpuIpcTransitionRing` 槽位与 `FinalObsStorage` 设备缓冲均在子进程完成 CPU/NUMA 亲和性绑定后分配并通过 `StartupHandshake` 交接。[FastSAC 异步训练设计](./fastsac-async-heterogeneous-trainer.md)
- **统一设备拓扑求解**：`resolve_async_trainer_topology` 同时接收 `learner_devices`、`collector_inference_device` 与 `sim_device`，一次性确定每个 Collector 的 `(sim_device, infer_device, owner_learner, use_cuda_ipc)`：

| 仿真设备请求 | 拓扑放置与传输行为 |
| :--- | :--- |
| `"cpu"` | 沿用 NUMA 本地 CPU 亲和性绑定；推理按 `collector_inference_device` 执行，经主机环或同卡 IPC 环送往所属 Learner。 |
| `"cuda"`（未指定卡号） | 每个 Collector 的仿真分片绑定到所属 Learner 所在 GPU；若推理也在该卡则全程设备内零主机中转（CUDA IPC Ring）。 |
| `"cuda:k"`（显式指定卡号） | 所有 Collector 仿真分片固定到 `cuda:k`；单 Learner 未显式绑卡时自动共置到 `cuda:k`，跨卡或主机环模式下 Collector 内部缓冲仍驻留 `cuda:k`，仅在跨设备边界做批量传输。默认按仿真与 Learner 是否同卡选择 IPC 或主机环。 |

### 3.3 运行记录、续训与回放

- `metadata.json` 记录 `sim` 与实际使用的 `sim_device`。异步 FastSAC 另存每个采集器的实际设备 `collector_sim_devices`。
- `mxlab play` 默认继承运行记录中的实际设备。`mxlab train resume=...` 按本次训练配置选择设备。两者均允许显式覆盖 `sim` 和 `sim_device`，记录缺失时使用环境默认值。

---

## 4. Warp 后端的性能现状与剩余空间

### 4.1 现状：适配器已把设备侧路径做满，余量在框架与任务

- 物理步、整批读和写通道都在设备上；物理 Graph 在构造期预录，整批读走 CUDA Graph，只在需要主机决策的边界同步。
- 归因（RTX 5060 Ti，1024–2048 世界）：`anymalc-walk-flat` 每步 2.16 ms，其中设备忙 0.81 ms；每步 179 次立即模式内核启动里适配器只占 3 次；`cartpole` 的 `env.step` 约 92% 是框架主机工作，四足约 64%–66%。`k1-walk-flat` 在随机探索状态下是物理瓶颈（站稳 2.5 ms/子步，随机 16.8 ms）。
- 适配器每步另有 5 次 Graph 回放和 3 次 `physics_stream()`（各约 18 µs）。不 reset 的步在 ±1% 内；每步都 reset 的 cartpole 在本次同步后快约 9%。

### 4.2 明显浪费性能的操作（按归属）

| 操作 | 归属 | 代价 |
| --- | --- | --- |
| `ArrayEnv.step` 对截断行、结束行各一次 `torch.nonzero`；Manager 的 sim-reset 行再一次 | 核心生命周期 | 每步 2–3 次同步、6–9 个内核 |
| `EffectiveParameterCache.invalidate` 对 `env_ids` 两次 `torch.any` | 核心参数缓存 | 每个 reset 步 2 次同步 |
| 奖励、终止、观测的逐算子主机工作 | 任务代码 | anymalc 每步 160+ 次立即模式启动；`k1` 命令项的 `nonzero` 紧跟物理步，站稳时等待 6.7 ms |
| 四足 `_advance_phase` 每步校验配置 | 任务代码 | 每步 1 次同步、约 17 µs |
| `_reward_base_height` 每步新建 `torch.arange` 并重复地形采样 | 任务代码 | 每步一次分配；适配器为地形采样多校验一次 |
| reset 写程序约 50 个逐算子内核；按行 reset 也刷新整批 FK | 适配器 | 每个 reset 步约 0.2–0.3 ms；K 每步不同，未录 Graph |
| `is_colliding` 整批读同步整卡、不能进入 Graph | 适配器（有碰撞查询的任务） | 每步 50–65 µs（1024 世界），任务不需要碰撞查询时为 0 |
| 无逐世界状态；容量溢出可能使 CUDA 上下文不可用 | 引擎 | 发散行无法按行复位 |

### 4.3 可借鉴或尚未覆盖的设计

- 已经借到的 CPU 思想：持久视图（对应设备持久快照）、写计划（对应写通道）、缓存（对应行选择校验与静态元数据）、编译期常量（`SimModelCompiler` 按目标设备构造张量）。
- 可以继续借：
  - **有效参数缓存**：GPU 的 `ActuatorKpQuery` / 阻尼查询可以直接绑定 override 列，零引擎调用并随写入缓存；内置任务暂无消费者，等域随机化接入再启用。
  - **构造期求值**：把每步重复的配置/常量校验（四足 phase）与常量张量（如 `arange` 下标）搬到构造期，这和 CPU 把静态元数据放进 `model.others` 是同一个思路。
  - **按 K 分桶的 reset Graph**：K 每步不同，补齐行即可复用固定形状。
- MotrixSim GPU 文档中已经在用的做法（《主函数随机化》的批量 override 语义、《GPU API 快速参考》的接口与 AOT 架构、《性能优化》的容量与同步说明）：设备数组、批量 override、CUDA Graph、严格 AOT 内核、避免逐对象 setter、`capture_step` / `invalidate_bindings`。未采用的都有明确原因：`get_sensor_values` 每次新分配（155 µs 对现有持久视图 5 µs）、引擎自动容量估算会改变数值、`ISLAND`/`dense` 求解器更慢或显存不够、`step_no_capture` 仅用于调试。
- 原则：适配器不为任务能力引入主机往返；缺失的引擎能力等上游 bump 后再接入，不提前用主机侧机制模拟。

### 4.4 建议的下一步（按收益/风险排序）

| 建议 | 依据 | 预计收益 | 风险 |
| --- | --- | --- | --- |
| 合并 `ArrayEnv.step` 的两次 `nonzero`；Manager 行选择不在物理步后立即做 | 每步 2–3 次同步 | 每步少 1–2 次同步；`k1` 最多省 1–2 ms 主机时间 | 中，改核心生命周期 |
| 编译 Direct 任务的 step | anymalc 设备忙 0.81 / 2.16 ms | 实测不可行（2026-12-05，隔离工作树）：整步 `torch.compile` 失败（physics Graph / Generator）；只编 obs/transition 时 anymalc 的 launch 179→78，但每步 2.93→6.00 ms、出现 22 个重编译图；cartpole launch 不变且更慢。需要固定 obs 缓冲、去掉 dict 变更的重构，不属于“小改动” | 高 |
| reset 写程序按 K 分桶录 Graph | 每 reset 步约 50 个内核 | 每个 reset 步 0.2–0.3 ms | 中 |
| 合并 `EffectiveParameterCache.invalidate` 的两次 `any`；四足 phase 校验移到构造期 | 每 reset 步 2 次同步 / 每步约 17 µs | 每个 reset 步少 1 次同步 | 低 |
| 碰撞读等引擎提供图内可用的批读取；在此之前保持 opt-in | `is_colliding` 同步且不可录 Graph | 有碰撞查询的任务每步 50–65 µs | 低，引擎侧 |

以上都属于框架侧重构，需要另立设计；适配器本身不再增加主机往返。
