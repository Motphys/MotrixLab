# MotrixSim Warp 后端架构设计

## 摘要

MotrixSim Warp 后端通过 `motrixsim-gpu` 在 NVIDIA CUDA 设备上执行物理仿真。环境前端的张量与物理数据使用同一设备。显式选择 `sim=motrixsim-warp` 时默认使用 CUDA。CPU 路径使用主机暂存缓冲，Warp 路径使用设备常驻视图和掩码执行。单进程与异步训练均按 `sim_device` 放置仿真数据。验收范围见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

---

## 1. 单一设备模型与后端解析契约

### 1.1 单一设备不变量（Single-Device Invariant）

- 后端按名称注册。训练侧根据 collector topology 放置环境，在构造与 rollout 的生命周期入口建立局部设备上下文。
- `ArrayEnv`（含 `DirectEnv` 与 `ManagerEnv`）通过 `self.device` 暴露配置的 `torch.device`。环境生命周期张量、Manager 上下文与持久状态、动作输入、观测输出以及物理后端数据均驻留在同一 `self.device` 上，不拆分独立的“物理设备 vs 前端张量设备”双轴。
- `registry.make(..., sim=..., sim_device=...)` 与 `EnvBuildSpec.make(..., sim_device=...)` 在解析出的 Torch 设备上下文中执行完整的环境构造函数。直接使用环境类时，可用 `EnvBuildSpec(MyEnv, cfg, sim=...).make()` 进入相同的构造入口。[环境注册入口](../../motrix_env_core/src/motrix_env_core/registry.py)
- initialize、step 覆盖任务回调、终态观测与自动重置。独立调用 Direct 任务的 reset 钩子时，用 `with env.device_context():` 进入环境的设备作用域。任务张量工厂跟随环境设备，返回后恢复调用方上下文。

### 1.2 统一后端配置与工厂派发

- `EnvCfg` 基类统一定义 `backend: str | None = None`（`DirectEnvCfg` 与 `ManagerBasedEnvCfg` 共享同一字段，子类不重复声明）。`DirectEnv` 与 `ManagerEnv` 优先使用显式名称，其次使用 `cfg.backend`。两者都省略时使用注册的默认后端。
- `motrix_env_core.sim.registry` 提供单点后端类解析入口：

```python
def create_sim_backend(name: str) -> type[SimBackend]: ...
```

- 后端发行包通过 entry point 注册零参数工厂。默认后端为 `motrixsim`；选择 GPU 仿真时指定 `sim=motrixsim-warp`。
- 环境通过以下签名构造具体后端 `(scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None)`。基类 `SimBackend.__init__` 另接收仅限关键字的 `device: torch.device = torch.device("cpu")`。Warp 后端将当前构造上下文解析为具体的 CUDA 卡号后传给基类。

---

## 2. CPU 与 Warp 后端执行模型

Warp 包的 `runtime.py` 管理场景、流和物理步，`compiler.py` 构建 GPU 模型，`sim_data.py` 和 `write_compiler.py` 绑定设备读写程序。CPU 和 Warp 复用 `motrix_env_motrixsim_common` 的主机侧场景、模型解析和渲染实现。

任务与前端层保持统一的声明式接口（`SimDataQuery`、`ModelQuery`、`SimWrite`、`EventTerm(mode="reset")` 及 `DirectEnv` 生命周期钩子），底层物理后端按设备内存形态采用各自的原生执行模型：

| 维度 | CPU 后端（`MotrixSimBackend`） | Warp 后端（`MotrixSimWarpBackend`） |
| :--- | :--- | :--- |
| **底层数据形态** | C++ AoS 世界实例内存，跨语言边界访问需聚合拷贝 | Warp / CUDA SoA 批量设备数组（`gpu.SceneData`），天然与 Torch 共享显存 |
| **物理读取模型** | `mtx.query.QueryProgram` 将多字段打包拷贝至单一连续 Host NumPy Arena，暴露只读视图 | DOF、控制量、运动学和支持的传感器读数发布到设备上的持久快照。局部执行只刷新选中行 |
| **物理写入模型** | `mtx.write.WriteProgram` 持有 Host 暂存缓冲，单次 C++ 调用批量散射并归一化/刷新 FK | 普通写入使用暂存缓冲并保持行隔离。球关节四元数在设备端归一化 |
| **局部 Reset 粒度** | 主机提取 `env_ids = nonzero(done)`（`(K,)`），仅复位 `K` 个世界以节省标量开销 | Warp 后端按选中行写回这些世界的 DOF 和控制，再刷新整批运动学 |
| **流与计时边界** | `nullcontext`，CPU 单调时钟直接反映真实耗时 | 物理流由 Torch 创建再交给 Warp 使用；Warp 创建的流是 blocking stream，Torch 2.12 / CUDA 13 无法在其上捕获 CUDA Graph。`physics_stream()` 在后端操作边界与调用方 Torch 流交换事件；后端构造末尾调用 `capture_step` 预录物理 Graph，第一步不再承担录制开销。基准测试在控制步结束时同步设备，步内各阶段使用主机计时 |

### 2.1 读侧视图生命周期契约

- 读程序拥有已发布的快照。动作写入、仿真推进和复位后，已有视图保留上次发布的值，直至下一次整批或局部读取。
- `execute()` 发布整批，`execute(env_ids)` 仅从设备数组读取并发布选中行。即使局部 reset 刷新整批 FK，其他行也保留上次发布的运动学快照。

### 2.2 写侧与掩码 Reset 契约

- 声明层继续使用 `SimWrite` 与 `ResetTerm` 描述写入目标。
- Manager 将复位项的紧凑输出写入对应环境行，调用 `execute(env_ids)` 提交。Warp 后端在内部按需构造世界掩码。
- 后端持有模型、批量数据和物理流，读写编译器解析任务声明并绑定执行程序。按行重置由 Warp 写程序完成：写回所选世界的 DOF 位置、速度和控制值，再刷新整批运动学。与 CPU 写程序一致，reset 恢复所选行已启用的参数覆盖默认值，再应用写程序中声明的覆盖。
- reset 写程序按行写回 DOF 位置、清零速度和控制量；标量清零使用 `index_fill_` / `zero_`，因为 `tensor[ids] = 0.0` 会把标量经主机上传并同步设备。
- Warp 在主机校验 CPU 行号的类型、形状和范围，写入还要求行号唯一。设备端行号由调用方保证有效，后端直接用于按行内核。
- 执行器 kp 与阻尼覆盖直接写入 `SceneData.actuator_kp_overrides` 和 `actuator_damping_overrides` 的对应列，下一次物理步生效。列是**关节执行器槽位**——模型顺序中 `target_type == "joint"` 的序号，tendon/adhesion/floating-base 没有列——不是 `Actuator.index`（后者按全部执行器计数，前面有 tendon 执行器时会错列）。引擎内核每步读取这两个设备数组，写入不调用引擎接口；逐对象 setter 经主机内存往返并同步设备，不在热路径使用。
- 模型静态元数据（`SimModel`、`BodyModel`、`KinematicTree`、`HeightFieldGrid`）在 `SimModelCompiler` 编译期直接按目标 `device` 构造张量。

### Warp 后端的适配边界

| 功能 | 绑定或执行时的处理 |
| --- | --- |
| 局部重置、逐世界步进状态 | `1.0.1.dev143439+nightly` 通过 `step_n` 发布 `SceneData.step_result`。Lab 在物理流上把逐世界设备端位掩码写入 `engine_error_codes`，非零值进入已有的异常复位流程。SDK 的公开 reset 仍为整批，且保留 warm-start 状态。 |
| 接触与传感器读数 | 当前位姿的几何体对碰撞、ContactSensor、TouchSensor、执行器传感器、link 接触力及射线相机查询在 Warp 编译期抛出 `NotImplementedError`。其他原生传感器按任务声明绑定。 |
| 参数写入 | 执行器 kp 与阻尼覆盖写入引擎的设备数组。质量、质心和几何体摩擦覆盖在 Warp 绑定时报告未支持。逐 DOF 的 armature、阻尼和摩擦损失使用设备数组读写；球、胶囊、圆柱和盒支持逐世界尺寸覆盖。 |

GPU 1.0.0 的逐项核实结论见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

在 RTX 5060 Ti 上用同一插销场景、初态和控制序列直接对照 SDK。GPU 1.0.0 在第 8 子步速度峰值达到
约 9.46 万，第 14 子步出现非有限值。GPU `1.0.1.dev143439+nightly` 的 15 个子步全程有限，速度峰值约
3.64。Lab 侧 `peg-insert` 的 2,048 世界随机动作验证跑完 310 个控制步，状态和奖励全程有限。

### 2.3 每世界接触预算

任务通过 `SimCfg.max_contacts` 与 `SimCfg.max_contact_constraints` 配置 Warp 后端的接触缓冲容量。三维摩擦接触每个接触点会展开为 3–4 条单边约束行，因此内置任务按接触复杂度分类预留余量：四足、G1 WBT、平衡球和轻量抓取/插销任务采用 `128 / 384`，台阶四足、常规平地人形行走、柜体抽屉和灵巧手操作任务采用 `256 / 768`，G1 平地/起伏地形行走与常规起伏地形人形任务采用 `512 / 1536`，高密度网格自碰撞人形（Dex-EVT / K1 平地与 WBT）采用 `1024 / 4096`、起伏地形采用 `1536 / 6144`。未指定的配置使用 SDK 默认值。MotrixSim GPU 1.0.0 通过 `SceneModel.from_cmodel` 提供这两项公开设置，凸包候选对容量由 SDK 管理。

定标时用默认环境批量分别检查随机探索、典型跌倒和稳定策略轨迹中的逐世界引擎错误，以及峰值显存。接触预算应为瞬时接触峰值留余量，避免溢出触发异常复位并改变训练样本分布。训练吞吐按稳定训练窗口内实际采集的环境步数除以窗口墙钟时间统计。

MotrixSim GPU 1.0.0 上容量溢出不只是丢接触。被检测到的溢出（把 `k1-walk-flat` 的预算缩小后随机动作）会打印错误、把接触封在容量上，物理结果随之改变；另一些场景（30 个相互重叠的球体、默认容量）在 `step` 内部直接非法访存，之后的 CUDA 调用都返回 `AcceleratorError: CUDA error: an illegal memory access was encountered`，进程的 CUDA 上下文不再可用。`motrixsim-gpu` 1.0.0 的 wheel 是严格 AOT 发行，`_aot/release_provenance.json` 的 `arch_list` 只有 80、86、89、120，即只带 `sm_80`、`sm_86`、`sm_89`、`sm_120` 的内核。当前锁定的 nightly wheel 包含 `sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_87`、`sm_89`、`sm_90`、`sm_100` 和 `sm_120` 产物。Lab 不另做架构校验。

内置任务的显式预算在站稳和随机动作下都没有触顶：1024 世界、各 300 步，单世界峰值接触点为 anymalc、go1 4 个（`max_contacts` 的 3%），franka 21 个（16%），microduck 5 个（2%），`g1-walk-rough` 46 个（9%），`k1-walk-flat` 站稳 12 个（1%）；`k1-walk-flat` 随机动作下因数值发散达到 746 个（72%）。预算本身有代价：引擎自动估算的容量比当前预算快约 10%（四足）、12%–16%（`g1-walk-rough`）、21%（franka）和 34%（`k1-walk-flat` 站稳），但容量不同时求解路径和数值都会变，且自动估算在 `k1-walk-flat` 随机动作下第 53 步就溢出，所以预算保持不变。

### 2.4 与官方文档和 1.0.0 wheel 的历史接口核对

下表是逐项实测的结论（RTX 5060 Ti，`motrixsim-gpu` 1.0.0，Warp 1.17.0），脚本与日志在 `runs/benchmarks/3090-train-ok5zCd/warp-ab/docs-sync/`。

| 接口 | 1.0.0 实测 | Lab 的处理 |
| --- | --- | --- |
| `SceneModel.from_cmodel` 与 `Options` | `dt`、迭代次数、容差、重力随 CPU 模型带入 GPU 模型，11 个任务逐一相同；改迭代次数会改变耗时和数值。选项在录制 Graph 时固化：录制后再改不生效，`invalidate_bindings(data)` 之后才生效。GPU `model.options` 的写入会落到它所来自的 CPU 模型上。 | `SimCfg` 已生效，无需接线。预录 Graph 把固化时刻从第一步提前到构造；Lab 不在构造后改选项 |
| `capture_step` | 自身 3.4 ms（256 世界），不推进状态；之后 50 步与惰性录制逐位相同。进程内模块已加载时第一步 0.8–6.7 ms（惰性 3.5–11.0 ms）。新进程里第一步仍有 Torch 内核首次加载的开销（32–808 ms），与引擎无关 | 已接入：构造末尾预录 |
| `step_no_capture` | 慢 22 倍，结果与录制路径逐位相同；之后 `step()` 继续复用已录制的 Graph | 调试用，不在运行路径 |
| `invalidate_bindings` | 0.37 ms；下一步重新录制（3.2 ms），结果逐位相同 | 只在改选项后需要，Lab 未调用 |
| 碰撞表刷新 | 位姿写入后 `forward_kinematic`、`compute_high_level_data`、`SceneData.reset(model)` 都不刷新，只有物理步刷新；引擎在创建 `ContactQuery` 时刷新，复用的查询返回旧表；每次调用分配输出并同步设备一次（1024 世界约 50–65 µs），不能进入 CUDA Graph | 不满足当前姿态碰撞查询或接触点计数的契约，Warp 在编译期明确拒绝这两类查询 |
| `SceneData.reset(model)`、`apply_keyframe`、`keyframes` | 整批主机上传（3 次 memset、6 次 H2D），`reset` 额外恢复质量、质心、摩擦覆盖并保留 kp/kd；`apply_keyframe` 在关键帧没有 `qvel` 时不清速度。Lab 的 9 个场景都没有关键帧 | 不适用于按行 reset，未接 |
| 随机化 setter | 传设备数组仍走主机：质量、质心每次 1.8–1.9 ms，7 次拷贝、2 次整卡同步；kp、阻尼 0.17 ms；摩擦 0.10–0.13 ms。只接受 `(N,)`（质心 `(N, 3)`、摩擦标量或 `(N,)`），拒绝 Torch 张量 | kp、阻尼写设备数组；质量、质心、摩擦写入继续拒绝 |
| `get_sensor_values` | 每次调用新分配并逐传感器各启动一个内核，6 个传感器 155 µs；Lab 的持久视图加图内 `cat` 为 5 µs，数值逐位相同 | 不接，现有做法更快 |
| 逐世界状态 | 公开接口没有；内部 `contact_count` / `overflow` / `solver_iter_count` 读一次 6.5–14 µs 并同步 | 1.0.0 路径历史上填零。当前 nightly 从 `SceneData.step_result` 复制逐世界状态。 |
| 求解器选项 | 默认 `auto` + `LEGACY` 已是最快：`dense` 慢 8–48%，大容量下要 70 GB 无法分配；`ISLAND` 流水线四足慢 1.6–1.75 倍，`k1-walk-flat` 与 `g1-walk-rough` 初始化失败。`set_solver_type` 的 `PGS` 与 `Jacobian` 耗时和数值都在运行间起伏之内 | 保持默认，只报告 |
| `gpu.ik` | `DlsSolver.solve` 在 franka 场景上报形状错误 `(4,9)` 对 `(4,16)`；文档标为 GPU 不支持 | 未用 |

GPU 1.0.0 的逐步主机审计与测量条件见[实施与验收](../plan/motrixsim-gpu.md)。

### 2.5 碰撞读数的新鲜度

`GeomPairCollidingQuery` 查询当前姿态的碰撞，CPU 支持在 reset 写入候选姿态后立即读取。Warp 的 `is_colliding` 仅返回上一个物理步的布尔值。`ContactSensor.found` 要求匹配接触点的总数，例如盒面接触平面时 CPU 可返回 4。Warp 在 `compile_reads` 阶段拒绝这两类查询。

---

## 3. RL 训练控制面与异构/同构拓扑对齐

### 3.1 无同步阻塞的控制步与指标归约

- 控制步热路径不得对环境指标（`state.metrics`、`state.reward_terms`）逐项调用 `.item()` 或 `.cpu()`。
- 使用 Warp 后端时，每步指标保留为设备张量或在设备侧窗口累加器中更新，SKRL Torch 和 FastSAC 在日志窗口结束时批量归约。SKRL Torch 也在需要按回报保存 checkpoint 时读取窗口统计。
- SKRL Torch、SKRL JAX（通过 DLPack 在同卡传输动作与环境输出快照）、RSLRL 与同步 FastSAC 在用户指定索引卡 `sim_device=cuda:k` 且未显式指定算法侧 `device` 时，默认将训练设备共置到 `cuda:k`。

### 3.2 异步 FastSAC 拓扑与进程隔离

- **父进程零 CUDA 上下文不变量**：父进程先解析 worker 放置，再用首个 collector 的后端与设备探测环境规格。CUDA 探测在短生命周期的 spawn worker 中执行，只向父进程返回环境元数据。CUDA 上下文、Warp 流、`GpuIpcTransitionRing` 槽位和 `FinalObsStorage` 设备缓冲均在各自子进程中分配，训练 worker 通过 `StartupHandshake` 交换所需句柄。[FastSAC 异步训练设计](./fastsac-async-heterogeneous-trainer.md)
- **统一设备拓扑求解**：`resolve_async_trainer_topology` 同时接收 `learner_devices`、`collector_inference_device` 与 `sim_device`，确定每个 Collector 的 `(sim_device, infer_device, owner_learner)`。探测环境规格后，FastSAC 在同一拓扑上确定各通道的传输策略。

| 仿真设备请求 | 拓扑放置与传输行为 |
| :--- | :--- |
| `"cpu"` | 沿用 NUMA 本地 CPU 亲和性绑定；推理按 `collector_inference_device` 执行，经主机环或同卡 IPC 环送往所属 Learner。 |
| `"cuda"`（未指定卡号） | 每个 Collector 的仿真分片绑定到所属 Learner 所在 GPU；若推理也在该卡则全程设备内零主机中转（CUDA IPC Ring）。 |
| `"cuda:k"`（显式指定卡号） | 所有 Collector 仿真分片固定到 `cuda:k`；单 Learner 未显式绑卡时自动共置到 `cuda:k`，跨卡或主机环模式下 Collector 内部缓冲仍驻留 `cuda:k`，仅在跨设备边界做批量传输。默认按仿真与 Learner 是否同卡选择 IPC 或主机环。 |

### 3.3 运行记录、续训与回放

- `metadata.json` 记录 `sim` 与实际使用的 `sim_device`。异步 FastSAC 另存每个采集器的实际设备 `collector_sim_devices`。
- `mxlab play` 默认继承运行记录中的后端与设备。用 `sim=motrixsim` 在 CPU 回放 Warp 训练的策略，用 `sim_device=cuda:k` 调整 Warp 回放所在的卡。

---

## 4. Warp 后端的性能现状与剩余空间

### 4.1 GPU 1.0.0 的逐步开销实测

- 物理步、整批读和写通道都在设备上；物理 Graph 在构造期预录，组合读项可走 CUDA Graph，单个原生读项直接发布快照。
- 归因（RTX 5060 Ti，1024–2048 世界）：`anymalc-walk-flat` 每步 2.16 ms，其中设备忙 0.81 ms；每步 179 次立即模式内核启动里适配器只占 3 次；`cartpole` 的 `env.step` 约 92% 是框架主机工作，四足约 64%–66%。`k1-walk-flat` 在随机探索状态下是物理瓶颈（站稳 2.5 ms/子步，随机 16.8 ms）。
- 适配器每步另有 5 次 Graph 回放和 3 次 `physics_stream()`（各约 18 µs）。不 reset 的步在 ±1% 内；每步都 reset 的 cartpole 在本次同步后快约 9%。

### 4.2 明显浪费性能的操作（按归属）

| 操作 | 归属 | 代价 |
| --- | --- | --- |
| `ArrayEnv.step` 对截断行、结束行各一次 `torch.nonzero`；Manager 的 sim-reset 行再一次 | 核心生命周期 | 每步 2–3 次同步、6–9 个内核 |
| 奖励、终止、观测的逐算子主机工作 | 任务代码 | anymalc 每步 160+ 次立即模式启动；`k1` 命令项的 `nonzero` 紧跟物理步，站稳时等待 6.7 ms |
| 四足 `_advance_phase` 每步校验配置 | 任务代码 | 每步 1 次同步、约 17 µs |
| reset 写程序约 50 个逐算子内核；按行 reset 也刷新整批 FK | 适配器 | 每个 reset 步约 0.2–0.3 ms；K 每步不同，未录 Graph |
| 历史探针中容量溢出导致非法访问 | 引擎 | CUDA 上下文失效时无法按行恢复 |

### 4.3 可借鉴或尚未覆盖的设计

有效参数缓存用于 CPU 读回。Warp 的执行器增益和阻尼查询直接绑定设备侧覆盖列。

- 已经借到的 CPU 思想：持久视图（对应设备持久快照）、写计划（对应写通道）、编译期常量（`SimModelCompiler` 按目标设备构造张量）。
- 可以继续借：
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

以上都属于框架侧重构，需要另立设计；适配器本身不再增加主机往返。
