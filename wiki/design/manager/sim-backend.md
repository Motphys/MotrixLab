# Manager SimBackend 设计

## 摘要

`SimBackend` 是 ManagerEnv 和 DirectEnv 共用的 backend-neutral simulator 边界。backend 在构造期把
`SceneCfg` 编译为自己的模型和批量状态；前端只通过模型 query compiler、读程序、写程序、`step`、可选渲染和地形采样访问仿真，
不接触具体 simulator 类型。

Manager runtime 与任务配置见 [Manager Runtime](./runtime.md) 和 [编写 ManagerEnv 环境](../../../docs/source/zh_CN/user_guide/tutorial/building_envs/manager_env.md)。reset write 的声明式设计见 [Reset Write Program 设计](../reset-program.md)。

## 1. 边界

```text
DirectEnv / ManagerEnv
    │ 仅依赖
    ▼
SimBackend(scene, sim, num_envs)
    ├── compile_model -> SimModel
    ├── compile_reads -> ReadProgram
    ├── compile_writes -> WriteProgram (普通写入 / reset=True)
    ├── step(substeps)
    ├── 可选 create_renderer / sample_terrain_height
    └── backend 私有 simulator model/data/state
```

`motrix_env_core` 不 import 具体 simulator。MotrixSim、MuJoCo 等 backend 在自己的发行包中注册，前端通过
`motrix_env_core.sim.registry` 按 registry 的 `sim` 参数选择；未指定时使用注册的默认 backend。

## 2. 当前接口

`SimBackend` 构造函数是 `(scene, sim, num_envs)`，构造完成后以下能力立即可用：

```python
class SimBackend(abc.ABC):
    @property
    def num_dof_pos(self) -> int: ...

    @property
    def num_dof_vel(self) -> int: ...

    @property
    def num_actuators(self) -> int: ...

    def compile_model(self, queries: Iterable[ModelQuery]) -> SimModel: ...

    def compile_reads(self, queries) -> ReadProgram: ...

    def compile_writes(self, writes, *, reset=False, forward_kinematics=True) -> WriteProgram: ...

    def step(self, substeps: int) -> None: ...

    def create_renderer(self, config, *, num_envs, render_spacing, system_camera) -> SimRenderer: ...

    def sample_terrain_height(self, geom_name, env_ids, xy) -> np.ndarray: ...
```

消费者仅通过 `compile_model`、`compile_reads` 和 `compile_writes` 编译声明；compiler 实例与原生编译 hook 属于 backend 私有 SPI，不允许绕过公共入口的选择解析和参数失效管理。模型结果通过 `query.resolve(model, context=...)` 读取，异构结果存储不作为消费者的平行读取入口。

Selector 与 Query/Write 始终为不可变声明，不携带已解析目标、不通过 replace 回填或生成第二份 resolved 声明。实时读取的公共目标族基类在编译期使用 compiler 的场景映射纯解析目标，具体 Query 只调用无业务 key 的 typed hook 并返回匿名 `ReadRef`；外层 compiler 将调用方名字绑定到引用。Write 与模型声明维持各自的显式 typed dispatch。具体目标只存在于编译期局部值或 backend 物理计划中。模型结果按声明值去重，每条 distinct 声明编译一次；读取计划按具体原生信号、目标和输出 shape 合并别名。原始声明保留为模型结果索引与 ReadProgram.query 的诊断信息；写入不合并独立输出，以保留每个命名 buffer 的所有权。link 选择器由 `names` 形式区分基数：`str` 选择单目标并解析为无 link 轴的标量 engine 名，tuple 选择集合并始终保留 link 轴，实体根使用 `RootLinkSelector`；Joint/Geom/Site 的 engine 入口只支持显式精确名称，不隐式发现或全场正则选择。关节、body/global DOF 位置限位统一为 `(*, 2)` Tensor，列顺序为 lower/upper，由消费者在数值层按列使用，不建立 lower/upper 编译路径。

Read/Write 的目标入口统一为必填 `selection`，不再并列提供 raw `joints/links/geoms/bodies/actuators`。精确 engine 名称也通过相应 Selector 表达；全场 actuator 选择须显式 `entity=None`，不隐式选择 robot 或全场。geom/site 分别使用 `GeomSelector` / `SiteSelector`，默认 `entity="robot"`，支持 local names、patterns 与 `preserve_order`；显式 `entity=None` 时使用精确 engine names。geom 位置/四元数/线速度在 `names` 为 str 时输出 `(N, 3/4)`、不带 geom 轴，为 tuple 时输出 `(N, G, 3/4)`、单项也保留 geom 轴，compiler SPI 对应接收标量 engine 名或有序 tuple；site 仍只支持集合，位置/四元数输出 `(N, S, 3/4)`，singleton 不压轴，compiler SPI 接收有序目标 tuple；backend 通过 `EntityNames.sites` 维护 site 的 local→engine 场景映射。单 sensor 仍使用明确的 engine 单目标 Selector，sensor 集合保持显式顺序。body 目标统一使用 `BodySelector`：`entity` 选择实体根，显式 `entity=None, names=(...)` 选择有序 engine roots，实体根和 str names 解析为标量，tuple 保留 body 轴；数值 Query/Write 遵循同一布局，body joint 集合要求等宽，结构查询只支持标量。碰撞配对选择区分显式有序 pair 与两集合笛卡尔积；link 排除名单属于 `LinkSelector.exclude` 的构建期过滤。world canonical DOF 查询无目标选择，camera field 与 reset/FK/行号等非目标执行设置保持原有职责。

模型编译接收 `Iterable[ModelQuery]`，按声明值有序去重；typed compiler hook 直接返回该字段结果，不通过字符串 key 写入第二份结果表。`SimModel` 仅保存场景结构映射与已声明查询结果：

- `entity_map`：借用 backend 构建的 `SceneEntityMap`，维护实体名称、全场 actuator 顺序与 actuator→joint 连接关系；不存放物理数值或 actuator 类型；
- 执行器字段按需通过 `ActuatorKpQuery`、`ActuatorDampingQuery`、`ActuatorControlRangeQuery`、`ActuatorForceRangeQuery`、`ActuatorTypeQuery` 编译。各声明显式使用 `ActuatorSelector`，全场选择使用 `entity=None`，数值结果保留选择顺序；范围缺省为无界，缺失增益只在所选目标上报错；
- Action 路由只持有有序 engine 名称 tuple，不持有执行器模型对象。joint-target 映射只包含真实 joint transmission，需关节姿态的消费者对非 joint 目标明确报错；
- `query_values`：以原始不可变 `ModelQuery` 声明索引结果；选择 lowering 只用于编译 dispatch，不改变消费者索引。消费者在构建期解析并缓存自身所需字段，不以字符串结果 key 寻址。

初始基座、关节位置、命名姿态、关节限位与初始 link 四元数均由具体字段 Query 显式声明，不提供 whole-body/model Query。初始关节坐标保留 articulated 多自由度坐标；单标量关节查询仅校验所选关节。没有配置 key pose 的 body 使用原生初始坐标，不伪造全零 quaternion。命名姿态与配置的初始姿态严格区分。

backend 的每次 compile 可共享惰性初始 DOF、配置姿态和初始 FK 计算；只在相关字段需要时提取，FK 在该次编译内至多执行一次。空查询编译不提取数值初始状态或执行 FK；编译结束不将私有缓存作为公共数值大包暴露。

backend 的内部 model/data/layout 不属于公共接口。需要 simulator 数据时，环境必须声明 `SimDataQuery` 并使用编译后的
`ReadProgram`；不得从 backend 取得原始 state。

## 3. 读写职责

- `compile_reads` 接收原始 query mapping；框架按完整声明相等性复用编译结果并维护 logical key 到匿名引用的绑定。
  backend 负责 physical planning、按物理来源合并读取、stable logical views 和 full/partial execute；原始声明仍由 `ReadProgram.query(key)` 返回。
- `compile_writes` 将声明式 write op 编译为 `WriteProgram`。program 持有自己的值 buffer，环境填充 buffer 后调用
  `execute(env_ids)`；名字和 target 在构造期校验。
- `step(substeps)` 只推进 physics。时间属于 control/training loop，reset 不通过 step 推进物理。
- `create_renderer` 和 `sample_terrain_height` 是可选 backend capability；不支持时必须显式报错。

Reset 使用 `compile_writes(writes, reset=True)` 生成的 reset-mode `WriteProgram`，不再要求 frontend 构造 scene-global canonical DOF rows。backend 私有 layout、default restore、局部状态应用和派生运动学刷新都属于该 program；完整设计见 [Reset Write Program](../reset-program.md)。

### 数值编译与原生 I/O 的边界

backend 的 model/read/write program 编译与 Manager 的 Torch 数值编译是不同层次。
Manager 常规 observation commit 按组编译原始项、noise/clip/scale、history append/repeat-fill、
布局组装与发布复制；reset mask 在最后一组消费后清零。输出槽和 mask 是显式参数，
不按交替输出槽捕获不同数值图。仅当前帧且布局相同的路径复用发布 buffer，跳过重复的
history 拼接 / 发布复制。final-observation preview 与显式 reset 发布的选行组装仍在 host 路径。

Manager reset 数值图包含 command reset hooks、独立持久 scratch 的紧凑 K 行视图、
事件输出，以及按原始 `env_ids` 将 scratch scatter 到 backend 写 buffer。
独立 scratch 与 native destination 不共享存储，乱序选行不会覆盖尚未读取的紧凑源行；
仅有 buffer 而没有事件回调的路径在图内 clone 原 buffer 前 K 行，再 scatter。
host 负责动态选择行、ID 适配与标记和调度，不准备紧凑输出视图；原生 reset 提交与读取刷新在数值图外。
动态 K 仍可能触发特化，不承诺任意 reset 批宽共享一个图。

执行器延迟在 backend-local 图中计算 requested/applied targets、history 与写计划的数值输出，
原生控制提交、原生读取和物理推进在图外，见[执行器命令延迟](./actuator-delay.md)。
上述边界不意味着整个 `env.step()` 单图，也不构成性能结论；吞吐或延迟结论须另有实测。

## 4. Backend 注册与注入

```python
backend_name = sim or default_sim_backend_name()
backend_type = get_sim_backend_type(backend_name)
sim = backend_type(cfg.scene, cfg.sim, num_envs)
```

backend package 通过 `motrix_env.sim_backends` entry point 注册到 `motrix_env_core.sim.registry`。注册采用 lazy factory，导入
core 或 registry 不应启动具体 simulator。`registry.make(..., sim=name)` 会把选定名称作为构造参数传给环境；未指定时传入注册的默认 backend。

## 5. 不变量与测试

- backend 身份在环境生命周期内不变，构造期完成 scene translation；
- 具体 simulator 类型不跨越 `motrix_env_core` 边界；
- `SimModel.query_values` 只包含消费者显式声明的 model query 结果，以原始声明按值索引；
- read/write/reset program 自己拥有运行期 buffer，前端只通过 program surface 访问；
- full/partial read 和 reset 保持原始 environment row mapping；
- fake backend 测试覆盖构造、query、write、step、partial reset 和可选 capability 的行为；
- import purity 测试确保 import `motrix_env_core`/manager 不加载具体 simulator。
