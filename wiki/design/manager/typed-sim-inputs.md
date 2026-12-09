# 构建期实体选择与 Sim Query

## 摘要

选择器决定“选谁”，`SimDataQuery` 决定“读什么”，`SimWrite` 决定“写什么”。
所有带目标的实时 Query 与所有 Write 必须显式提供 `selection`；joint 目标由 `JointSelector` 表达。
Query / Write 始终是原始不可变声明，没有 resolved 状态或声明替换生命周期。
`SimBackend.compile_reads(queries)` 接收原始声明，不触发数值模型编译；Manager 只按原始
Query 的相等性去重并分配绑定 key。实时读取的公共目标族基类使用 compiler 的 `entity_map`
统一解析 Selector；具体 Query 仅将已解析的 engine 目标分派给无业务 key 的 typed hook，返回匿名 `ReadRef`。
read compiler 外层保存原始 Query 与 logical key 到引用的绑定；原生、host 参数、复合读取及 camera 视图均通过
backend 自有的引用计划组装，最终再发布为按调用方 key 寻址的 `ReadProgram`。全选与 pattern 声明走同一路径。
Write 与模型 Query 的编译协议保持独立，不因读取引用设计而改变。
Selector 校验实体归属与 local 名；显式 engine 目标由 backend 校验。模型常量继续使用 `SimModelDeclaration`。
实时 Query 输入仍只绑定 Tensor；模型常量也可绑定明确的合法 kernel-data carrier。
没有运行期 scene facade、lazy simulator 访问、函数体依赖推断或第二套数据缓存。

## 公开接口

`motrix_env_core.sim.selection.joint.JointSelector` / `motrix_env_core.sim.selection.link.LinkSelector` 为不可变声明：`names` 与 `patterns`
互斥，均未设置表示实体内全部目标。显式空选择、重复名字、非法正则、无匹配 pattern、
重叠 pattern、未知实体/名字均构建期报错。正则 fullmatch；names 保持显式顺序；patterns
默认保持当前模型顺序，`preserve_order=True` 按 pattern 分组、组内保持模型顺序。
实体使用 `SceneEntityMap.entities` 的 scene object key，不是 backend root 名或全局物理 ID。
`JointSelector`、`LinkSelector`、`GeomSelector` 和 `SiteSelector` 的 names 与 patterns 均针对 entity-local 原名，
不含 scene prefix/suffix；`SceneEntityMap.entities[entity]` 的 `EntityNames.joints/links/geoms/sites`
保存按 backend 模型顺序排列的 local→engine 映射。Selector 只匹配 local key，再返回 engine 名，
不尝试 resolved-name fallback。MotrixSim 仅从实体实际拥有的 engine 名严格去掉该对象配置的
scene prefix/suffix；装饰不匹配或反解出重复 local key 即报错，不靠任意字符串裁剪猜测归属。
编译查询中的精确目标使用 engine 名，返回数组按声明的目标轴对齐；
这些 engine 名不回填到 local Selector。
错误携带 term/参数位置。不同 backend 的隐式模型顺序不承诺一致；pattern 组内也是如此，
顺序敏感的 policy 应使用完整精确名称列表并确认 layout。
只通过 `SceneCfg.file` 加载且未声明 `scene.objs` 对象的树不会自动生成 entity key；这些任务
使用 `JointSelector(entity=None, names=(...))` 声明精确 engine 关节，不将原始 body 名伪装成 scene entity。
`BodyJoint*Query` 只接受 `selection=BodySelector(...)`；单自由度子集或不同顺序由显式
`JointSelector(entity=None, names=(...))` 表达，不硬编码 backend 的关节列号，也不为了名称布局构建运动学模型。

`JointSelector(entity="robot", names=..., patterns=..., preserve_order=False)` 自身携带实体，
可由实时位置、速度与模型常量输入复用。显式 `JointSelector(entity=None, names=(...))`、
`GeomSelector(entity=None, names=(...))` 与 `SiteSelector(entity=None, names=(...))`
只表达精确 engine 名，必须指定 names，不支持 patterns。
`JointPositionQuery(selection=...)` 与
`JointVelocityQuery(selection=...)` 必须提供 `JointSelector`；精确 engine 目标使用
`JointSelector(entity=None, names=(engine_name, ...))`。Selector 中的精确 local 名也必须属于所选实体。
`selector.position` / `selector.velocity` 是等价的只读便捷属性，每次创建相应 Query 并借用
原 Selector；不缓存、不解析模型、不触发仿真读取，显式 Query 构造仍可使用。
`LinkSelector` 使用同样的实体字段和解析签名。不同实体的目标用不同声明显式组合。
每项 Query 恰好请求一个信号，输出 `(N,J)`，不引入多类目标的大参数包。
Joint Query 的公共目标族基类在编译入口通过场景实体映射校验 local 名与实体归属，
具体 Query 将有序 engine 名 tuple 交给对应 typed hook；`entity=None` 的精确 engine 名不再作为 local 名匹配。
logical key 仅在 compiler 外层用于结果绑定与错误诊断，不进入具体 Query 或 typed hook；`ReadRef` 不携带
simulator handle 或调用方名字。匿名引用只在本次编译内使用，不写回原声明、不创建已解析声明副本。
实时 Query 不提供 `.resolve()`，也不生成另一份精确目标 Query。没有具体 Input 类型表、registry 或反射字段扫描。
LinkSelector 作为 Link*Query 的集合 selection 声明，在 typed dispatch 时解析，
用户工厂不手动调用 resolve；单 link 和 batch link 分别保持各自的输出轴。

```python
legs = JointSelector(
    entity="robot",
    patterns=(".*_hip_.*_joint", ".*_knee_joint"),
    preserve_order=True,
)
reward = FuncRewardCfg(
    func=joint_speed_cost,
    params={"velocity": legs.velocity},
    weight=-0.01,
)

def joint_speed_cost(ctx: ManagerContext, velocity: torch.Tensor) -> torch.Tensor:
    return velocity.square().sum(-1)
```

实际用例为已注册的 `go2-navigation-flat`（以及共用配置的 quadruped navigation 家族）：
位置/速度观测直接使用 FuncObservationCfg，params 中分别声明 JointPositionQuery /
JointVelocityQuery，位置项还声明 InitialJointPositionQuery；使用默认的全关节选择。
scale、noise、clip、history 仍为公共具名字段，可直接覆写，不放进 params 字典。
nominal stance 在构建期按同一选择排序，运行期不增加 gather；观测维数、默认顺序、缩放和
噪声保持原任务行为。实现位于 navigation 的 `cfg.py` / `observations.py`，无需独立示例脚本。

## 构建与所有权

1. term 参数归一化直接接受 SimDataQuery 和 SimModelDeclaration。
2. Manager 收集 reward/termination/observation/event 的 args/kwargs、ActionCfg 与 CommandCfg 的 simbinding 快照；
   实时 Query 只按原始声明去重并分配 key，模型输入使用已编译 SimModel 读取事实；
   编译器在本次编译内共享相同具体请求的结果，不做全局缓存。
3. 原始 Query 进入 backend read planning；物理共享由 compiler 按数据源、有序目标与 shape 决定。
4. resolver 将原 Query 声明映射到内部 read key，复用现有 SimArg。没有独立 Selection→Tensor 缓存、
   新 tensor/view、额外 gather 或 copy。dispatch 参数需标注 torch.Tensor。
5. 阶段 refresh 更新持久 read buffer，kernel 与直接 query 参数的执行路径相同。

观测沿用 Manager 的原生 term 构造和首次初始化流程：构造时创建 term 并收集输入，
首次 `initialize()` 正式 reset、command 更新后真实调用观测，确定布局和持久输出。
Query 选择与 SimModelDeclaration 仅扩展输入绑定，不改变上游的后处理、history 或初始化时机。

`ManagerContext` 不暴露仿真读取映射。运行期 read program 仍拥有唯一持久读取缓存；
执行绑定通过独立 `sim_states` 映射将 SimArg 转为 Tensor 参数，不将映射传给数值函数。
`TermCall.invoke(ctx, ..., sim_states=..., sim_writes=...)` 保留内部读写路由绑定映射；
观测探测与 reset/step/interval 调度显式传入所需执行映射，
更换 context 和映射时使用本次输入，不在 call 中捕获旧 Tensor。无 Query 的调用可以省略映射；
包含 SimArg 而未提供映射时明确报错，不设隐式 fallback。
nominal/model-only 值不塞入实时读取集合，继续使用 ModelQuery 与构建期固定参数。

声明不包含 backend 对象、状态ful getter 或运行期名称解析。消费者不得原地修改借用
Tensor。事件允许 Query 参数并复用数值项的声明、解析与 Tensor 绑定；step/interval/reset
事件读取相应阶段最近一次 refresh 的快照，不因事件执行隐式刷新。所有 EventTerm 的前两个
运行期参数为 `(ctx, env_ids)`，输出只由完整 args/kwargs 参数树中的 SimWrite 叶子声明并绑定；
函数式事件由 `params` 组装该树。`writes` 与 `sim_writes` 是普通参数名，不触发第三参数注入。
CommandCfg.simbinding property 声明实时 Query，默认返回 {}，可按配置字段生成。
CommandManager 在调用 cfg(ctx) 前复制并校验快照，框架绑定到 term 的 self.sim；
CommandTerm 只有 sim: dict[str, torch.Tensor] 绑定结果，绑定后 key 固定，不携带声明；
kernel-data 不识别 sim 专用 metadata。共享读取与指标物化、绑定语义不变。update(self, ctx) 直接读取；
三个 hooks 均不增加查询参数。command hook 每次从当前 ctx.commands 获取 receiver，不捕获旧实例。
观测探测将独立 sim_states 纳入 CUDA RNG 设备收集，保持形状探测不消耗随机序列。

### Geom 局部 pose 写入

`GeomPoseWrite(selection=GeomSelector(...))` 声明相对父 link 的绝对局部位姿，布局为
`[x, y, z, qx, qy, qz, qw]`。str 目标绑定 `(N, 7)`，tuple 目标绑定 `(N, G, 7)`；
与实时世界坐标 `GeomPositionQuery` / `GeomQuaternionQuery` 区分，不把世界 pose 当作局部值写入。
`selector.write.pose` 返回同一声明。名义局部 pose 来自 `GeomSpecsQuery` 的 `GeomSpec.local_pose`，
消费者如需数值参数树，应显式声明返回 Tensor 的模型输入，不在 callback 解析模型或场景。

局部 pose 与尺寸是独立覆盖通道，可在同一 WriteProgram 合并；二者均不自动改变质量、COM 或惯量。
任务需要尺寸与惯性联动时，必须显式写入各通道并保持一致。MotrixSim 后端映射到
`GeomPoseOverride`，沿用参数覆盖的 reset 持久化契约，执行后按程序的 FK 设置刷新派生几何状态。
其他 backend 未实现该通道时明确拒绝，不以视觉变换替代物理几何变换。

## Model 与实例语义

`SimModelDeclaration[T].resolve(model, *, context) -> T` 读取已经存在的 backend-neutral 模型元数据，
构建期解析一次。Tensor 或合法 kernel-data 输入可由 resolver 自动作为 ConstantArg 绑定；
结构元数据不作为数值参数自动绑定；Command 配置根据 scene robot 配置组装 runtime，Event 在 params 中逐项声明所需模型事实，事件自身负责操作专用派生计算，不由工厂手动解析；Action 的 Tensor 依赖通过配置的 `simbinding` property 声明。不添加 read query 或 N 维副本。
`InitialJointPositionQuery(selection=JointSelector(...))` 显式请求所选单自由度关节的初始位置，
配置了机器人 `init_key_pose` 时使用该姿态，而不是任意 simulator 的 qpos0。
结果按声明顺序编译，多个消费者复用相等声明的解析结果。Go2 navigation 的
位置观测同时声明 JointPositionQuery 和 InitialJointPositionQuery，无需手写 defaults 索引。

读写声明不提供 `.resolve()`、resolved 属性或 `requires_resolution` 标记。
`compile_with` 使用 compiler 的 `entity_map` 解析 Selector 并直接调用 typed hook，
不会复制、替换声明或生成私有精确目标声明类。Selector 是纯名称选择：单个 link 返回 `str`，
集合返回有序 tuple，即使只有一个目标也保留集合语义。
`BodySelector` 使用同一 `resolve()` 返回 str 或 tuple：实体选择解析为单个根；精确 engine names 的
str 表示标量，tuple 表示集合。实体与 names 互斥，engine names 必须非空且唯一，不支持正则或发现。
body 数值 Query 和 Write 的标量输出不带 body 轴，集合保留该轴；body joint 集合必须等宽，否则编译报错。
`BodyJointNamesQuery` 和 `KinematicTreeQuery` 是单 body 结构数据，显式拒绝集合选择。
Selector 的显式 local names 不跳过归属校验，`entity=None` 的精确 engine 名不经过 local 映射。

`sim.entity_map.SceneEntityMap` 是 backend 构建时生成并持有的场景路由：`entities` 保存各 scene
object 的 `EntityNames`（含 backend 维护的 local→engine `sites` 映射），`root_links` 保存 body entity 到 engine 根 link 名的映射，
`actuator_names` 保存全场 engine actuator 顺序（包括未归属配置实体的执行器）；
`actuator_joint_targets` 仅保存 engine actuator→engine JOINT 名映射，不登记非关节 transmission。这些映射构建后只读。
Selector、SimDataQuery 和 SimWrite 只依赖此映射，不依赖数值模型事实。
`SimModel.entity_map` 引用同一实例供模型 Input 与 ModelQuery 的选择解析使用；其数值解析接口仍接收
`SimModel`。`compile_reads` / `compile_writes` 不接收外部模型，也不隐式调用 `compile_model`。
`SimModel` 只持有 `entity_map` 与 `query_values`，没有预填充 body 数值大包。
`compile_model(queries: Iterable[ModelQuery])` 接受声明 tuple 等 iterable；每次编译只生成本次声明的事实，
不累计旧查询。`query_values` 以原始声明为 key，相等声明按值去重。
各模型 Query 的 `compile_with` 直接解析 Selector，再调用 typed hook；模型结果按声明值去重，每条 distinct 声明
编译一次，`key_pose` 等静态参数是声明字段，不同声明不合并。
`KinematicTreeQuery` 只声明 body 选择，MotrixSim 在仿真设备上编译树。消费者需要在其他设备上使用时，可通过非原地 `tree.to(device)` 转换。不生成中间精确目标声明，也没有 `resolve_selection`。
消费者使用 `backend.compile_model(queries)`，再以 `query.resolve(model, context=...)`
只读查找已声明结果，不直接索引 `query_values`。此 `.resolve()` 是值查找，不是目标解析；
typed compiler hook 直接返回事实，不向字符串 key 结果表写入。
消费者仅调用 backend 的 `compile_model`、`compile_reads` 与 `compile_writes`，
compiler hooks 由 backend 私有持有，不暴露公开 compiler property。

初始状态与限位的 canonical Query 均定义在 `motrix_env_core.sim.model`：

| Query | 结果与含义 |
| --- | --- |
| `InitialDofPositionQuery()` | 原生 canonical 初始 position 坐标，不叠加配置的机器人 key pose |
| `InitialBasePositionQuery(selection=body)` / `InitialBaseQuaternionQuery(selection=body)` | 初始世界位姿：标量 `(3,)` / `(4,)`，tuple `(B, 3)` / `(B, 4)`，四元数为 xyzw |
| `InitialBodyJointPositionQuery(selection=body)` | 不含基座的完整 articulated position 坐标：标量 `(D,)`，tuple `(B, D)`，原生默认值保留多自由度坐标 |
| `InitialJointPositionQuery(selection=joints)` | `(J,)` 所选单自由度关节初始位置，使用配置的 `init_key_pose` |
| `JointPositionLimitsQuery(selection=joints)` | 所选单自由度关节的 `(J, 2)` Tensor，列为下限 / 上限 |
| `BodyJointPositionLimitsQuery(selection=BodySelector(...))` | body joint-DOF 顺序的 Tensor：标量 `(D, 2)`，tuple `(B, D, 2)`，列为下限 / 上限 |
| `DofPositionLimitsQuery()` | 全场 DOF-position 顺序的 `(D, 2)` Tensor，列为下限 / 上限 |
| `ActuatorJointPositionQuery(selection=actuators, key_pose="default")` | `(A,)`，按所选 actuator target joint 排列的指定命名姿态 |
| `InitialLinkQuaternionQuery(selection=links)` | 初始世界 FK xyzw 四元数：str 选择为 `(4,)`，tuple 选择为 `(L, 4)` |

初始世界位姿 Query 在每次编译内共享惰性初始 FK 快照；非位姿事实不触发该 FK，
空查询集合不提取数值事实，也不运行 FK。未配置机器人 key pose 时，单自由度位置与限位查询
只校验所选关节，不因无关多自由度关节而失败。配置的命名 key pose 仍遵循全 body 关节逐名标量覆盖契约，
不能用于表示多自由度姿态；没有这种配置时，body 初始位置查询保留原生完整坐标。

选择器只产出具体 engine 目标，不产出 SimDataQuery。所有 nominal 数值模型事实使用显式 ModelQuery：
不以“参数在 model 对象中”或 Tensor 是否有 N 维判断共享/实例语义。后续若扩展 effective
parameter input，必须明确命名与失效刷新语义，不能与 nominal 隐式混用。

JointPosition/VelocityQuery 的当前 backend 仅支持单 DOF articulated joints；选择 ball joint
会在 backend 编译边界明确报错，不将 quaternion/角速度悄悄压成单标量。

### Geom 选择与碰撞关系

`GeomSelector(entity, names/patterns)` 按场景实体选择已命名的 geom，名称、pattern 与顺序规则和
`JointSelector` 相同；省略名称选择实体内全部命名 geom。实体可为 `BodyCfg` 或独立 `GeomCfg`。
`SceneEntityMap.entities[entity].geoms` 保存 local geom 名到 engine geom 名的有序映射，由支持运行时的
backend 在场景构建时填充；独立 `GeomCfg` 的 local key 为其 scene object key。匿名 geom 无法按名称
选择，不通过 link 名或名称前缀推断 geom 归属。

`GeomPairCollidingQuery(selection=GeomCartesianSelector(first=GeomSelector(...), second=GeomSelector(...)))`
在构建期按 first 外层、second 内层顺序生成笛卡尔积，输出保持 `(N, P)`。精确 engine 配对使用
`selection=GeomPairSelector(pairs=((a, b), ...))`，保留声明的配对顺序。所有权校验及配对只在构建期执行，数值 termination 仍接收
碰撞 Tensor。查询不额外筛除 visual-only geom，任务应明确选择实际所需的碰撞目标。

### Geom/site 集合、sensor 与接触力选择

`LinkSelector` 与 `GeomSelector` 的 `names` 为 str 时，model/read/write 的数值结果和写入 buffer
均不带目标轴；tuple 保留目标轴，单项 tuple 不压轴。编译器 typed hook 直接接收 str 或有序 tuple，
不提供第二套集合解析入口。例如名义质量为标量 Tensor 或 `(L,)`，link 惯量为 `(6,)` 或 `(L, 6)`；
实时 geom 位置为 `(N, 3)` 或 `(N, G, 3)`，参数 Write 的 buffer 遵循同一规则。
`GeomPositionQuery`、`GeomQuaternionQuery`、`GeomLinearVelocityQuery` 使用 `GeomSelector`。
`SitePositionQuery`、`SiteQuaternionQuery` 使用仅支持集合的 `SiteSelector`，输出分别为
`(N, S, 3)`、`(N, S, 4)`，单项集合也不压轴。
两种 Selector 默认 `entity="robot"`；`SiteSelector` 与 `GeomSelector` 使用相同的 local names、patterns
和 `preserve_order` 规则，省略 names/patterns 选择实体内全部命名目标。显式 `entity=None` 时必须提供
精确 engine names，不支持发现或 patterns。定义模块分别为 `motrix_env_core.sim.selection.geom`
和 `motrix_env_core.sim.selection.site`，不从 selection package initializer 重导出。
`SensorValuesQuery(selection=SensorSelector(names=(...)))`
按声明的 engine sensor 顺序拼接值；`RaycastCameraImageQuery(selection=SensorSelector(names=...),
field="depth")` 选择单个 engine sensor，`field` 只是非目标的输出选项。

`LinkNetContactForceQuery(selection=...)` 接受 `LinkSelectorBase` 的具体选择器：
`RootLinkSelector` 与 `names` 为 `str` 的单目标 `LinkSelector` 输出 `(N, 6)`，集合形式的 `LinkSelector` 输出 `(N, L, 6)`，
集合只有一项时也不压缩轴。`LinkSelector` 的 `exclude` 在构建期过滤已解析的 link 名：
含 regex 元字符的项按 `re.search` 匹配，其余为精确名；过滤后为空报错。
声明属性 `LinkSelector(...).net_contact_force` 等价于显式构造该 Query。
这是实体 link 集合的关系选择，不是 body 根集合选择。
全场 `DofPositionQuery()` / `DofVelocityQuery()` 无 selection。
所有 Write 必须显式提供相应 selection，不提供原始 joints/links/geoms/bodies/actuators 参数，
也不提供隐式目标默认值或兼容原始入口。compiler 的具体名称 tuple 仅为内部 typed SPI。

### MDP 构建期模型依赖

MDP 数值函数与用户 term 工厂都不手动解析模型。目标由 JointSelector、LinkSelector、
RootLinkSelector 与 BodySelector 表达，实时 Query 和模型属性 Input 在框架中统一解析绑定。RootLinkSelector
的 position/quaternion/linear_velocity/angular_velocity 为单 link 信号；LinkSelector 的 str 形式同样为单 link 信号，
tuple/集合形式保留 L 轴。BodySelector(entity) 表达 body 级初始状态与写入目标，`.root` 返回 RootLinkSelector；
`BodySelector(entity=None, names="engine_root").root` 返回标量 LinkSelector；tuple 则返回集合 LinkSelector。
engine 选择的 `.root` 保持 str/tuple 基数，不隐式取第一项。根 link 选择器只用于实时信号，不提供默认状态或写入。
BodyJoint*Query 使用 `selection=BodySelector(...)`，保留 articulated DOF 而不退化为单 DOF query。
InitialBasePositionQuery、InitialBaseQuaternionQuery 与 InitialBodyJointPositionQuery
均使用 BodySelector；`body.default_position` / `body.default_quaternion` 分别声明无环境轴的初始
世界位置与 xyzw 四元数，标量选择为 `(3,)` / `(4,)`，tuple 选择为 `(B, 3)` / `(B, 4)`。
Action 配置通过 `ActionCfg.simbinding: dict[str, SimModelDeclaration | SimDataQuery | SimWrite]` property 唯一声明模型 Input、实时 Query 与显式 Write，默认返回 `{}`，可按配置字段生成。框架在模型编译前读取、复制并校验一次各配置的声明快照（非空字符串 key 与合法叶子），收集直接声明的 ModelQuery 并编译模型，不构造 Action runtime 探测依赖。编译后先正常调用 command 的 `cfg(ctx)`、物化指标并验证 kernel-data，再调用一次 `ActionCfg.__call__(ctx: BuildContext) -> ActionTerm`；此时 `ctx.actions` 为空，`ctx.commands` 完整。随后向 runtime 绑定模型 leaves、读取 `action_space` 并分配公共两帧 raw history，最后绑定 read/write views。`ActionTerm` 与 `FuncActionTerm` 均不接受 `simbinding` 构造参数，也不持有声明属性，只持有绑定结果 `self.sim: dict[str, torch.Tensor]`；绑定后 key 固定，term 只读输入或原地写声明的输出，不修改映射结构。不添加 `FuncActionTermCfg`、第二套声明或兼容入口。框架在环境构建时从函数式 params 与已捕获的 Action 快照收集 ModelQuery 并按声明值去重，不创建 runtime；收集与绑定复用同一份 Action 快照，不再读取 property。CommandManager 直接调用 `cfg(ctx) -> CommandTerm`，不向配置注入 kwargs；EventManager 直接调用 `cfg(ctx)`。函数式事件的 params（含函数默认值）在模型编译前递归收集 Input、Query、Write 声明，不提前执行自定义 event 工厂。诊断路径、解析和构建内共享缓存由框架负责。
BuildContext 不持有解析缓存或提供 resolver，不返回完整模型包装。
InitialBasePositionQuery、InitialBaseQuaternionQuery 与 InitialBodyJointPositionQuery
表达无环境轴的初始状态 Tensor。普通 SimModelDeclaration 只读取已编译模型元数据，
不提供额外查询依赖协议。框架在 Manager 环境构建时仅收集函数式 params（含嵌套 Mapping 与函数默认值）
和 Action simbinding 构建快照中直接声明的 ModelQuery，并按声明值去重；不遍历普通 Input 的依赖，
不构建递归依赖图，也不在运行期访问 backend。Command 配置在模型编译后返回完整 term，
不参与编译前依赖收集；框架不提前调用 cfg 探测返回值，也不自动补编译 ModelQuery。
具体模型查询实现 `ModelQuery` 编译协议，并经基类继承 `SimModelDeclaration[T]` 解析协议：例如 `ActuatorKpQuery(selection=ActuatorSelector(...))`、
`LinkMassQuery(selection=LinkSelector(...))`、`GeomFrictionQuery(selection=GeomSelector(entity=None, names=...))` 明确表达对象和属性，返回类型由
声明类型确定，不使用任意 key 或调用方填写泛型的 metadata 门面。模型编译器将预声明的
Query 按值关联到编译结果，`resolve` 只读取这一关联；不触发 backend 查询、不自动补声明，
未预声明的对象/属性构建期报错。
`JointPositionLimitsQuery(selection=...)` 显式编译所选单自由度关节限位，返回 `(J, 2)` Tensor，第 0 列为下限、第 1 列为上限。具体 Query 和模型派生输入共享一个输入基类，不为每个 Query 再包同义 Input。
结构元数据不作为数值参数自动绑定；数值 term 自动模型输入绑定允许 Tensor
或合法 kernel-data（例如 HeightFieldGrid），必须标注对应具体类型，不接收任意 Python 对象。
ActionCfg 在 `simbinding` property 中、函数式 term 在 `params` 中预声明需要 backend 数据的输入及其编译依赖。
ObservationTermCfg、RewardTermCfg、TerminationTermCfg、EventCfg 不提供 model_inputs，由框架直接调用
`cfg(ctx)`，不经过 build_term。它们将模型 Input 放在函数式 params 或 native 数值参数中，
由框架收集与绑定；需要 backend ModelQuery 的数值输入必须通过函数式 params 在模型编译前
预声明，或直接声明在 Action simbinding 中。普通 Input 可在 native 数值参数中读取模型既有元数据，
无需额外 backend 查询时模型编译接收空查询集合。Manager 不提供环境级查询登记表，框架不提前执行数值工厂探测返回参数。
环境持有唯一的已解析模型输入表，供 Action 与数值 term 共享；
model-free 构建只有实际请求模型输入时才报错。
不以完整 SimModel 作为输入返回，也不建立第二份元数据门面。
工厂若只把解析值原样交给数值 dispatch，应改用函数式 `params` 中的 `SimModelDeclaration`，
由框架直接收集依赖与绑定结果。例如 feet-phase reward 直接将
`TerrainHeightQuery(selection=GeomSelector(entity=None, names=ground_geom))` 放入 `params["heightfield"]`。该声明定义在
`motrix_env_core.sim.model`，继承 `SimModelDeclaration[HeightFieldGrid]` 解析协议，
不为传递网格增加同义 Input 包装或 `model_inputs()` 中转。`HeightFieldGrid` 与
`heightfield_lookup` 定义在 `motrix_env_core.sim.terrain`，网格为只读、无环境轴的共享
sim 模型事实；网格 Tensor 与 lookup 结果均为 float64，水平 plane 使用常数高度。
模型配置声明 ground geom，backend 自动识别水平 plane 或 world-aligned height field，
不让数值层读取 `ctx.model` 或选择地形类型。当前 MotrixSim 按静态根地形的 `local_pose`
解释坐标，不支持任意旋转 height field 或合成父 link 世界变换，详见[地形高度数据](terrain-data.md)。
walk state reset 同样在 `params["heightfield"]` 中直接声明该 Query，并独立绑定初始位置、
初始四元数和初始关节位置（`joints.default_position` 声明 `InitialJointPositionQuery`，不是命名 `"default"` key pose），不组装整体参数 Input。仅为生成 Body 写目标取得名称的
reset 直接声明 `BodySelector(...).write`，不注入名称字符串。相对关节观测在配置工厂中创建完整的
`FuncObservationCfg`，把指定命名 key pose 的 `JointValuesBinding` 与同一 Selector 的位置 Query
直接放进 params；不在 term 构建时再次访问 robot 配置，也不以初始姿态替代指定参考姿态。
`SimModelDeclaration` 只读模型事实，不修改模型或名义 Tensor；组件专用的派生数据由消费组件持有。
Action 使用 `simbinding` 中的模型 Input 构造其自有索引或状态；
Command 配置直接根据已声明的 scene robot 配置构造 term；Event 在 `params` 中声明模型 Input，由框架统一绑定。
仅传递名义值时直接使用具体 `ModelQuery`（继承 `SimModelDeclaration`），绑定模型编译结果，
不添加同义准备层或实时 backend 查询。例如关节参数、actuator force range 与 contact response
随机化直接绑定相应 Query。JointArmatureQuery、JointDampingQuery、JointFrictionLossQuery
只接受 JointSelector；LinkInertiaQuery 只接受 LinkSelector；GeomContactResponseQuery 与
GeomContactImpedanceQuery 只接受 GeomSelector，均通过 `selection` 声明，不接受原始目标 tuple。惯量直接使用普通 `FuncEventCfg(func=randomize_link_inertia, params=...)`，
在 `params` 中唯一声明 `nominal: links.inertia`、`output: links.write.inertia`、`log_range` 与 `shear_range`。
`randomize_link_inertia` 每次触发时从只读名义惯量转换 second moment、校验物理有效性与采样数值边界，
再采样与写入。派生数据只属于本次调用，不缓存或使用初始化钩子，不修改借用的名义 Tensor，
不手工解析 Input，也不为 `EventCfg` 增设 `model_queries()`。模型 Query 直接放在消费者的参数树中，
不为 walk reset 创建替代参数包或派生输入准备层。


CommandManager 在模型编译后直接调用 `cfg(ctx) -> CommandTerm`，随后物化指标并验证
kernel-data；不解析配置返回的 Input，不向配置 kwargs 注入，也不递归绑定 term 的 Tensor 字段。
配置返回时所有 Tensor 字段均为真实值，不能使用模型声明占位。无需模型的配置照常支持 model-free
构建。Command 配置的 `simbinding` property 只声明实时 Query，不接受模型 Input 或 Write；工厂不得读取
`ctx.model`、手动调用 Input/Selector 的 resolve 或框架内部 resolver。

WBT 配置根据 `robot.key_pose.joint_names` 经 scene prefix/suffix 得到的 engine 名，校验
`cfg.command_cfgs()["motion"].joint_names` 与该配置轴完全一致；按对应 local 名加载真实 clip、构造 sampler，
直接分配 `(N, 2 * motion_J)` command 与其他状态缓冲并返回完整 term。每次构建独立拥有
sampler 和状态，不通过模型输入缓存持有这些资源。模型编译器保证 key pose 覆盖所有 body joints，
但会将姿态排列到 backend 的 body joint 轴，因此不保证两种轴相同。WBT 不要求 compiled body
joint order 等于 motion order；reset 的位置、速度 Write 与限位 Input 通过同一个显式 local 名称
Selector 保持 motion 列顺序。Action 以 actuator target joint 映射姿态；reward/observation 的
模型常量与实时 Query 各自共用 Selector，不从 clip 列号猜测模型列号。无需新增 BuildContext
结构元数据门面或构建生命周期钩子。实时查询由 command 配置的 `simbinding` property 按配置字段（WBT tracked names、navigation root）生成，框架绑定到
`self.sim` 的全批视图，`update(self, ctx)` 直接读取；构建职责不移入 update。

`LinkMassQuery(selection=LinkSelector(...))` 直接选择 link 的名义质量，不另声明 body 范围。
实体内 names/patterns 使用 local link 名；精确 engine 目标使用 `entity=None`。
str 选择返回标量 Tensor，tuple 返回按选择顺序排列的 `(L,)`；Query 与 Write 复用同一选择声明。
它不持有随机化范围、base 索引或派生策略。walk 的任务配置工厂分别声明非基座质量缩放与
基座质量偏移的 Query/Write；两项路由互不重叠，COM 随机化只声明基座。
状态 reset 始终单独声明六项状态 Write，随机化事件各取所需的名义事实、范围与输出；
禁用或退化范围不登记 Write，kp/damping 的显式全 scene Query/Write 保持其原有轴。

### 声明式 reset 输入与写入目标

`JointPositionWrite(selection=joints)` / `JointVelocityWrite(selection=joints)` 接受同一个
`JointSelector`，写入列顺序与 `joints.default_position` 的构建期常量一致。精确 engine 关节同样
通过 `JointSelector(entity=None, names=(...))` 声明。位置、姿态及线/角速度的 `Body*Write` 只接受
`selection=BodySelector(...)`；实体选择解析为单个 body 根名，
实体根和 str names 的写入轴为 `(K, D)`；`BodySelector(entity=None, names=(...))` 按显式 engine 根名顺序
选择集合，保留 `(K, B, D)` 写入轴。写入声明直接持有 BodySelector，不接受其他选择器，也不隐式压缩 tuple 轴。
`body.write.position/quaternion/linear_velocity/angular_velocity` 分别声明 floating body 的位置、
姿态及线/角速度写入；`body.write.kinematic_position/kinematic_quaternion` 显式声明 kinematic body
位姿写入，不根据实体类型隐式切换。
实体内单自由度关节写入使用 `JointPositionWrite(selection=JointSelector(entity))` 与
同选择的 `JointVelocityWrite`。这不是完整 articulated 坐标写入；`BodyJointPositionQuery` /
`BodyJointVelocityQuery` 仍保留多自由度关节的完整位置 / 速度坐标，不能将其布局视为每关节一列。
file-only Direct 场景在构建期显式声明 `BodyJointNamesQuery(selection=BodySelector(entity=None, names=engine_body))`，随其他
ModelQuery 一起传入 `compile_model`，再解析一次有序 engine 关节 tuple，交给具名 Write：

```python
from motrix_env_core.sim.model import BodyJointNamesQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import JointPositionWrite, JointVelocityWrite

names_query = BodyJointNamesQuery(selection=BodySelector(entity=None, names="torso"))
model = backend.compile_model((names_query,))
joints = JointSelector(entity=None, names=tuple(names_query.resolve(model, context="task setup")))
reset_program = backend.compile_writes(
    {"position": JointPositionWrite(selection=joints), "velocity": JointVelocityWrite(selection=joints)},
    reset=True,
)
```

`BodyJointNamesQuery` 不含 floating base，并拒绝多自由度关节；它返回构建层结构信息，
不自动绑定到数值回调。已有其他模型依赖时在同一次编译中共同声明，不再次编译来补查名称。
Manager 实体任务直接使用 `JointSelector`，不在 term 工厂中手动解析名称。
Write 的 `compile_with` 在 compiler 持有的 `entity_map` 上解析选择，typed hook 只接收
名称、有序具体目标及静态参数，不接收整个 Write 对象。每项声明保留独立写入 buffer；
相同或重叠目标不合并为共享输出，冲突由 backend 编译期检查。参数写入和 reset 的失效通知
仍由公共 `compile_writes` 包装，不改变 effective-parameter 刷新语义。

普通 reset 可用 `FuncEventCfg(func=..., mode="reset", params={...})` 直接绑定 Tensor Input
与这些写入声明，不需要为了取得关节名、默认关节位置或初始基座姿态再写一层 `model_inputs()`
工厂。`params` 的嵌套字符串 key Mapping 可同时包含 Input、Query 和 Write 叶子，例如
`{"defaults": {"position": body.default_position}, "writes": {"position": BodyPositionWrite(selection=body)}}`。
函数使用 `(ctx, env_ids, *, defaults: Mapping[str, torch.Tensor], writes: Mapping[str, torch.Tensor])`，
没有固定第三个写入参数；参数名 `writes` 或 `sim_writes` 都无特殊注入行为。
自定义 EventCfg 返回的 EventTerm 也按完整 args/kwargs 参数树统一收集写入一次。
Query 绑定全批 N 行快照，reset Write 绑定紧凑 K 行 buffer；仅 event
允许 Write 叶子，其他函数式 term 的 Map 只接受输入和静态值。省略参数的默认值也在构建期绑定，
嵌套参数中直接声明的 ModelQuery 在模型编译前收集；写入依赖由 SimWrite 声明表达，无需额外依赖 decorator。
普通配置工厂仅根据 robot 配置与静态开关组装声明，不接收模型注入。

### 按名称绑定关节标量

`JointValuesBinding(selection=selector, values=mapping)` 将名称到标量的配置绑定为 `(J,)`
float32 常量，`values` 的 key 为 entity-local 关节原名，不是 engine 名，顺序完全由同一个
Selector 决定；scene prefix/suffix 不改变这些 key。构造时复制 mapping 为按名称排序的不可变
键值 tuple，使声明可哈希且不受原字典后续修改影响；映射插入顺序不影响声明等价性。
该 frozen 声明的自定义构造仅在初始化中写入规范化字段，不在 post-init 中绕写配置。
解析时必须覆盖全部选中关节，缺项带 term 参数上下文报错，允许未选中额外项，不提供隐式默认值。
绑定时在当前作用域的默认设备上创建 float32 Tensor。结果只依赖传入值与实体名称映射，不依赖初始姿态，不创建环境维度，也不在 step 中对齐。
负值是通用标量映射的合法输入；pose reward 自行检查权重非负。pose reward 的函数式 params 使用同一
Selector 声明默认姿态、权重与实时位置，不直接读取模型或重复维护轴排序。

### Actuator 选择与独立属性

`ActuatorSelector(entity="robot", names/patterns=...)` 使用 actuator 的 entity-local 原名，
不是 target joint 名；顺序与错误规则和其他集合 Selector 相同。`EntityNames.actuators` 保存实体
拥有的 actuator 名称映射，scene 中未归属该实体的 actuator 不会进入其选择范围。

`actuators.ctrl` 声明实时控制值 `(N,A)`，`actuators.write.ctrl` 声明同序控制输出。
`ActuatorCtrlQuery` 仅接受 `selection=ActuatorSelector(...)`；显式 `entity=None` 时按 engine 名选择，
省略 names/patterns 则保持全 scene canonical actuator 轴，不回退到 entity-local 名称。
`CtrlTargetsWrite(selection=actuators)` 使用同一选择；无参数 Query/Write 不隐式选择控制目标。
显式 `ActuatorSelector(entity=None)` 的全场控制读写在零执行器场景保留 `(N, 0)`，
不因此允许任意 `names=()` 的空精确选择。Selector 及其属性只创建声明，不进行执行期写入。

`BodyJointQuery` 仅接受 `BodySelector`；`LinkQuery` 接受 `RootLinkSelector` 或 `LinkSelector`（`names` 为 `str` 时单目标无轴）。
Root selector 返回单 link 信号，不保留 link 轴；集合 selector 即使只有一项也保留 link 轴。
`RootLinkSelector(entity)` 只选择实体根；对于 file-only 场景，`LinkSelector(entity=None, names=engine_name)` 指定精确单 link，
`LinkSelector(entity=None, names=engine_names)` 显式指定集合，不支持省略 names 或全场 pattern 搜索。
非空 entity 始终按原有 entity-local 规则解析，不接受 engine 名 fallback。

名义模型属性拆成 `default_kp`、`default_damping`、`range`、`force_range`，不提供 `.specs`
大包。gain/damping 返回 `(A,)`；范围返回 `(A,2)`，无界范围表示 `(-inf,inf)`。
`.range` 声明通用 `ActuatorControlRangeQuery`，读取任意 actuator 类型的控制范围；
`ctrl_range=None` 时返回 `(-inf,inf)`，不要求 POSITION 类型。它们返回 `sim.model` 中实现 `ModelQuery`（继承 `SimModelDeclaration`）的 canonical
`ActuatorKpQuery`、`ActuatorDampingQuery`、`ActuatorControlRangeQuery`、`ActuatorForceRangeQuery`，
构建期按选中顺序绑定，无环境轴，不等于物理 override 后的实时参数读回。
名义 gain 由 backend 按字段查询编译；选中的 actuator 缺少该
属性时带参数路径报错，不填零。同场景未被选中的 motor 不会阻止 position actuator 的 gain 读取。

`ActionCfg.actuators: ActuatorSelector | None` 默认为 `ActuatorSelector("robot")`，省略名称时选择 robot 实体全部 actuator；`None` 表示不保留执行器路由。配置不提供 `actuator_names`。Selector 使用 entity-local actuator 名，不是 target joint 名；框架保留未知、重复和跨 action 路由重叠校验。写入由 ActionCfg 的 `simbinding` property 显式声明，不从路由隐式生成。

`FuncActionTerm` 从 `motrix_env_core.manager.actions` 导入，必需 `action_space`，可选 `process=None`、`reset=None`，不接收 `params` 或 `apply`。普通同步函数签名为 `process(actions: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None`、`reset(env_ids: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None`；空间函数为 `space(sim: Mapping[str, torch.Tensor]) -> gym.spaces.Box`，也可直接提供 Box。`Mapping` 从 `collections.abc` 导入。process 接收借用的只读当前策略动作与 runtime sim 映射，直接原地填写声明的 Write Tensor，不得原地修改 actions；空间函数在 read/write views 绑定前只读取模型 leaves。依赖只由 ActionCfg 的 `simbinding` property 声明，runtime 仅持有 `sim` 绑定结果。此入口不要求 runtime 子类、State 或 initializer。

`JointPositionActionCfg.__call__(ctx: BuildContext)` 创建具体 `JointPositionActionTerm`。普通模式的 `simbinding` 声明 `ctrl_range`（`self.actuators.range`，即 `ActuatorControlRangeQuery`）与显式 `ctrl`（`CtrlTargetsWrite`），不声明 joint limits、kp 或 force range。`use_default_offset=True` 时额外声明 `default_position=ActuatorJointPositionQuery(selection=cfg.actuators, key_pose="default")`，仅表达模型姿态事实；False 时不声明姿态依赖。effort-normalized 模式额外显式声明 `self.actuators.default_kp` 与 `self.actuators.force_range`。模型结果都按选中 actuator 顺序排列，default_position、kp 为 `(A,)`，范围为 `(A,2)`，不是按 body joint 顺序排列的大包。

模型 leaves 绑定后的首次 `action_space` 访问在具体 action 内生成 `self._offset` 并推导保存 `self._scales`，缓存空间；后续访问与每步执行不重新推导。`use_default_offset: bool = True` 时借用已绑定的 `default_position` Tensor，忽略标量 `offset`，不再次 resolve；False 时按 `ctrl_range` 的执行器行数、dtype 和 device 将显式 `offset: float = 0.0` 广播为 `(A,)`，不要求 default key pose，也不读取其值。普通 scale 使用 `torch.full_like(self._offset, action_scale)`。派生 offset、scale 不放入 key 固定的 `self.sim`；只读 `action_offsets`、`action_scales` 属性向 deploy 提供绑定后的策略参数。`_process(actions)` 计算 `actions * self._scales + self._offset`，再按 actuator `ctrl_range` clamp，不按 joint limits clamp。
`ActuatorJointPositionQuery` 按所选 actuator target joint 编译请求的命名姿态；目标必须是单自由度关节。
默认模式缺少目标或指定 pose 时带参数路径报错。只编译请求的姿态事实；
命名 `"default"` offset 不使用初始状态 Query，为 reset 选择其他 `init_key_pose` 不改变该 offset。

Actuator 名义字段 Query 统一只接受 `selection: ActuatorSelector = ActuatorSelector()`，
默认选择 robot 实体；显式 `ActuatorSelector(entity=None)` 按 engine 名选择全 scene，
全部名义字段均支持 names/patterns 与省略名称的全选，不接受公开 `actuators` tuple。
`ActuatorTypeQuery` 同样定义在 `sim.model`，返回结构元数据 `tuple[ActuatorType, ...]`，
不自动绑定数值回调。模型不保存 ActuatorSpec、SimModel/body actuator 大包或 gain maps；
ActionManager 仅持有有序 engine 名 tuple 路由。
这些 Query 必须直接在函数式 params、Action simbinding 快照或 Direct compile_model 查询列表中声明，
不经同义 Input 包装，不隐藏依赖，也不自动补编译。
`ActuatorJointPositionQuery` 必须在编译前直接声明，按选择顺序编译命名姿态 `(A,)`。
缺少关节目标或 pose 明确报错，不从未声明的 body pose 隐式派生。
`ActuatorControlRangeQuery` 只读取原始名义控制范围，`ctrl_range=None` 时返回 `(-inf, inf)`，不校验 POSITION 类型或要求范围已定义。位置 action 在两种模式下都直接绑定 `self.actuators.range`，不额外声明类型或范围校验依赖，也不新增结构元数据 Input。
缩放及其必要物理校验由 action 负责：action_scale 必须有限且为正；普通模式填充 action_scale，不读取 gains 或 force limits；effort-normalized 模式使用 `action_scale * max(abs(force_range)) / kp`，要求有限 force range 及正 effort limit，零 kp 对应零 scale。Input 只返回原始名义模型属性，不承担动作策略推导；数值 sim key 仍为 `ctrl_range`。

需要关节限位的 reward/reset 直接声明 `JointPositionLimitsQuery(selection=joints)`
或 `joints.position_limits`，绑定单个 `(J, 2)` `position_limits` Tensor。数值函数通过
`position_limits[:, 0]` / `position_limits[:, 1]` 读取下限 / 上限，不使用分离的上下限 Query，
不依赖 action state 或 action sim。
G1 walk deploy 仍要求解析后的 action offset 等于 `RobotSpec.default_joint_position`，artifact schema 不增加任意 offset 字段。

## 验证与性能

selector 单测覆盖完整匹配规则和两个不同实体/模型顺序；与精确 query 比较有序布局，
按信号请求和去重。实际 G1 Manager 测试覆盖 observation/reward 参数绑定、Tensor identity、
初始化/step/乱序选行 reset/全量 reset，精确 query 和选择 query 的实际读回一致。
CPU fullgraph Inductor 对照直接 query 和输入降低两条路径，检查原地刷新后不重编译。

性能验收按等价配置单独记录 read、observe、evaluate 与 env.step，不能只用物理主导
的总耗时声称零回退。记录启动缓存状态、图数、生成 kernel、物理 read fields、arena 与 strides。
不同 backend 的完整任务数值/速度等价不在本次证明范围；selector 本身只消费 backend-neutral
metadata，支持范围和跨 backend 顺序限制如上。

### 输入绑定原型实测

以下记录来自采用原型观测执行器时的等价输入绑定 A/B，不是当前上游公共后处理与初始化流程的
重新测量；仅用于说明当时两种输入声明没有新增 read/layout 成本，不作当前版本吞吐保证。

Python 3.10、Torch 2.12.0+cu130、MotrixSim 1.0.1.dev143439+nightly，Ryzen 9 9950X。
G1 dance 保留原 action/command/reset，但以相同四关节位置/速度 observation 和 reward
替换数值项；只切换精确 query 与 Input 声明，数值函数完全相同。每组 warmup 100 步，
read/observe/evaluate 各测 1000 次，step 测 500 次，按 raw/input/input/raw 交错两轮。
表为两轮中位数的平均值，单位 ms；这是环境微基准，不是训练吞吐验收。

| N | 路径 | read | observe | evaluate | step |
|---|---|---:|---:|---:|---:|
|1024|精确 query|0.179856|0.028288|0.114611|15.389565|
|1024|SimStateInput|0.183858|0.027597|0.114495|14.073769|
|4096|精确 query|0.902963|0.042041|0.223593|44.734531|
|4096|SimStateInput|0.894362|0.048125|0.244014|43.797052|

两路径均为 9 个物理 query fields、4 个编译图、57 个 generated kernels；arena 分别为
1,654,784 / 6,619,136 bytes，term 输出 strides 相同，稳态测量期间编译图数不变。
因此没有额外物理读取、buffer 或结构性代码生成成本。4096 的 observe/evaluate 测量
仍有微秒级回退与运行波动，不能把相同图数或 step 改善当作严格零性能退化的证明。
首次 raw 启动约 8 秒，后续多为缓存命中，启动时间不用于路径优劣结论。

与 [term 自声明 query](./term-required-queries.md)、[SimBackend 设计](./sim-backend.md)
共用数据所有权与刷新语义，没有新的 reset/final observation 生命周期。
