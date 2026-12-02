# ReadProgram 读侧编译设计

## 摘要

读侧只有一个编译入口和一个运行时产物：`SimBackend.compile_reads(queries) -> ReadProgram`。
框架负责 query 的配置级解析和 key 校验；backend 负责 simulator handle 解析、physical memory planning、相等 query 的去重、
logical view 和 full/partial execute。

Manager task 的 query 来源（任务 `queries.data` 与 term 的 `SimDataQuery` 参数）见
[Manager Task API](./task-authoring.md)；整体 simulator 边界见
[Manager SimBackend](./sim-backend.md)。

## 有效物理参数与名义模型参数

`sim.model` 中的 `ModelQuery` 返回编译期名义参数；`sim.read` 中的 `ActuatorKpQuery`、`ActuatorDampingQuery`、`GeomFrictionQuery`、`LinkMassQuery`、`LinkCenterOfMassQuery` 返回逐环境实际有效参数，包括已生效override。同名model/data query必须从各自定义模块导入，不能混淆默认值与有效值。

Observation factory可以把data query直接作为`ObsTerm`静态参数，由既有编译流程解析成稳定tensor视图；归一化基准在构造时从名义model query或明确配置取得。ResetTerm仅负责采样和写入，不作为其他manager的共享状态入口。MotrixSim缺少对应native compiled query时，由backend adapter通过公开参数getter填充预分配读arena，遵守full/partial execute和固定目标顺序；不是通过任务自己的采样缓存冒充实际值。Host getter不是native零拷贝：2048world每次回读62个对象约2.1ms，因此由core统一管理有效参数读缓存。可被override的参数查询继承`OverrideParameterQuery`，参数覆盖写入继承`ParameterOverrideWrite`；core按这两个语义类别协调缓存，不枚举具体query或write类型。参数查询读取当前实际生效值，未设置override时读取默认生效值。core的`SimBackend`基类持有逐world失效版本；`compile_reads`区分动态状态和有效参数，调用具体backend的`_compile_reads`生成实时回读程序，并仅包装参数程序以按版本刷新。实际getter结果保存在原生读程序的稳定arena中，core包装器保存各读取者自己的已读版本，不复制arena；首次或dirty行读取时才回读，普通动力学step不使这些静态参数失效。具体backend与原生读写compiler不接收或传递缓存对象。

core的`SimBackend.compile_writes`为参数写入和reset程序附加失效通知；执行后使对应world失效，即使原生写入失败也失效，因为可能已部分生效。消费者通过`compile_writes`获取程序，`write_compiler`仅作为生成原生计划的backend SPI。下次read从native读取**实际生效值**而非复制write输入，保留引擎拒绝非法值的语义。多读程序各自比较版本，不因一个程序刷新而掩盖其他程序尚未刷新；partial read只刷新选中dirty行，不改变未选行。直接使用native setter绕过backend时，调用方须显式通知backend失效。独立低层读程序未接入backend版本源时保持每次实时getter行为，不引入全局对象registry。

Reset失效不等于缓存强行恢复名义值：MotrixSim1.0实测reset会恢复摩擦/质量/COM，但保留KP/KD覆盖，因此缓存统一在reset后回读native，不能用名义值覆盖它。任务若需固定world startup参数仍按reset write明确回写。

2048world实际Hand2默认62getter微基准（同实例、顺序运行300次）：live每次约1.611ms，缓存clean读取约0.00179ms，输出一致；首次/dirty回读仍付getter成本。此数值仅是参数读程序，不代表整环境或训练吞吐提升同样倍数。

## 1. 数据流与责任

```text
cfg.queries.data + term args 中的 SimDataQuery
  -> ManagerEnv 构造期合并（_merge_query_declarations）
  -> SimBackend.compile_reads
  -> ReadProgram
  -> ManagerContext.sim / term 参数视图
```

| 组件 | 职责 |
| --- | --- |
| `SimDataQuery` | 描述 backend-neutral 的固定 simulator quantity |
| `resolve_sim_queries` | 校验 key、解析 `lambda cfg:` 等 config-level resolver |
| core `SimBackend.compile_reads` | 区分动态/参数查询，组装实时读取与缓存刷新 |
| backend `SimBackend._compile_reads` | 解析名称、规划 physical storage、去重并创建原生 program |
| `ReadProgram` | 拥有 authoritative storage，刷新 full/partial rows，提供 stable views |
| `ManagerContext.sim` | 为 compiled term 提供固定 literal-key 的 lane-local 输入 |

Term 不持有 backend handle，也不在 step 中创建或执行 query。

## 2. ReadProgram 服务面

```python
class ReadProgram(abc.ABC):
    arena_bytes: int
    keys: tuple[str, ...]

    def query(self, key: str) -> SimDataQuery: ...
    def view(self, key: str) -> np.ndarray: ...
    def execute(self, env_ids: np.ndarray | None = None) -> None: ...

    @property
    def inputs(self) -> Mapping[str, np.ndarray]: ...
```

不变量：

- `keys` 包含所有声明 key，包括共享 physical storage 的 alias；
- `view(key)` 返回稳定的 logical view，首维是 `num_envs`，dtype 为 `float32`；
- exact-equal queries 可共享同一个 physical region 和 view object；
- authoritative arena 为 program 私有，`execute` 是唯一写者；
- partial execute 只刷新传入的 environment rows；
- trailing shape 和 strides 直接由 logical view 暴露，不维护第二份 layout 描述。

## 3. Query 声明

```python
@configclass
class MySimQueriesCfg(SimDataQueriesCfg):
    robot_dof_pos: BodyJointPositionQuery = ...
    tracked_body_pos: BatchLinkPositionQuery = ...
```

字段名就是 compiled query key。rename key 是 compiled interface 变化，必须同步修改 `ctx.sim["key"]` 消费者。
一个 key 只能有一个 logical query；完全相等的不同 key 可以由 backend 折叠为一次 physical read。

Query 支持 config-level resolver，例如根据 `scene.objs.robot` 解析最终 link/joint names。resolver 只在 composition/compile 阶段执行，
program 和 kernel 不保留 callable。

## 4. Term required queries

声明来源有两处：任务 `queries.data` / `queries.model`，以及 reward/termination/observation term 参数中的
`SimDataQuery` 对象。Manager 在 backend 编译前合并它们：

- 任务显式声明的 key 由任务拥有；
- term 参数中的 query 按相等去重，登记为合成 key；
- 同一 key 下不相等声明构造期报错；
- 相等声明折叠为一条声明、一次 physical read；
- data query 进入 read program；model query 在 term construction 时解析为静态参数。

具体协议和限制见 [Term 自声明 Sim Query](./term-required-queries.md)。

## 5. Backend 实现步骤

1. 实现 `SimBackend._compile_reads`，接收 core 分派的声明集，提供无缓存的实际回读；
2. 使用 backend-specific typed resolver 将 query 转为 simulator indices/handles 和 logical shape；
3. 对 exact-equal declarations 建立 canonical physical operation 和 key aliases；
4. 分配 program-owned arena，建立每个 key 的 view、query metadata 和 stride 信息；
5. 实现 full execute 与按 `env_ids` 的 partial execute；
6. 添加 unknown name、unsupported query、shape/layout、view identity 和 full/partial read 测试。

Resolver 只能返回后续 physical planning 所需的 backend-private resolved query，不得把 simulator object 暴露给 frontend 或 kernel。

## 6. 诊断与验收

构造/编译期应明确报告：非法 key、bare query、unknown body/link/sensor/geom、unsupported query、dtype/shape/layout 不匹配以及
`ctx.sim` literal key 不存在。测试至少覆盖：

- query key 和 config resolver 校验；
- exact-equal query 的 physical deduplication；
- stable logical view identity、shape、stride 和 dtype；
- full execute 更新全部 rows；
- partial execute 只更新指定 rows；
- compiled term 通过 `ctx.sim[key]` 读取 snapshot；
- import core/manager 不加载具体 simulator。
