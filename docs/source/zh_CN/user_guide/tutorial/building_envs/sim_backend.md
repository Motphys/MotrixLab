# SimBackend：与仿真器解耦

`DirectRLEnv` 与 `ManagerBasedRLEnv` 的所有仿真交互都通过 backend 中立的 `SimBackend` 接口完成
（即环境持有的 `self.sim`）。具体仿真器类型不会跨越 core 边界——同一份环境代码可以运行在
任何实现了该接口的后端上。

## 编译三类程序

环境在构造阶段对 `self.sim` 编译三类程序，之后每步只做轻量的 buffer 写入和 `execute()`：

- `compile_model(queries)`：模型查询，即不随仿真变化的结构信息（执行器列表、关节限位等）。
- `compile_reads(queries)`：仿真数据读取程序（关节位置、速度、link 位姿等），
  每次 `execute(env_ids)` 批量刷新，读取结果按声明时的 key 索引。
- `compile_writes({name: SimWrite})`：由 backend 编译的写入程序。控制目标用 `CtrlTargetsWrite`；
  重置写入（初始位姿等）传入 `reset=True`。写入时先填 `buffer(name)`，再 `execute(env_ids)`。

两类工作流的分工：`DirectRLEnv` 在自己的构造函数中编译这些程序
（见[编写 DirectRLEnv 环境](direct_env.md)的最小示例）；`ManagerBasedRLEnv` 则由 term 参数与
Action / Command 配置 `simbinding` 中的消费者声明自动生成，用户通常无需直接操作
（见[编写 ManagerBasedRLEnv 环境](manager_env.md)的查询一节）。

compiler hooks 为 backend 私有接口；消费者使用上述三个 backend 方法，不访问 compiler properties。
已声明的模型结果通过 `query.resolve(model, context="task setup")` 读取；此方法只查找已编译值。
结果以原始声明索引，每次模型编译只对相等的原始声明去重；解析为相同具体目标不保证共享结果。

所有带目标的实时 Query 与所有 Write 都必须提供 `selection`，不提供原始目标参数或隐式目标默认值。
按需使用 entity-local Selector、显式精确 engine Selector，或以 `ActuatorSelector(entity=None)`
声明全场控制目标。全场 `Dof*Query()` 不带 selection。各目标类型的 Selector 见
[编写 ManagerBasedRLEnv 环境](manager_env.md)的查询一节。

Selector 只将名称解析为 engine 目标：单 link 返回字符串，集合返回有序 tuple，即使仅有一项也
保留集合语义。body 根统一使用 `BodySelector(entity="robot")` 或
`BodySelector(entity=None, names=...)`：实体根与 str names 解析为标量，tuple 在数值 Query 和 Write 中
保留 body 轴。body joint 集合要求坐标等宽，单 body 结构查询只接受标量选择。
实时 Query 的目标由框架在构建期通过 backend 的 `entity_map` 统一解析；
`compile_reads({key: query})` 的 key 只是外层逻辑名称，与 Query 的目标选择分开。
实时 Query 与 Write 不提供 `.resolve()` 或 resolved 状态，也不替换为精确目标声明。
读编译器可按相同数据源、有序目标与 logical shape 共享物理读取；所有 key 仍可访问，
`ReadProgram.query(key)` 返回该 key 的原始声明，`ReadProgram.view(key)` 读取对应的 Tensor 视图。
Write hook 接收具体目标而不是整个 Write 对象，各写入声明保留独立 buffer、不合并；
参数写入与 reset 的失效通知语义不变。

这些仿真程序与 Manager 的 `torch.compile` 数值 kernel 不同。常规观测发布包含后处理与
历史组装；reset kernel 包含紧凑输出准备和 scatter。原生仿真 I/O 与动态 host 行选择仍在图外。
执行器目标延迟由 Manager 持有并执行编译张量处理，原生控制提交与物理推进仍在其图外；
直接 backend 控制写入仍立即生效，DirectRLEnv 不支持非零延迟配置。
这些边界不表示整个 `env.step()` 是单个编译图，也不能据此推断性能提升。

## backend 的选择与注册

- backend 是构造级别的字符串选择：创建环境时 `backend=None` 使用注册的默认后端
  （当前为 `motrixsim`），也可显式传入后端名，或通过
  `registry.make(..., sim="motrixsim")` 指定。
- backend 通过 `motrix_env.sim_backends` entry-point 组懒发现：
  第三方仿真器实现一个 `SimBackend` 工厂并注册到该组即可接入，导入开销为零。
- `motrix_env_mujoco` 仅用于 MuJoCo scene 编译，不作为训练后端。
