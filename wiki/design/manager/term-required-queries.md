# Term 自声明 Sim Query 设计（SimDataQuery 参数）

## 摘要

Manager 的 simulator 读取由消费者显式声明：数值 term 的参数携带 `SimDataQuery`，ActionCfg
在 `simbinding` property 中声明输入，CommandCfg 在 `simbinding` property 中声明实时读取。
`ManagerBasedRLEnv` 按原始 query 相等去重并生成包含消费路径的内部 key，再交给 backend；Query 在编译中纯解析 Selector 并直接 dispatch，不回填声明状态。
Manager 不提供环境级查询登记表；底层 `ModelQuery`、`SimDataQuery` 仍是模型编译和实时读取协议。
完整任务接口见 [编写 ManagerBasedRLEnv 环境](../../../docs/source/zh_CN/user_guide/tutorial/building_envs/manager_env.md)，读侧契约见 [SimBackend 设计](./sim-backend.md)。

## 1. 声明与消费同属一个 term

reward、termination、observation 和所有 mode 的 event term 直接在 args/kwargs 中传入 Query，
函数式配置则在 params（含默认参数）中声明。参数支持嵌套字符串 key Mapping，叶子按声明绑定。
数值 dispatch 对应参数注解为 `torch.Tensor`，不从 context 或生成名称中查找数据：

```python
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.rl.manager.rewards import RewardTerm
from motrix_env_core.sim.read import JointPositionQuery
from motrix_env_core.sim.selection.joint import JointSelector

def robot_joint_pos_reward(ctx: ManagerContext, joint_pos: torch.Tensor,
                           penalty_scale: float) -> torch.Tensor:
    return penalty_scale * joint_pos.square().sum(dim=-1)


joint_pos_query = JointPositionQuery(selection=JointSelector(entity="robot"))

RewardTerm(
    robot_joint_pos_reward, joint_pos_query, -0.5,
)
```

Action 通过 `ActionCfg.simbinding` property 唯一声明 Query、模型 Input 与 Write，默认返回 `{}`；
框架在模型编译前读取、复制并校验一次快照，不创建 runtime。编译后先构造共享数据和 commands 并物化指标，
再调用 `cfg.action_space(model=model)`，由 `build_action` 校验空间并构造动作项。
动作工厂 `cfg(ctx, model=model)` 使用同一份只读模型映射，返回 `ActionTerm`（此时 `ctx.actions` 为空、`ctx.commands` 完整）。
框架在发布动作项前绑定原始动作历史。项显式保存需要的数值，`self.sim` 只绑定实时 Query/Write 视图，详见 [Manager Runtime](./runtime.md)。
框架在环境构建时从函数式 params 与已捕获的 Action 快照收集 ModelQuery 并按声明值去重，
不构造 runtime；收集与绑定复用同一份快照，不重复读取 property。
CommandCfg 的 `simbinding: dict[str, SimDataQuery]` property 是唯一 host 实时输入声明，默认返回 `{}`，
可按配置字段生成。CommandManager 在调用 `cfg(ctx)` 前复制并校验声明快照，框架绑定到 term 的
普通字典 `self.sim: dict[str, torch.Tensor]`，绑定后 key 固定。CommandTerm 不携带声明，
kernel-data 不识别 sim 专用 metadata；共享读取与指标物化、绑定语义不变；
`update(self, ctx: ManagerContext)` 从中读取全批张量，三个 hooks 都不增加 Query 参数。
该声明仅支持实时 Query，不扩展模型构建依赖或写入能力。

带目标的实时 Query 与所有 Write 必须显式声明 `selection`，不接受原始目标字段或隐式目标默认值。
实体内使用 local 名；精确 engine 关节使用 `JointSelector(entity=None, names=(...))`，单 link 使用
集合保留目标轴，`names` 为 `str` 时选择单目标并解析为无轴标量名。全场控制使用 `ActuatorSelector(entity=None)`，零执行器时
控制读写保留 `(N, 0)`；任意空精确 names 仍非法。全场 `Dof*Query()` 不需要 selection。
body 根统一使用 `BodySelector(entity="robot")` 或 `BodySelector(entity=None, names=(...))`：
实体与 names 互斥，engine names 必须非空且唯一，不支持正则或发现；实体根与 str names 解析为标量，tuple 保留集合轴。
Body 数值 Query 和 Write 使用相同基数规则；body joint 集合要求等宽，结构查询只接受标量。
`.root` 对实体根返回 RootLinkSelector，对 engine names 返回保持 str/tuple 形式的 LinkSelector。
`LinkSelector` 的 `exclude` 在构建期过滤已解析 link 名：含 regex 元字符按 `re.search`，其余精确名。
geom、site、sensor 与碰撞配对各使用其明确类型的 Selector，详见
[构建期实体选择与 Sim Query](./typed-sim-inputs.md)。compiler 的具体目标 tuple 仅为内部 SPI，
不是消费者的另一条入口；声明始终不可变并直接 typed dispatch。

## 2. 收集、去重与内部 key

Manager 在 read program 编译前递归扫描所有数值 term 的完整 args/kwargs、Action simbinding
和 CommandCfg simbinding 声明快照。Manager 仅按原始声明值去重；backend compiler 按具体信号、有序目标与输出 shape 共享物理读取，不生成另一份已解析 Query。
每条 distinct query 的内部 key 保留首个消费方与参数路径，便于编译错误诊断；Query→key 映射仅供 resolver 和执行器绑定。

生成 key 取决于声明收集，不是面向任务的稳定命名契约。参数名、Action simbinding key 与 CommandCfg
simbinding key 属于各消费者自己的接口，不是 backend read key。消费者必须显式声明 Query，
不得遍历生成 key、匹配名称后缀或按收集位置追名。

底层 `SimBackend.compile_reads(queries)` 仍接受具名声明，允许 backend 对相等 query 的不同
key 共享物理读取；这不构成 Manager 环境级集中声明 API。用户只读 snapshot 接口维持既有 API，
内部绑定映射不作为新的公共查询命名空间。

## 3. 执行映射与快照

`ManagerProgramResolver` 将 Query 参数经内部映射转换为 read program 视图引用。
`TermCall.invoke(ctx, ..., sim_states=map)` 接收独立执行映射，只向 dispatch 传入原参数位置
绑定的整批 Tensor（`(N, ...)`）；`ManagerContext` 不提供 simulator 数据映射。
view 的 shape/stride 进入 layout fingerprint，输入布局变化须重新解析。

所有 event mode 读取最近 refresh 快照，不额外 refresh。两种重置事件的 Query 输入均为全批 N 行，
不读取尚未提交的事件输出。`episode_reset` 禁止声明 Write，`sim_reset` 的 Write 输出为与 `env_ids` 对齐的紧凑 K 行。

## 4. 模型依赖边界

`SimModelDeclaration` 声明构建期输入，不进入动态 read program。框架在环境构建时仅从 Action
`simbinding` 构建快照与函数式 `params`（含嵌套 Mapping 和函数默认参数）收集直接声明的
`ModelQuery`，并按声明值去重。具体 ModelQuery 继承 SimModelDeclaration 解析协议，直接绑定名义模型值。
普通 Input 只读取已编译 metadata，不通过方法隐藏查询依赖，不增加第二套声明或 alias。

数值配置直接调用 `cfg(ctx)`，不提供 model_inputs()，也不提前执行自定义数值工厂探测依赖。
自定义数值工厂返回的 native term 参数可自动绑定普通模型 Input；需要 backend ModelQuery 时，
应在真实消费者的函数式 params 或 Action simbinding 中直接预声明，不能藏在构建 Input 中，
也不能为登记依赖创建无消费方的虚假 Action/Command。

数值输入的解析结果须为 Tensor 或合法 kernel-data（如 HeightFieldGrid），结构元数据留在真正
需要它的类型化模型 Input 内。CommandManager 正常调用一次 `cfg(ctx) -> CommandTerm`，
随后物化指标并验证 kernel-data；不通过 Input resolver 或 identity cache 构造 command，
不注入 kwargs，也不递归绑定 term 字段。cfg 直接完成资源构造和缓冲分配；框架不提前调用 cfg
探测依赖，也不自动补编译。需要的 ModelQuery 必须已由真实消费者通过函数式 params 或
Action simbinding 直接预声明。普通 SimModelDeclaration 只读模型事实，不构造组件。MDP 不手动调用
Input/Selector resolve。环境持有唯一的已解析输入表供 Action 和数值 term 共享；BuildContext 不承担解析或缓存。完整契约见
[构建期实体选择与 Sim Query](./typed-sim-inputs.md)。

## 验收标准

- Query 声明与消费者同处一份参数树，dispatch 收到正确 shape 的全批 Tensor。
- 相等原始声明共享读取；具体有序目标等价的物理共享由 backend compiler 管理，不需要环境级登记。
- 所有 Manager read key 均由框架生成，消费者不依赖其字符串或顺序。
- 模型依赖由编译前可见的类型化声明收集，不提前调用数值工厂探测。
- 事件读取最近 refresh 快照，`sim_reset` 使用全批输入与紧凑写入。
