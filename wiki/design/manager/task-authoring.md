# Manager Task API

## 摘要

本文面向任务开发者，说明如何使用 `ManagerBasedEnvCfg` 和 Manager term 创建一个 config-driven `ManagerEnv`。
内容覆盖任务文件组织、manager groups、term 创建、`SimDataQuery` 参数、kernel-data dataclass 字段和常用 term 接口。
运行时边界见 [Manager Runtime](./runtime.md)。

## 观测后处理

`ObservationTermCfg` 统一提供 `noise: UniformNoiseCfg | None = None`、`clip: tuple[float, float] | None = None` 和 `scale: float = 1.0`。`UniformNoiseCfg` 从 `motrix_env_core.manager.observations` 导入，`amplitude` 表达原始信号单位的对称均匀噪声。Term dispatch 只写入原始观测，框架在同一 observation group 编译图内按 `compute -> noise -> clip -> scale` 执行，再发布 history；不要在公式里重复缩放或加噪。

原生 group 的 `enable_corruption=False` 默认关闭 noise，显式设置 True 才应用 term 配置的噪声，clip/scale 不受该开关影响；普通 dict group 同样默认关闭 noise，需要噪声时应使用原生 group 并显式启用。该默认值与 mjlab、IsaacLab 一致。关闭噪声或 amplitude=0 不消耗随机数。配置在构建期固定，修改 cfg 不会热更新已编译 program；动态参数更新不属于该入口。旧 term 若采用先缩放再加噪，迁移到公共后处理时须把 amplitude 除以 abs(scale) 转回原始信号单位；scale=0 且旧噪声非零无法按此式转换，不能静默改变分布。

## 观测历史配置

ObservationTermCfg提供`history_length=0`（不启用历史）和`flatten_history_dim=True`。Group的`history_length=None`默认尊重各term；显式设置非负整数则覆盖所有term的长度，同时应用group的flatten选项。每个term先形成自己的时间窗口，group按声明顺序term-major拼接。未展开的时间轴只有在各term输出rank/长度可拼接时允许，否则配置构造阶段报错。

长度0直接输出本次frame；长度1输出本次frame（不保留旧值），flatten=False时仍保留单帧时间轴。正常commit推进一次，preview用当前endpoint构造临时窗口但不推进；reset后的选中行用新观测repeat-fill，不暴露上一回合历史。这不采用mjlab/IsaacLab某些非更新调用返回旧buffer的语义。

单term组可向ObservationSpec派生统一history metadata。多term在相同正数历史长度且全部`flatten_history_dim=False`时，沿特征轴拼接为`(N,H,sum(term.size))`，metadata描述单帧宽度和H；运行时统一按term维护历史，再沿最后一维拼接；历史存储方式不改变对外的frame-major布局，也不要求下游传输完整历史。Policy可先按单帧特征归一化，再flatten最后两个轴。该布局也适用于SuperMimic：imagined observation head只计算单帧，rollout负责维护历史。

其他多term组发布完整term-major输入，metadata history=1，避免消费者把它错误重建为整组frame-major历史。各term先flatten再拼接与完整frame先堆叠再flatten的排列不同，checkpoint必须匹配所选布局。统一未flatten历史在policy边界flatten时保留完整frame的时间顺序；单term帧组（例如Wuji Actor）保持原排列。

## 1. 任务文件组织

一个简单任务通常拆成：

```text
my_task/
├── __init__.py   # 注册配置和环境
├── cfg.py        # 组合 manager 配置组
└── mdp.py        # 定义 term cfg 和 concrete terms
```

配置负责声明使用哪些 term 及其参数；`mdp.py` 负责实现 term 行为。配置对象不保存每个 environment 的运行期数组。

## 2. 顶层配置

Manager 配置继承 `ManagerBasedEnvCfg`，不需要再次继承 `EnvCfg`：

```python
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerBasedEnvCfg


@registry.envcfg("my-task")
@configclass
class MyTaskEnvCfg(ManagerBasedEnvCfg):
    actions: dict = {}
    commands: dict = {}
    observations: dict = {}
    rewards: dict = {}
    terminations: dict = {}
```

Manager group 可以使用普通 `dict[str, TermCfg]`，也可以使用对应的 typed group。归一化会保留声明顺序；该顺序决定 action
切片、observation layout 和同组 term 的执行顺序。

各组职责如下：

| 配置组 | 职责 |
| --- | --- |
| `actions` | 定义 action space、处理 action、维护 action history |
| `commands` | 维护目标、轨迹或采样状态 |
| `queries.data` | 声明 simulator snapshot |
| `queries.model` | 声明构造期模型 metadata |
| `observations` | 生成 policy/value observation |
| `rewards` | 计算 reward term |
| `terminations` | 计算 termination term |
| `events` | 以 `EventCfg.mode` 声明 reset、step 或 interval 行为；支持 `ManagerEventsCfg` typed group 或 dict |

例如：

```python
from motrix_env_core.manager import ActionCfg, CommandCfg, ManagerBasedEnvCfg


@configclass
class MyTaskEnvCfg(ManagerBasedEnvCfg):
    commands: dict[str, CommandCfg] = {}
    actions: dict[str, ActionCfg] = {
        "arm": JointPositionActionCfg(
            actuator_names=("shoulder", "elbow"),
            default_positions=(0.1, -0.2),
            action_scale=0.25,
        ),
    }
```

## 3. Term 创建与字段

### 无状态 functional Observation

简单观测可使用 `FuncObservationCfg`（从 `motrix_env_core.manager.observations` 或公共 `motrix_env_core.manager` 导入）：

```python
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.sim.read import JointVelocityQuery


def selected_velocity(ctx: ManagerContext, *, velocity: torch.Tensor) -> torch.Tensor:
    return velocity


joint_velocity = FuncObservationCfg(
    func=selected_velocity,
    params={"velocity": JointVelocityQuery(joints=("left_knee", "right_knee"))},
    noise=UniformNoiseCfg(amplitude=0.1),
    scale=0.05,
)
```

所有 observation dispatch 统一返回 `torch.Tensor`，形状必须为 `(num_envs, D)` 且 `D > 0`；不接收 `out`，不要求用户声明 `size`。首次 `initialize()` 在正式 reset、simulator reads 和 command 派生数据更新后真实调用原始函数，推导并保存固定单帧宽度；探测不执行公共后处理或 history，在 `no_grad` 下保存并恢复 Torch RNG。初始化前不得读取观测规格和 state。函数必须只读输入，保持输出宽度固定；推导不隔离 Python、外部 I/O 或任意用户副作用，也不证明未来输出 shape 恒定。初始化及形状错误按 group/term 定位。

首参数必须注解为 `ManagerContext`，返回注解必须为 `torch.Tensor`。`FuncObservationCfg` 的其余参数必须支持关键字传入；只接受普通同步 Python 函数，拒绝 callable class、bound method、partial、生成器及可变参数签名。构建时复制遗漏的默认参数，显式 tensor/kernel-data 参数沿用 native 借用语义。返回值可借用输入；框架先复制到私有 buffer，再执行后处理，不原地修改返回的输入。函数应只读数据、不推进 command 或 history；noise/history/preview 的时钟沿用原有路径。需要构建期模型解析时使用 typed 工厂返回 `ObsTerm(dispatch, *args)`；它与 `FuncObservationCfg` 使用相同的返回值契约和融合编译路径。

直接使用 OmegaConf structured 序列化带 callable 的配置时，须显式设置 `flags={"allow_objects": True}`；这不意味着普通 YAML 能保存 Python 函数。训练 CLI 通过 registry 构建环境，不需要改变全局 Hydra flags。

### Typed term 工厂与 kernel-data

各 term cfg 通过 `__call__()` 创建 concrete runtime term。Concrete term 使用 plain frozen dataclass（kernel-data record）声明固定字段：

```python
@dataclass(frozen=True, slots=True)
class TrackingErrorTermination:
    threshold: np.float32
    error: torch.Tensor = metric()

    def compute(self, ctx: ManagerContext) -> bool:
        value = ...
        self.error[0] = value
        return value > self.threshold
```

kernel-data record 的字段必须有类型标注，结构在构造期固定。Term record 不可替换字段，但 owner 可以按契约原地更新 backing（tensor 写入或经 `tensor.numpy()` 视图写入）。
支持的 leaf 类型为：

- `torch.Tensor`：term 拥有字段的默认且唯一的数组类型，是宿主 numpy arena 上的零拷贝视图；lane 形状张量第一维为 `num_envs`，模型参数、查表数据和 motion clip 等共享张量则没有 batch 维（宿主侧 numpy 代码通过 `tensor.numpy()` 视图读写同一 backing）；
- Python 标量（bool/int/float；NumPy 标量与 ndarray 均不是合法 leaf）；
- 另一个 kernel-data record 类型。

需要对外发布逐环境指标时使用 `metric()` 字段。框架为其分配 `(num_envs, 1)` backing，term 在当前 lane 写入 `[0]`。

## 4. Simulator query 声明

任务可以在 `cfg.queries.data` 和 `cfg.queries.model` 中声明 query；此外，reward、termination 和
observation term 可以把 `SimDataQuery` 对象直接作为 term 参数传入，声明自己需要的 sim 数据：

```python
@configclass(kw_only=True)
class RobotPositionObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(
            robot_position_obs,
            LinkPositionQuery(link=ctx.cfg.scene.objs.robot.resolved_base_link_name),
            0.5,
        )
```

dispatch 收到的对应参数是 read program 提供的整批 sim 视图（`(N, ...)`）。合并规则：

1. Manager 构造期扫描 term 参数中的 `SimDataQuery`，按相等去重登记为合成 key，与任务声明统一合并；
2. 同一 key 下不相等的声明构造期报错；
3. 相等 query 由 backend read program 折叠为一次 physical read，并保留各 key 的 logical view。

完整机制见 [Term 自声明 Sim Query](./term-required-queries.md)。Query key 是 compiled interface；重命名
key 需要同步修改所有 `ctx.sim["key"]` 消费者。Term 不持有 backend handle，也不在运行期创建或执行
simulator query。

## 5. Action

`ActionCfg.actuator_names` 声明 simulator control route，空 tuple 表示所有 actuator。Manager 在构造期解析并校验未知、重复和重叠 route。

ActionCfg 在构造期返回冻结的 host 描述对象：

```python
ActionTerm(
    action_space=space,
    state=state,  # kernel-data dataclass（BaseActionState 子类）
    process=process_action,  # process_action(state, actions_batch) -> controls | None
    reset=reset_action,  # reset_action(state, env_ids) -> None
)
```

`BaseActionState` 声明 `action_queue` 和 `action_ptr`，配置为每个环境分配独立 history。
Manager 在 process 回调之前推进共享 cursor 一次并写入 raw action slice；回调只处理该 slice，
返回 route-local controls，不重复维护 history。episode reset 时 Manager 先清目标 lanes 的整个 queue，
再调用 reset 回调，cursor 保持不变。Manager 将各 term 输出合并并写入 simulator。

Host 通过 `env.action_terms[name].state` 访问状态；compiled term 通过 `ctx.actions[name]` 直接读取
lane-scoped state，不能调用 process/reset callback。具体状态可增加 delay、目标缩放和模型参数字段。

## 6. Observation、Reward、Termination

Observation term 是纯函数，返回全批 `(N, D)` Tensor，框架推导宽度并负责输出缓冲区：

```python
def compute(ctx: ManagerContext, state: TrackingState) -> torch.Tensor: ...
```

Reward term 返回当前 environment 的 scalar，Manager 最终按配置 weight 和 `ctrl_dt` 汇总；加权结果发布到 `ctx.reward`（与 `state.reward` 别名）。

Termination term 返回单个 environment 的 `bool`：

```python
@dataclass(frozen=True, slots=True)
class OutOfBoundsTermination:
    limit: np.float32

    def compute(self, ctx: ManagerContext) -> bool:
        return abs(ctx.sim["dof_pos"][0]) > self.limit
```

Observation、reward、termination term 不应通过共享全局 registry 查找其他 term；需要的数据依赖应通过 `ManagerContext` 的固定 store 表达。
`ctx.actions` 的类型为 `Mapping[str, ActionState]`，`ctx.commands` 为 `Mapping[str, CommandTerm]`，
`ctx.sim` 与 `ctx.metrics` 为 `Mapping[str, torch.Tensor]`（`Mapping` 从 `collections.abc` 导入）。
运行时这些映射是普通 `dict`，构造后 key 固定；term 只读取条目或原地更新 tensor，不修改映射结构。

## 7. Reset

Simulator reset 通过 `events` 中的 `EventCfg` 声明，配置的 `mode="reset"`，
`__call__(ctx: BuildContext)` 返回 `EventTerm(dispatch, *static, mode="reset", sim_writes={...})`。
`sim_writes` 声明 `BodyPositionWrite`、`JointVelocityWrite` 等 backend-neutral 写路由。
`events` 可以是 `dict[str, EventCfg]`，也可以是继承 `ManagerEventsCfg` 的 `@configclass` typed group；
`EventCfg`、`EventTerm` 与 `ManagerEventsCfg` 从 `motrix_env_core.manager.events` 导入。
用户配置不使用 `ResetTerm`；它仅用于 runtime lowering。

初始化、显式/自动 episode reset 与 sim-only reset 都执行 reset 事件。command reset hooks 先执行，
再按 `events` 声明顺序执行 reset 事件；全部复用同一次 compiled reset kernel 和一个 reset write program，
不逐事件提交 backend reset。写路由必须互不重叠，声明顺序不是覆盖同一路由的机制。
恢复行为只修改指定 environment rows；不要在 term 中实现全局 auto-reset、episode step 或 truncation。
这些职责属于 [Manager Runtime](./runtime.md) 所述的 `ArrayEnv` lifecycle 和 backend reset program。

对外 API 层面，`ManagerEnv.reset(env_ids, sim_reset_ids=None)` 接收整数 `torch.Tensor`
（例如 `torch.tensor([0, 2], dtype=torch.long)`），传入 numpy 数组抛出 `TypeError`。
Action 的 host `_reset(env_ids: torch.Tensor)` 只处理 episode-reset 行；command reset 是数值 hook，签名为
`reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None`。
`env_ids` 是本 pass 的 K 个原始环境行号，`episode_reset` 是与 `env_ids` 对齐的 bool `(K,)`：
True 表示回合级重置（含初始化与显式重开），False 表示仅 sim reset、当前回合继续；
它不等于 `terminated`，也不必然表示上一回合已经结束。
按 `env_ids` 对常驻全批状态 gather/scatter，用 `episode_reset` 限定回合级统计。

sim-reset dispatch 签名为
`(ctx: ManagerContext, env_ids: torch.Tensor, sim_writes: Mapping[str, torch.Tensor], *static) -> None`。
`ManagerContext` 与 query 参数始终保持全批 N 行，不携带 reset 选择字段；
只有 `sim_writes` 为紧凑 `(K, *write_shape)`，第 j 行对应 `env_ids[j]`。
`sim_writes` 运行时也是普通 `dict`，key 固定；dispatch 原地写入 tensor，不修改映射结构。
读取全批输入时按原始行号 gather，写入紧凑 buffer 时不要再次按 `env_ids` 索引。
sim-only reset 不重启 episode bookkeeping 或清 action history。

## 8. 开发验收

新增 Manager task 至少应验证：

- config 能通过 `ManagerBasedEnvCfg` 的 group 和 query 校验；
- action route、observation layout、reward 和 termination 行为符合配置顺序；
- full reset 与 partial reset 只修改目标 rows，buffer identity 保持稳定；
- query key 和 term method 返回契约在 warm-up 阶段能被发现；
- 不支持的 Python object、动态字典 key 或 simulator handle 不进入 kernel ABI；
- 与 reference NumPy 实现进行确定性输入下的数值 parity 检查。
