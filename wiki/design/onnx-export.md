# ONNX 模型导出设计

## 1. 目标

MotrixLab 通过统一入口将 metadata-backed training run 的最佳策略导出为 ONNX。导出结果满足以下约束：

- 输入为未归一化的原始 actor observation；
- observation normalizer 烘焙在 ONNX 内；
- 输出为 deterministic policy action，不包含探索噪声、critic 或 optimizer；
- ONNX 接口是一步确定性问题：第一个输入为动态 batch 的 `obs`，第一个输出为 `actions`；带循环记忆等附加状态的策略可以声明更多输入和输出；
- 导出后必须执行训练框架 reference 与 ONNX Runtime 的数值一致性验证，覆盖每一个输出；
- 框架发现复用 `RlFramework`，不维护独立 exporter registry。

当前首版支持：

| RL framework | Train backend | Algorithm | Checkpoint | 状态 |
|---|---|---|---|---|
| RSL-RL | Torch | PPO | `.pt` | 支持 |
| SKRL | Torch | PPO | `.pt` | 支持 |
| SKRL | JAX | PPO | `.pickle` | 后续 adapter |
| Motrix | Torch | FastSAC | `.pt` | 支持 |
| Motrix | Torch | APPO | `.pt` | 支持，含 GRU actor；[actor/checkpoint 契约](./appo.md#onnx-policy-导出) |

FastSAC 的规范身份是 `(motrix, torch, fastsac)`。同步/异步是 algorithm config，不构成新的 exporter key。

## 2. 架构

Exporter 是现有 RL framework integration 的一项可选 capability：

```text
metadata.json + task_config.yaml + checkpoints/manifest.json
                            |
                            v
                    export_onnx(run_dir)
                            |
                            v
             get_framework(metadata.rllib)
                            |
                            v
              RlFramework.export_policy(...)
                            |
             get_agent_provider(algo, backend)
                            |
                            v
              provider OnnxPolicyExporter
                 restore -> OnnxStepPolicy
                            |
                            v
             export_step_policy (shared Torch pipeline)
                 torch.onnx.export / metadata / parity
                            |
                            v
                       policy.onnx
```

`RlFramework` 已经按 agent 和 train backend 索引 `AgentProvider`。Provider 本身唯一对应
`(rllib, train_backend, algo)`，因此 exporter capability 直接挂在 provider 上，不建立第二套 registry。

公共编排与具体实现按所有权拆分：

```text
motrix_rl/deploy/api.py             policy/deployment protocol and data
motrix_rl/deploy/onnx.py            metadata/checkpoint-driven ONNX entry point
motrix_rl/deploy/torch_onnx.py      shared Torch-to-ONNX step export
motrix_rl/deploy/onnx_validation.py shared ONNX Runtime parity validation
motrix_rl_appo/export.py            APPO policy restoration
motrix_rl_builtin/.../fastsac/export.py   FastSAC policy restoration
motrix_rl_rslrl/export.py           RSL-RL policy restoration
motrix_rl_skrl/torch/export.py      SKRL/Torch NumPy graph construction
```

具体 exporter 不放在公共 `motrix_rl.deploy` package 中，新增 rllib/backend 时由其自己的模块维护实现。
Exporter 只负责从配置和 checkpoint 严格恢复策略，并把它交给共享 pipeline；Torch 图导出、元数据、
checker 和 parity 的编排只有一份实现。

```python
class AgentProvider:
    def create_policy_exporter(self) -> OnnxPolicyExporter | None:
        return None


class RlFramework:
    def export_policy(self, request: OnnxExportRequest) -> OnnxModelArtifact: ...
```

不支持导出的 provider 返回 `None`；公共错误会同时报告请求组合和当前支持矩阵。

## 3. 公共接口

公共数据类型定义在 `motrix_rl.deploy.api`，只依赖 `motrix_rl` 的 run/config 数据和 `motrix_deploy` core contract，
不导入 Torch、JAX、SKRL、RSL-RL、MuJoCo 或厂商 SDK。

```python
@dataclass(frozen=True)
class OnnxExportRequest:
    run: RunContext
    checkpoint: Path
    task_config: TaskConfig
    opset: int
    parity: OnnxParityConfig


@dataclass(frozen=True)
class OnnxExportReport:
    input_spec: PolicyTensorSpec
    output_spec: PolicyTensorSpec
    parity: OnnxParityMetrics
    extra_inputs: tuple[PolicyTensorSpec, ...]
    extra_outputs: tuple[PolicyTensorSpec, ...]
    extra_parity: tuple[OnnxParityMetrics, ...]


@dataclass(frozen=True)
class OnnxModelArtifact:
    model_bytes: bytes
    report: OnnxExportReport


class OnnxPolicyExporter(ABC):
    @abstractmethod
    def export(self, request: OnnxExportRequest) -> OnnxModelArtifact: ...
```

Framework exporter 返回已验证的内存 artifact；公共 service 原子落盘后返回包含 `path` 和同一份
`OnnxExportReport` 的 `OnnxExportResult`。这两个阶段不通过可选的 `model/path` 字段混合在一个类型里。

公共 service 负责：

1. 打开 `RunContext`；
2. 校验 task snapshot 与 metadata 身份一致；
3. 通过 checkpoint manifest 定位 `best_policy`；
4. 调用 `RlFramework.export_policy()`；
5. parity 成功后原子写入 `.onnx`。

Exporter 不搜索文件名，也不创建训练环境。

### 一步策略接口

共享 pipeline 不认识任何网络结构。可导出的策略是实现了 `OnnxStepPolicy` 的 `torch.nn.Module`：

```python
class OnnxStepPolicy(Protocol):
    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]: ...
    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]: ...
    def export_forward(self, *inputs: Tensor) -> tuple[Tensor, ...]: ...
```

- `export_inputs` / `export_outputs` 按参数顺序命名一步的全部张量。每个 spec 的第 0 维是动态 batch，其余维度固定，类型均为 `float32`。第一个输入是观测，第一个输出是动作。
- `export_forward` 是导出图必须复现的确定性计算，每个声明的输出返回一个张量。

`export_step_policy(policy, request, source=..., metadata=...)` 据此完成整条链路：

1. 按 spec 生成示例输入，调用 `torch.onnx.export`，所有张量的 batch 轴动态，权重保持为 initializer；
2. 写入公共 metadata，合并算法特定的附加项，运行 `onnx.checker`；
3. 以 `export_forward` 为 reference，对每一个输出做 ONNX Runtime parity 验证。

新增网络形态时只在该网络自己的类里实现这三个方法；导出器只负责从配置和 checkpoint 恢复策略。不经过 `torch.onnx.export` 的实现（例如手工构图）可以单独复用 `policy_metadata` 和 `validate_onnx_policy`，两者都只依赖张量 spec。

## 4. ONNX 契约

| | 名称 | 形状 | 类型 |
|---|---|---|---|
| 第一个输入 | `obs` | `(batch_size, obs_dim)` | `float32` |
| 第一个输出 | `actions` | `(batch_size, action_dim)` | `float32` |
| 附加输入/输出 | 由策略声明 | `(batch_size, ...)` | `float32` |

其中 `batch_size` 是动态维度。附加张量由策略定义，例如 GRU actor 的 `hidden` 输入和 `next_hidden` 输出；调用方负责在相邻两步之间传递它们，并在回合结束时清零记忆。无状态的 `onnx/v1` 部署策略组件每步只接收一个观测、返回一个动作，带附加输入或附加输出的策略由 `export-deploy` 明确拒绝。模型内的 initializer 名带 `policy.` 前缀，不属于契约；消费者按输入输出名绑定。ONNX metadata properties 记录：

- `env_name`；
- `rllib`；
- `train_backend`；
- `algo`；
- `obs_dim`；
- `action_dim`；
- `source_checkpoint`；
- 算法特定的附加项，例如 APPO GRU actor 的 `hidden_dim`。

公共 validator 从 ONNX Runtime session 读取实际 input/output 的数量、顺序、名称、dtype 和 shape，逐项与声明比对，不能仅信任 exporter 声明。

## 5. RSL-RL / Torch / PPO

RSL-RL 4.0.1 自带两层 ONNX 能力：

- `MLPModel.as_onnx()` 返回适合导出的 wrapper；
- `OnPolicyRunner.export_policy_to_onnx()` 将 runner 中的 policy 写入文件。

Runner 入口要求先构造完整 runner 和环境。MotrixLab exporter 已经从 metadata、typed task config 和 checkpoint
获得所需信息，因此使用模型级 `as_onnx()`：

1. 从 `actor_state_dict` 的 MLP 权重得到 observation/action dimension；
2. 使用 `RslrlCfg.actor` 和 `obs_groups` 重建 `MLPModel`；
3. strict load `actor_state_dict`；
4. 调用 `actor.as_onnx()`，并用随机样本核对该导出拷贝与训练出的 actor 一致；
5. 把拷贝包装为 `OnnxStepPolicy`，交给共享 pipeline 导出。

RSL-RL 的 `_OnnxMLPModel` 会复制 actor 的 `EmpiricalNormalization` 和 MLP。Actor 默认 forward 返回
deterministic mean，因此无需导出 stochastic sampling path。

首版只支持：

- `actor.class_name=MLPModel`；
- 单一 `obs_groups.actor=[policy]`；
- 非 state-dependent standard deviation。

其他结构 fail fast，不猜测 checkpoint 语义。

## 6. SKRL / Torch / PPO

SKRL 2.1.0 没有 ONNX exporter。它的完整 agent checkpoint 是 module state mapping，当前 PPO 训练产物至少包含：

- `policy`：policy model state dict；
- `observation_preprocessor`：`RunningStandardScaler` state dict；
- value、optimizer 和其他训练模块。

旧设计中的 `state_preprocessor` 名称不适用于当前 actor observation 路径；实际 checkpoint key 是
`observation_preprocessor`。

Adapter 只读取 deployment inference 所需状态：

```text
policy.net.*
policy.mean_layer.*
observation_preprocessor.running_mean
observation_preprocessor.running_variance
```

`log_std_parameter`、value network 和 optimizer 不进入 ONNX。

从 checkpoint 提取出的纯 NumPy 权重用于直接构造 ONNX graph：

```text
obs
 -> Sub(running_mean)
 -> Div(Sqrt(running_variance) + epsilon)
 -> Clip(-5, 5)
 -> MLP hidden layers
 -> mean layer
 -> actions
```

支持当前 trainer 的 ELU、ReLU、Tanh、Sigmoid、LeakyReLU 和 SELU。网络 shape 必须与 resolved `SkrlCfg`
一致，否则在生成 ONNX 前失败。

数值 reference 使用 SKRL 2.1 的 `RunningStandardScaler` 和 Torch layer/activation 实现，避免用同一份 ONNX
构图逻辑自证正确。

## 7. Motrix / Torch / FastSAC

FastSAC checkpoint 同时包含训练状态和部署所需的 actor 状态。Adapter 只恢复：

- `actor`：deterministic mean policy、action scale 和 action bias；
- `obs_normalizer`：actor observation 的运行均值、方差和标准差。

Critic、target critic、entropy temperature、optimizer 和 replay buffer 不进入 ONNX。FastSAC agent 始终保留
canonical actor/critic module，`torch.compile` 只创建训练期 runtime wrapper；checkpoint 只序列化 canonical
module，因此开启 compile 不会引入 `_orig_mod.` 前缀或改变 checkpoint contract。Adapter 直接 strict load
canonical actor state，不理解 PyTorch compile wrapper 的内部结构。

导出的 inference path 为：

```text
obs
 -> EmpiricalNormalization (when enabled)
 -> actor MLP
 -> deterministic mean
 -> optional tanh
 -> action scale + bias
 -> actions
```

同步和异步 trainer 产生相同 checkpoint contract，因此共享 `(motrix, torch, fastsac)` exporter。actor 与 normalizer 组成的确定性模块实现 `OnnxStepPolicy`，经共享 pipeline 导出。

## 8. Parity validation

每次导出都显式配置：

- random seed，默认 `1`；
- sample count，默认 `32`；
- `atol`，默认 `1e-4`；
- `rtol`，默认 `1e-5`。

每个输入的样本包含一条全零向量和固定 seed 的标准正态随机输入。公共 validator 检查：

1. ONNX 的输入、输出数量与顺序和策略声明一致；
2. 每个张量的名称、dynamic batch、feature dimension 和 `float32` dtype；
3. framework reference 与 ONNX 的每个输出 shape；
4. 两侧每个输出全部 finite；
5. 对每个输出做 `numpy.allclose` 并记录最大绝对/相对误差。

验证失败时不会写入或覆盖目标 ONNX 文件。

## 9. 用户接口

ONNX 导出依赖已包含在运行环境中；FastSAC 与 SKRL Torch 必需安装，RSLRL 按需安装：

```bash
sh install.sh
sh install.sh --rslrl
source .venv/bin/activate
```

CLI 使用 run directory，不接受脱离 metadata 的裸 checkpoint：

```bash
mxlab export-onnx \
  run_dir=runs/cartpole/skrl/torch/ppo/<run-id> \
  output=/tmp/cartpole.onnx
```

可显式覆盖验证参数：

```bash
mxlab export-onnx \
  run_dir=<run-dir> \
  parity.seed=7 \
  parity.samples=64 \
  parity.atol=1e-5 \
  parity.rtol=1e-5
```

Python API：

```python
from motrix_rl.deploy import export_onnx

result = export_onnx("runs/cartpole/skrl/torch/ppo/<run-id>")
print(result.path, result.report.parity.max_abs_error)
```

未指定 output 时，默认写到 best checkpoint 同目录的 `policy.onnx`。

## 10. 扩展新 backend

新增 adapter 时：

1. 实现 `OnnxPolicyExporter`；
2. 在对应 `AgentProvider.create_policy_exporter()` 中延迟构造；
3. 从 typed task config 和 manifest checkpoint 严格恢复 deterministic policy，把 observation normalization 烘焙进策略模块；
4. 让策略模块实现 `OnnxStepPolicy`，调用 `export_step_policy`；不经过 Torch 导出的实现复用 `policy_metadata` 与 `validate_onnx_policy`；
5. 增加小型 synthetic checkpoint 测试，不提交真实训练 checkpoint。

新增网络形态不改编排代码：在该网络自己的类里声明导出契约即可。

SKRL/JAX 可以复用 SKRL/Torch 的 NumPy weights 到 ONNX graph 路径，只需增加 Flax checkpoint extractor。
