# AGENTS.md

本文件为 AI 编码 agent 在本仓库中工作时提供指引。

## 项目概览

MotrixLab 是构建在 MotrixSim 仿真后端之上的强化学习框架，提供统一的多仿真后端训练接口，并集成 SKRL 与 RSLRL。
框架面向机器人仿真，内置 cartpole、locomotion、manipulation 等多种环境。

## Workspace 结构

项目使用 UV workspace，包含以下 package：

- `motrixlab`：提供统一 CLI `mxlab` 与跨组件可视化的应用集成包，默认安装 core、deploy、RL、builtin provider 与 MotrixSim 环境后端
- `motrix_env_core`：backend 无关的环境框架、配置与机器人 registry
- `motrix_env_motrixsim`：MotrixSim 仿真后端（SimBackend、scene compiler、renderer）
- `motrix_env_mujoco`：仅用于编译的 MuJoCo scene 后端
- `motrix_robots`：可复用机器人配置、默认姿态与模型资产；仅依赖 core。框架代码从定义模块导入模型类，例如 `motrix_robots.unitree`
- `motrix_envs`：内置环境与任务资产
- `motrix_rl`：RL 控制平面、训练编排与稳定 contracts（runner、run/checkpoint、backend 选择、`motrix_rl.frameworks` discovery、provider/trainer 接口）
- `motrix_rl_builtin`：内置 Motrix 算法集成插件，统一注册 FastSAC、SuperMimic 与 APPO provider（公开名分别为 `motrix.fastsac`、`motrix.supermimic`、`motrix.appo`）
- `motrix_rl_supermimic`：独立的 SuperMimic world-model MBRL 实现与 provider，由 builtin 集成注册
- `motrix_rl_skrl`：SKRL PPO provider 插件（Torch 必需，额外 JAX runtime 可选）
- `motrix_rl_rslrl`：RSLRL PPO provider 插件（Torch）
- `motrix_rl_appo`：独立的 APPO 异步 PPO 实现与 provider（Torch，V-trace / IMPACT），由 builtin 默认依赖并注册为 `motrix.appo`；不是独立 public framework 插件
- `motrix_deploy`：框架无关的 artifact、运行时契约与部署 CLI
- `motrix_deploy_mujoco`：SceneCfg 支撑的 MuJoCo 后端插件
- `motrix_deploy_motrixsim`：SceneCfg 支撑的原生 MotrixSim 部署后端插件
- `motrix_deploy_unitree`：Unitree 硬件配置、sensor/actuation 接线与 SDK2 DDS 硬件后端插件
- `motrix_deploy_piper`：AgileX Piper CAN 硬件后端插件
- `motrix_deploy_tasks`：具体部署任务实现

`motrixlab` 提供唯一的 `mxlab` 入口，在 `motrixlab.commands.view` 实现环境与机器人可视化，并在 `motrixlab.configs` 打包 `view.yaml`。
`train`、`play`、`export-onnx`、`export-deploy` 分发到 `motrix_rl.commands`，`deploy` 分发到 `motrix_deploy.cli`；
组件命令实现与内部可调用 adapter 保持在各自 package 中，不提供独立模块 CLI。
版本查询只使用 `mxlab --version`。环境与机器人可视化使用 `mxlab view`；`scripts/` 保留其他仓库辅助工具。
内置环境由环境 package 注册并通过项目 registry 暴露；simulator backend 通过项目 backend registry 选择，
core package 不依赖任何具体 simulator 实现。

## 本文件维护准则

- 只记录长期稳定、跨任务适用的核心原则、职责边界与必要工作流程，保持精简。
- 具体 API、字段与类型清单、shape、数值公式、内部时序及任务特例应维护在代码、`wiki/` 设计文档或 `docs/` 用户文档中；本文件仅概括原则并链接权威说明，不重复维护细节。
- 不因每次实现调整追加规则，不记录修改历史或一次性迁移验收；更新前先确认是否属于长期规范，并优先合并、精简已有内容。

## 编码规范

框架接口在实现单个功能时可以保持通用，但实现范围必须由当前具体需求驱动。不要为未提出的未来场景添加投机性的
provider、兼容路径、配置变体、registry 或中间抽象。

### Python 代码风格

- `motrix_env_core` 与 `motrix_envs` 声明式配置类使用 `@configclass`；runtime state、result、metadata 等普通数据对象继续使用 `@dataclass`
- 避免过度防御式编程。只在系统边界（例如用户输入、文件、网络和第三方接口）或明确的公共契约处做必要校验；
  内部调用应信任类型标注和上游已建立的契约，不要重复检查类型、shape、有限性或取值范围，也不要为假设性错误增加辅助函数和分支

### Package Initializer

默认保持 `__init__.py` 精简。包内代码（包括兄弟模块）应从定义符号的模块导入符号，而不是把 package initializer
当作内部聚合门面。例如使用 `from package.feature.command import CommandCfg`，而不是为了让附近代码能写
`package.feature.CommandCfg` 而通过 `package.feature` re-export `CommandCfg`。

只有当 package 是有意设计且有文档说明的公共 API 边界时，才从 `__init__.py` re-export 符号。这样的门面应有明确的
package 级用途、显式的 `__all__`，以及预期依赖该稳定 import 路径的真实使用方。不要创建与现有公共命名空间重复的
第二个门面。

当 `__init__.py` 中的 import 是注册或插件副作用所必需时，同样允许，但要用注释标明该意图。不要把副作用模块 import
与从同一模块冗余 import 符号组合在一起——import 那些符号本身就会执行该模块。

Review 或修改 initializer 时：

- 区分公共 API/注册 import 与兄弟代码的便捷 re-export；
- 移除 re-export 前先把内部使用方迁移到具体定义模块；
- 保留已确立的用户可见命名空间和跨 package 契约；
- 检查仓库使用方、文档、环境/插件注册和 import 环风险；
- 清理后验证 package import 与注册行为。

### Package README

README 从宏观上说明 package：它提供什么能力、如何安装与使用、以及该 package 特有的契约与边界。不要把 README
写成实现文档——内部数值（增益、维度、阈值列表）、actor 数学公式、逐字段契约说明、调度器/时钟语义等应留在代码、
设计文档（`wiki/`）或用户教程（`docs/`）中，README 最多以一两句话概括并链接过去。不要叙述修改历史、调试过程或
对旧实现/历史报告作辩护。

框架级契约（Runtime/ControlSession/Controller 语义、rollout result 口径等）只在一处维护——对应框架 package 的
README 或教程；插件与任务 package 的 README 不重复这些内容，只描述本 package 特有的部分。

### 用户文档修改与审查

修改 `docs/source/{zh_CN,en}/user_guide/` 用户文档（包括代码变更附带的教程补充、PR review 修复）前，
必须加载 `write-motrixlab-task-docs` skill 并读取对应 writing/tutorial standard。
提交或推送前，必须由未参与本次文档编写的子 agent 对最终改动做只读规范审查；
检查项、结果分类与复查要求以该 skill 的“Independent review before submission”为准。
若无法使用子 agent，明确报告审查未执行，不得以作者自查冒充独立审查。

### Manager term 与运行时边界

- 简单数值项优先使用函数式配置，显式绑定参数；仅在任务需要构建期组装或自有状态时新增配置类与 runtime，不为参数转发增加薄包装。
- 数值 term 使用明确的类型注解和整批 Torch 张量接口。框架负责初始化、观测规格推导、调度、history 与 reset 生命周期；term 不重复实现这些机制，也不在初始化前读取观测规格或 state。
- reset 的 context 与读取保持全批，`env_ids` 表示选中的原始环境行号，写入 buffer 只包含对应的紧凑行。读取时按原始行号 gather，写入时不得再次按原始行号索引；区分回合重置与仅重置仿真的语义。
- Action 配置声明仿真依赖，runtime 只持有绑定结果与自身加工状态；公共 action history 表达原始策略动作，与执行器目标及其延迟独立。动作输入是借用的只读数据，输出必须通过显式 Write 原地填写，不靠返回值或路由推断写入。
- Command 配置负责资源与完整 runtime 的构造，只声明实时读取；term 负责命令状态推进、重置与指标，不通过模型输入 resolver 构造 runtime，也不将构建工作推迟到数值回调。
- 绑定映射构建后结构固定，term 只读借用输入或原地更新声明的输出，不增删替换映射条目。查询读取最近 refresh 的快照，不因 term 执行隐式刷新。

具体签名、批次布局与执行时序见 [Manager Runtime](wiki/design/manager/runtime.md)；
执行器配置与目标延迟的所有权、支持范围见[执行器命令延迟](wiki/design/manager/actuator-delay.md)。

### Manager 模型依赖与 Selector

- MDP 与 term 工厂不读取 `ctx.model`，不手动调用 Input/Selector 的 `resolve()`。框架统一收集、解析、去重和绑定依赖，共享解析结果；不在 BuildContext 增加 resolver 或第二份缓存。
- 模型 Query 必须在编译前由消费者显式声明：Manager 使用函数式参数或 Action 配置的依赖快照，Direct 使用模型编译查询列表。普通 Input 仅读取已编译事实，不隐藏查询依赖；不提前执行工厂探测依赖，也不自动补编译或新增平行登记入口。
- 模型名义值与运行时 effective 参数读取严格区分。模型输入只读，不修改模型或借用的名义张量；动作推导、随机化等操作专用数据由消费组件负责，不塞入通用模型事实。
- Selector 表达目标选择，Query/Input 表达所需数据，Write 表达输出。实体内选择使用不含场景装饰的 local 名，通过 backend 持有的场景映射解析到 engine 名；全场或精确 engine 目标须使用相应接口的显式入口，不做名称 fallback，也不把解析后的 engine 名重新作为 local 名匹配。
- 名称路由与数值模型事实分离；Selector 和实时读写解析不依赖数值模型编译。数值回调只绑定 Tensor 或合法 kernel-data，不传完整模型、结构元数据大包或 simulator handle；结构信息留在构建层。
- core 保持 backend 无关，不引入具体 simulator 类型或隐式 backend 访问；模型能力与支持限制由对应 backend 的显式契约定义。

选择规则、模型字段与输入绑定细节见[构建期实体选择与 Sim Query](wiki/design/manager/typed-sim-inputs.md)；
地形事实与坐标支持范围见[地形高度数据](wiki/design/manager/terrain-data.md)。

### 环境配置与注册规范

- 环境配置使用 `@configclass`，并继承与运行时一致的配置基类：直接工作流继承 `DirectRLEnvCfg`，Manager RL 工作流继承 `ManagerBasedRLEnvCfg`，非 RL Manager 工作流继承 `ManagerBasedEnvCfg`；其他公共配置基类不得重复继承 `EnvCfg`。
- 环境配置通过 `@registry.envcfg("name")` 注册。注册对象可以是配置类，也可以是返回具体 `EnvCfg` 子类的零参数 factory；factory 必须提供返回类型标注。
- 配置注册必须先于环境类注册。环境类通过 `@registry.env("name")` 或等价的 `registry.env("name")(EnvClass)` 注册。
- 环境类必须继承受支持的运行时基类：RL 工作流使用 `DirectRLEnv` 或 `ManagerBasedRLEnv`，非 RL 验证和闭环控制使用 `ManagerBasedEnv`（均为 torch 张量前端）。registry 根据类继承关系推断前端类型，不要手动指定 backend 类型。
- Simulator backend 是配置级别的字符串选择：`EnvCfg.backend` 使用 registry 中的 backend 名称；`None` 使用默认 backend。Direct/Manager 环境通过 `self.sim` 使用 backend-neutral `SimBackend` 接口，不得让具体 simulator 类型跨越 core 边界。

### RL 任务配置规范

- RL provider 配置使用对应插件包的 `@dataclass` 配置类：SKRL 使用 `motrix_rl_skrl.config.SkrlCfg`，RSLRL 使用 `motrix_rl_rslrl.cfg.RslrlCfg`，FastSAC 使用 `motrix_rl_builtin.fastsac.config.FastSacCfg`。
- provider 配置的字段结构必须与对应的 `motrix_rl/src/motrix_rl/configs/algo_base/*.yaml` 保持一致；不要使用已经删除的 `@rlcfg` 或旧的嵌套结构。
- APPO 的 dataclass 配置与训练实现归 `motrix_rl_appo`；builtin 拥有公开 provider 与 ConfigStore `algo_base/motrix.appo` 注册，默认依赖 APPO 实现包，不提供单独的 APPO extra。
- 超参数在配置对象初始化或明确的配置组装流程中赋值；同一环境的多个变体应通过配置复用，子变体只覆写实际差异。
- SKRL 和 RSLRL 的 provider 配置结构不同，不要为了统一接口强行增加无用的兼容层；框架通过 provider 的 `config_type` 和 trainer context 选择对应实现。

### 通用环境要求

- 环境以 `observation_spec` 作为唯一观测描述，与 `action_space` 一起作为 property 定义；不重复提供环境侧 `observation_space`，第三方 RL adapter 所需的同名属性从 spec 派生。
- 常量（初始位置、空间定义、query 名称等）在 `__init__` 或配置构造阶段预计算，不在 step 循环中重复创建。
- NumPy/Array 环境中使用向量化操作，禁止 Python for 循环遍历 environment 维度；遍历固定数量的关节、脚或 term 配置可以使用普通循环。
- RL 的 reset、step、auto-reset、truncation 和 termination 语义必须遵循 `ArrayRLEnv`/`DirectRLEnv` 的生命周期，不要在子类中重复实现前端生命周期管理。

### 测试规范

- 根目录及各 package 的长期测试应面向通用功能、公共接口、行为契约和不变量，确保实现变化不会破坏框架能力。长期测试保护长期契约，一次性验收证明本次改动，不要混淆两者。
- 新增测试前，明确它保护的契约、能够发现的真实错误，以及是否能用更小、更稳定的测试覆盖同样风险。不要为了覆盖率或证明某次配置搬迁而机械新增测试。
- 优先测试可观察的输入输出、状态转换和错误处理，不绑定内部函数调用顺序或实现结构，除非它们本身就是公共契约。修复可复现缺陷时，优先保留最小回归测试，不复制整套任务或运行环境。
- 不要在测试中重复抄写实现或配置作为唯一的正确性依据。版本、内部依赖等跨文件一致性规则可以测试，但应断言关系或不变量，而不是固定当前版本号。

#### 测试分层与成本

- 单元测试应快速、确定、范围小，不依赖网络、真实 GPU 或外部服务。模块协作、插件和 CLI 行为归入集成测试；依赖解析、包构建与安装闭包归入安装/发布验收；实际 GPU 运行、训练和性能验证使用专门环境。
- 优先用较低成本的测试保护行为。联网解析、创建临时 Git 仓库、调用包管理器、解析第三方 CLI 输出或搭建完整环境的验证，若只服务于本次依赖调整或迁移，应作为一次性验收，不保留为长期测试。
- 只有当高成本验证保护明确、持续支持的跨系统契约，且轻量测试不足时，才保留为长期集成/安装测试；明确执行入口、所需环境和维护归属，与默认单元测试分开。默认跳过或增加 opt-in 开关不能单独构成保留理由。
- 在 PR 中记录实际执行的验收命令和结果，并区分依赖解析、安装计划、实际安装及硬件运行；不要用 dry-run 或元数据检查声称运行时兼容。

#### 配置与迁移验收

- 不应针对具体任务配置中的固定数值编写测试，例如 reward scale、默认姿态、训练超参数或其他可能随调参变化的值。
- 不应为纯配置的缺失状态编写负向单元测试，例如断言某个环境注册名、配置字段、preset 或兼容 alias 不存在。删除这类配置时，
  应通过引用扫描、静态检查和现存功能的正向行为测试完成验收。
- 只有当某个配置值本身属于公共契约或用于复现特定缺陷时，才应断言其具体值，并在测试中说明原因。
- 重构过程中用于确认旧模块、旧路径、旧文件或旧 import 已删除的扫描属于一次性迁移验收，不应保留为长期单元测试；应在开发和评审阶段使用 grep、构建产物检查等方式完成。只有旧行为仍属于明确的兼容性公共契约时，才为其保留测试。
- 测试应覆盖 backend 选择、query 声明/解析、reset 生命周期、termination/truncation 区分以及关键的配置契约；不要只验证环境能否实例化。

### 版本与依赖一致性

- 所有 workspace package（见上文 Workspace 结构）的 `pyproject.toml` 中 `version` 字段必须保持一致。
- MotrixSim 相关依赖版本必须在使用该依赖的 workspace package 之间保持一致。
- 关键第三方依赖使用精确版本锁定（`===`）；新增或升级依赖时同步更新 `uv.lock`。

## 开发环境

项目使用 UV 管理依赖，默认 Python 3.10；不含 Unitree 硬件部署插件的仿真与训练也支持 Python 3.11–3.13。
Unitree 硬件部署插件与包含该插件的 `--all` 安装仍仅支持 Python 3.10；Unitree 机器人模型的仿真与训练不受此限制。
根开发环境默认安装 `motrixlab`，提供 `mxlab` CLI。可用的依赖组与 extras 见 `pyproject.toml`。

完整开发环境（Python 3.10，全部 package、依赖组与 extras；`--gpu rocm` 切换 AMD wheel）：

```bash
sh install.sh --all
```

运行环境（无开发工具链；GPU 厂商自动探测；builtin 与 SKRL Torch 必需，`--rslrl` 追加 RSLRL，`--skrl-jax` 追加 JAX runtime）：

```bash
sh install.sh
# 不含 Unitree 硬件部署插件的 Python 3.11–3.13 运行环境（以 3.13 为例）：
sh install.sh --python 3.13
```

避免裸 `uv run` / `uv sync`：`cuda`/`rocm` extras 声明为互斥，裸命令会解析到默认 fork（PyPI torch）
并重装环境。运行命令先 `source .venv/bin/activate`，之后直接 `python` / `pytest`（下文示例即此写法），
或对单条命令使用 `uv run --no-sync`。依赖变更（`pyproject.toml` / `uv.lock`）后重新执行对应 install 命令。

## 常用命令

train/play/view CLI 由 [Hydra](https://hydra.cc/) 驱动，参数使用 `key=value` 语法（不是 `--flag`）。
CLI 用法与项目配置接入见 [motrix_rl/README.md](motrix_rl/README.md)。

### 训练

SKRL（默认）：

```bash
mxlab train task=cartpole/skrl.ppo
```

RSLRL：

```bash
mxlab train task=cartpole/rslrl.ppo
```

直接覆写框架运行时设置和类型化 RL 参数：

```bash
mxlab train task=cartpole/skrl.ppo num_envs=64 algo.agent.learning_rate=1e-3
mxlab train task=cartpole/skrl.ppo logging.interval=20 checkpoint.interval=100
```

### 环境可视化

不训练只查看环境：

```bash
mxlab view env=cartpole
```

查看内置机器人（不创建 RL 环境）：

```bash
mxlab view robot=g1-29dof
```

### 评估

```bash
mxlab play env=cartpole
```

指定 policy 文件：

```bash
mxlab play env=cartpole policy=<path/to/best.[pickle/pt]>
```

### ONNX 导出

```bash
mxlab export-onnx run_dir=<run-dir> output=/tmp/policy.onnx
```

### 部署 artifact 导出

```bash
mxlab export-deploy run_dir=<run-dir> output=artifacts/policy.deploy
```

### 渲染

训练时开启可视化：

```bash
mxlab train task=cartpole/skrl.ppo render=true
```

### TensorBoard

```bash
tensorboard --logdir runs/{env-name}
```

### 测试

```bash
# 与 PR CI 一致的快速测试（不执行集成、慢速测试）
python -m pytest -m "not slow and not integration"
# 慢速回归、跨模块/进程集成分别执行
python -m pytest -m "not integration and slow"
python -m pytest -m integration
```

`integration` 包含真实 HTTP、子进程/分布式、ONNX round-trip 及完整 simulator 集成等跨系统契约；
依赖要求由对应 package/测试声明。真实 GPU 测试同样标记为 `integration`，仅在配置好运行时的专用环境执行；
无 GPU 时的 skip 不替代执行分层。完整执行不加 `-m`，会包含这些测试。

RL 测试按所有权组织：`motrix_rl/tests` 覆盖公共契约与控制面；`motrix_rl_builtin/tests`、
`motrix_rl_skrl/tests`、`motrix_rl_rslrl/tests` 覆盖各插件实现；根目录 `tests/` 覆盖 workspace CLI 和 task 配置集成。
插件与 workspace 集成测试需要安装相应依赖；完整验证使用 `sh install.sh --all` 后运行：

```bash
python -m pytest motrix_rl/tests motrix_rl_builtin/tests motrix_rl_skrl/tests motrix_rl_rslrl/tests tests
```

### Issue 与 PR 提交规范

Agent 与人工贡献者均须遵循 [贡献指南](CONTRIBUTING.md) 中的分支、commit、测试和评审规范。
提交可复现 Bug 使用 [Bug 模板](.github/ISSUE_TEMPLATE/bug_report.md)，具体功能请求使用
[Feature 模板](.github/ISSUE_TEMPLATE/feature_request.md)；使用问题和设计讨论按
[支持指引](SUPPORT.md) 进入 Discussions。

创建或更新 PR 时按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md) 填写，关联 Issue，记录实际执行的
验证命令、结果和未执行项及原因，不要将跳过、dry-run 或静态检查表述为运行验证通过。

提交、push 或发布 Issue/PR 内容前，Agent 必须检查待提交 diff、待推送 commits，以及正文、日志、截图和附件，
不得泄露本地敏感或隐私信息。具体检查范围与脱敏要求见
[贡献指南的隐私与敏感信息规范](CONTRIBUTING.md#privacy-and-sensitive-information)。

### 提交前检查

push / 提交 PR 前，先在本地跑一次 pre-commit 钩子（ruff check、ruff format 等），确保 CI 不因 lint 失败空转：

```bash
prek run --all-files
```

若 hook 自动修改了文件，将修改并入提交后再 push。

## 架构要点

- **Backend 无关 core**：`motrix_env_core` 不 import 任何 simulator；前端只通过 `motrix_env_core.sim.registry` 解析 backend。
- **多后端训练**：同一环境支持不同仿真 backend，backend 是配置级别的字符串选择。
- **环境命名**：简单字符串标识（例如 "cartpole"）。
- **自动 backend 选择**：SKRL 下训练脚本根据 GPU 可用性自动选择 JAX 或 PyTorch；RSLRL 仅使用 PyTorch。
- **结果存储**：训练结果保存在 `runs/{env-name}/` 目录结构中，包含 checkpoint 和 TensorBoard 日志。

## 备注

- JAX 与 PyTorch backend 均支持 CUDA。
- MotrixSim（`motrixsim` / `motrixsim-core`）通过公开 PyPI 分发。
