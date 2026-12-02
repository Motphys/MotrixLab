# 训练指标、日志与终端展示

## 摘要

训练观测通过 `TrainingMetrics` 一次记录，分发给持久化日志、终端面板或外部输出对象。各输出端独立聚合和调度；普通指标按名称自动分组，摘要和专用视图只改变展示，不改变日志中的指标身份。

本文说明共享框架契约及 APPO、FastSAC 的接入边界。算法与数据所有权分别见 [APPO 设计](./appo.md)和 [FastSAC 异步训练设计](./fastsac-async-heterogeneous-trainer.md)；HTTP/JSONL 记录格式、环境变量和交付语义以 [Live Metrics 设计](./live-metrics.md)为准。

## 1. 数据流与职责

```text
环境 / collector / learner
        │ 原始观测、完成回合、阶段计时
        ▼
provider 指标映射与必要的跨 worker 聚合
        │ canonical key/value
        ▼
TrainingMetrics
  ├─ 统一进度、最近回合统计、吞吐量
  ├─ TrainingLogger ── TensorBoard + MotrixLiveLogger
  ├─ MetricsPanel ──── Overview / Timing / System 或纯文本
  └─ 外部 MetricsSink
```

| 组件 | 负责 | 不负责 |
| --- | --- | --- |
| `TrainingMetrics` | 统一进度、观测分发、共享 episode/throughput、事件分发 | 选择主输出端、关闭借用的 sinks |
| `MetricsSink` | 定义结构化接入协议 | 注册、继承框架基类或统一输出频率 |
| `TrainingLogger` | host 指标窗口、iteration 输出节拍、后端分发 | 设备热路径统计、终端布局 |
| `MetricsPanel` | 显示窗口、前缀分组、摘要投影、终端刷新 | 重新定义算法指标或另算吞吐量 |
| `TrainingPanelSession` | Console/Live、阶段切换、键盘与终端恢复 | 训练指标聚合和算法流程 |
| `CollectorStatsTracker` | 环境统计、最近回合、报告窗口和快照 | 环境 reset、timeout bootstrap、算法决策 |
| provider | 生产数值、定义 iteration、计时边界、指标命名及多 worker 聚合策略 | 重复实现上述通用机制 |

日志模块位于 `motrix_rl.log`，终端渲染位于 `motrix_rl.console`。provider 不直接构造用于渲染的 `TrainingPanelStats`。

## 2. 统一记录 API

### 2.1 进度与记录顺序

```python
metrics_logger = TrainingMetrics(
    sinks=[training_log, panel],
    initial_iteration=resume_iteration,
    initial_env_steps=resume_env_steps,
)

# 完成本轮采集 / 更新后：
metrics_logger.record(values)
metrics_logger.advance(iterations=1, env_steps=batch_transitions)
metrics_logger.flush(force=is_final)
```

- `iteration` 是算法定义的主进度：APPO 为 learner update count，FastSAC 为完成采集批次或全批环境等价进度；不保证等于梯度更新次数。
- `env_steps` 是累计环境 transition 数。APPO 使用 learner 已消费量，FastSAC 使用已采集量。
- `advance()` 接收非负增量，不自动输出。异步父进程用真实观测减当前进度，重复 poll 的增量为零。
- `record()` 只接受 mapping；标量是一个样本，iterable 是多个样本。generator 在分发前只物化一次，所有 sinks 得到相同样本。
- `flush()` 是输出机会，不保证所有端都写出；每个 sink 自行判断是否到期。
- 最终输出使用 `force=True`。`close()` 不猜测最终进度，也不代替日志的最终 flush。

底层 TensorBoard/live 协议仍使用 `step` 字段，由适配器将 `iteration` 写入；checkpoint 和 IPC 已有字段不因此改名。

### 2.2 外部输出端

满足 `MetricsSink` Protocol 的对象即可接入，无需继承或注册：

```python
record(metrics)
advance(*, iterations=1, env_steps)
flush(*, force=False)
start(*, now)
event(name, *, iteration, data)
```

sinks 应以相同恢复基线创建，各自配置聚合策略。dispatcher 自己持有权威进度，不从 logger 或 panel 反读。`start()` 或不关心的事件可由 sink 明确实现为空操作。

`TrainingMetrics.event()` 默认使用当前 iteration；延迟收到的 checkpoint 通知可指定保存时的 iteration。`checkpoint(path, iteration=...)` 生成一次 `checkpoint_saved` 事件：logger 记录，面板显示提示，其他 sink 按自己的事件策略处理。只有文件保存及产物登记成功后才能发送该事件。

### 2.3 输出周期与采样周期

三种周期互相独立：

| 周期 | 所有者 | 示例 |
| --- | --- | --- |
| 观测发布 | 数据生产方 | 设备指标窗口 drain、worker payload 发布 |
| 持久化输出 | `TrainingLogger` | 每 N iteration 写出 |
| 终端刷新 | `MetricsPanel` | 秒级 wall-clock 刷新 |

不能用某个 sink 的 `due()` 决定所有观测的生产频率。FastSAC 的设备统计由明确的 `observation_schedule` 或 worker 发布节拍控制，只在边界转换为 host 数值；面板可以更频繁地刷新进度和最近观测，不因此增加 GPU 同步。

对于 FastSAC sync，昂贵标量只能在完成本轮、判断观测发布边界后提取，因此允许 `advance → 边界取值/record → flush`，不为形式顺序增加逐步 `.item()` 或空记录。

刷新是协作式的：等待数据、更新完成和保存成功都是刷新机会。长时间编译、GPU update 或第三方阻塞期间不保证重绘；框架不为 UI 增加线程或 CUDA 同步，也不补发一串过期帧。

## 3. 聚合、回合与速率

### 3.1 输出窗口

`TrainingLogger` 与 `MetricsPanel` 使用独立的 `MetricAccumulator`：

- 创建时确定 key 的 `mean` / `last` 策略，未指定的动态 key 使用默认策略。
- `mean` 按样本累计 sum/count，不是对每次调用的均值等权平均；`last` 保留最近样本。
- 空 iterable 不产生观测。缺失值不伪造零或 NaN 占位，真实 NaN/Inf 由后端按其协议处理。
- 一个输出端清空窗口，不影响另一个输出端。

`TrainingLogger` 的 `IterationLogSchedule` 支持跨阈值和恢复基线：异步观察从 19 跳到 23 仍可越过 interval=20 的边界；一次跳过多个区间只输出当前窗口，不补历史窗口。成功输出后清空并推进边界，空窗口不推进。

多后端写入不是事务。某后端写入后另一后端失败，即使待输出样本保留，重试也可能重复已写入的数据。

### 3.2 最近完成回合

一个 episode 是某个环境行从开始到终止或截断的完整轨迹，不是 rollout chunk 或训练 iteration。未结束的轨迹可以跨越多个 chunk。

`TrainingMetrics.record_episodes(returns, lengths)` 一次消费新增完成回合，维护所有并行环境最近 100 条记录；不足 100 条按实际数量计算，首次完成前不发布均值。输出：

- `episode/recent_return_mean`
- `episode/recent_length_mean`

最近回合窗口不会因日志或面板 flush 清空。累计完成数只在内部维护，不发布 `episode/completed`；恢复累计训练进度不会伪造未保存在 checkpoint 中的 episode 历史。

return 必须来自原始环境 reward，不从 bootstrap 调整后的训练 batch 重算。原始性由 collector 的生产契约保证，输出层只统计收到的样本。

### 3.3 吞吐量、训练起点与 ETA

`TrainingMetrics` 是共享速率的唯一生产者：

- `throughput/env_steps_per_s`
- `throughput/iterations_per_s`

面板直接读取这些值，不维护第二套速率计算。等待期间，dispatcher 按秒级重新观测当前计数，使停顿反映到滚动速率；不重复登记 episode 或计时样本。

`start()` 按当前计数重锚定训练时钟和速率，排除 boot/compile/barrier 等启动等待，保留累计进度与待输出观测。ETA 优先使用有效迭代速率；fallback 只使用本次调用的 `iteration - initial_iteration` 和训练 elapsed。无正速率时 ETA 不可用，完成时为零。

## 4. 终端阶段与展示

### 4.1 阶段对象与所有权

```python
with TrainingPanelSession.open(title=..., screen=True) as session:
    boot = session.boot_panel(workers)
    boot.message("starting workers")
    boot.mark_ready("collector")

    panel = session.metrics_panel(
        total_iterations=max_iterations,
        initial_iteration=training_log.iteration,
        initial_env_steps=training_log.env_steps,
        reductions=training_log.reductions,
        default_reduction=training_log.default_reduction,
    )
    # panel 作为 MetricsSink 接入 TrainingMetrics
```

session 仅拥有终端和当前阶段身份。创建新阶段后，旧 handle 不再更新、采样或绘制；关闭后也不输出。`session.close()` 强刷当前 metrics 阶段的待处理数据后停止 Live；当前若为 boot，不生成假的训练帧。日志最终 flush 仍由 trainer 负责。

`BootWorker` 只包含固定的显示名称和可选日志路径。`BootPanelView` 记录就绪集合、启动状态和阶段消息，`refresh()` 节流读取 worker 日志尾部；它不启动进程、不判断健康、不控制 barrier。底层 `BootPanel` 只渲染固定尺寸布局。

TTY 中使用 1/2/3 切换 Overview、Timing、System；非 TTY 使用节流纯文本输出，不输出交互式 redraw。两种模式都显示最近成功保存的 checkpoint 路径。

### 4.2 自动分组与显式投影

普通指标只保存一份 canonical mapping，在渲染边界按名称分组：

```text
train/policy/loss → train 组 / policy/loss 标签
collector/0/ring_fill → collector 组 / 0/ring_fill 标签
score → ungrouped 组 / score 标签
```

所有非空组自动生成，组名不决定颜色、精度或正负号；不固定合并 collector、learner 等角色。组名和 label 按 literal 文本显示。新增 group 无需修改 renderer。

| 配置 | 默认行为 | 关闭或覆盖 |
| --- | --- | --- |
| `ThroughputSummary` | 顶部投影两个 `throughput/*` key | 可自定义 exact keys；`None` 关闭卡片 |
| `EpisodeSummary` | 顶部投影两个 recent episode 均值 | 可自定义 exact keys；`None` 关闭卡片 |
| `TimingView` | `timing/` 路由至 Timing 专页，Overview 不平铺 | 可改 prefix；`overview=True` 保留平铺 |

摘要只隐藏实际投影的精确 key，不隐藏整个 group：`throughput/custom_rate`、`episode/custom` 等仍正常展示。关闭摘要时对应普通组完整显示。canonical metrics 和日志内容不受这些配置影响。

Timing 专页显示完整树和直接父节点 SHARE；不能构成时长树的同 namespace 指标进入附加区，纯文本也保留 detail 输出。System 专页及 System Health 卡片使用结构化硬件观测。

## 5. 计时契约

### 5.1 指标路径与单位

计时指标使用秒值、斜线路径和 `_s` 后缀；面板渲染时转毫秒：

```text
timing/learner/total_s                 → learner 的显式总时长
timing/learner/update_s                → update 的显式时长
timing/learner/update/optimize_s       → update 下的 optimize
```

`total_s` 定义所在父路径的耗时，不是子项名称。父时长必须显式提供，缺失时不对子节点求和；SHARE 使用直接父节点的正时长，父时长缺失或为零则不显示占比。

collector 与各 learner 是独立并发根，不相加成串行总时长或跨进程占比。多 learner 概览对各显式有效 total 取均值，详细树保留 rank 名称。

携带 root/total_s 的完整报告定义当前阶段集合：新报告缺席的旧阶段从 latest 和 pending 中移除，共同阶段保留当前显示窗口中的 mean 样本；没有新 root 报告时保留整树。

所有计时反映已有 host wall/enqueue 边界，不是精确 GPU kernel 执行时长。显示不额外插入 CUDA events 或同步。

### 5.2 core Perf 与设备统计

`ArrayEnv` 基类拥有 `Perf`。`PerfTimingWindow` 明确借用并独占该 profiler 的报告窗口：start 清历史并 enable，snapshot 消费 step 子树后 reset，close 恢复原 enabled 状态；这些操作要求没有活动 scope，不能让多个消费者相互 reset。

`PerfNode` 直接递归转 `TimingNode`，保留深层 scope 及各自均值；环境子阶段挂入 collector 自测 env_step 下，父分母仍是外层 wall 测量。`timing_metrics()` 再将树直接投影为 canonical 秒值，不经点分路径字典往返。

`TensorMetricWindow` 在原设备 FP32 累积 detached 标量，创建时配置 mean/range 策略；动态 reward key 可显式配置默认 mean。只在 drain 边界转 Python 标量，不能用逐 update 的 `.item()` 代替。`TimingWindow` 则维护普通阶段时长的独立 sum/count。

## 6. 系统观测与进程日志

### 6.1 系统指标路由

`SystemSampler` 生成 UI 无关的 `SystemStats`。面板使用自己的 sampler 生成硬件卡片；`TrainingMetrics(system_sink=training_log)` 另按 `system_interval_seconds` 采样，只把生成的 `sys/*` 发给该已连接 sink，不广播到普通 console 指标组。不指定 system_sink 即关闭系统日志采样。

FastSAC logger 将 `sys/` 配置为 live-only，APPO 不自动新增系统日志。用户显式 record 的 `sys/custom` 仍正常分发和展示，不由 renderer 隐式过滤。

### 6.2 worker 输出与错误

`WorkerRuntime.log_path` 配合两阶段隔离：父侧在 spawn 的短作用域重定向 fd 1/2，覆盖子进程重导入输出；child bootstrap 在运行初始化前配置日志和 fd，捕获 Python print、stderr、warnings 及 native 输出。父侧作用域立即恢复自身 fd。

fd 重定向是进程全局行为，worker 必须串行启动；guard 中不绘制面板，其他父线程在该短区间的输出也可能进入 worker 文件。普通 worker 不依赖 Rich。

错误通道由 `Worker.start()` 创建。bootstrap 捕获异常、发送有界摘要后重新抛出；完整 traceback 保留在进程日志。`WorkerHandle.check()` 非阻塞、缓存失败，无报告时仍按非零 exitcode 报错；正常退出是否提前由 provider 判断。退出后 `close()` 释放进程和接收端，启动失败清理两端。

父进程自身作为 learner 时使用 `scoped_file_logging` 路由明确的 Python logger namespace，作用域退出恢复 handlers、level、propagate；不拦截 stdout/native，也不关闭借用的 handlers。

## 7. Provider 接入

### 7.1 APPO

- collector 子进程生成 transition chunk 和一次性 `CollectorMetrics`，父进程是 learner。
- boot 完成边界是环境信息、learner、初始权重和 transport 已就绪；进入训练循环前创建指标阶段并 start。首个 chunk 等待和首次 update 都属于训练，不在循环内调用 boot API。
- 每个成功消费并更新的 chunk 只登记一次 episode delta。reward terms 在设备上按 chunk 累积，末尾归约并清空；env metrics 使用 chunk 最后状态。sideband 先于 ring 发布，父进程按顺序一对一消费。
- APPO 只保留 `metric_values()` 无状态映射：train/env/reward、weight lag、queue depth 与计时。共享框架拥有最近回合与双输出，不保留算法私有 state/snapshot 包装。
- learner processing=ingest+update，update 是包含 optimize 和 weight publish 的实测范围。日志和显示各自对该范围求窗口 mean。

### 7.2 FastSAC

- sync 的无状态 `sync.metrics.metric_values()` 负责命名；collect/learn 通过 `TimingWindow` 每成功 batch 记录，warmup learn 显式为零。设备窗口仅在 observation 发布边界 drain。
- async 的 `AsyncTrainingStatsSource` 拥有队列和 latest 快照；aggregator 只维护更新速率、版本差分和 warmup 转换；纯 `metric_values()` 执行算法聚合，不缓存 source 配置或承载日志节拍。
- `LearnerStatsPublisher` 管观测窗口、首次/首 update/对齐/最终 partial 发布，不持有 agent/learner。队列满时按既有非阻塞策略丢弃完成窗口。checkpoint 走独立事件，不在统计 payload 重复传路径。
- collector 使用可重复读取的 `CollectorStats`：最近回合均值与累计完成数不是同一窗口，不能用累计数加权最近均值；reward/timing 报告窗口在 snapshot 清空，latest 环境指标保留。APPO 的 chunk episode delta 不等同于这种快照。
- 多 collector 聚合维持等权均值、policy lag 最大值等算法策略。计时在 canonical key 上聚合，已聚合的 worker 均值在父输出端使用 last，不二次平均。
- collector/learner 任务继承 Worker；DDP、slot handshake、startup barrier、首份数据 gate 和同组停止仍归 FastSAC。handoff 后按当前计数 start，排除 worker 初始化时间。

普通指标按职责归组：`train/` 是优化指标，`collector/` 是采集状态，`learner/` 是更新、buffer、权重发布及 replay 预热状态；`reward/`、`env/` 保留环境观测。没有额外的 async/runtime/diagnostics 顶层分类。ring fill 的 slots 与 APPO queue depth 的 chunks 是不同单位，不以改名伪装成同一指标。

## 8. 验证边界

低成本测试覆盖聚合权重与清空、独立 sink 节拍、恢复进度、空样本/真实非有限值、动态分组及 literal 名称、摘要精确隐藏、计时树与并发分母、阶段退役、非 TTY checkpoint 文本、资源失败时的清理。

进程集成覆盖真实 spawn、原始 episode/timeout 分流、reward sideband、checkpoint 和 warm resume。真实 TTY 的键盘切换/Ctrl+C恢复、GPU/NCCL 多 learner、CUDA IPC、compile/capture 与训练性能需在相应环境单独验收；快速测试、静态检查或 skip 不能替代这些证据。
