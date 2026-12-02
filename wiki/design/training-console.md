# 通用训练终端与 APPO 接入设计

## 摘要

为 [issue #199](https://github.com/Motphys/MotrixLab/issues/199) 提供共享训练终端方案：复用 `motrix_rl.console` 的会话、三视图与聚合工具，在框架层补齐恢复训练计时、缺失值、存储单位、刷新前节流、启动状态及 worker 日志隔离；APPO 只负责自身指标映射和主循环接入。

本文描述已实现的首版方案。第一期支持单 collector、父进程 learner，不引入监控线程，不改变算法、transport 协议、训练预算、checkpoint 格式或 TensorBoard/live-metrics 输出语义。算法及数据所有权见 [APPO 设计](./appo.md)，外部指标协议见 [Live Metrics 设计](./live-metrics.md)。

## 1. 结构与所有权

```text
APPO collector ── 现有 chunk + CollectorMetrics ──> APPO trainer（父进程 learner）
                                                      │
                                          APPO 指标映射与显示窗口
                                                      │
                                           TrainingPanelStats
                                                      │
                              motrix_rl.console.TrainingPanelSession
                                        ├─ TTY：Overview / Timing / System
                                        └─ 非 TTY：节流纯文本快照

APPO trainer ── 原有 logging.interval 分支 ──> TensorBoard / live metrics
worker stdout / stderr / logging / warnings ──> run_dir/logs/collector.log
worker failure ── 原有 error pipe ──> 父进程异常与日志路径
```

- `motrix_rl.console` 拥有渲染、刷新策略、终端输入和恢复，不认识 learner、chunk、Torch tensor 或算法配置。
- `EpisodeWindow`、`RateTracker`、`TimingWindow` 保持普通 Python 数据工具；算法侧决定计数和观测边界。
- APPO trainer 持有显示窗口和最后一份 learner metrics，每个已消费 chunk 只登记一次。共享 sampler 在显示到期时调用，不在每个 update 调用。
- worker 输出隔离属于 `motrix_rl` 的进程运行机制，不属于 console，也不要求 worker 依赖 Rich。
- APPO 不导入 builtin。启动状态表与日志尾部归共享 console；FastSAC 的 stats source/aggregator、启动 barrier、readiness gate 和监控循环仍归算法实现。

## 2. 共享 console 的最小补齐

### 2.1 数据契约

扩展现有 `TrainingPanelStats`，不另建平行 snapshot/event 协议：

| 数据 | 契约 |
| --- | --- |
| `iteration` / `total_iterations` | 累计进度；APPO 分别为 learner update count 与 max iterations |
| `initial_iteration` | 本次调用恢复后的起始进度，fresh run 为 0；供累计平均速率与 ETA 使用 |
| throughput 标签 | 速率单位固定显示 `env-steps/s`；consumed 口径由 steps 行的 `env-steps (consumed)` 标注表达，不把 learner consumed 描述为 collector sampled |
| episode mean | 接受 `None` 并渲染为 `n/a`；已有调用方使用的非有限占位值也渲染为不可用，而不是有效的 0 |
| `episodes` | 明确累计范围；APPO 为本次调用中随已消费 chunk 收到的完成 episode 数；TTY 与纯文本都显示 |
| timing group total | 允许对分组显式给出分母或无分母，避免只靠 collector/learner 字符串前缀推断比例 |

总环境步数与 episode 数要出现在概览和纯文本中，不能只放在隐藏的 timing diagnostics 中。非 TTY 同样显示最后成功的 checkpoint 路径。

恢复后的平均更新速率与 ETA：

```text
updates_this_invocation = iteration - initial_iteration
average_update_rate = updates_this_invocation / training_elapsed
ETA = max(total_iterations - iteration, 0) / average_update_rate
```

没有正的可用速率时显示 `n/a`，训练完成时 ETA 为 0。滚动 FPS 与滚动 updates/s 使用 `RateTracker`，不以恢复前的历史计数除以本次耗时。共享 renderer 的迭代速率 fallback 也必须使用本次调用增量。

不把 APPO 数据硬塞成 replay buffer。共享 renderer 必须在两种输出模式中尊重标签和单位；没有 storage 的算法可以不显示该行，但本期不增加 storage registry。

### 2.2 刷新策略

在 `TrainingPanelSession` 增加公开的到期判断（例如 `due()`），由 `TrainingPanelSession.boot_panel(workers)` 绑定 worker 列表并返回 `BootPanelView` 阶段句柄。 统一管理 monotonic deadline。只有到期时，算法侧才生成快照、计算显示窗口、采样系统信息并 `submit()`；不能先做昂贵采样，再依赖 `submit()` 丢弃输出。

- 默认沿用秒级刷新；不新增算法专属的刷新配置体系。
- update 完成、等待 ring 数据的轮询、启动等待的轮询都是协作式刷新机会，和 `logging.interval` 无关。
- 每次刷新推进 deadline，不因训练较慢而补发一串历史帧。
- 周期 checkpoint 成功、最终保存成功和退出允许强制刷新；强制刷新可复用最近系统样本，不必额外探测 GPU。
- 无后台刷新线程时，单次长 learner update、compile/capture 或阻塞第三方调用期间无法保证秒级重绘。调用前显示阶段消息，返回后立即检查刷新；不为 UI 插入 CUDA 同步或拆分算法执行。
- 等待期间可重新观测当前计数，使 rate 窗口反映停顿；不得再次登记 episode 或 timing 样本。

### 2.3 启动状态与生命周期

`BootWorker` 只携带 spawn 时固定的事实：`name` 和可选 `log_path`。共享 `BootPanel` 是纯渲染器，负责状态表、日志尾部和固定尺寸布局，不创建 Console/Live，不判断进程健康或启动完成。

`TrainingPanelSession.boot_panel(workers)` 绑定 worker 列表并返回 `BootPanelView` 阶段句柄。输入按类别划分：构造参数是 spawn 固定的结构（worker 身份与日志路径）；`mark_ready(*names)` 与 `start()` 是单调状态事件（就绪集合、barrier 释放）；`message(text)` 覆盖式更新阶段行；`refresh()` 按会话节奏重绘使日志尾部滚动。行内状态由渲染器从记录的事实派生。同一个 session/Live 展示启动画面；TTY 事件立即重绘，非 TTY 仅打印事件本身。创建 `metrics_panel()` 切换为训练阶段并让启动句柄退役，session 统一关闭终端资源。启动不构造假的 TrainingPanelStats，也不把算法的 barrier、超时或启动阶段枚举放进框架。保存成功经 `checkpoint(path)` 在训练帧显示；收尾阶段不提供独立消息 API，最终帧定格于 close。

FastSAC 与 APPO 各自生成 worker 快照并控制启动到训练的切换；FastSAC 保留 ready barrier 和首份统计 gate。APPO 在现有等待轮询中刷新 collector 日志，阻塞 learner 构造期间不引入刷新线程。

APPO 的父进程就是 learner 进程：trainer 使用框架 `scoped_file_logging` 将 `motrix_rl_appo` 命名空间及其正常传播的子 logger 写入 `run_dir/logs/learner.log`，不向父终端重复传播；这只路由 Python logging，不拦截 stdout/native 输出。作用域退出恢复 handler/level/propagate，借用 handler 不关闭。异常写入文件后继续向外传播，ExitStack 保证即使 worker 清理失败仍关闭日志和面板。boot panel 展示 learner 状态行和日志窗格；最终训练统计强制刷新后才报告保存通知。

APPO boot 阶段负责启动 collector/等待环境信息、构造并恢复 learner、发布初始权重和建立 transport。发送 CollectorConnection 后即创建 MetricsPanel/TrainingMetrics 并 start，然后进入训练循环；等待首个及后续 chunk、第一次 update 的编译/捕获均属于训练阶段，循环不再调用 boot API 或延迟创建指标对象。训练预算已满足的恢复调用也使用同一指标阶段完成最终保存，不走可空 logger 特例。

`TrainingPanelSession.boot_panel(workers)` 绑定 worker 列表并返回 `BootPanelView` 阶段句柄。 在启动 collector 前打开，由上下文管理器或 ExitStack 保证覆盖正常结束、异常、启动失败及 Ctrl+C。清理 worker、writer、pipe、queue 的单项失败不能跳过终端恢复；不吞掉原始训练错误。退出阶段显示停止状态，最终关闭 Live 后再向外传播异常与 traceback。不为 console 安装全局信号处理器。

`checkpoint(path)` 仅在文件保存和 manifest 登记均成功后调用；保留现有会话记住最近 checkpoint 的行为。保存失败不得显示成功通知；没有有效训练帧时也应能显示保存消息。

### 2.4 统一指标入口

`session.metrics_panel(total_iterations=..., initial_iteration=..., initial_env_steps=..., reductions=..., default_reduction=...)` 创建独立 MetricsPanel 阶段；`TrainingMetrics(sinks, initial_iteration=..., initial_env_steps=...)` 借用任意实现 MetricsSink Protocol 的对象，提供唯一 record(mapping)/advance/flush 入口。协议包含 record、advance、flush、start(now=...)、event(name, iteration=..., data=...)，无需继承或注册。dispatcher 自己拥有权威进度，sinks 从同一恢复基线创建，不读取特定 logger 的进度；dispatcher 不查询任一 sink 的 due，也不指定主输出端；flush 只提供输出机会，各 sink 内部独立决定是否到期。设备→host 观测发布节拍由生产方明确控制，不由新增高频sink改变；系统采样使用独立 system_interval_seconds wall-clock间隔。一次 record 将相同样本送进两个独立的 MetricAccumulator，generator 只物化一次；日志按 iteration interval 输出，面板按 wall-clock cadence 输出，互不 drain。算法不再手工构造 TrainingPanelStats，APPO 私有 AppoConsole 删除。

MetricsPanel 阶段对象使用与 logger 对齐的 record/advance/flush，以及 start/due/checkpoint；session 不承载训练数据API，仅管理终端、boot_panel/metrics_panel阶段工厂与关闭。新phase激活后旧handle的事件、指标、采样、绘制均失效，关闭后也不输出。普通指标区完全由完整 key 自动分组：第一个 / 前为组名，剩余完整相对路径为组内label，无 / 归 ungrouped；不特判 train/reward/env 或合并 diagnostics，所有非空组动态生成，所有组使用相同数值格式规则。快照只保留 canonical metrics mapping，不再存专用字段或额外 metric_groups 缓存。episode/timing/system 的顶部摘要与专页只是额外投影。ThroughputSummary 是显式摘要配置，默认绑定 throughput/env_steps_per_s 和 throughput/iterations_per_s，面板只读共享观测，不重新计算速率。仅已显示的精确key从普通分组隐藏，throughput/custom等仍动态显示；配置为None时移除顶部吞吐卡且普通分组完整显示。EpisodeSummary 同理默认绑定 episode/recent_return_mean 和 episode/recent_length_mean，仅这两项投影顶部并隐藏普通行；episode/custom保留自动分组，episode_summary=None时无顶部episode卡且普通分组完整显示。canonical mapping始终保留全部keys。TimingView(prefix="timing/", overview=False) 显式将计时命名空间路由至专页，默认不在overview普通指标区生成timing组；overview=True可保留平铺。canonical映射和日志不变，顶部Collect/Learn摘要保留。非_s或不能构成树的同namespace指标在Timing专页附加区及纯文本detail区可见，不静默丢弃。timing 使用秒值、斜线层级和 _s 后缀；total_s 显式定义所在父路径总时长，不猜测子项总和，渲染时转毫秒。结构化系统硬件观测仍由框架采样，boot/checkpoint 保持事件接口。

计时报告携带 root/total_s 时定义该 root 的完整当前阶段集合：删除 latest/pending 中缺席旧阶段，共同阶段保留各自窗口 mean 样本；没有新 root 时保留整树，不拼入过期子阶段。多 learner 概览对 learner[N]/total_s 有效时长取均值，不相加并发时长。

TrainingMetrics 统一根据进度生成 throughput/env_steps_per_s 与 throughput/iterations_per_s，记录到两端而非只在面板生成；等待期间flush按秒级重新观测当前计数，使停顿速率能衰减至零，面板和日志消费同源数值。start() 在 boot/handoff 完成后按当前观测计数重锚定训练 elapsed 和速率，保留恢复累计计数与缓冲指标，排除 spawn/compile/barrier 时间。

TrainingMetrics checkpoint(path, iteration=...) 生成统一 checkpoint_saved 事件并分发所有sink；logger写事件，MetricsPanel显示提示，其余sink可明确忽略。事件默认dispatcher当前iteration，保留延迟历史iteration；关闭资源仍由 trainer 所有。TrainingPanelStats 是框架渲染快照，不再公开 submit；MetricsPanel 内部提交渲染结果给 session 的私有终端入口。session.close 强制输出当前 metrics 阶段未刷新的数据，当前若为 boot 不生成假训练帧。

## 3. APPO 指标映射

APPO 增加一个小型的显示状态组件，建议放在实现包的 `console.py`。它仅接受明确类型的 counters、CollectorMetrics、Python learner metrics 和 phase durations，复用公共窗口并构造 TrainingPanelStats；不持有 learner、writer 或 worker，不发送 IPC，不重建一套通用 trainer abstraction。

| 显示项 | 来源及含义 |
| --- | --- |
| updates | `learner.update_count` / `cfg.max_iterations`，累计更新次数 |
| consumed env steps | `learner.global_step`，每次 update 消费 T×N；不乘 epochs/minibatches |
| FPS | rolling delta(global_step)/delta(monotonic time)，标明 consumed |
| updates/s | rolling delta(update_count)/delta(time) |
| elapsed / ETA | 进入可训练主循环后本次调用的时间；启动状态单独报告启动等待 |
| recent return / length | `record.returns` / `record.lengths` 输入独立 EpisodeWindow，最近 100 个已完成回合 |
| recent episode window | 内部维护本次调用完成数与最近窗口，不发布累计完成数指标；不假装恢复 checkpoint 中不存在的 episode 历史 |
| learner scalars | 显式映射现有 policy/value loss、entropy、KL、learning rate、policy std、grad norm；保留生产者的原有聚合语义 |
| queue | `ring.size()` / `cfg.queue_chunks` 为瞬时 chunks 快照，仅在纯文本 diagnostics/timing 场景按需显示；面板不再有通用 buffer 行 |
| weight lag | 现有 `record.published_version - record.weight_version`，标明 collector chunk 的版本观测，不称为父进程实时最新滞后 |
| transport / device | 已解析的 transition transport、weight transport 与 learner/collector device 记录在训练启动日志，不占面板 diagnostics；面板 diagnostics 只保留随训练变化的 weight lag |
| collector timing | `record.latency_s`，一整个 rollout chunk 的采集 host wall duration，不含之后的 publication/backpressure |
| learner timings | 现有 ingest、optimize、weight publish host wall duration；明确单位与样本边界 |

每个 record 在 learner 成功完成该 batch 后登记一次。原始 episode return 已在 collector 中维护，不从经过 timeout bootstrap 的 batch reward 重算。

### 3.1 时间窗口与并发语义

- EpisodeWindow 独立于日志分支；首次完成 episode 前显示 `n/a`，已有回合后在新回合未完成期间保留最近窗口均值。
- TimingWindow 按显示间隔累计、生成均值后 reset。没有新 timing 样本时显示上一份有效结果并保留样本边界说明，不用 0 假装测量结果。
- learner 的现有 update duration 包含 optimize 与 publish，但不含 ingest。若显示父进程 ingest+optimize+publish 之和，应明确命名为 learner processing host wall，不把它混同为完整 loop wall。
- collector 与 learner 分组并列，绝不把两者相加解释为串行 update 时间，不显示跨进程总 share 或伪造 learn_percent。
- 面板通过 `timings: tuple[TimingNode, ...]` 接收计时森林。每个节点包含 `name`、`duration_ms: float | None` 和 `children`；节点耗时由生产方显式提供，不默认对子节点求和。collector 与各 learner 是独立根节点，不创建跨并发进程的合计。
- SHARE 使用直接父节点的耗时作为分母；父节点耗时缺失或为零时不显示子节点占比。纯组织节点的耗时为 `None`，不借用祖先分母。明细可以不完整或重叠，不强制占比合计为 100%。
- 计时树只在面板刷新时由计时窗口快照构造；训练热路径继续累计原有数值，不重建展示对象。普通文本与 Rich 面板均递归渲染同一结构。
- 所有计时都是现有 host wall/enqueue 边界，不能声称为 GPU kernel 精确执行时间；不增加 CUDA events 或同步用于面板。

### 3.2 日志窗口完全独立

APPO 的日志输出经共享 `TrainingLogger`（TensorBoard + live，与 FastSAC 同一入口），TensorBoard 不可用时降级为 live-only。TrainingLogger 直接拥有 host 聚合窗口，创建时通过 `reductions` 定义各 key 的聚合方式，未列出的动态 key 使用 `default_reduction="last"`。`record(metrics)` 统一接收 mapping，标量为单个样本、iterable 为多个样本，不提供单 key 重载或 record_many；只累积、不输出，不重复指定策略；mean 按样本累计 sum/count，last 保留最新值。空样本不产生输出；策略在构造时复制并校验，不随窗口清空而改变。进程日志工具统一位于 `motrix_rl.log.process_logging`。创建时 initial_iteration/initial_env_steps 定义恢复基线；`advance(iterations=1, env_steps=...)` 只累加非负增量，不自动输出。同一轮所有输出共享只读 iteration/env_steps 上下文；异步父进程按真实观测减当前 logger 计数推进，重复 poll 的增量为零。`flush(force=False)` 按内部 iteration 跨阈值判断 interval（非正 interval 沿用每步输出），强制输出由调用方决定，不依赖算法 max_iterations；成功输出后清空窗口，空窗口不重复发送。后端 `_emit()` 为私有实现，所有标量都通过 record/flush。统一执行顺序为完成本轮工作 → record普通观测 → advance → due时补充昂贵窗口观测 → flush → checkpoint事件。每个sink拥有自己的输出节拍；FastSAC设备/collector昂贵观测用独立observation_schedule按发布interval或最终边界drain，输出端只消费最近观测。FastSAC sync允许先advance，再按观测发布节拍record该边界观测；不为形式顺序增加逐步 GPU→host 同步或空 record。常规 flush 不 force，最终输出才 force。FastSAC 已聚合 payload 按 last 记录，禁止对 worker 窗口均值再平均。系统指标按构造时 live_only_prefixes=("sys/",) 路由，不在 flush 传后端参数；缺失指标不记录，真实 NaN/Inf 保留，取消占位NaN和名单协议。event 默认当前 iteration，也可显式覆盖历史事件 iteration（例如延迟到达的 checkpoint 通知）。close 仅关闭后端，不猜测最终 step，不隐式输出尚未 flush 的样本。

APPO 仅保留接收 learner_metrics、CollectorMetrics、StageTimings 与 queue_depth 的无状态 metric_values 映射，不构造中间 observation/state/snapshot 包装。TrainingMetrics.record_episodes(returns,lengths) 一次消费新增完成回合，在共享的 EpisodeWindow 维护最近100回合与累计完成数，随后把同一快照送入日志/显示窗口；该最近回合窗口不因任一输出 flush 清空，恢复进度也不伪造历史回合。learner/env/diagnostics 直接通过 record(mapping) 分发，不另存算法侧 latest 缓存。episode/recent_return_mean、episode/recent_length_mean 是最近回合均值（不足100按实际数，未完成回合不纳入），累计完成数仅内部维护，不再发布 episode/completed 或在面板重复显示；删除旧 Train/mean_* 区间均值语义。train/*、env/*、collector/weight_lag、collector/queue_depth 两端覆盖和命名一致，不再显示侧过滤 learner 白名单。

统一 timing/* 秒值映射定义 rollout、ingest、optimize、weight_publish、update、processing；update 包含 optimize 与 publish 的完整实测范围，processing=ingest+update。日志与显示均求各自输出窗口内均值，console 仅转毫秒并渲染树（processing 的 children 为 ingest/update，update 的 children 为 optimize/publish）。两个窗口不互相清空，窗口边界不同时数值可不同但定义相同。logger 对 latest/recent snapshot 采用 last，只有 timing keys 采用 mean，不对 recent mean 再求均值。最终迭代强制输出。使用 TrainingLogger 的 provider 同步迁移至单一 mapping record/flush 入口，不保留公开即时输出兼容方法。

异步轮询可能跳过 step 的整数倍。通用 `IterationLogSchedule` 从 initial_iteration 后的下一个区间开始，达到或跨过阈值输出一次，再将阈值推进至当前 step 之后；重复观测同一步不补发历史窗口。TrainingLogger 的 host 窗口复用该节拍，只有成功输出后推进；FastSAC 父进程 aggregator 只生成当前观测，不拥有日志 schedule 或 TrainingLogRecord；重复快照按 last 记录，不增量平均。worker 的观测发布节拍独立于父日志节拍，保留初始、首update和最终报告。FastSAC 面板使用共享 RateTracker 和 monotonic 时间，首秒按真实采样跨度计算速率而非人为限制分母为一秒。

系统采样由 `motrix_rl.system_metrics.SystemSampler` 生成 UI 无关的 `SystemStats`；面板和 `motrix_rl.log.system_metrics.system_scalars` 各自映射同一观测，不以 TrainingPanelStats 作为日志输入。TrainingMetrics(system_sink=logger) 显式启用并只向该已连接sink发送系统采样，不再广播给面板；省略system_sink即关闭系统日志采样，无额外system_logging布尔。MetricsPanel自身采样只负责System Health结构化卡片，避免普通sys组重复；用户显式record的sys/custom等仍正常广播、动态分组，不由渲染器隐藏。保持 provider 的输出范围：FastSAC 的 sys/* 仅发 live，APPO 不自动新增系统日志指标。

设备侧 `TensorMetricWindow` 在创建时确定 mean/range 策略，在原设备累计 sum/count/min/max，drain 才转换 Python 标量；不得用每 update 的 float()/item() 替换而引入逐步 GPU 同步。FastSAC worker 的阶段时长使用共享 TimingWindow，输出节拍使用 IterationLogSchedule，首份/首 update 完成通知显式强制发送。

FastSAC 指标按角色分组：collector/policy_lag（max）、collector/ring_fill（slots总和）、collector/{i}/policy_lag与ring_fill（多collector）、learner/weight_version、learner/weight_publishes_per_iteration、learner/updates_per_s、learner/replay_warming；后者是replay预热而非进程启动/编译。统一吞吐只由TrainingMetrics生成throughput/*，不再重复生成diagnostics/collector/env_steps_per_s。同步即时平均reward使用collector/reward_mean；取消async/runtime/diagnostics这三种顶层用途分类。ring slots与APPO queue chunks单位不同，不做同名合并。

FastSAC sync 的 step 统一为完成采集批次数，env_steps=step*num_envs，interval 与最终输出使用完成批次语义，不保留旧零基日志偏移。恢复和 warmup/refill 的策略仍由算法决定。

### 3.3 Collector 快照契约

`motrix_rl.log.collector_stats.CollectorStats` 是可重复读取的最新观测快照，不是 APPO 每 chunk 消费一次的增量记录。`episodes` 是本次 collector 调用的累计完成数，mean_return/mean_episode_length 来自生产方最近回合窗口，不能用累计数作为均值权重；无回合样本用 None，真实非有限观测保留。reward_terms/timings 为报告窗口，env_metrics/diagnostics 为最新值。生产方创建独立映射副本，跨进程发送完整 dataclass 与 TimingNode 树。

`CollectorStatsTracker` 维护最近 N 个完成回合与累计计数，reward terms 按报告窗口求均值，timing 每次 `record_timings` 表示一个成功采集批次（未执行阶段显式记零）。snapshot 清空 reward/timing 窗口但保留最近回合、累计计数与最新 env/diagnostics；绑定的 PerfTimingWindow 将原生 profiler 子树合入快照，不二次平均、不经过路径字典覆盖参数。collector 提供普通数值及明确的 core Perf 对象，core 不读取算法私有字段。

`CollectorStatsTracker` 构造时绑定 collector_id、num_envs/device 与最近回合窗口长度；record_step 接收原始 rewards、显式 episode_done、reward_terms 和环境 metrics，统一维护逐环境 return/length、完成回合窗口及报告窗口。完成行向量化导出后清零；reset(env_ids) 只丢弃指定未完成轨迹，不改变累计完成数/最近窗口，不 reset 环境、不 bootstrap、不读取具体 env。snapshot 不清逐环境未完成轨迹。FastSAC 负责从结果中提取 terminated|truncated 和原始 reward，再提交观测。

启用 `collect_episode_deltas=True` 后，tracker 独立积累完成回合原始样本，`take_episodes()` 消费一次；snapshot/reset 均不消费此增量。APPO 使用增量构造 chunk sideband，在父进程共享状态维护最近100完成回合；环境 metrics 仍在 chunk 末尾归约一次；每步 reward_terms 在原设备 FP32 累积本 chunk 的逐环境均值，chunk 末尾才转 Python 标量并清空。CollectorMetrics 同时携带 env_metrics 与 reward_terms，父侧统一映射 env/* 与 reward/*，两种输出均可见，不额外增加逐步设备同步。reward 分项为环境已加权贡献，不承诺与 bootstrap 后 batch reward 或 episode return 相同。默认快照模式不保存无限增长的增量历史。

FastSAC 保留等权 collector 均值、episodes 求和、policy_lag 取最大值的现有策略；policy_lag 位于 diagnostics，不成为 core 的算法专属字段。缺失均值保持 None，日志不输出对应 key；面板显示 n/a，真实非有限值不作为缺失占位处理。快照重复读取不得重复累积 episode 或进入增量 mean 日志窗口。

### 3.4 统一环境 profiler 采样

ArrayEnv 在基类中无条件拥有 core Perf，RL 适配器使用明确 ArrayEnv 类型和直接 perf 属性。`PerfTimingWindow` 借用 Perf 并独占其报告窗口：显式 start 清空历史并 enable，采样 snapshot 的 step 根后 reset，close 恢复原 enabled 状态；不在活动 scope 内操作。该窗口不与其他 reset 消费者共享同一 Perf。

PerfNode 直接递归转 TimingNode，ns 转 ms，保留所有层级与显式父耗时。环境 step 子阶段挂入 collector 自测 env_step 下，保持外层 wall duration 为该父节点分母，不将各子阶段相加或丢弃深层节点。无 step 样本时不伪造子节点。learner IPC 直接传 TimingNode tuple，取消嵌套字典 total 保留键和算法私有树转换。

## 4. Worker 输出隔离

FastSAC 已有 spawn 继承 stdout/stderr 文件描述符、child 内 logging 配置的两段机制。提取真正通用的文件输出能力到 `motrix_rl`，由 Worker 启动路径复用；FastSAC 原调用方同步切换到定义模块，不保留同一 PR 中间版本的 wrapper。

建议在 `WorkerRuntime` 增加可选日志文件路径，并由 Worker.start/bootstrap 协同处理：

1. 父进程建立日志目录，在 Process.start 的短作用域内让子进程继承日志 fd，覆盖 spawn 重导入 Torch/simulator 时的 Python 和 native 输出。
2. 重定向前后 flush 父进程 Python 输出流，finally 中立即恢复父进程 fd；此机制修改进程全局 fd，必须串行启动，不能声称线程局部重定向。spawn guard 内不渲染 UI；其他父进程线程在该极短区间的输出也可能进入 worker 日志，这一限制需文档化。
3. child bootstrap 在 placement/runtime 初始化前配置 logging 及 fd 1/2，后续 stdout、stderr、warnings、traceback 与 native 输出都留在文件。所有自有 fd 都有明确关闭路径。
4. APPO 给 collector 传入固定日志路径；错误通道由 Worker.start 创建和管理，bootstrap 捕获初始化/run 异常，发送有界 UTF-8 摘要后重新抛出，完整 traceback 留在进程日志。WorkerHandle.check 非阻塞并缓存报告，未收到报告时仍依据非零 exitcode 报 WorkerError；正常退出由算法判断是否提前结束。WorkerHandle.close 在退出后释放进程与接收端，start 失败关闭两端；startup/metrics/stop 的算法协议不混入错误通道。
5. FastSAC async 的 CollectorWorker/LearnerWorker 同样继承框架 Worker；父侧为各 rank/collector 传 WorkerPlacement 和 WorkerRuntime，bootstrap 统一日志隔离、NUMA 和派生 seed。父侧通过 handle.check 消费错误并发送 worker_crashed 事件，错误日志路径指向已有 logs 文件，不另设 error_queue 或重复 async_errors 文件。startup barrier、DDP、ring/weight slots 与全组停止策略仍归 FastSAC。正常结束/启动失败均回收已启动 handles；启动一半失败也必须释放 barrier 和停止同组。

6. 父进程使用同一个 console 的受控输出显示重要 warning/status。关闭 Live 后正常输出最终异常。不引入日志转发队列或日志尾部线程。

警告不再散落到终端，但仍完整可查：启动阶段显示 collector 日志位置，失败时再次给出位置和 error pipe traceback。非 TTY 也保留日志文件和失败摘要，不静默丢弃诊断。`logging.captureWarnings` 不作为必要条件，默认 warnings stderr 本身已写入文件；是否使用它只影响日志格式。

## 5. 实施边界与顺序

1. 补齐共享 panel 的 resume ETA、None/nonfinite 显示、env steps/episodes、storage labels、timing 分母控制、due/status 和纯文本 checkpoint。
2. 提取 worker 文件日志机制，接入 WorkerRuntime；同步迁移 FastSAC 对通用 helper 的调用，保留其私有 startup UI。
3. 实现 APPO 显示状态与父进程 hooks：启动状态、等待轮询、update 后登记、到期采样、保存成功通知和全生命周期清理。
4. 在 APPO 使用说明中描述视图切换、consumed FPS、日志位置与非 TTY 行为；APPO 算法设计链接本文，不重复定义共享契约。
5. 按下节验证后再考虑让其他 provider 采用同样入口。本期不强制改造 SKRL/RSLRL/SuperMimic，也不搬迁 FastSAC 的私有聚合架构。

本方案不新增事件总线、provider registry、监控 daemon、worker-grid、日志 tail、通用 collector 协议或 UI 专用 transport 字段。设计确认后再建立带 TODO 的实施计划，随后进入编码。

## 6. 验证

### 快速契约测试

- panel：fresh/resume 的 ETA 与速率 fallback、完成时 ETA、缺失回合、env steps 与 episode count、queue labels/units、并发 timing 无跨进程 share、纯文本 checkpoint。
- cadence：假 monotonic clock 验证日志 interval 不影响显示、未到期不调用 system sampler、等待轮询可更新状态、强制通知不改变日志窗口。
- APPO 映射：使用 CollectorMetrics 与 Python scalars 验证 consumed counter、resume baseline、raw episode、窗口重置、无重复 episode 登记与现有 learner key 映射。
- lifecycle：正常、启动失败、learner 异常、保存失败、KeyboardInterrupt 均恢复 terminal；成功保存才更新 checkpoint，重复 close 安全。
- 日志不变量：同一固定输入和 logging.interval 下，是否刷新面板不改变 writer/context.metrics 收到的 records、tags、step 与 env_steps。

### 进程集成与人工验收

- spawn 子进程在 import 阶段和 run 阶段分别产生 Python print、stderr、warning、logging、native fd 输出及异常，验证进入日志文件，父终端恢复，错误信息仍可诊断；此项属于 integration。
- CPU CartPole 短训练覆盖首次启动、正常退出、checkpoint、warm resume；记录实际命令与结果。
- 非 TTY 重定向验证节流和无 ANSI redraw 控制序列，并检查 worker 日志与最终失败摘要。
- 真实 TTY 人工切换 1/2/3，分别在启动等待和训练期间 Ctrl+C，确认回显、光标和输入模式恢复。
- CUDA 仅在真实硬件执行后报告支持证据，记录设备、执行模式、transport、命令及结果；不能以静态检查、CPU 冒烟或 skip 代替。

训练日志公开 API 使用 iteration 表达算法主进度，env_steps 表达 transition 数。TensorBoard/live 的底层 step 字段由后端适配保留，checkpoint/IPC 原有 step 字段不受此命名迁移影响。
