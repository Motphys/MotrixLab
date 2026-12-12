# CPU 拓扑调度实验结论

## 摘要

[Issue #251](https://github.com/Motphys/MotrixLab/issues/251) 调查小型 Torch/Inductor 数值 kernel 的 CPU placement。在服务器上，初始化完成后固定 primary 与七个 helpers 可改善孤立 env.step；桌面未显示稳定收益，短程真实训练也未显示端到端收益。

下表为历史候选的测量，不等同于当前 collector-only 实现的性能验收。当前实现与限制见 [Collector CPU placement 设计](../design/benchmark-cpu-placement.md)。默认不启用，不使用 `GOMP_parallel` 私有 ABI，也不通过新增线程 ID 猜测 worker 身份。

## 环境与测量口径

实验源码基线为 `b3378bfb5cf05f8b814816e67c94467e35edd5d8`，两端使用同一源码，未改任务物理或数值公式。

| 项目 | 服务器 | 桌面 |
| --- | --- | --- |
| CPU | AMD EPYC 9J14，96C / 192T | AMD Ryzen 7 9700X，8C / 16T |
| L3 / NUMA | 12 个 L3 / 1 NUMA node | 1 个 L3 / 1 NUMA node |
| Python | 3.10.21 | 3.10.18 |
| Torch | 2.12.0+cu130，GNU OpenMP | 同左 |
| MotrixSim core | 1.0.1.dev143439+nightly | 同左 |

任务为 `g1-wbt-dance`、train mode、2048 环境、固定种子随机 action batch。普通吞吐测量为 100 warmup / 1000 measured steps，采用 sustained env steps/s，不用 median 的倒数代替持续吞吐。

```bash
mxlab bench env.step --env g1-wbt-dance --num-envs 2048 \
  --steps 1000 --warmup 100 --sim-backend motrixsim --breakdown
```

普通吞吐先测；breakdown 另建环境，执行独立阶段计时，阶段值为 aggregate mean。两者不能混用。等待策略保持 bounded spin `10000`；匹配对照中两臂均使用八线程预算。机器不是独占性能环境，启动成本未单独拆分，仿真实际 worker 数未通过受支持查询接口核实。

## 机制边界

- OpenMP pool 是进程共享资源，环境关闭不代表销毁 pool 或恢复 worker placement。
- 使用标准 `OMP_PLACES` / `OMP_PROC_BIND=close`，place0 为完整 allowed CPU 集，其余七个为不同物理核的 singleton。primary 初始化时保持宽 affinity，避免新建仿真线程或编译进程继承单核限制。
- 机制检查使用标准编译的 OpenMP region，在实际 team 内查询 OS affinity。八线程时得到一个宽 primary 与七个 pinned helpers；十六线程会在 singleton 上叠加 workers，因此不能将八线程布局推广到任意预算。
- 新 caller 第一次进入 GNU OpenMP region 可能重新绑定到 place0；仅 import Torch 不等于已完成 caller 初始化。
- `fail_on_recompile` 在固定阶段拒绝冷编译或 guard miss，避免编译器继承窄 affinity。不重试已部分执行的 step，以保护 physics/RNG 生命周期。
- 本地 MotrixSim wheel 另带直接链接的 GNU OpenMP 库；包文件归属检查不证明多运行时隔离或并发安全。

## 候选与负面结果

A 为默认调度，B 为候选；ABBA / BAAB 均为不同新进程交错执行。

| 候选 | 服务器结果 | 桌面结果 | 结论 |
| --- | --- | --- | --- |
| 宽 primary，仅七 helpers 固定在同 L3 | ABBA：199,857 / 189,334 / 189,324 / 200,755 env steps/s | 没有稳定收益 | 服务器回退约 5.5%，不采用 |
| 宽 primary，七 helpers 分散到不同 L3 | BAAB：192,395 / 202,758 / 200,399 / 191,987 env steps/s | 未测 | 分散配置也未改善 |
| 启动即八线程、宽 primary + 同 L3 helpers | ABBA：192,792 / 188,497 / 187,820 / 194,288 env steps/s | 未单独复测 | 启动线程预算一致仍未改善 |

### 仅 eval/obs 固定 primary

七个 helpers 持续固定，primary 仅在 evaluate/observation scope 内固定，退出恢复。直接 CLI 测量：

| 服务器 ABBA | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| sustained env steps/s | 193,705 | 209,946 | 210,796 | 193,079 |
| median ms | 10.565 | 9.727 | 9.699 | 10.613 |
| 独立 physics mean ms | 4.724 | 4.676 | 4.678 | 4.734 |

服务器吞吐均值提高约 **8.8%**。不启用 breakdown 的反向 BAAB 为 **210,745 / 193,253 / 192,543 / 209,937 env steps/s**，复现局部收益。

桌面 ABBA 为 **69,347 / 69,593 / 67,381 / 70,015 env steps/s**，B 均值低约 1.7%，不支持自动启用。

### 预热后整个 step 持续固定 primary

S 为仅 eval/obs 固定，P 为整个 step 持续固定。两臂均在宽 mask 下执行一次完整 step、显式单行 reset，再进行相同普通测量；case 结束才恢复宽 mask。独立 profile 没有额外的 100-step warmup。该候选修改了 benchmark preparation，是诊断测量，不是当前实现的生产验收。

| 服务器 SPPS | S1 | P1 | P2 | S2 |
| --- | ---: | ---: | ---: | ---: |
| sustained env steps/s | 208,963 | 220,102 | 219,961 | 210,757 |
| median ms | 9.779 | 9.299 | 9.301 | 9.698 |
| 独立 physics mean ms | 4.673 | 4.590 | 4.593 | 4.674 |

P 均值比 S 提高约 **4.85%**，未观察到 physics 退化。早期未预热单行 reset 的尝试被 shape guard 拦住，该未完成组不计入上表。不能据此证明从进程启动就固定 primary 安全。

桌面探索性 SPPS 为 **69,067 / 66,830 / 64,122 / 68,714 env steps/s**，P 均值低约 5.0%；该轮准备步骤未完全匹配，未做最终匹配复测。

## 正确性检查

64 环境、两次构造、每次100 steps、固定环境与全局 Torch seed、独立 action generator，包含非连续行 reset。分别对比 wide-primary、局部 primary 和全 step primary 候选的 observation groups、reward/reward terms、terminated、truncated、episode steps；对应检查均有 **3000 个张量 bitwise 相等**。

该证据不覆盖所有 RNG state、final observations、metrics、engine errors、2048 环境长轨迹或新 caller。顺序释放 Python 引用不等于验证共享 runtime teardown。

## 真实异步训练对照

历史局部 primary 候选使用全进程 OpenMP 配置，同时影响 collector 与 learner；**不是当前 collector-only 实现**。真实 `mxlab train`，任务 `g1-wbt-dance/motrix.fastsac`、2048 环境、seed=1、strict UTD，2000 collector iterations，A1→B1→B2→A2。GPU learner 和 inference 使用 RTX 4090，仿真为 CPU。

稳态按 JSONL 首次到达 step 的时间计算1000→2000 counter差商；1000的时间由相邻记录插值。不是对10秒滚窗吞吐求平均，也不取重复终点的 shutdown 记录。

| 指标 | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| 稳态 env steps/s（插值估计） | 125,781 | 122,559 | 122,689 | 122,340 |
| metadata 全程 env steps/s（含启动） | 60,401 | 60,386 | 60,401 | 59,930 |
| metadata wall seconds（舍入值） | 67.8 | 67.8 | 67.8 | 68.3 |
| checkpoint global_step | 2000 | 2000 | 2000 | 2000 |
| checkpoint update_idx | 7968 | 7968 | 7976 | 7964 |
| 最终 UTD | 3.984 | 3.984 | 3.988 | 3.982 |

A1/B1实际更新数相同，B1稳态估计低约2.56%；整组B均值低约1.2%，范围重叠。**没有可复现端到端训练提速证据。** 单seed、两次重复、短程预算也不能证明训练质量无退化。

## 当前验收边界

保留服务器孤立 env.step 的局部收益与桌面、训练负面结果。当前 collector-only 实现已做针对性测试、启动隔离检查及本地CLI smoke，但未完成新实现的长程训练或性能验收。首次成功采样不保证所有后续编译分支就绪；fail-fast、多角色支持范围及统一CPU预算契约以[设计说明](../design/benchmark-cpu-placement.md)为准。
