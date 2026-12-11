# 地形高度数据

## 摘要

静态地形高度是 simulator 编译产出的模型事实。`TerrainHeightQuery(selection=GeomSelector(entity=None, names=name: str))` 同时是
`ModelQuery` 与 `SimModelDeclaration[HeightFieldGrid]`，数值 term 直接声明该输入；backend
根据指定 geom 自动选择水平 plane 或轴对齐 height field，不由任务配置选择地形类型。
本契约不提供通用地形系统、动态地形或整个模型的访问口。

## 接口与所有权

- `motrix_env_core.sim.model.TerrainHeightQuery(selection=GeomSelector(entity=None, names=...))` 是唯一地形高度模型声明；通过
  `SimModelCompiler.compile_terrain_height(geom)` 编译并从模型查询结果解析。
- `motrix_env_core.sim.terrain.HeightFieldGrid` 是共享、非环境批量的 kernel-data。
  `heightfield_lookup(grid, x, y)` 在同一模块定义，消费 term 不需要额外 Input 包装。
- Query 编译依赖与数值绑定遵循[类型化仿真输入](typed-sim-inputs.md)；
  core 的 sim 层不依赖 mdp 层。
- grid 与插值属于 sim 数据契约；reset、reward 等消费组件负责各自采样与控制逻辑。

## 支持范围与坐标边界

MotrixSim 编译器支持水平 `GeomPlane` / `GeomInfinitePlane` 与携带数据的 `GeomHField`。
水平 plane 输出 `enabled=False`、`constant=geom.local_pose[2]` 的 grid，允许绕 z 轴旋转，
但拒绝倾斜 plane，不能静默把斜面近似成常数高度。

当前坐标解释保持 MotrixSim 现有 terrain 数据提取范围：读取 `geom.local_pose`，
将其视为地形坐标，并不合成父 link 的世界变换。调用方须提供位于世界根节点、无额外父变换的
静态地形；不承诺任意 body-attached 地形的世界坐标查询。height field 必须具有 identity
local rotation（quaternion 正负等价）；其 xy 原点与 z 偏移从 local pose 提取。
这不是任意姿态 height field 或世界 pose 合成能力。

## 数值契约

height field 的样本矩阵必须至少具有 2 行和 2 列，才能定义双线性插值的邻接单元；
backend 在第三方数据提取边界拒绝不满足该条件的网格。
样本矩阵、xy 原点、xy 间距与 z 偏移在编译时一次性转换为连续 float64 Tensor。
plane 使用相同数据类型，未启用的网格字段不参与 lookup。

`heightfield_lookup` 保留双线性插值以及既有边界规则：xy 映射到分数网格坐标后，
分别 clamp 至 `[0, ncol - 1 - 1e-6]` / `[0, nrow - 1 - 1e-6]`，
以四个邻近样本插值并加 z 偏移。返回 float64，不改变边缘或越界查询语义。
