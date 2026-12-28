# LooMesh 架构图

一份作品的扫描提供形状，照片提供颜色。两者对齐后，先保留带原始起伏的彩色扫描，再按需展平、制作用于展示的材质和模型。核心计算共用一份实现。

## 按职责找代码

下图箭头表示调用或导入方向。单步模块在子进程中执行，虚线表示启动进程。

```mermaid
flowchart TB
  user["使用者 · Python / 终端"]
  subgraph A["Applications · 接收请求，接入外部程序"]
    cli["终端入口 · loomesh / python -m loomesh<br/>cli · options"]
    launch["独立阶段 · stages"]
    editor["可编辑针迹场景 · stitch_scene"]
    blender["Blender 打包、回导与渲染<br/>export_blender_assets · render_scan_preview · cycles"]
  end
  api["公开 API · plan / run"]
  subgraph W["Workflows · 安排工作，核对结果"]
    plan["融合计划 · fusion"]
    study["独立实验 · reconstruction"]
    run["隔离执行 · runner"]
    cache["目录、源码摘要与成功快照<br/>paths · sources · manifest"]
    tasks["显影与扫描投影 · 全局与局部配准 · 烘焙 · 展平"]
    run --> plan
    run --> cache
  end
  subgraph C["Core · 对数据做计算"]
    source["照片显影与扫描投影<br/>imaging · scan"]
    align["寻找对应位置<br/>registration"]
    surface["估计底布与校正浮雕<br/>surface"]
    asset["网格、贴图、GLB 与核验<br/>assets"]
    stitches["纹理方向、直针和交叠 · stitches"]
    base["配置、坐标、滤波与文件格式<br/>contracts · geometry · filters · files · io_ply"]
  end
  user --> cli --> api
  cli -->|reconstruct| study
  study --> stitches
  study -.-> editor
  stitches --> asset
  user --> api
  api --> plan
  api --> run
  run -.-> launch
  launch --> tasks
  launch --> asset
  launch --> blender
  tasks --> source
  tasks --> align
  tasks --> surface
  tasks --> asset
  blender --> asset
  source --> base
  surface --> base
  asset --> base
```

| 想改什么 | 首先查看 | 保持的边界 |
|---|---|---|
| 解码 RAW、线性颜色或照片特征 | [imaging](../src/loomesh/core/imaging/) | 线性数据与展示颜色分开 |
| 扫描投影、栅格与浮雕 | [scan.py](../src/loomesh/core/scan.py) · [geometry.py](../src/loomesh/core/geometry.py) | 毫米、右手系、像素中心 |
| 全局搜索、ECC、局部匹配与映射 | [registration](../src/loomesh/core/registration/) | 候选、验收和最终写色分开 |
| 刺绣遮罩、底布拟合和法向校正 | [surface](../src/loomesh/core/surface/) | 保留原形，展平单独输出 |
| 网格、UV、法线、展示修正与 GLB | [assets](../src/loomesh/core/assets/) | 展示修正不回写科研主档 |
| 启用目标、安排步骤与恢复运行 | [fusion.py](../src/loomesh/workflows/fusion.py) · [runner.py](../src/loomesh/workflows/runner.py) | 先检查输入、参数、源码、上游和产物，再决定复用 |
| 命令、Blender 和设备选择 | [applications](../src/loomesh/applications/) | 仅在 Blender 进程使用 bpy |
| 从展平 GLB、正射照片、点云或配准结果推断可编辑直针 | [stitch_inputs.py](../src/loomesh/workflows/stitch_inputs.py) · [stitches](../src/loomesh/core/stitches/) · [reconstruction.py](../src/loomesh/workflows/reconstruction.py) | [显式实验](stitch-reconstruction.md)，独立目录，不修改融合计划和科研主档 |

实验针迹沿用上述入口。[线束](../src/loomesh/core/stitches/bundles.py)、[层序](../src/loomesh/core/stitches/layers.py)、[光位](../src/loomesh/core/stitches/lighting.py)与[路径](../src/loomesh/core/stitches/routing.py)处理数组。[stitch_study.py](../src/loomesh/workflows/stitch_study.py) 读写辅助观测和预览，不依赖 Blender。

## 按数据看执行顺序

下图只表示主要数据流。完整依赖由 [融合计划](../src/loomesh/workflows/fusion.py) 根据目标计算。执行 `loomesh --assets --flatten --dry-run` 可查看本次命令，不会写入作品目录。

```mermaid
flowchart LR
  d["DNG 照片"] --> p["1 显影"]
  s["PLY 扫描"] --> h["2 投影"]
  p & h --> g["3a 全局定位"]
  g --> c["3b 局部校正与上色"]
  c --> m["原形彩色 PLY"]
  m --> r["4 预览"]
  m --> b["5a 共用贴图与原形网格"]
  m --> f["6a 展平"]
  f --> fm["展平彩色 PLY"]
  b --> e["5b / 5c 原形资产"]
  b & f --> ef["6b / 6c 展平资产"]
  b & f -.-> x["可选展示修正"]
  x -.-> e & ef
```

- `--flatten-ply` 只在彩色主档之上增加展平，跳过网格资产、贴图和 Blender。单独使用 `--flatten` 时，5a 仅烘焙所需的共用贴图。
- 后缀 b 使用 Blender，保存 GLB 与打包的网格场景并回导。后缀 c 使用 Python 直接写 GLB。原形和展平复用各后端的实现。展示修正只处理所选目标的派生贴图。
- 改动共享函数会沿静态导入和阶段依赖触发重算。旧缓存首次运行可能失效。显式跳步遇到失效时，取消相应跳步后重跑。

## 命名与扩展

模块用问题域名词，函数用动作加对象，参数在有歧义时注明单位。例子有 `registration.mapping`、`flatten_normals` 和 `grid_spacing_mm`。全局候选估计、验证、采样与写色分别命名。控制点和无标记对应属于配准策略，生产与研究属于准入条件。新的数据来源按实际输入设计计划。已烘焙网格和可编辑针脚结构有不同的数据契约。

| 类别 | 命名规则 |
|---|---|
| Python 文件与包 | 小写 ASCII、数字和单下划线。模块以字母起始，保留 `__init__.py` 等约定名。新实现归入三层目录 |
| 包根 | `__init__.py` 导出 plan、run、PipelineConfig、ArtifactPaths 和版本。`pipeline.py` 提供 plan 和 run。`__main__.py` 与控制台命令共用 [CLI](../src/loomesh/applications/cli.py) |
| 单步命令 | [applications/stages](../src/loomesh/applications/stages/) 下用动作和对象命名。八个 Python 模块用 `python -m` 启动，两个 Blender 模块用 `--python` 启动。两个后端各自用 `--flat` 选择展平网格。清单和实验记录沿用阶段 ID |
| 测试与工具 | `tests/<suite>/test_<topic>.py`，允许 conftest、support、fixtures 与 Blender 探针。工具按职责命名 |
| 文档与测试目录 | `docs/<topic-name>.md` 和 `docs/test-catalog.json`。仓库根目录保留双语 README、LICENSE、CHANGELOG.md、CONTRIBUTING.md 等标准文件 |

[命名及依赖检查](../tools/architecture.py)随每次 CI 执行。禁止用 utils、misc、new、final、pro、backup 或 tmp 区分实现。增加行为要有独立输入和预期结果。新增参数、缓存语义和兼容性变更参见[工程规范](engineering.md)与[验收规则](testing.md)。

### 科研展平与展示的边界

`core/geometry.py` 统一双精度投影，`core/raster.py` 汇集分块测量。`workflows/aligned_scan.py` 只读两种模态，`flatten_cloth.py` 写入展平 PLY 和曲面。只有要求展示时，阶段才加载 `flat_assets.py`。原形与展平共用 `surface_mesh.py` 和 `textures.py`。修改展示专用模块不使单独的 `--flatten-ply` 失效。

包根在调用 plan 或 run 时才加载驱动。阶段清单追踪实际导入的包初始化文件、阶段脚本与依赖，按同一组参数从工作树和候选 wheel 算出。仅改调度器不重新计算图像或几何，参数、修订、输入、上游和产物仍逐项核验。
