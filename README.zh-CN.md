# LooMesh

[English](README.md) | 简体中文

*Where the loom meets the mesh.*

LooMesh 是一套面向刺绣与传统纺织类文化遗产的开源三维数字化管线。项目将工业级**高精度三维白模扫描（`.ply`）**与消费级**16-bit RAW 实拍影像（`.dng`）**跨模态自动配准融合，在通过遮罩双调和曲面展平消除底布宏观褶皱的同时完整保留丝线微观针脚浮雕，并一键产出科研级彩色/展平网格与轻量化 PBR `GLB` / `.blend` 展示资产。

![展平版 GLB Cycles 四视角 3D 渲染效果](docs/assets/flattened_glb_render.jpg)

## 核心特性

- **工业 3D 白模 + 16-bit RAW 跨模态色彩融合** — 科学显影线性 DNG RAW 数据（自动兼容 `OpcodeList2` 镜头暗角校正与 `rawpy` 多品牌 16-bit 解码、白平衡及色彩管理），将高保真丝线色彩精准映射至千万级工业 `.ply` 三维几何。
- **抗褶皱高频法线自动配准** — 不依赖原始模型颜色，从三维扫描中提取带通高频法线与相对高度浮雕特征以抑制宏观布面褶皱，结合全局粗搜（手性 × 360° × 多尺度）、多尺度 ECC 单应性精化及稀疏块 NCC + 强正则 RBF 平滑非刚性微调，实现亚毫米级边缘咬合。
- **遮罩双调和底布展平（保留微观针脚）** — 剔除刺绣区域，仅在纯底布锚点上求解加权双调和薄板样条（TPS）参考曲面并同步校正顶点法向，在彻底拉平宏观大褶皱的同时完整保留刺绣针脚立体起伏：
  - 底布高度标准差 `std`：**1.725 mm → 0.019 mm**（压平约 **88.7×**）
  - 底布峰谷差 `p99–p1`：**7.986 mm → 0.107 mm**（压平约 **74.4×**）
- **科研存档与 Web 展示双轨导出** — 同步输出全量科研级彩色/展平 `.ply`、无接缝烘焙 PBR 贴图（`albedo`、`normal`、`roughness`）、自包含 `.blend` 工程，以及经无头 Blender 自动回导验证的轻量化 `.glb` 模型与多视角质检图。

## 效果与质检展示

### 亚毫米级跨模态对齐（纯单应性 vs. 强正则平滑 RBF）

![1:1 局部对齐对比](docs/assets/closeup_alignment.jpg)

### 底布褶皱展平定量诊断

![底布展平诊断图](docs/assets/flatten_qa.jpg)

## 安装

需要 **Python ≥ 3.10**。仅 `--render` 和默认的 Blender 资产后端需要 **Blender**，可通过 `BLENDER_BIN` 或 `PATH` 指定。

CI 验证[最低依赖组合](ci/minimum.txt)。指定其他 `--python` 时，该环境需安装同源码的 LooMesh，阶段以隔离模式运行。

```bash
git clone https://github.com/wynter-yaxley/loomesh.git
cd loomesh
pip install -e .
```

## 快速开始

在作品目录的 `raw/` 子文件夹中放入一份三维扫描文件（`.ply`）和一份 RAW 照片（`.dng`），即可运行管线：

```bash
# 仅检查解析后的路径与执行命令，不实际运行
loomesh --artifact-dir ./artifact --render --assets --flatten --dry-run

# 运行核心 DNG → PLY 跨模态上色流程（Step 1–3）
loomesh --artifact-dir ./artifact

# 运行完整流水线：包含 Blender 质检渲染、GLB 导出与底布展平（Step 1–6）
loomesh --artifact-dir ./artifact --render --assets --flatten
```

支持的环境变量覆盖项：

- `LOOMESH_ARTIFACT_DIR` — 默认作品根目录（未设置时默认为当前工作目录下的 `./artifact`）。
- `BLENDER_BIN` — Blender 可执行文件路径（未设置时回退到 `PATH` 中的 `blender`）。

## 作品数据目录规范

`ArtifactPaths` 在 `raw/` 下自动选择唯一的扫描与照片，优先使用非 `*_colored.ply` 扫描。仍有多个候选时必须用 `--ply` 或 `--dng` 指定对应输入。空目录预览使用 `sample.ply` 和 `sample.dng`。

```text
artifact/
├── raw/            # 原始输入：工业三维扫描 (*.ply) 与 16-bit RAW 照片 (*.dng)
├── processed/      # 彩色与展平版全量 PLY、自包含 .blend 工程及 textures/
│   └── textures/   # albedo.png, normal.png, normal_flat.png, roughness.png
├── preview/        # 导出的轻量化 .glb 模型与 Blender Cycles 质检渲染图
├── qa/             # 对齐 1:1 特写、展平诊断剖面图与量化报告 JSON
└── cache/          # 中间计算缓存（numpy/图像），便于单步快速复跑
```

## 流水线阶段说明

[架构图与模块命名](docs/architecture.md) · [测试与验收](docs/testing.md)

`loomesh` 和 `python -m loomesh` 使用同一套参数。更新已有开发安装后执行 `python -m pip install -e .` 以刷新命令。使用 `--check-paths` 列出全部输入和产物路径，使用 `--dry-run` 预览具体命令。两者都不会创建文件。

阶段 ID 用于清单和实验记录。单步模块位于 [applications/stages](src/loomesh/applications/stages/)。例如 `python -m loomesh.applications.stages.prepare_scan --artifact-dir ./artifact` 只投影扫描。Blender 阶段使用预演给出的命令。单步操作不发布工作流快照，请在独立目录中运行。

| 阶段 ID | 模块 | 功能说明 |
| :--- | :--- | :--- |
| 1 | `prepare_photo` | DNG 科学显影（平坦场去暗角、sRGB 还原）与刺绣前景特征提取 |
| 2 | `prepare_scan` | PLY 局部右手系投影与带通高频高度/法线浮雕特征提取 |
| 3a | `estimate_global_alignment` | 全局粗搜（手性 × 360° × 尺度）与多尺度 ECC 单应性精配准 |
| 3b | `refine_and_colorize` | 稀疏块 NCC + 强正则 RBF 非刚性微调与全量 PLY 顶点上色写出 |
| 4 | `render_scan_preview` | 无头 Blender Cycles/EEVEE 2×2 四视角彩色 PLY 质检渲染 |
| 5a | `bake_surface_assets` | 烘焙超采样颜色图、切线空间针脚法线图、粗糙度图与 UV 网格数据 |
| 5b | `export_blender_assets` | 在 Blender 中组装 PBR 网格、导出 `.glb`/`.blend` 并清空回导核验 |
| 6a | `flatten_surface` | 加权双调和底布褶皱展平、法向校正与微观针脚高度保留 |
| 6b | `export_blender_assets` | 在 Blender 中导出展平版 `.glb`/`.blend` 并完成回导渲染验证 |
| display | `prepare_display_textures` | 可选的底布法线去噪与低频光照补偿 |
| 5c / 6c | `export_web_glb` | 直接用 Python 导出原形或展平 GLB |

## 展示贴图与免 Blender 导出

```sh
loomesh --artifact-dir ./artifact --assets --flatten --glb-backend python --denoise-cloth --deshadow
```

`--assets` 生成普通版，`--flatten` 生成展平版，可单独使用。Python 后端输出自包含的 `preview/*_web.glb` 和 `preview/*_flattened_web.glb`，不生成 blend 或 Blender 渲染。移除 `--glb-backend python` 即可将相同展示贴图用于 Blender 导出。

两项修正默认关闭。原始烘焙贴图、显影和科研 PLY 均保留。去影用底布估计平滑光场，无法区分缓慢变化的染色与阴影。可用 `--web-max-texture 1024` 限制嵌入贴图尺寸，保留网格。查看 `qa/web_glb*.json` 了解纹理降采样误差和文件大小。

## 从展平 GLB 推断可编辑针迹（实验）

```sh
loomesh reconstruct flat.glb --output study
```

打开 `study/stitches.blend` 即可逐针编辑。源网格和贴图作为隐藏参考保留。每次运行使用新目录。可通过 `--blender 路径` 或 `BLENDER_BIN` 指定 Blender，也可用 `--analysis-only` 只输出数组和报告。可选的 `--guide 文件.npz` 提供与源文件绑定的分区和方向提示。

该命令独立于扫描流程，要求输入具有单张规则公制 UV 网格和内嵌 LooMesh 贴图。自动分区按连通区域分组，针脚端点、粗细和交叠次序均为推断。详见[输入约定、Python API 和适用边界](docs/stitch-reconstruction.md)。

## 复现与科研展平

使用 `loomesh --artifact-dir ./artifact --flatten-ply --lam2 4` 可在没有 Blender 时生成展平 PLY。

显影保留 float32 线性 sRGB 到 `cache/dng_linear.npy`，每像素 12 字节。PLY 颜色与 albedo 使用 8 位 sRGB。校准状态见 `qa/dng_meta.json`。`cache/alignment_result.npz` 中的 `vertex_valid` 按原始 PLY 顶点排序，值为假时，对应的全零 RGB 仅用于占位。详见[测量与回退规则](docs/engineering.md)和[合成验收范围](docs/testing.md)。

清单使用 schema 2。入口迁移后首次运行请去掉跳步参数以重建缓存。之后可用 `--skip 3a 3b` 要求复用两步配准。完整命中时复用原快照。在 `cache/ply_maps.npz` 中核对实测高度时取 `measured_mask & valid_mask`。补洞像素可以参与特征提取，不能作为针脚高度的实测依据。
`--flatten` 单独使用也会构建必要贴图。用 `--ply` 和 `--dng` 指定原件。
`--force` 强制重算。显式跳步要求已验证的缓存。当前成功清单位于作品目录的 `.loomesh/current.json`，快照与私有数据均不要提交。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--lam2` | `1.0` | 有限正数，TPS 平滑系数 |
| `--grid-spacing-mm` | `0.15` | PLY 栅格间距，毫米 |
| `--pre-sigma-mm` | `0.15` | 浮雕预滤波标准差，毫米 |
| `--rbf-smoothing` | `400.0` | RBF 平滑系数 |
| `--rbf-max-mm` | `3.0` | 局部位移上限，毫米 |
| `--lam2-sweep` | `()` | 额外比较的平滑系数 |
| `--engine` | `CYCLES` | 第 4 步渲染引擎 |
| `--samples` | `24` | 第 4 步每视角采样数 |
| `--decimate-ratio` | `1.0` | 第 4 步减面比例，范围 (0, 1] |
| `--denoise-cloth` | `False` | 仅平滑底布区法线，保护针脚与边界 |
| `--deshadow` | `False` | 保存增益场并派生去影颜色贴图 |
| `--glb-backend` | `blender` | 可选 python，无需 Blender 即可导出 GLB |
| `--web-max-texture` | `0` | Python 导出贴图最长边像素，0 保持原尺寸 |

```python
from loomesh import PipelineConfig, plan, run

task = plan("./artifact", targets=["flattened_ply"], config=PipelineConfig(lam2=4.0))
report = run(task)
```

支持小端二进制 PLY，首元素为顶点，要求浮点坐标与法线。可选 uchar RGB 与索引面，保留未知标量顶点属性。
参见[工程规范](docs/engineering.md)和[测试与科研验收](docs/testing.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
