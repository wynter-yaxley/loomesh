# 从公制观测推断可编辑针迹

## 运行

本实验单独运行。输入和引导文件只读。输出目录必须尚不存在，分析或 Blender 失败时不发布结果。无需改变原扫描管线或安装 AI 扩展。

```sh
loomesh reconstruct flat.glb --output analysis --analysis-only
loomesh reconstruct flat.glb --output edit --guide analysis/regions.npz
```

第二条命令可省去 `--guide` 以自动分区。默认按 `BLENDER_BIN` 和 PATH 查找 Blender，可用 `--blender PATH` 指定。打开 `edit/stitches.blend`，在 Inferred stitches 集合中按区域选择对象。进入编辑模式后取消全选，悬停于一条针迹并按 L 选择整针。显示 Source reference 可查看打包的原始参考网格。

```python
from pathlib import Path
from loomesh.workflows.reconstruction import reconstruct

report = reconstruct(Path("flat.glb"), Path("study"), analysis_only=True)
print(report["contacts"])
```

## R2 观测与证据

默认 `--method classic` 保留 R1 的 GLB 推断。显式传入 `--method evidence` 或 Python 参数 `method="evidence"` 才执行 R2。方法修订分别为 `straight-stitches-v1` 和 `evidence-stitches-v2`。详见[研究路线和验收表](stitch-roadmap.md)与[论文、项目和许可](references.md)。

```sh
loomesh reconstruct flat.glb --method evidence --output study-r2
loomesh reconstruct rectified.png --mm-per-pixel 0.1 --method evidence --output photo
loomesh reconstruct scan.ply --method evidence --output relief
loomesh reconstruct ./artifact --method evidence --analysis-only --output joint
```

| 输入 | 公制网格与适用条件 |
|---|---|
| GLB | 同下方 GLB 契约。记录贴图和高度格的较粗轴间距。仅此模式保存隐藏的参考网格 |
| PNG | 已校正透视、等距采样、四周露出底布的彩色照片。必须指定正数 `--mm-per-pixel`（Python 为 `mm_per_pixel`），示例数值需按实物换算。引导摘要绑定文件内容和尺度。以边缘中位色估计前景，缺少实测高度 |
| PLY | 毫米制、带定向法线的密集表面。复用 PCA 投影和带通高度，仅使用测到的格点。以灰色表示缺少照片。稀疏点或强褶皱宜先走扫描管线 |
| 已展平作品目录 | 复用同次扫描栅格、已选配准、显影颜色、照片特征与底布拟合。保留照片和实测高度的共同有效区，输入摘要按上述依赖文件内容计算。须自行确认文件来自同次融合。报告的间距对应配准后网格 |

非 GLB 网格按输入像素中心采样并相对工作格中心输出。插值不代表新增观测。自动分区按颜色、高度、坡度及无向轴的变化分隔相接区域，有引导时沿用指定分区。越过内部边界比较高度，仅在相邻区之间有明确高差时投票。自动模式可能合并弱边界或拆分花纹。单张照片无法恢复绝对高度。

R2 增加以下可回查数组。索引均从零开始，使用 `np.load(path, allow_pickle=False)` 读取。

- `evidence.npz` 中 `axis2` 为二倍角余弦和正弦，`owner` 为边界较高侧的区域编号，0 表示未知。`center_px` 是工作格中的列行坐标。沿轴的法线取横截面，通过局部抛物线峰、半高交点和邻峰估计 `width_mm`、`spacing_mm` 和 `contrast`。对比度为归一化亮度差，单独 PLY 使用毫米高度差。要求同区完整剖面、可分辨宽度和邻峰。一个线束可产生许多样本。
- `contacts.npz` 中 `profile_index` 为控制点一格内最近的剖面编号，−1 表示无。`near_profile` 仅表示该针存在邻近样本，`end_in_region` 记录两端是否落入本区。所有端点均为推断。分散播种后按剩余空隙补针，可分辨线束的相对宽度只对生成半径做有限修正。
- `boundary_vote` 为 +1 时支持 a 在上，−1 时支持 b 在上，0 表示无票。`conflict` 标出强冲突。`indptr[i]:indptr[i+1]` 切出第 i 针的 `neighbor` 和 `contact_index`，包含未知交叉。上下约束仅改变整针高度，优先维持层序，再争取净空。没有推导生产针序。

## GLB 输入范围

使用可信本地 LooMesh 展平 GLB 2.0，单个无变换节点、单个有索引的三角网格、紧密排列的 float32 位置与 UV、内嵌底色、粗糙度和切线法线。网格位置单位为米。只支持规则 UV 格点和单一、无镜像的仿射平面投影。投影最大分量残差上限为 0.02 mm，**该检查无法判断实物是否真的已展平**。不支持任意场景、外部纹理、压缩几何或多块 UV 岛。

分析网格间距 0.15 mm，含边界最多 600 万格。先拟合 UV 到 glTF X、Z 的映射，再按网格插值 Y 高度。输出针迹采用 Blender 轴向和毫米单位。以 `regions.npz` 的 `origin_px` 为原点，列向右为正 X，行向下为负 Y。实际可用区域见 `valid`。不要从贴图宽高直接推算引导网格。

## 分区与方向提示

自动模式依据 LooMesh 粗糙度和局部法线提取前景，按连通区域分组。相接的花瓣可能属于同一个对象。需要指定图层时，从第一次分析输出的 `regions.npz` 复制数组，另存新的 NPZ。以 `np.load(path, allow_pickle=False)` 读取，保留 `source_sha256`，避免误用另一份模型的标注。

| 字段 | 含义 |
|---|---|
| `labels` | 与 `valid` 同尺寸的 uint8 区域编号。0 为底布或无效区，其余编号各生成一个有针迹的曲线对象。底布和前景都须存在 |
| `families` | 由区域编号索引的 uint8 向量。0 号为 0，1 表示细条，2 表示前景点缀，3 表示翻折面，4 及以上表示普通面。普通面可用相同值允许跨编辑分区连续走线 |
| `angles` | 可选同尺寸有限弧度数组。相对于向右方向顺时针计算，以 π 为周期。纹理弱时引导轴向 |
| `palette` | 可选的 1 至 256 行归一化 sRGB 三列色板，默认使用中位切分量化 |
| `outline` 和 `fold_label` | 可选单个闭合翻折面轮廓。按顺序给出网格列、行坐标，首尾不重复，指定对应的翻折面区域编号。算法沿轮廓法向比较颜色、高度和法线，再局部修正边界 |

自动分区可直接用作引导模板。若另行指定了方向、轮廓或色板，复现实验时须保存输入引导原件。所有实物引导和结果仅在受控环境使用。

## 几何与证据

1. 在区域内部估计纹理和法线的结构张量，用双角向量平均无向轴。边缘主要从内部延拓方向，减弱轮廓造成的假包边。
2. 每对落针点固定一个三维直线方向。方向突变时缩短针迹。用半径变化模拟收针，在三倍分辨率覆盖图中寻找空隙，分轮补短针。
3. 对夹角超过 18° 的内部交叉比较方向、颜色连续性和高度，并单列区域提示权重。证据弱或存在强冲突时保留未知。求解器以整针竖直平移尝试满足次序和间距，每针最多调整 0.14 mm。
4. `stitches.npz` 按 `offsets` 切分 `xyz_mm` 和 `radius_mm`。每针有一个 `groups` 区域编号和一个索引到 `colors` 的色号 `ids`。曲线中间控制点用于记录半径，不表示弯折。
5. `contacts.npz` 的 `a,b` 为从零开始的针迹索引，`ta,tb` 为归一化交点参数。候选按 `accepted` 筛选，`upper=-1` 表示未知。高度差和净空数组只含已接受项，`z_shift_mm` 逐针记录。负净空表示按交点估计仍有重叠风险。
6. `report.json` 记录输入、引导和产物摘要，列出候选、已判定、未知、符合预测次序和满足净空的数量。次序满足率衡量求解器对自身约束的满足程度。没有独立针迹标注时，真实走线、遮挡下的结构、背面与制作顺序仍未知。近似平行的相邻针迹也可能互穿。

[合成验收](testing.md) 覆盖 STITCH-01 至 STITCH-11。实验产物不参与原扫描缓存，不可用作科研测量真值。
