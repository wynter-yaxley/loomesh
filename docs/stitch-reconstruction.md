# 从展平 GLB 推断可编辑针迹

## 运行

本实验从已导出的展示模型开始，单独运行。输入和引导文件只读。输出目录必须尚不存在，分析或 Blender 失败时不发布结果。无需改变原扫描管线或安装 AI 扩展。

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

## 输入范围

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

[合成验收](testing.md) 覆盖 STITCH-01 至 STITCH-06。实验产物不参与原扫描缓存，不可用作科研测量真值。
