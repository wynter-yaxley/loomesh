# 刺绣数字化参考文献与实现

按任务列出论文原文、项目页和公开实现。引用只说明思想来源。原论文、数据、模型权重和第三方代码各自遵循原作者许可，仓库不重分发这些材料。

## 主要参考

1. Liu Zhenyuan, Michal Piovarči, Christian Hafner, Raphaël Charrondière, Bernd Bickel. [Directionality-Aware Design of Embroidery Patterns](https://doi.org/10.1111/cgf.14770), Computer Graphics Forum, 2023. [作者项目与论文](https://desmondlzy.me/publications/embroidery/) · [源码](https://github.com/desmondlzy/embroidery-streamlines)。R2-D 借鉴方向与密度联合约束。无向轴的符号不等于落针顺序。
2. Rafael Bischof, Liu Zhenyuan, Nicola Spirig, Dominik Stoll, Fábio Porfírio, Bernd Bickel. [EmbroiderAnything: Machine-Ready Embroidery Patterns from Images in the Wild](https://arxiv.org/abs/2612.17744), 2026 预印本。[方法与消融](https://arxiv.org/html/2612.17744v1) · [项目](https://github.com/rbischof/EmbroiderAnything)。R2-B 至 D 参考边界归属、细线和间隔控制。其[代码许可](https://github.com/rbischof/EmbroiderAnything/blob/main/LICENSE)为非商业许可。本项目独立实现，不引入其源码或模型。
3. Xinling Chen, Michael McCool, Asanobu Kitamoto, Stephen Mann. [Embroidery Modeling and Rendering](https://graphicsinterface.org/proceedings/gi2012/gi2012-17/), Graphics Interface, 2012. [相关学位论文](https://uwspace.uwaterloo.ca/items/56d0d579-536c-410e-94b7-b6cce570b6a7)。R2-E 与 R4 参考分层建模和纹理空间渲染。

## 识别与验证

- [Steger, An Unbiased Detector of Curvilinear Structures](https://www.computer.org/csdl/journal/tp/1998/02/i0113/13rRUyfbwrN) 与 [Geller 等的实物缝线识别](https://www.lfb.rwth-aachen.de/bibtexupload/pdf/GEL20a.pdf)。参考中心定位、线宽与像素支撑。已知针版是额外信息。
- [Image-based Textile Decoding](https://arxiv.org/abs/2101.00395)。参考交叉中间表示，苏绣不预设规则经纬网。
- [Digitally Reintegrating Losses in Heritage Embroidery](https://doi.org/10.2312/gch.20261012) · [表面描述子](https://github.com/geojenks/digitally-reintegrating-losses)。法线与局部周期可作诊断，不能证明单针位置正确。

## 针法与制造

- [MasterSu](https://www.mdpi.com/2071-1050/14/12/7094) 与 [EmbroMaster 预印本](https://arxiv.org/abs/2611.35475)。参考苏绣针组、区域与工艺规则。
- [Ink/Stitch 缎面针](https://inkstitch.org/docs/stitches/satin-column/) · [引导填充](https://inkstitch.org/docs/stitches/guided-fill/) · [PEmbroider](https://github.com/CreativeInquiry/PEmbroider) · [pyembroidery](https://github.com/EmbroidePy/pyembroidery)。参考可编辑边界和机器指令表达。制造路线与文物证据分开。
