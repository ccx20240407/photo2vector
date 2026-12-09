# 素材、分解与验收

工作区起点为 `3214d78`。在上一阶段的 28 张图上加入 4 张彩色摄影，前 28 张的顺序、内容和用途保持原样。新增的阳光下的猫和冈比亚人像用于开发，逆光蘑菇和玻璃碗草莓用于留出验收。全库 32 张，22 张调参，10 张留出。主要效果统计取其中 25 张彩色非平面样本。其余 4 张旧灰度图和 3 张原生插画参加完整回归。[素材清单](../../../samples/manifest.json) · [新增照片及演绎图署名](credits.md)

每一轮先冻结代码，再从同一批输入导出 `illustration` 与 `flat` 两种真实 SVG。每轮 64 个输出全部齐全后，研究审阅者才对照原图和此前入选版，决定该候选是否进入下一轮。工程师可在调参图和合成图上试原型。留出图在各轮集体验收时对审阅者可见。全部影像通过项目的 `resvg` 接口独立渲染，度量按图等权。起点的 28 张沿用上阶段同一份后端源码的 SVG，新增 4 张另外生成。

先看全图是否能辨出主体、表情、材质、光影和前后关系，再放大检查颜色和线条。数值记录明显色差面积（OKLab 距离大于 0.10）、最大连片误差、色面边缘召回、无原图支持的边长、色块数和锚点数。六条旧轮廓和六条新轮廓均只从原图描出，每个取样点在画布长边 0.3% 范围内寻找最近的可见边缘，最小容差 2 像素。边缘可能来自邻近的其他形状，因此局部数值要与原图裁切一起读。[诊断曲线](diagnostic-curves.json)

## 相对漫反射与光照

在中性光照的近似下，线性 RGB 可以写成相对反射色乘以标量光照。OKLab 在这个模型中随光照的立方根一起缩放。实验在对数明度上提取缓慢梯度，遇到陡峭明度或相对色度变化时减小其权重，再用带弱约束的泊松积分估计光照。约定中位光照为 1。由于单张图的照明、真实反射率、镜面高光都未知，输出是相对估计。

下图采用真实分区的去纹理工作画布。中列按估计光照校正颜色，右列中灰为单位光照。两张图的主体大部分差异仍留在相对固有色里。这个保守的分解能从数值上重建输入，重建精度本身并不检验材质识别是否正确。

![咖啡与冈比亚人像的工作图、相对固有色与光照层](decomposition.jpg)

以下命令导出工作图、两个显示用 PNG 和浮点 `layers.npz`。在 OKLab 空间，`diffuse_oklab * cbrt(shading_linear)[..., None]` 可重建工作图的数值；显示用 PNG 会进行 sRGB 色域裁切和量化。

```bash
python docs/research/intrinsic/show_layers.py samples/commons_gambian_portrait.png --out outputs/layers/portrait
```

理论背景包括 Land 与 McCann 对相对亮度的研究、Finlayson 等对阴影与颜色不变量的研究，以及 Farbman 等对保边多尺度分解的研究。它们说明了各类分解所依赖的假设。[Retinex](https://doi.org/10.1364/JOSA.61.000001) · [On the Removal of Shadows from Images](https://doi.org/10.1109/TPAMI.2005.229) · [Edge-Preserving Decompositions](https://www.cs.huji.ac.il/~danix/epd/)

## 复现一轮

在仓库根目录运行。以下以第三轮为例，`--code` 指定该轮的后端源码，`--corpus` 指向含有本次 32 张样本的仓库。每张输入先走正常的图像分析和笔画提取，再用两种预设生成 SVG。颜色、几何和描线的评分取自项目的 `run_metrics.py`。需要安装后端与开发依赖。

```bash
rev=$(git rev-parse f7fb53d)
mkdir -p outputs/replay/source-r03
git archive "$rev" | tar -x -C outputs/replay/source-r03
python docs/research/intrinsic/evaluate.py \
  --code outputs/replay/source-r03 --corpus . --out outputs/replay/r03 \
  --revision "$rev" --cache outputs/replay/preprocessing --jobs 3 --reuse-extraction
python backend/run_contour_probes.py docs/research/intrinsic/diagnostic-curves.json \
  --run illustration=outputs/replay/r03/illustration --run flat=outputs/replay/r03/flat \
  --out outputs/replay/r03-probes.json
```

提取缓存只复用输入、预处理参数、软件版本与相关源码摘要一致的计算。对比时按 SVG 和源文件的 SHA-256 校验产物。计时受机器与缓存命中影响，未用于挑选画风。


第九轮在第八轮的普通画风旁增加照片细节档，全量评测显式传入 `--config docs/research/intrinsic/photo-detail.json`。配置只含两种风格共用的 `photo_detail=1`。批处理将配置摘要纳入每张 SVG 的检查点，报告中的 `overrides` 会记录启用了该档。

## 在自己的照片上比较

在工作台选「勾线平涂」或「无线平涂」，勾选「照片细节档」后重新提取和绘制。勾线照片档使用原有像素线稿中的高证据笔画。无线照片档可从同一提取结果重画。勾线普通档的高级选项「连续光照渐变组数」设为 2 后直接重画即可。

下面的命令对同一张照片导出普通勾线、有连续光照的勾线，以及更多色面的无线版本。

```bash
python backend/run_draw.py extract samples/commons_gambian_portrait.png --out portrait.npz --stage3 preset=illustration
python backend/run_draw.py draw portrait.npz --out portrait.svg
python backend/run_draw.py draw portrait.npz --out portrait-light.svg --stage3 gradients=2
python backend/run_draw.py extract samples/commons_gambian_portrait.png --out portrait-detail.npz --stage3 preset=flat photo_detail=1
python backend/run_draw.py draw portrait-detail.npz --out portrait-detail.svg
```

R07 拟合的是工作图上各个大面内部的缓慢明暗。两个色标在 SVG 的 `<linearGradient>` 中，多个形状可共用同一组色标；源物体的路径、遮挡顺序与锚点保留。评分中的历史 `style.palette` 仍然计算实际渲染的色值，`style.designed_palette` 另记渐变前的离散配色。R01 的相对固有色导出是独立的分解实验。
