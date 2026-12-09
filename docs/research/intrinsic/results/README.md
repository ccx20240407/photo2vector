# 数值结果

[逐图指标](per-image.csv)每行是一版、一种风格、一张图。保留输入与 SVG 的 SHA-256，可与相应的原始 `report.json` 复核。[分组均值](summary.csv)对每组内的图片等权平均，并记录 `n`。各组可以重叠。

- `all` 是清单中全部样张。
- `main_color` 是彩色非平面主集，排除 `kind=illustration` 和四张灰度素材（`sci_camera`、`sci_eagle`、`sci_gravel`、`sci_grass`）。
- `holdout` 取 `split=holdout`。
- `added` 取本实验加入的 Wikimedia Commons 样张（`commons_` 开头）。

`_pct` 字段采用百分比数值，例如 `12.3` 表示 12.3%，版本之间的差值单位为百分点。色差采用 OKLab，`full_bad_pct` 统计完整 SVG 独立渲染中 ΔE 大于 0.10 的像素。最大误差块先对超标像素做圆盘开运算，再取最大 8 连通块，以全图面积为分母。形状边界使用去线渲染和像素线稿参照。无支持色块边界按原图边缘和邻近像素线稿评估，`unsupported_boundary_per_diag` 以画布对角线长度为单位。
