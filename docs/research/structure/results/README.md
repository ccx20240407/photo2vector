# 逐图数值及分组汇总

- [逐图指标](per-image.csv) 每行对应一个版本、一种风格和一张图。保留算法提交、实际输入与原始 SVG 的 SHA-256。可用同轮原始 `report.json` 的 `samples[id]` 复核。
- [分组均值](summary.csv) 每行按组内图片等权计算各指标均值。四组有交叠。横向比较在同一组、同一风格内进行。
- `base` 是原始算法，`r1`、`r2` 分别是两轮冻结版本。`illustration` 是勾线平涂，`flat` 是无线平涂。
- `all` 有 28 张。`non_illustration` 有 25 张，排除清单标为 `kind=illustration` 的 3 张。`added` 有 13 张新增图，对应 `added=1`。`holdout` 有 8 张，对应 `split=holdout`。

## 字段和单位

| 字段 | 含义 |
| --- | --- |
| `shape_count`、`shape_anchors` | SVG 色块数和色块锚点数 |
| `stroke_paths`、`stroke_anchors` | SVG 勾线路径数和锚点数 |
| `svg_bytes` | 导出 SVG 的字节数 |
| `full_delta_e_mean`、`full_delta_e_p90` | 完整渲染的 OKLab 色差均值和第 90 百分位 |
| `full_bad_pct` | 完整渲染中 OKLab 色差大于 0.10 的像素占比 |
| `full_largest_blob_pct` | 对超标像素掩码做圆盘开运算后，最大 8 连通块占全图的比例 |
| `shape_boundary_recall_pct`、`shape_boundary_precision_pct` | 去线渲染的色块边界与像素线稿的召回率和精确率 |
| `full_boundary_recall_pct`、`full_boundary_precision_pct` | 完整渲染边界与像素线稿的召回率和精确率 |
| `unsupported_boundary_pct` | 色块边界中缺少原图边缘与邻近像素线稿支持的比例 |
| `unsupported_boundary_per_diag` | 缺少支持的色块边长，以画布对角线长度为单位 |

`_pct` 字段按百分比的数值写入 CSV，例如 `12.3` 表示 12.3%。两轮相减时单位是百分点。完整定义见[评测方法](../method.md)和[指标文档](../../../metrics/README.md)。
