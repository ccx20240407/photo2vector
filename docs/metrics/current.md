# 保真度指標 2026-12-03

渲染器：resvg_py 0.5.0 (resvg 0.48.1)；模式：set:all。指標說明見 `docs/metrics/README.md`。

## 摘要

| 樣張 | 集 | ΔE均值 | ΔE p90 | >0.10 | 最大壞塊 | 邊界召回 | 邊界精確 | 色塊召回 | 路徑 | 閉合率 | 懸空端點 | 墨線召回 | 色塊 | 錨點 | SVG KB | 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 骑士 | tune | 0.056 | 0.119 | 0.147 | 0.015 | 0.443 | 0.708 | 0.398 | 343 | 0.096 | 297 | 0.921 | 58 | 1043 | 49.7 | 0.005 |
| 蓝砖 | tune | 0.048 | 0.104 | 0.107 | 0.003 | 0.756 | 0.786 | 0.552 | 253 | 0.103 | 244 | 0.959 | 58 | 1056 | 78.7 | 0.011 |
| 海滩 | tune | 0.040 | 0.080 | 0.070 | 0.001 | 0.753 | 0.709 | 0.537 | 201 | 0.119 | 111 | 0.891 | 58 | 1081 | 72.9 | 0.010 |
| 潮玩 | tune | 0.047 | 0.105 | 0.109 | 0.003 | 0.871 | 0.825 | 0.687 | 178 | 0.096 | 143 | 0.931 | 58 | 1003 | 71.6 | 0.011 |
| 毛氈狼 | holdout | 0.038 | 0.091 | 0.084 | 0.002 | 0.794 | 0.633 | 0.663 | 270 | 0.119 | 218 | 0.920 | 59 | 1410 | 84.4 | 0.007 |
| 藍墨漫畫 | tune | 0.049 | 0.143 | 0.157 | 0.002 | 0.713 | 0.666 | 0.597 | 324 | 0.133 | 361 | 0.897 | 58 | 1098 | 78.3 | 0.014 |
| 暗場鋼琴 | tune | 0.026 | 0.064 | 0.044 | 0.001 | 0.663 | 0.684 | 0.604 | 228 | 0.101 | 186 | 0.935 | 58 | 910 | 47.3 | 0.004 |
| 絲綢舞者 | holdout | 0.047 | 0.100 | 0.100 | 0.005 | 0.452 | 0.601 | 0.422 | 331 | 0.042 | 426 | 0.935 | 58 | 1125 | 52.2 | 0.003 |
| 沙發女孩 | tune | 0.063 | 0.136 | 0.188 | 0.004 | 0.705 | 0.827 | 0.533 | 273 | 0.117 | 189 | 0.930 | 58 | 967 | 70.1 | 0.010 |
| 豹頭骨 | tune | 0.059 | 0.139 | 0.199 | 0.011 | 0.911 | 0.857 | 0.763 | 177 | 0.130 | 180 | 0.955 | 58 | 927 | 72.5 | 0.014 |
| 白虎武士 | holdout | 0.056 | 0.118 | 0.148 | 0.005 | 0.512 | 0.784 | 0.405 | 484 | 0.095 | 427 | 0.910 | 58 | 1158 | 74.8 | 0.008 |
| 香氛靜物 | tune | 0.053 | 0.136 | 0.161 | 0.002 | 0.798 | 0.752 | 0.568 | 298 | 0.097 | 175 | 0.909 | 58 | 1280 | 91.9 | 0.011 |
| 泡泡糖 | holdout | 0.031 | 0.059 | 0.045 | 0.001 | 0.660 | 0.580 | 0.587 | 200 | 0.075 | 196 | 0.947 | 58 | 1110 | 57.1 | 0.006 |
| 霓虹跑車 | tune | 0.064 | 0.125 | 0.178 | 0.013 | 0.646 | 0.769 | 0.510 | 344 | 0.105 | 305 | 0.915 | 58 | 1074 | 68.9 | 0.008 |
| 海邊花園 | holdout | 0.053 | 0.115 | 0.132 | 0.002 | 0.718 | 0.686 | 0.542 | 383 | 0.115 | 299 | 0.895 | 58 | 1295 | 85.5 | 0.009 |
| 均值·調參集（10） |  | 0.051 | 0.115 | 0.136 | 0.005 | 0.726 | 0.758 | 0.575 | 262 | 0.110 | 219 | 0.924 | 58 | 1044 | 70.2 | 0.010 |
| 均值·留出集（5） |  | 0.045 | 0.097 | 0.102 | 0.003 | 0.627 | 0.657 | 0.524 | 334 | 0.089 | 313 | 0.922 | 58 | 1220 | 70.8 | 0.007 |
| 均值·全部（15） |  | 0.049 | 0.109 | 0.125 | 0.005 | 0.693 | 0.724 | 0.558 | 286 | 0.103 | 250 | 0.923 | 58 | 1102 | 70.4 | 0.009 |

## 全部數值

### knight（骑士，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05583 |
| `color.full.p90` | 0.11894 |
| `color.full.bad_frac` | 0.14731 |
| `color.full.largest_blob` | 0.01472 |
| `color.shapes.mean` | 0.05446 |
| `color.shapes.p90` | 0.11661 |
| `color.shapes.bad_frac` | 0.14288 |
| `color.shapes.largest_blob` | 0.01343 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 17 |
| `complexity.shape_count_fg` | 41 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1043 |
| `complexity.stroke_paths` | 45 |
| `complexity.stroke_anchors` | 194 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 50871 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.44306 |
| `boundary.all.precision` | 0.70753 |
| `boundary.all.f1` | 0.5449 |
| `boundary.all.ref_px` | 28450 |
| `boundary.all.cand_px` | 20751 |
| `boundary.shapes.recall` | 0.39789 |
| `boundary.shapes.precision` | 0.66355 |
| `boundary.shapes.f1` | 0.49748 |
| `boundary.shapes.ref_px` | 28450 |
| `boundary.shapes.cand_px` | 17655 |
| `boundary.strokes.recall` | 0.14316 |
| `boundary.strokes.precision` | 0.96388 |
| `boundary.strokes.f1` | 0.2493 |
| `boundary.strokes.ref_px` | 28450 |
| `boundary.strokes.cand_px` | 3793 |
| `strokes.path_count` | 343 |
| `strokes.total_length` | 27128.8 |
| `strokes.median_length` | 52.67 |
| `strokes.mean_length` | 79.09 |
| `strokes.closed_count` | 33 |
| `strokes.closed_ratio` | 0.09621 |
| `strokes.dangling_endpoints` | 297 |
| `strokes.long_length_share` | 0.79566 |
| `strokes.ink_recall` | 0.92144 |
| `strokes.ink_precision` | 0.95016 |
| `consistency.final.mean` | 0.00528 |
| `consistency.final.frac_gt_005` | 0.02912 |
| `consistency.shapes.mean` | 0.003 |
| `consistency.shapes.frac_gt_005` | 0.01623 |

### tile（蓝砖，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0482 |
| `color.full.p90` | 0.10361 |
| `color.full.bad_frac` | 0.10679 |
| `color.full.largest_blob` | 0.00268 |
| `color.shapes.mean` | 0.04398 |
| `color.shapes.p90` | 0.09588 |
| `color.shapes.bad_frac` | 0.09106 |
| `color.shapes.largest_blob` | 0.00318 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 54 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1056 |
| `complexity.stroke_paths` | 146 |
| `complexity.stroke_anchors` | 606 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 80615 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.75632 |
| `boundary.all.precision` | 0.78576 |
| `boundary.all.f1` | 0.77076 |
| `boundary.all.ref_px` | 19259 |
| `boundary.all.cand_px` | 26428 |
| `boundary.shapes.recall` | 0.55195 |
| `boundary.shapes.precision` | 0.67429 |
| `boundary.shapes.f1` | 0.60702 |
| `boundary.shapes.ref_px` | 19259 |
| `boundary.shapes.cand_px` | 16619 |
| `boundary.strokes.recall` | 0.62843 |
| `boundary.strokes.precision` | 0.97502 |
| `boundary.strokes.f1` | 0.76427 |
| `boundary.strokes.ref_px` | 19259 |
| `boundary.strokes.cand_px` | 12008 |
| `strokes.path_count` | 253 |
| `strokes.total_length` | 19354.2 |
| `strokes.median_length` | 51.63 |
| `strokes.mean_length` | 76.5 |
| `strokes.closed_count` | 26 |
| `strokes.closed_ratio` | 0.10277 |
| `strokes.dangling_endpoints` | 244 |
| `strokes.long_length_share` | 0.79798 |
| `strokes.ink_recall` | 0.95934 |
| `strokes.ink_precision` | 0.95166 |
| `consistency.final.mean` | 0.01057 |
| `consistency.final.frac_gt_005` | 0.06485 |
| `consistency.shapes.mean` | 0.00311 |
| `consistency.shapes.frac_gt_005` | 0.01968 |

### beach（海滩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04025 |
| `color.full.p90` | 0.07973 |
| `color.full.bad_frac` | 0.07041 |
| `color.full.largest_blob` | 0.00075 |
| `color.shapes.mean` | 0.03474 |
| `color.shapes.p90` | 0.0718 |
| `color.shapes.bad_frac` | 0.04834 |
| `color.shapes.largest_blob` | 0.00079 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 9 |
| `complexity.shape_count_fg` | 49 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1081 |
| `complexity.stroke_paths` | 109 |
| `complexity.stroke_anchors` | 512 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 74615 |
| `boundary.tau` | 2.937 |
| `boundary.all.recall` | 0.75276 |
| `boundary.all.precision` | 0.70949 |
| `boundary.all.f1` | 0.73048 |
| `boundary.all.ref_px` | 17133 |
| `boundary.all.cand_px` | 25118 |
| `boundary.shapes.recall` | 0.53744 |
| `boundary.shapes.precision` | 0.57921 |
| `boundary.shapes.f1` | 0.55754 |
| `boundary.shapes.ref_px` | 17133 |
| `boundary.shapes.cand_px` | 16545 |
| `boundary.strokes.recall` | 0.62418 |
| `boundary.strokes.precision` | 0.96453 |
| `boundary.strokes.f1` | 0.7579 |
| `boundary.strokes.ref_px` | 17133 |
| `boundary.strokes.cand_px` | 10630 |
| `strokes.path_count` | 201 |
| `strokes.total_length` | 16722.7 |
| `strokes.median_length` | 46.25 |
| `strokes.mean_length` | 83.2 |
| `strokes.closed_count` | 24 |
| `strokes.closed_ratio` | 0.1194 |
| `strokes.dangling_endpoints` | 111 |
| `strokes.long_length_share` | 0.79173 |
| `strokes.ink_recall` | 0.89062 |
| `strokes.ink_precision` | 0.90192 |
| `consistency.final.mean` | 0.01035 |
| `consistency.final.frac_gt_005` | 0.05776 |
| `consistency.shapes.mean` | 0.00262 |
| `consistency.shapes.frac_gt_005` | 0.0151 |

### toy（潮玩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04679 |
| `color.full.p90` | 0.10547 |
| `color.full.bad_frac` | 0.10866 |
| `color.full.largest_blob` | 0.0027 |
| `color.shapes.mean` | 0.04169 |
| `color.shapes.p90` | 0.09493 |
| `color.shapes.bad_frac` | 0.09031 |
| `color.shapes.largest_blob` | 0.00244 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 54 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1003 |
| `complexity.stroke_paths` | 119 |
| `complexity.stroke_anchors` | 549 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 73327 |
| `boundary.tau` | 2.943 |
| `boundary.all.recall` | 0.87077 |
| `boundary.all.precision` | 0.8246 |
| `boundary.all.f1` | 0.84706 |
| `boundary.all.ref_px` | 19098 |
| `boundary.all.cand_px` | 27725 |
| `boundary.shapes.recall` | 0.6874 |
| `boundary.shapes.precision` | 0.75753 |
| `boundary.shapes.f1` | 0.72076 |
| `boundary.shapes.ref_px` | 19098 |
| `boundary.shapes.cand_px` | 18468 |
| `boundary.strokes.recall` | 0.60985 |
| `boundary.strokes.precision` | 0.96528 |
| `boundary.strokes.f1` | 0.74747 |
| `boundary.strokes.ref_px` | 19098 |
| `boundary.strokes.cand_px` | 11606 |
| `strokes.path_count` | 178 |
| `strokes.total_length` | 18858 |
| `strokes.median_length` | 50.79 |
| `strokes.mean_length` | 105.94 |
| `strokes.closed_count` | 17 |
| `strokes.closed_ratio` | 0.09551 |
| `strokes.dangling_endpoints` | 143 |
| `strokes.long_length_share` | 0.83195 |
| `strokes.ink_recall` | 0.93067 |
| `strokes.ink_precision` | 0.92256 |
| `consistency.final.mean` | 0.0113 |
| `consistency.final.frac_gt_005` | 0.06086 |
| `consistency.shapes.mean` | 0.00337 |
| `consistency.shapes.frac_gt_005` | 0.01886 |

### mj01_felt_wolf（毛氈狼，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.03831 |
| `color.full.p90` | 0.09138 |
| `color.full.bad_frac` | 0.08356 |
| `color.full.largest_blob` | 0.00162 |
| `color.shapes.mean` | 0.03636 |
| `color.shapes.p90` | 0.08714 |
| `color.shapes.bad_frac` | 0.07369 |
| `color.shapes.largest_blob` | 0.00157 |
| `complexity.shape_count` | 59 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 55 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1410 |
| `complexity.stroke_paths` | 117 |
| `complexity.stroke_anchors` | 430 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 86465 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.7936 |
| `boundary.all.precision` | 0.63302 |
| `boundary.all.f1` | 0.70427 |
| `boundary.all.ref_px` | 16676 |
| `boundary.all.cand_px` | 25252 |
| `boundary.shapes.recall` | 0.66299 |
| `boundary.shapes.precision` | 0.55665 |
| `boundary.shapes.f1` | 0.60518 |
| `boundary.shapes.ref_px` | 16676 |
| `boundary.shapes.cand_px` | 20460 |
| `boundary.strokes.recall` | 0.36843 |
| `boundary.strokes.precision` | 0.96429 |
| `boundary.strokes.f1` | 0.53316 |
| `boundary.strokes.ref_px` | 16676 |
| `boundary.strokes.cand_px` | 5684 |
| `strokes.path_count` | 270 |
| `strokes.total_length` | 16155.6 |
| `strokes.median_length` | 34.84 |
| `strokes.mean_length` | 59.84 |
| `strokes.closed_count` | 32 |
| `strokes.closed_ratio` | 0.11852 |
| `strokes.dangling_endpoints` | 218 |
| `strokes.long_length_share` | 0.7187 |
| `strokes.ink_recall` | 0.92018 |
| `strokes.ink_precision` | 0.94348 |
| `consistency.final.mean` | 0.0072 |
| `consistency.final.frac_gt_005` | 0.04366 |
| `consistency.shapes.mean` | 0.00347 |
| `consistency.shapes.frac_gt_005` | 0.02204 |

### mj02_ink_cartoon（藍墨漫畫，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04868 |
| `color.full.p90` | 0.14339 |
| `color.full.bad_frac` | 0.15712 |
| `color.full.largest_blob` | 0.00234 |
| `color.shapes.mean` | 0.04447 |
| `color.shapes.p90` | 0.13477 |
| `color.shapes.bad_frac` | 0.14703 |
| `color.shapes.largest_blob` | 0.00234 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 2 |
| `complexity.shape_count_fg` | 56 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1098 |
| `complexity.stroke_paths` | 152 |
| `complexity.stroke_anchors` | 567 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 80131 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.71328 |
| `boundary.all.precision` | 0.6657 |
| `boundary.all.f1` | 0.68867 |
| `boundary.all.ref_px` | 20926 |
| `boundary.all.cand_px` | 29794 |
| `boundary.shapes.recall` | 0.59734 |
| `boundary.shapes.precision` | 0.572 |
| `boundary.shapes.f1` | 0.5844 |
| `boundary.shapes.ref_px` | 20926 |
| `boundary.shapes.cand_px` | 22853 |
| `boundary.strokes.recall` | 0.4428 |
| `boundary.strokes.precision` | 0.97789 |
| `boundary.strokes.f1` | 0.60957 |
| `boundary.strokes.ref_px` | 20926 |
| `boundary.strokes.cand_px` | 8637 |
| `strokes.path_count` | 324 |
| `strokes.total_length` | 18773.9 |
| `strokes.median_length` | 30.97 |
| `strokes.mean_length` | 57.94 |
| `strokes.closed_count` | 43 |
| `strokes.closed_ratio` | 0.13272 |
| `strokes.dangling_endpoints` | 361 |
| `strokes.long_length_share` | 0.65106 |
| `strokes.ink_recall` | 0.8974 |
| `strokes.ink_precision` | 0.95801 |
| `consistency.final.mean` | 0.0139 |
| `consistency.final.frac_gt_005` | 0.05804 |
| `consistency.shapes.mean` | 0.00643 |
| `consistency.shapes.frac_gt_005` | 0.02565 |

### mj03_piano_portrait（暗場鋼琴，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.02633 |
| `color.full.p90` | 0.06414 |
| `color.full.bad_frac` | 0.04417 |
| `color.full.largest_blob` | 0.00123 |
| `color.shapes.mean` | 0.0255 |
| `color.shapes.p90` | 0.06264 |
| `color.shapes.bad_frac` | 0.03988 |
| `color.shapes.largest_blob` | 0.00123 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 16 |
| `complexity.shape_count_fg` | 42 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 910 |
| `complexity.stroke_paths` | 39 |
| `complexity.stroke_anchors` | 160 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 48436 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.66327 |
| `boundary.all.precision` | 0.68392 |
| `boundary.all.f1` | 0.67343 |
| `boundary.all.ref_px` | 14311 |
| `boundary.all.cand_px` | 15575 |
| `boundary.shapes.recall` | 0.60366 |
| `boundary.shapes.precision` | 0.64266 |
| `boundary.shapes.f1` | 0.62255 |
| `boundary.shapes.ref_px` | 14311 |
| `boundary.shapes.cand_px` | 13623 |
| `boundary.strokes.recall` | 0.17979 |
| `boundary.strokes.precision` | 0.97302 |
| `boundary.strokes.f1` | 0.3035 |
| `boundary.strokes.ref_px` | 14311 |
| `boundary.strokes.cand_px` | 2372 |
| `strokes.path_count` | 228 |
| `strokes.total_length` | 13644.8 |
| `strokes.median_length` | 41.68 |
| `strokes.mean_length` | 59.85 |
| `strokes.closed_count` | 23 |
| `strokes.closed_ratio` | 0.10088 |
| `strokes.dangling_endpoints` | 186 |
| `strokes.long_length_share` | 0.74394 |
| `strokes.ink_recall` | 0.93481 |
| `strokes.ink_precision` | 0.95612 |
| `consistency.final.mean` | 0.0036 |
| `consistency.final.frac_gt_005` | 0.02341 |
| `consistency.shapes.mean` | 0.00231 |
| `consistency.shapes.frac_gt_005` | 0.01498 |

### mj04_silk_dancer（絲綢舞者，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04663 |
| `color.full.p90` | 0.10006 |
| `color.full.bad_frac` | 0.10018 |
| `color.full.largest_blob` | 0.00517 |
| `color.shapes.mean` | 0.04561 |
| `color.shapes.p90` | 0.09839 |
| `color.shapes.bad_frac` | 0.09547 |
| `color.shapes.largest_blob` | 0.00473 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 11 |
| `complexity.shape_count_fg` | 47 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1125 |
| `complexity.stroke_paths` | 31 |
| `complexity.stroke_anchors` | 107 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 53413 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.45182 |
| `boundary.all.precision` | 0.60073 |
| `boundary.all.f1` | 0.51574 |
| `boundary.all.ref_px` | 20484 |
| `boundary.all.cand_px` | 18331 |
| `boundary.shapes.recall` | 0.42179 |
| `boundary.shapes.precision` | 0.56952 |
| `boundary.shapes.f1` | 0.48465 |
| `boundary.shapes.ref_px` | 20484 |
| `boundary.shapes.cand_px` | 16944 |
| `boundary.strokes.recall` | 0.09432 |
| `boundary.strokes.precision` | 0.98414 |
| `boundary.strokes.f1` | 0.17214 |
| `boundary.strokes.ref_px` | 20484 |
| `boundary.strokes.cand_px` | 1765 |
| `strokes.path_count` | 331 |
| `strokes.total_length` | 19516.1 |
| `strokes.median_length` | 41.16 |
| `strokes.mean_length` | 58.96 |
| `strokes.closed_count` | 14 |
| `strokes.closed_ratio` | 0.0423 |
| `strokes.dangling_endpoints` | 426 |
| `strokes.long_length_share` | 0.67439 |
| `strokes.ink_recall` | 0.93497 |
| `strokes.ink_precision` | 0.95264 |
| `consistency.final.mean` | 0.00349 |
| `consistency.final.frac_gt_005` | 0.02307 |
| `consistency.shapes.mean` | 0.00191 |
| `consistency.shapes.frac_gt_005` | 0.01357 |

### mj05_sofa_girls（沙發女孩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06314 |
| `color.full.p90` | 0.13601 |
| `color.full.bad_frac` | 0.18832 |
| `color.full.largest_blob` | 0.00385 |
| `color.shapes.mean` | 0.06044 |
| `color.shapes.p90` | 0.13015 |
| `color.shapes.bad_frac` | 0.17941 |
| `color.shapes.largest_blob` | 0.00385 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 54 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 967 |
| `complexity.stroke_paths` | 111 |
| `complexity.stroke_anchors` | 540 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 71808 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.70526 |
| `boundary.all.precision` | 0.82715 |
| `boundary.all.f1` | 0.76136 |
| `boundary.all.ref_px` | 23743 |
| `boundary.all.cand_px` | 27267 |
| `boundary.shapes.recall` | 0.53291 |
| `boundary.shapes.precision` | 0.74758 |
| `boundary.shapes.f1` | 0.62225 |
| `boundary.shapes.ref_px` | 23743 |
| `boundary.shapes.cand_px` | 17645 |
| `boundary.strokes.recall` | 0.51607 |
| `boundary.strokes.precision` | 0.97723 |
| `boundary.strokes.f1` | 0.67544 |
| `boundary.strokes.ref_px` | 23743 |
| `boundary.strokes.cand_px` | 11987 |
| `strokes.path_count` | 273 |
| `strokes.total_length` | 22898.4 |
| `strokes.median_length` | 52.84 |
| `strokes.mean_length` | 83.88 |
| `strokes.closed_count` | 32 |
| `strokes.closed_ratio` | 0.11722 |
| `strokes.dangling_endpoints` | 189 |
| `strokes.long_length_share` | 0.77507 |
| `strokes.ink_recall` | 0.93 |
| `strokes.ink_precision` | 0.94922 |
| `consistency.final.mean` | 0.00961 |
| `consistency.final.frac_gt_005` | 0.05682 |
| `consistency.shapes.mean` | 0.00361 |
| `consistency.shapes.frac_gt_005` | 0.01854 |

### mj06_jaguar_skull（豹頭骨，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05868 |
| `color.full.p90` | 0.13905 |
| `color.full.bad_frac` | 0.19883 |
| `color.full.largest_blob` | 0.01077 |
| `color.shapes.mean` | 0.05518 |
| `color.shapes.p90` | 0.13075 |
| `color.shapes.bad_frac` | 0.1856 |
| `color.shapes.largest_blob` | 0.0109 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 1 |
| `complexity.shape_count_fg` | 57 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 927 |
| `complexity.stroke_paths` | 136 |
| `complexity.stroke_anchors` | 540 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 74284 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.9109 |
| `boundary.all.precision` | 0.85678 |
| `boundary.all.f1` | 0.88301 |
| `boundary.all.ref_px` | 14793 |
| `boundary.all.cand_px` | 24180 |
| `boundary.shapes.recall` | 0.76252 |
| `boundary.shapes.precision` | 0.78657 |
| `boundary.shapes.f1` | 0.77436 |
| `boundary.shapes.ref_px` | 14793 |
| `boundary.shapes.cand_px` | 15415 |
| `boundary.strokes.recall` | 0.79321 |
| `boundary.strokes.precision` | 0.98352 |
| `boundary.strokes.f1` | 0.87818 |
| `boundary.strokes.ref_px` | 14793 |
| `boundary.strokes.cand_px` | 11653 |
| `strokes.path_count` | 177 |
| `strokes.total_length` | 14386.9 |
| `strokes.median_length` | 51.6 |
| `strokes.mean_length` | 81.28 |
| `strokes.closed_count` | 23 |
| `strokes.closed_ratio` | 0.12994 |
| `strokes.dangling_endpoints` | 180 |
| `strokes.long_length_share` | 0.81232 |
| `strokes.ink_recall` | 0.95538 |
| `strokes.ink_precision` | 0.9628 |
| `consistency.final.mean` | 0.01438 |
| `consistency.final.frac_gt_005` | 0.0741 |
| `consistency.shapes.mean` | 0.00515 |
| `consistency.shapes.frac_gt_005` | 0.02438 |

### mj07_tiger_samurai（白虎武士，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05599 |
| `color.full.p90` | 0.11752 |
| `color.full.bad_frac` | 0.1478 |
| `color.full.largest_blob` | 0.00491 |
| `color.shapes.mean` | 0.05367 |
| `color.shapes.p90` | 0.11311 |
| `color.shapes.bad_frac` | 0.13781 |
| `color.shapes.largest_blob` | 0.00491 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 51 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1158 |
| `complexity.stroke_paths` | 110 |
| `complexity.stroke_anchors` | 543 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 76623 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.51186 |
| `boundary.all.precision` | 0.78413 |
| `boundary.all.f1` | 0.6194 |
| `boundary.all.ref_px` | 34187 |
| `boundary.all.cand_px` | 27725 |
| `boundary.shapes.recall` | 0.40533 |
| `boundary.shapes.precision` | 0.71132 |
| `boundary.shapes.f1` | 0.5164 |
| `boundary.shapes.ref_px` | 34187 |
| `boundary.shapes.cand_px` | 20005 |
| `boundary.strokes.recall` | 0.28523 |
| `boundary.strokes.precision` | 0.97557 |
| `boundary.strokes.f1` | 0.4414 |
| `boundary.strokes.ref_px` | 34187 |
| `boundary.strokes.cand_px` | 9373 |
| `strokes.path_count` | 484 |
| `strokes.total_length` | 32415.3 |
| `strokes.median_length` | 46.94 |
| `strokes.mean_length` | 66.97 |
| `strokes.closed_count` | 46 |
| `strokes.closed_ratio` | 0.09504 |
| `strokes.dangling_endpoints` | 427 |
| `strokes.long_length_share` | 0.72665 |
| `strokes.ink_recall` | 0.91011 |
| `strokes.ink_precision` | 0.94482 |
| `consistency.final.mean` | 0.00795 |
| `consistency.final.frac_gt_005` | 0.04819 |
| `consistency.shapes.mean` | 0.00333 |
| `consistency.shapes.frac_gt_005` | 0.01895 |

### mj08_jar_still_life（香氛靜物，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05295 |
| `color.full.p90` | 0.13589 |
| `color.full.bad_frac` | 0.16119 |
| `color.full.largest_blob` | 0.00219 |
| `color.shapes.mean` | 0.05022 |
| `color.shapes.p90` | 0.12865 |
| `color.shapes.bad_frac` | 0.15157 |
| `color.shapes.largest_blob` | 0.00256 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 12 |
| `complexity.shape_count_fg` | 46 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1280 |
| `complexity.stroke_paths` | 159 |
| `complexity.stroke_anchors` | 721 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 94120 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.79771 |
| `boundary.all.precision` | 0.7522 |
| `boundary.all.f1` | 0.77428 |
| `boundary.all.ref_px` | 23530 |
| `boundary.all.cand_px` | 30831 |
| `boundary.shapes.recall` | 0.56753 |
| `boundary.shapes.precision` | 0.643 |
| `boundary.shapes.f1` | 0.60291 |
| `boundary.shapes.ref_px` | 23530 |
| `boundary.shapes.cand_px` | 20563 |
| `boundary.strokes.recall` | 0.54879 |
| `boundary.strokes.precision` | 0.97312 |
| `boundary.strokes.f1` | 0.7018 |
| `boundary.strokes.ref_px` | 23530 |
| `boundary.strokes.cand_px` | 12201 |
| `strokes.path_count` | 298 |
| `strokes.total_length` | 22333.9 |
| `strokes.median_length` | 47.46 |
| `strokes.mean_length` | 74.95 |
| `strokes.closed_count` | 29 |
| `strokes.closed_ratio` | 0.09732 |
| `strokes.dangling_endpoints` | 175 |
| `strokes.long_length_share` | 0.77413 |
| `strokes.ink_recall` | 0.90918 |
| `strokes.ink_precision` | 0.94965 |
| `consistency.final.mean` | 0.01134 |
| `consistency.final.frac_gt_005` | 0.06174 |
| `consistency.shapes.mean` | 0.00447 |
| `consistency.shapes.frac_gt_005` | 0.02144 |

### mj09_bubblegum（泡泡糖，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.03051 |
| `color.full.p90` | 0.05939 |
| `color.full.bad_frac` | 0.0446 |
| `color.full.largest_blob` | 0.00051 |
| `color.shapes.mean` | 0.02909 |
| `color.shapes.p90` | 0.05728 |
| `color.shapes.bad_frac` | 0.03756 |
| `color.shapes.largest_blob` | 0.00046 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 9 |
| `complexity.shape_count_fg` | 49 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1110 |
| `complexity.stroke_paths` | 57 |
| `complexity.stroke_anchors` | 204 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 58471 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.65983 |
| `boundary.all.precision` | 0.58028 |
| `boundary.all.f1` | 0.61751 |
| `boundary.all.ref_px` | 15607 |
| `boundary.all.cand_px` | 22315 |
| `boundary.shapes.recall` | 0.58672 |
| `boundary.shapes.precision` | 0.51596 |
| `boundary.shapes.f1` | 0.54907 |
| `boundary.shapes.ref_px` | 15607 |
| `boundary.shapes.cand_px` | 19234 |
| `boundary.strokes.recall` | 0.26072 |
| `boundary.strokes.precision` | 0.98164 |
| `boundary.strokes.f1` | 0.41201 |
| `boundary.strokes.ref_px` | 15607 |
| `boundary.strokes.cand_px` | 3867 |
| `strokes.path_count` | 200 |
| `strokes.total_length` | 15284.9 |
| `strokes.median_length` | 55.29 |
| `strokes.mean_length` | 76.42 |
| `strokes.closed_count` | 15 |
| `strokes.closed_ratio` | 0.075 |
| `strokes.dangling_endpoints` | 196 |
| `strokes.long_length_share` | 0.79906 |
| `strokes.ink_recall` | 0.94708 |
| `strokes.ink_precision` | 0.9538 |
| `consistency.final.mean` | 0.00586 |
| `consistency.final.frac_gt_005` | 0.03418 |
| `consistency.shapes.mean` | 0.00357 |
| `consistency.shapes.frac_gt_005` | 0.01852 |

### mj10_neon_car（霓虹跑車，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06417 |
| `color.full.p90` | 0.12493 |
| `color.full.bad_frac` | 0.17752 |
| `color.full.largest_blob` | 0.01329 |
| `color.shapes.mean` | 0.06141 |
| `color.shapes.p90` | 0.1206 |
| `color.shapes.bad_frac` | 0.16804 |
| `color.shapes.largest_blob` | 0.01329 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 51 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1074 |
| `complexity.stroke_paths` | 109 |
| `complexity.stroke_anchors` | 442 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 70560 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.64592 |
| `boundary.all.precision` | 0.76855 |
| `boundary.all.f1` | 0.70192 |
| `boundary.all.ref_px` | 21015 |
| `boundary.all.cand_px` | 22657 |
| `boundary.shapes.recall` | 0.50978 |
| `boundary.shapes.precision` | 0.68876 |
| `boundary.shapes.f1` | 0.58591 |
| `boundary.shapes.ref_px` | 21015 |
| `boundary.shapes.cand_px` | 16174 |
| `boundary.strokes.recall` | 0.37664 |
| `boundary.strokes.precision` | 0.97071 |
| `boundary.strokes.f1` | 0.5427 |
| `boundary.strokes.ref_px` | 21015 |
| `boundary.strokes.cand_px` | 7580 |
| `strokes.path_count` | 344 |
| `strokes.total_length` | 20130.8 |
| `strokes.median_length` | 38.73 |
| `strokes.mean_length` | 58.52 |
| `strokes.closed_count` | 36 |
| `strokes.closed_ratio` | 0.10465 |
| `strokes.dangling_endpoints` | 305 |
| `strokes.long_length_share` | 0.67335 |
| `strokes.ink_recall` | 0.91454 |
| `strokes.ink_precision` | 0.94966 |
| `consistency.final.mean` | 0.00759 |
| `consistency.final.frac_gt_005` | 0.05064 |
| `consistency.shapes.mean` | 0.00293 |
| `consistency.shapes.frac_gt_005` | 0.01908 |

### mj11_seaside_garden（海邊花園，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05328 |
| `color.full.p90` | 0.1151 |
| `color.full.bad_frac` | 0.13213 |
| `color.full.largest_blob` | 0.00232 |
| `color.shapes.mean` | 0.05024 |
| `color.shapes.p90` | 0.10656 |
| `color.shapes.bad_frac` | 0.11591 |
| `color.shapes.largest_blob` | 0.0021 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 6 |
| `complexity.shape_count_fg` | 52 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1295 |
| `complexity.stroke_paths` | 142 |
| `complexity.stroke_anchors` | 550 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 87590 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.71782 |
| `boundary.all.precision` | 0.68597 |
| `boundary.all.f1` | 0.70153 |
| `boundary.all.ref_px` | 20310 |
| `boundary.all.cand_px` | 25128 |
| `boundary.shapes.recall` | 0.5419 |
| `boundary.shapes.precision` | 0.58391 |
| `boundary.shapes.f1` | 0.56212 |
| `boundary.shapes.ref_px` | 20310 |
| `boundary.shapes.cand_px` | 18532 |
| `boundary.strokes.recall` | 0.42339 |
| `boundary.strokes.precision` | 0.97666 |
| `boundary.strokes.f1` | 0.5907 |
| `boundary.strokes.ref_px` | 20310 |
| `boundary.strokes.cand_px` | 7926 |
| `strokes.path_count` | 383 |
| `strokes.total_length` | 19003.9 |
| `strokes.median_length` | 36.5 |
| `strokes.mean_length` | 49.62 |
| `strokes.closed_count` | 44 |
| `strokes.closed_ratio` | 0.11488 |
| `strokes.dangling_endpoints` | 299 |
| `strokes.long_length_share` | 0.61134 |
| `strokes.ink_recall` | 0.89527 |
| `strokes.ink_precision` | 0.94695 |
| `consistency.final.mean` | 0.00934 |
| `consistency.final.frac_gt_005` | 0.06105 |
| `consistency.shapes.mean` | 0.00368 |
| `consistency.shapes.frac_gt_005` | 0.02264 |
