# 保真度指標 2026-12-03

渲染器：resvg_py 0.5.0 (resvg 0.48.1)；模式：set:all。指標說明見 `docs/metrics/README.md`。

## 摘要

| 樣張 | 集 | ΔE均值 | ΔE p90 | >0.10 | 最大壞塊 | 邊界召回 | 邊界精確 | 色塊召回 | 路徑 | 閉合率 | 懸空端點 | 墨線召回 | 色塊 | 錨點 | SVG KB | 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 骑士 | tune | 0.054 | 0.117 | 0.139 | 0.005 | 0.430 | 0.671 | 0.388 | 435 | 0.023 | 483 | 0.735 | 58 | 1058 | 51.7 | 0.005 |
| 蓝砖 | tune | 0.045 | 0.097 | 0.095 | 0.003 | 0.701 | 0.729 | 0.550 | 291 | 0.021 | 340 | 0.720 | 59 | 1132 | 80.0 | 0.009 |
| 海滩 | tune | 0.038 | 0.076 | 0.064 | 0.001 | 0.711 | 0.672 | 0.547 | 255 | 0.031 | 247 | 0.714 | 58 | 1076 | 75.3 | 0.008 |
| 潮玩 | tune | 0.044 | 0.099 | 0.098 | 0.002 | 0.830 | 0.766 | 0.686 | 242 | 0.012 | 282 | 0.700 | 58 | 1090 | 81.2 | 0.009 |
| 毛氈狼 | holdout | 0.038 | 0.090 | 0.080 | 0.001 | 0.765 | 0.614 | 0.655 | 276 | 0.018 | 326 | 0.681 | 59 | 1393 | 81.3 | 0.006 |
| 藍墨漫畫 | tune | 0.048 | 0.141 | 0.153 | 0.002 | 0.660 | 0.627 | 0.566 | 350 | 0.063 | 469 | 0.693 | 58 | 1118 | 73.7 | 0.012 |
| 暗場鋼琴 | tune | 0.026 | 0.063 | 0.040 | 0.001 | 0.588 | 0.620 | 0.552 | 231 | 0.026 | 284 | 0.727 | 58 | 929 | 45.6 | 0.003 |
| 絲綢舞者 | holdout | 0.046 | 0.099 | 0.099 | 0.003 | 0.451 | 0.552 | 0.431 | 337 | 0.018 | 496 | 0.708 | 58 | 1224 | 56.2 | 0.003 |
| 沙發女孩 | tune | 0.062 | 0.134 | 0.180 | 0.004 | 0.652 | 0.804 | 0.513 | 342 | 0.023 | 334 | 0.726 | 58 | 968 | 72.1 | 0.008 |
| 豹頭骨 | tune | 0.057 | 0.137 | 0.193 | 0.005 | 0.858 | 0.823 | 0.745 | 214 | 0.061 | 260 | 0.757 | 58 | 967 | 75.5 | 0.012 |
| 白虎武士 | holdout | 0.054 | 0.115 | 0.138 | 0.003 | 0.490 | 0.754 | 0.407 | 575 | 0.016 | 637 | 0.761 | 58 | 1230 | 79.1 | 0.007 |
| 香氛靜物 | tune | 0.052 | 0.131 | 0.152 | 0.002 | 0.741 | 0.712 | 0.580 | 369 | 0.030 | 347 | 0.718 | 58 | 1467 | 98.1 | 0.010 |
| 泡泡糖 | holdout | 0.031 | 0.059 | 0.042 | 0.001 | 0.643 | 0.607 | 0.592 | 211 | 0.028 | 249 | 0.827 | 58 | 1018 | 53.3 | 0.005 |
| 霓虹跑車 | tune | 0.064 | 0.125 | 0.176 | 0.014 | 0.571 | 0.723 | 0.472 | 340 | 0.041 | 373 | 0.715 | 58 | 1017 | 61.7 | 0.006 |
| 海邊花園 | holdout | 0.051 | 0.112 | 0.126 | 0.002 | 0.670 | 0.650 | 0.536 | 411 | 0.029 | 412 | 0.689 | 58 | 1330 | 89.1 | 0.008 |
| 均值·調參集（10） |  | 0.049 | 0.112 | 0.129 | 0.004 | 0.674 | 0.715 | 0.560 | 307 | 0.033 | 342 | 0.720 | 58 | 1082 | 71.5 | 0.008 |
| 均值·留出集（5） |  | 0.044 | 0.095 | 0.097 | 0.002 | 0.604 | 0.635 | 0.524 | 362 | 0.022 | 424 | 0.733 | 58 | 1239 | 71.8 | 0.006 |
| 均值·全部（15） |  | 0.047 | 0.106 | 0.118 | 0.003 | 0.651 | 0.688 | 0.548 | 325 | 0.029 | 369 | 0.725 | 58 | 1134 | 71.6 | 0.007 |

## 全部數值

### knight（骑士，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05425 |
| `color.full.p90` | 0.11699 |
| `color.full.bad_frac` | 0.13912 |
| `color.full.largest_blob` | 0.00455 |
| `color.shapes.mean` | 0.05301 |
| `color.shapes.p90` | 0.11474 |
| `color.shapes.bad_frac` | 0.13501 |
| `color.shapes.largest_blob` | 0.00455 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 17 |
| `complexity.shape_count_fg` | 41 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1058 |
| `complexity.stroke_paths` | 59 |
| `complexity.stroke_anchors` | 196 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 52894 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.43047 |
| `boundary.all.precision` | 0.67082 |
| `boundary.all.f1` | 0.52442 |
| `boundary.all.ref_px` | 28450 |
| `boundary.all.cand_px` | 20460 |
| `boundary.shapes.recall` | 0.38801 |
| `boundary.shapes.precision` | 0.63143 |
| `boundary.shapes.f1` | 0.48066 |
| `boundary.shapes.ref_px` | 28450 |
| `boundary.shapes.cand_px` | 17926 |
| `boundary.strokes.recall` | 0.11497 |
| `boundary.strokes.precision` | 0.95423 |
| `boundary.strokes.f1` | 0.20522 |
| `boundary.strokes.ref_px` | 28450 |
| `boundary.strokes.cand_px` | 2993 |
| `strokes.path_count` | 435 |
| `strokes.total_length` | 20949.6 |
| `strokes.median_length` | 36.29 |
| `strokes.mean_length` | 48.16 |
| `strokes.closed_count` | 10 |
| `strokes.closed_ratio` | 0.02299 |
| `strokes.dangling_endpoints` | 483 |
| `strokes.long_length_share` | 0.52619 |
| `strokes.ink_recall` | 0.73487 |
| `strokes.ink_precision` | 0.93386 |
| `consistency.final.mean` | 0.00501 |
| `consistency.final.frac_gt_005` | 0.02756 |
| `consistency.shapes.mean` | 0.00299 |
| `consistency.shapes.frac_gt_005` | 0.01572 |

### tile（蓝砖，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04546 |
| `color.full.p90` | 0.09748 |
| `color.full.bad_frac` | 0.09508 |
| `color.full.largest_blob` | 0.00255 |
| `color.shapes.mean` | 0.04236 |
| `color.shapes.p90` | 0.09167 |
| `color.shapes.bad_frac` | 0.08203 |
| `color.shapes.largest_blob` | 0.00281 |
| `complexity.shape_count` | 59 |
| `complexity.shape_count_bg` | 5 |
| `complexity.shape_count_fg` | 54 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1132 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 81921 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.70144 |
| `boundary.all.precision` | 0.72851 |
| `boundary.all.f1` | 0.71472 |
| `boundary.all.ref_px` | 19259 |
| `boundary.all.cand_px` | 24590 |
| `boundary.shapes.recall` | 0.54987 |
| `boundary.shapes.precision` | 0.6389 |
| `boundary.shapes.f1` | 0.59105 |
| `boundary.shapes.ref_px` | 19259 |
| `boundary.shapes.cand_px` | 17959 |
| `boundary.strokes.recall` | 0.4453 |
| `boundary.strokes.precision` | 0.97308 |
| `boundary.strokes.f1` | 0.61099 |
| `boundary.strokes.ref_px` | 19259 |
| `boundary.strokes.cand_px` | 8135 |
| `strokes.path_count` | 291 |
| `strokes.total_length` | 14122.8 |
| `strokes.median_length` | 33.43 |
| `strokes.mean_length` | 48.53 |
| `strokes.closed_count` | 6 |
| `strokes.closed_ratio` | 0.02062 |
| `strokes.dangling_endpoints` | 340 |
| `strokes.long_length_share` | 0.59709 |
| `strokes.ink_recall` | 0.71951 |
| `strokes.ink_precision` | 0.93797 |
| `consistency.final.mean` | 0.00871 |
| `consistency.final.frac_gt_005` | 0.05454 |
| `consistency.shapes.mean` | 0.00322 |
| `consistency.shapes.frac_gt_005` | 0.02001 |

### beach（海滩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0376 |
| `color.full.p90` | 0.07555 |
| `color.full.bad_frac` | 0.064 |
| `color.full.largest_blob` | 0.00086 |
| `color.shapes.mean` | 0.03394 |
| `color.shapes.p90` | 0.0701 |
| `color.shapes.bad_frac` | 0.04895 |
| `color.shapes.largest_blob` | 0.00101 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 51 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1076 |
| `complexity.stroke_paths` | 146 |
| `complexity.stroke_anchors` | 447 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 77082 |
| `boundary.tau` | 2.937 |
| `boundary.all.recall` | 0.71073 |
| `boundary.all.precision` | 0.67192 |
| `boundary.all.f1` | 0.69078 |
| `boundary.all.ref_px` | 17133 |
| `boundary.all.cand_px` | 23022 |
| `boundary.shapes.recall` | 0.54672 |
| `boundary.shapes.precision` | 0.57584 |
| `boundary.shapes.f1` | 0.5609 |
| `boundary.shapes.ref_px` | 17133 |
| `boundary.shapes.cand_px` | 16885 |
| `boundary.strokes.recall` | 0.44125 |
| `boundary.strokes.precision` | 0.94293 |
| `boundary.strokes.f1` | 0.60118 |
| `boundary.strokes.ref_px` | 17133 |
| `boundary.strokes.cand_px` | 7412 |
| `strokes.path_count` | 255 |
| `strokes.total_length` | 13601.6 |
| `strokes.median_length` | 34.05 |
| `strokes.mean_length` | 53.34 |
| `strokes.closed_count` | 8 |
| `strokes.closed_ratio` | 0.03137 |
| `strokes.dangling_endpoints` | 247 |
| `strokes.long_length_share` | 0.59478 |
| `strokes.ink_recall` | 0.71406 |
| `strokes.ink_precision` | 0.85983 |
| `consistency.final.mean` | 0.00775 |
| `consistency.final.frac_gt_005` | 0.04461 |
| `consistency.shapes.mean` | 0.00264 |
| `consistency.shapes.frac_gt_005` | 0.01584 |

### toy（潮玩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04389 |
| `color.full.p90` | 0.09871 |
| `color.full.bad_frac` | 0.09775 |
| `color.full.largest_blob` | 0.00242 |
| `color.shapes.mean` | 0.04035 |
| `color.shapes.p90` | 0.09166 |
| `color.shapes.bad_frac` | 0.08397 |
| `color.shapes.largest_blob` | 0.00242 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 54 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1090 |
| `complexity.stroke_paths` | 173 |
| `complexity.stroke_anchors` | 520 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 83148 |
| `boundary.tau` | 2.943 |
| `boundary.all.recall` | 0.82962 |
| `boundary.all.precision` | 0.76648 |
| `boundary.all.f1` | 0.7968 |
| `boundary.all.ref_px` | 19098 |
| `boundary.all.cand_px` | 26670 |
| `boundary.shapes.recall` | 0.68646 |
| `boundary.shapes.precision` | 0.70794 |
| `boundary.shapes.f1` | 0.69703 |
| `boundary.shapes.ref_px` | 19098 |
| `boundary.shapes.cand_px` | 19763 |
| `boundary.strokes.recall` | 0.47644 |
| `boundary.strokes.precision` | 0.93841 |
| `boundary.strokes.f1` | 0.632 |
| `boundary.strokes.ref_px` | 19098 |
| `boundary.strokes.cand_px` | 8963 |
| `strokes.path_count` | 242 |
| `strokes.total_length` | 14505.2 |
| `strokes.median_length` | 36.36 |
| `strokes.mean_length` | 59.94 |
| `strokes.closed_count` | 3 |
| `strokes.closed_ratio` | 0.0124 |
| `strokes.dangling_endpoints` | 282 |
| `strokes.long_length_share` | 0.66138 |
| `strokes.ink_recall` | 0.69981 |
| `strokes.ink_precision` | 0.86776 |
| `consistency.final.mean` | 0.00933 |
| `consistency.final.frac_gt_005` | 0.05261 |
| `consistency.shapes.mean` | 0.00355 |
| `consistency.shapes.frac_gt_005` | 0.01999 |

### mj01_felt_wolf（毛氈狼，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.03824 |
| `color.full.p90` | 0.08987 |
| `color.full.bad_frac` | 0.0796 |
| `color.full.largest_blob` | 0.001 |
| `color.shapes.mean` | 0.03698 |
| `color.shapes.p90` | 0.08684 |
| `color.shapes.bad_frac` | 0.07252 |
| `color.shapes.largest_blob` | 0.00116 |
| `complexity.shape_count` | 59 |
| `complexity.shape_count_bg` | 6 |
| `complexity.shape_count_fg` | 53 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1393 |
| `complexity.stroke_paths` | 122 |
| `complexity.stroke_anchors` | 337 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 83284 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.76457 |
| `boundary.all.precision` | 0.61354 |
| `boundary.all.f1` | 0.68078 |
| `boundary.all.ref_px` | 16676 |
| `boundary.all.cand_px` | 24093 |
| `boundary.shapes.recall` | 0.65495 |
| `boundary.shapes.precision` | 0.55045 |
| `boundary.shapes.f1` | 0.59817 |
| `boundary.shapes.ref_px` | 16676 |
| `boundary.shapes.cand_px` | 20327 |
| `boundary.strokes.recall` | 0.29246 |
| `boundary.strokes.precision` | 0.95784 |
| `boundary.strokes.f1` | 0.4481 |
| `boundary.strokes.ref_px` | 16676 |
| `boundary.strokes.cand_px` | 4341 |
| `strokes.path_count` | 276 |
| `strokes.total_length` | 11432.1 |
| `strokes.median_length` | 29.09 |
| `strokes.mean_length` | 41.42 |
| `strokes.closed_count` | 5 |
| `strokes.closed_ratio` | 0.01812 |
| `strokes.dangling_endpoints` | 326 |
| `strokes.long_length_share` | 0.50112 |
| `strokes.ink_recall` | 0.68074 |
| `strokes.ink_precision` | 0.91769 |
| `consistency.final.mean` | 0.00639 |
| `consistency.final.frac_gt_005` | 0.03965 |
| `consistency.shapes.mean` | 0.0034 |
| `consistency.shapes.frac_gt_005` | 0.0217 |

### mj02_ink_cartoon（藍墨漫畫，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04819 |
| `color.full.p90` | 0.14128 |
| `color.full.bad_frac` | 0.15265 |
| `color.full.largest_blob` | 0.0017 |
| `color.shapes.mean` | 0.04524 |
| `color.shapes.p90` | 0.13514 |
| `color.shapes.bad_frac` | 0.14615 |
| `color.shapes.largest_blob` | 0.0017 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 2 |
| `complexity.shape_count_fg` | 56 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1118 |
| `complexity.stroke_paths` | 150 |
| `complexity.stroke_anchors` | 416 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 75472 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.65994 |
| `boundary.all.precision` | 0.62724 |
| `boundary.all.f1` | 0.64318 |
| `boundary.all.ref_px` | 20926 |
| `boundary.all.cand_px` | 27460 |
| `boundary.shapes.recall` | 0.56614 |
| `boundary.shapes.precision` | 0.55418 |
| `boundary.shapes.f1` | 0.56009 |
| `boundary.shapes.ref_px` | 20926 |
| `boundary.shapes.cand_px` | 22601 |
| `boundary.strokes.recall` | 0.31048 |
| `boundary.strokes.precision` | 0.97194 |
| `boundary.strokes.f1` | 0.47062 |
| `boundary.strokes.ref_px` | 20926 |
| `boundary.strokes.cand_px` | 5952 |
| `strokes.path_count` | 350 |
| `strokes.total_length` | 14364.8 |
| `strokes.median_length` | 27.37 |
| `strokes.mean_length` | 41.04 |
| `strokes.closed_count` | 22 |
| `strokes.closed_ratio` | 0.06286 |
| `strokes.dangling_endpoints` | 469 |
| `strokes.long_length_share` | 0.42594 |
| `strokes.ink_recall` | 0.69325 |
| `strokes.ink_precision` | 0.93112 |
| `consistency.final.mean` | 0.01174 |
| `consistency.final.frac_gt_005` | 0.04871 |
| `consistency.shapes.mean` | 0.0064 |
| `consistency.shapes.frac_gt_005` | 0.02534 |

### mj03_piano_portrait（暗場鋼琴，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.02555 |
| `color.full.p90` | 0.06294 |
| `color.full.bad_frac` | 0.0402 |
| `color.full.largest_blob` | 0.00126 |
| `color.shapes.mean` | 0.02505 |
| `color.shapes.p90` | 0.062 |
| `color.shapes.bad_frac` | 0.03723 |
| `color.shapes.largest_blob` | 0.00126 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 15 |
| `complexity.shape_count_fg` | 43 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 929 |
| `complexity.stroke_paths` | 37 |
| `complexity.stroke_anchors` | 108 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 46690 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.58752 |
| `boundary.all.precision` | 0.62015 |
| `boundary.all.f1` | 0.6034 |
| `boundary.all.ref_px` | 14311 |
| `boundary.all.cand_px` | 14727 |
| `boundary.shapes.recall` | 0.55195 |
| `boundary.shapes.precision` | 0.59182 |
| `boundary.shapes.f1` | 0.57119 |
| `boundary.shapes.ref_px` | 14311 |
| `boundary.shapes.cand_px` | 13646 |
| `boundary.strokes.recall` | 0.11355 |
| `boundary.strokes.precision` | 0.9738 |
| `boundary.strokes.f1` | 0.20338 |
| `boundary.strokes.ref_px` | 14311 |
| `boundary.strokes.cand_px` | 1336 |
| `strokes.path_count` | 231 |
| `strokes.total_length` | 10327.7 |
| `strokes.median_length` | 30.74 |
| `strokes.mean_length` | 44.71 |
| `strokes.closed_count` | 6 |
| `strokes.closed_ratio` | 0.02597 |
| `strokes.dangling_endpoints` | 284 |
| `strokes.long_length_share` | 0.54986 |
| `strokes.ink_recall` | 0.72685 |
| `strokes.ink_precision` | 0.92968 |
| `consistency.final.mean` | 0.00314 |
| `consistency.final.frac_gt_005` | 0.02089 |
| `consistency.shapes.mean` | 0.0023 |
| `consistency.shapes.frac_gt_005` | 0.01501 |

### mj04_silk_dancer（絲綢舞者，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04585 |
| `color.full.p90` | 0.09947 |
| `color.full.bad_frac` | 0.09862 |
| `color.full.largest_blob` | 0.00344 |
| `color.shapes.mean` | 0.04503 |
| `color.shapes.p90` | 0.09802 |
| `color.shapes.bad_frac` | 0.09469 |
| `color.shapes.largest_blob` | 0.0034 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 13 |
| `complexity.shape_count_fg` | 45 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1224 |
| `complexity.stroke_paths` | 36 |
| `complexity.stroke_anchors` | 93 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 57510 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.45113 |
| `boundary.all.precision` | 0.55165 |
| `boundary.all.f1` | 0.49636 |
| `boundary.all.ref_px` | 20484 |
| `boundary.all.cand_px` | 19824 |
| `boundary.shapes.recall` | 0.43121 |
| `boundary.shapes.precision` | 0.52884 |
| `boundary.shapes.f1` | 0.47506 |
| `boundary.shapes.ref_px` | 20484 |
| `boundary.shapes.cand_px` | 18794 |
| `boundary.strokes.recall` | 0.0764 |
| `boundary.strokes.precision` | 0.97279 |
| `boundary.strokes.f1` | 0.14168 |
| `boundary.strokes.ref_px` | 20484 |
| `boundary.strokes.cand_px` | 1360 |
| `strokes.path_count` | 337 |
| `strokes.total_length` | 14390.9 |
| `strokes.median_length` | 31.77 |
| `strokes.mean_length` | 42.7 |
| `strokes.closed_count` | 6 |
| `strokes.closed_ratio` | 0.0178 |
| `strokes.dangling_endpoints` | 496 |
| `strokes.long_length_share` | 0.45984 |
| `strokes.ink_recall` | 0.70797 |
| `strokes.ink_precision` | 0.93999 |
| `consistency.final.mean` | 0.00313 |
| `consistency.final.frac_gt_005` | 0.02082 |
| `consistency.shapes.mean` | 0.00197 |
| `consistency.shapes.frac_gt_005` | 0.01369 |

### mj05_sofa_girls（沙發女孩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06182 |
| `color.full.p90` | 0.13424 |
| `color.full.bad_frac` | 0.18013 |
| `color.full.largest_blob` | 0.00385 |
| `color.shapes.mean` | 0.05983 |
| `color.shapes.p90` | 0.1298 |
| `color.shapes.bad_frac` | 0.17294 |
| `color.shapes.largest_blob` | 0.00385 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 3 |
| `complexity.shape_count_fg` | 55 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 968 |
| `complexity.stroke_paths` | 144 |
| `complexity.stroke_anchors` | 482 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 73834 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.65249 |
| `boundary.all.precision` | 0.80394 |
| `boundary.all.f1` | 0.72034 |
| `boundary.all.ref_px` | 23743 |
| `boundary.all.cand_px` | 24870 |
| `boundary.shapes.recall` | 0.51261 |
| `boundary.shapes.precision` | 0.73881 |
| `boundary.shapes.f1` | 0.60527 |
| `boundary.shapes.ref_px` | 23743 |
| `boundary.shapes.cand_px` | 17405 |
| `boundary.strokes.recall` | 0.40631 |
| `boundary.strokes.precision` | 0.95958 |
| `boundary.strokes.f1` | 0.57089 |
| `boundary.strokes.ref_px` | 23743 |
| `boundary.strokes.cand_px` | 9179 |
| `strokes.path_count` | 342 |
| `strokes.total_length` | 17620.5 |
| `strokes.median_length` | 33.77 |
| `strokes.mean_length` | 51.52 |
| `strokes.closed_count` | 8 |
| `strokes.closed_ratio` | 0.02339 |
| `strokes.dangling_endpoints` | 334 |
| `strokes.long_length_share` | 0.60682 |
| `strokes.ink_recall` | 0.72628 |
| `strokes.ink_precision` | 0.92724 |
| `consistency.final.mean` | 0.00818 |
| `consistency.final.frac_gt_005` | 0.04839 |
| `consistency.shapes.mean` | 0.0036 |
| `consistency.shapes.frac_gt_005` | 0.01803 |

### mj06_jaguar_skull（豹頭骨，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05739 |
| `color.full.p90` | 0.13738 |
| `color.full.bad_frac` | 0.19254 |
| `color.full.largest_blob` | 0.00467 |
| `color.shapes.mean` | 0.05458 |
| `color.shapes.p90` | 0.13067 |
| `color.shapes.bad_frac` | 0.18129 |
| `color.shapes.largest_blob` | 0.00467 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 1 |
| `complexity.shape_count_fg` | 57 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 967 |
| `complexity.stroke_paths` | 166 |
| `complexity.stroke_anchors` | 492 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 77338 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.85818 |
| `boundary.all.precision` | 0.82336 |
| `boundary.all.f1` | 0.84041 |
| `boundary.all.ref_px` | 14793 |
| `boundary.all.cand_px` | 22034 |
| `boundary.shapes.recall` | 0.74461 |
| `boundary.shapes.precision` | 0.76914 |
| `boundary.shapes.f1` | 0.75667 |
| `boundary.shapes.ref_px` | 14793 |
| `boundary.shapes.cand_px` | 15481 |
| `boundary.strokes.recall` | 0.61441 |
| `boundary.strokes.precision` | 0.96114 |
| `boundary.strokes.f1` | 0.74962 |
| `boundary.strokes.ref_px` | 14793 |
| `boundary.strokes.cand_px` | 8877 |
| `strokes.path_count` | 214 |
| `strokes.total_length` | 11486.5 |
| `strokes.median_length` | 37.42 |
| `strokes.mean_length` | 53.68 |
| `strokes.closed_count` | 13 |
| `strokes.closed_ratio` | 0.06075 |
| `strokes.dangling_endpoints` | 260 |
| `strokes.long_length_share` | 0.66279 |
| `strokes.ink_recall` | 0.75684 |
| `strokes.ink_precision` | 0.92959 |
| `consistency.final.mean` | 0.0121 |
| `consistency.final.frac_gt_005` | 0.06314 |
| `consistency.shapes.mean` | 0.0052 |
| `consistency.shapes.frac_gt_005` | 0.02494 |

### mj07_tiger_samurai（白虎武士，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0537 |
| `color.full.p90` | 0.11522 |
| `color.full.bad_frac` | 0.13785 |
| `color.full.largest_blob` | 0.00285 |
| `color.shapes.mean` | 0.05176 |
| `color.shapes.p90` | 0.1108 |
| `color.shapes.bad_frac` | 0.12916 |
| `color.shapes.largest_blob` | 0.00285 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 10 |
| `complexity.shape_count_fg` | 48 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1230 |
| `complexity.stroke_paths` | 143 |
| `complexity.stroke_anchors` | 463 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 80958 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.48966 |
| `boundary.all.precision` | 0.75386 |
| `boundary.all.f1` | 0.5937 |
| `boundary.all.ref_px` | 34187 |
| `boundary.all.cand_px` | 26717 |
| `boundary.shapes.recall` | 0.4067 |
| `boundary.shapes.precision` | 0.69014 |
| `boundary.shapes.f1` | 0.5118 |
| `boundary.shapes.ref_px` | 34187 |
| `boundary.shapes.cand_px` | 20609 |
| `boundary.strokes.recall` | 0.22959 |
| `boundary.strokes.precision` | 0.97009 |
| `boundary.strokes.f1` | 0.3713 |
| `boundary.strokes.ref_px` | 34187 |
| `boundary.strokes.cand_px` | 7256 |
| `strokes.path_count` | 575 |
| `strokes.total_length` | 25994.5 |
| `strokes.median_length` | 33.43 |
| `strokes.mean_length` | 45.21 |
| `strokes.closed_count` | 9 |
| `strokes.closed_ratio` | 0.01565 |
| `strokes.dangling_endpoints` | 637 |
| `strokes.long_length_share` | 0.49466 |
| `strokes.ink_recall` | 0.76052 |
| `strokes.ink_precision` | 0.93325 |
| `consistency.final.mean` | 0.00717 |
| `consistency.final.frac_gt_005` | 0.04385 |
| `consistency.shapes.mean` | 0.00339 |
| `consistency.shapes.frac_gt_005` | 0.01942 |

### mj08_jar_still_life（香氛靜物，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0518 |
| `color.full.p90` | 0.13051 |
| `color.full.bad_frac` | 0.15168 |
| `color.full.largest_blob` | 0.00163 |
| `color.shapes.mean` | 0.04949 |
| `color.shapes.p90` | 0.12443 |
| `color.shapes.bad_frac` | 0.1436 |
| `color.shapes.largest_blob` | 0.00255 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 10 |
| `complexity.shape_count_fg` | 48 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1467 |
| `complexity.stroke_paths` | 193 |
| `complexity.stroke_anchors` | 570 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 100484 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.74097 |
| `boundary.all.precision` | 0.7121 |
| `boundary.all.f1` | 0.72625 |
| `boundary.all.ref_px` | 23530 |
| `boundary.all.cand_px` | 29246 |
| `boundary.shapes.recall` | 0.57969 |
| `boundary.shapes.precision` | 0.62976 |
| `boundary.shapes.f1` | 0.60369 |
| `boundary.shapes.ref_px` | 23530 |
| `boundary.shapes.cand_px` | 21794 |
| `boundary.strokes.recall` | 0.40969 |
| `boundary.strokes.precision` | 0.95795 |
| `boundary.strokes.f1` | 0.57393 |
| `boundary.strokes.ref_px` | 23530 |
| `boundary.strokes.cand_px` | 8847 |
| `strokes.path_count` | 369 |
| `strokes.total_length` | 17094.5 |
| `strokes.median_length` | 32.17 |
| `strokes.mean_length` | 46.33 |
| `strokes.closed_count` | 11 |
| `strokes.closed_ratio` | 0.02981 |
| `strokes.dangling_endpoints` | 347 |
| `strokes.long_length_share` | 0.53768 |
| `strokes.ink_recall` | 0.71823 |
| `strokes.ink_precision` | 0.92447 |
| `consistency.final.mean` | 0.00968 |
| `consistency.final.frac_gt_005` | 0.05176 |
| `consistency.shapes.mean` | 0.0048 |
| `consistency.shapes.frac_gt_005` | 0.02288 |

### mj09_bubblegum（泡泡糖，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.03056 |
| `color.full.p90` | 0.05921 |
| `color.full.bad_frac` | 0.04185 |
| `color.full.largest_blob` | 0.00056 |
| `color.shapes.mean` | 0.02954 |
| `color.shapes.p90` | 0.05779 |
| `color.shapes.bad_frac` | 0.03629 |
| `color.shapes.largest_blob` | 0.00056 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 9 |
| `complexity.shape_count_fg` | 49 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1018 |
| `complexity.stroke_paths` | 57 |
| `complexity.stroke_anchors` | 169 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 54550 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.6426 |
| `boundary.all.precision` | 0.60747 |
| `boundary.all.f1` | 0.62454 |
| `boundary.all.ref_px` | 15607 |
| `boundary.all.cand_px` | 20192 |
| `boundary.shapes.recall` | 0.59172 |
| `boundary.shapes.precision` | 0.5559 |
| `boundary.shapes.f1` | 0.57325 |
| `boundary.shapes.ref_px` | 15607 |
| `boundary.shapes.cand_px` | 17701 |
| `boundary.strokes.recall` | 0.2151 |
| `boundary.strokes.precision` | 0.97967 |
| `boundary.strokes.f1` | 0.35274 |
| `boundary.strokes.ref_px` | 15607 |
| `boundary.strokes.cand_px` | 3197 |
| `strokes.path_count` | 211 |
| `strokes.total_length` | 13402.6 |
| `strokes.median_length` | 43.47 |
| `strokes.mean_length` | 63.52 |
| `strokes.closed_count` | 6 |
| `strokes.closed_ratio` | 0.02844 |
| `strokes.dangling_endpoints` | 249 |
| `strokes.long_length_share` | 0.70407 |
| `strokes.ink_recall` | 0.82662 |
| `strokes.ink_precision` | 0.93149 |
| `consistency.final.mean` | 0.00524 |
| `consistency.final.frac_gt_005` | 0.03051 |
| `consistency.shapes.mean` | 0.00323 |
| `consistency.shapes.frac_gt_005` | 0.01576 |

### mj10_neon_car（霓虹跑車，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06374 |
| `color.full.p90` | 0.12484 |
| `color.full.bad_frac` | 0.17611 |
| `color.full.largest_blob` | 0.01358 |
| `color.shapes.mean` | 0.06166 |
| `color.shapes.p90` | 0.12131 |
| `color.shapes.bad_frac` | 0.16939 |
| `color.shapes.largest_blob` | 0.01358 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 5 |
| `complexity.shape_count_fg` | 53 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1017 |
| `complexity.stroke_paths` | 100 |
| `complexity.stroke_anchors` | 292 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 63209 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.57088 |
| `boundary.all.precision` | 0.72284 |
| `boundary.all.f1` | 0.63793 |
| `boundary.all.ref_px` | 21015 |
| `boundary.all.cand_px` | 20367 |
| `boundary.shapes.recall` | 0.47195 |
| `boundary.shapes.precision` | 0.65289 |
| `boundary.shapes.f1` | 0.54787 |
| `boundary.shapes.ref_px` | 21015 |
| `boundary.shapes.cand_px` | 15949 |
| `boundary.strokes.recall` | 0.27223 |
| `boundary.strokes.precision` | 0.97793 |
| `boundary.strokes.f1` | 0.42591 |
| `boundary.strokes.ref_px` | 21015 |
| `boundary.strokes.cand_px` | 5166 |
| `strokes.path_count` | 340 |
| `strokes.total_length` | 15520.4 |
| `strokes.median_length` | 31.64 |
| `strokes.mean_length` | 45.65 |
| `strokes.closed_count` | 14 |
| `strokes.closed_ratio` | 0.04118 |
| `strokes.dangling_endpoints` | 373 |
| `strokes.long_length_share` | 0.56527 |
| `strokes.ink_recall` | 0.71511 |
| `strokes.ink_precision` | 0.91631 |
| `consistency.final.mean` | 0.00612 |
| `consistency.final.frac_gt_005` | 0.04042 |
| `consistency.shapes.mean` | 0.0029 |
| `consistency.shapes.frac_gt_005` | 0.01853 |

### mj11_seaside_garden（海邊花園，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0513 |
| `color.full.p90` | 0.11195 |
| `color.full.bad_frac` | 0.12597 |
| `color.full.largest_blob` | 0.00187 |
| `color.shapes.mean` | 0.0491 |
| `color.shapes.p90` | 0.10658 |
| `color.shapes.bad_frac` | 0.11544 |
| `color.shapes.largest_blob` | 0.00186 |
| `complexity.shape_count` | 58 |
| `complexity.shape_count_bg` | 8 |
| `complexity.shape_count_fg` | 50 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 1330 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 91195 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.67016 |
| `boundary.all.precision` | 0.65043 |
| `boundary.all.f1` | 0.66015 |
| `boundary.all.ref_px` | 20310 |
| `boundary.all.cand_px` | 23992 |
| `boundary.shapes.recall` | 0.53644 |
| `boundary.shapes.precision` | 0.56977 |
| `boundary.shapes.f1` | 0.5526 |
| `boundary.shapes.ref_px` | 20310 |
| `boundary.shapes.cand_px` | 19004 |
| `boundary.strokes.recall` | 0.33245 |
| `boundary.strokes.precision` | 0.9573 |
| `boundary.strokes.f1` | 0.49351 |
| `boundary.strokes.ref_px` | 20310 |
| `boundary.strokes.cand_px` | 5949 |
| `strokes.path_count` | 411 |
| `strokes.total_length` | 14144.9 |
| `strokes.median_length` | 25.09 |
| `strokes.mean_length` | 34.42 |
| `strokes.closed_count` | 12 |
| `strokes.closed_ratio` | 0.0292 |
| `strokes.dangling_endpoints` | 412 |
| `strokes.long_length_share` | 0.38947 |
| `strokes.ink_recall` | 0.68897 |
| `strokes.ink_precision` | 0.9243 |
| `consistency.final.mean` | 0.00781 |
| `consistency.final.frac_gt_005` | 0.05186 |
| `consistency.shapes.mean` | 0.00366 |
| `consistency.shapes.frac_gt_005` | 0.02326 |
