# 保真度指標 2026-12-03

渲染器：resvg_py 0.5.0 (resvg 0.48.1)；模式：set:all。指標說明見 `docs/metrics/README.md`。

## 摘要

| 樣張 | 集 | ΔE均值 | ΔE p90 | >0.10 | 最大壞塊 | 邊界召回 | 邊界精確 | 色塊召回 | 路徑 | 閉合率 | 懸空端點 | 墨線召回 | 色塊 | 錨點 | SVG KB | 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 骑士 | tune | 0.075 | 0.158 | 0.221 | 0.021 | 0.274 | 0.819 | 0.220 | 435 | 0.023 | 483 | 0.735 | 38 | 381 | 28.5 | 0.005 |
| 蓝砖 | tune | 0.095 | 0.216 | 0.323 | 0.081 | 0.550 | 0.867 | 0.302 | 291 | 0.021 | 340 | 0.720 | 42 | 584 | 60.2 | 0.009 |
| 海滩 | tune | 0.066 | 0.155 | 0.198 | 0.047 | 0.599 | 0.714 | 0.360 | 255 | 0.031 | 247 | 0.714 | 33 | 604 | 55.8 | 0.008 |
| 潮玩 | tune | 0.071 | 0.159 | 0.173 | 0.024 | 0.780 | 0.832 | 0.531 | 242 | 0.012 | 282 | 0.700 | 47 | 740 | 66.4 | 0.009 |
| 毛氈狼 | holdout | 0.073 | 0.191 | 0.241 | 0.032 | 0.598 | 0.800 | 0.392 | 276 | 0.018 | 326 | 0.681 | 42 | 585 | 47.4 | 0.006 |
| 藍墨漫畫 | tune | 0.062 | 0.232 | 0.167 | 0.010 | 0.598 | 0.679 | 0.464 | 350 | 0.063 | 469 | 0.693 | 38 | 748 | 60.8 | 0.011 |
| 暗場鋼琴 | tune | 0.045 | 0.121 | 0.141 | 0.031 | 0.437 | 0.685 | 0.376 | 231 | 0.026 | 284 | 0.727 | 48 | 578 | 30.4 | 0.003 |
| 絲綢舞者 | holdout | 0.076 | 0.155 | 0.278 | 0.040 | 0.276 | 0.625 | 0.246 | 337 | 0.018 | 496 | 0.708 | 35 | 602 | 31.3 | 0.003 |
| 沙發女孩 | tune | 0.097 | 0.223 | 0.352 | 0.067 | 0.596 | 0.766 | 0.381 | 342 | 0.023 | 334 | 0.726 | 39 | 692 | 60.3 | 0.008 |
| 豹頭骨 | tune | 0.079 | 0.204 | 0.321 | 0.029 | 0.817 | 0.845 | 0.575 | 214 | 0.061 | 260 | 0.757 | 38 | 705 | 63.7 | 0.012 |
| 白虎武士 | holdout | 0.083 | 0.189 | 0.275 | 0.019 | 0.385 | 0.791 | 0.222 | 575 | 0.016 | 637 | 0.761 | 40 | 542 | 52.0 | 0.007 |
| 香氛靜物 | tune | 0.112 | 0.321 | 0.320 | 0.075 | 0.654 | 0.786 | 0.391 | 369 | 0.030 | 347 | 0.718 | 38 | 724 | 69.0 | 0.010 |
| 泡泡糖 | holdout | 0.061 | 0.136 | 0.154 | 0.028 | 0.389 | 0.649 | 0.260 | 211 | 0.028 | 249 | 0.827 | 29 | 512 | 32.8 | 0.005 |
| 霓虹跑車 | tune | 0.093 | 0.180 | 0.320 | 0.043 | 0.487 | 0.802 | 0.340 | 340 | 0.041 | 373 | 0.715 | 42 | 669 | 46.8 | 0.006 |
| 海邊花園 | holdout | 0.096 | 0.214 | 0.362 | 0.139 | 0.480 | 0.692 | 0.259 | 411 | 0.029 | 412 | 0.689 | 53 | 729 | 65.4 | 0.007 |
| 均值·調參集（10） |  | 0.079 | 0.197 | 0.254 | 0.043 | 0.579 | 0.779 | 0.394 | 307 | 0.033 | 342 | 0.720 | 40 | 642 | 54.2 | 0.008 |
| 均值·留出集（5） |  | 0.078 | 0.177 | 0.262 | 0.052 | 0.426 | 0.711 | 0.276 | 362 | 0.022 | 424 | 0.733 | 40 | 594 | 45.8 | 0.005 |
| 均值·全部（15） |  | 0.079 | 0.190 | 0.256 | 0.046 | 0.528 | 0.757 | 0.355 | 325 | 0.029 | 369 | 0.725 | 40 | 626 | 51.4 | 0.007 |

## 全部數值

### knight（骑士，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07536 |
| `color.full.p90` | 0.15817 |
| `color.full.bad_frac` | 0.2206 |
| `color.full.largest_blob` | 0.02056 |
| `color.shapes.mean` | 0.07463 |
| `color.shapes.p90` | 0.15586 |
| `color.shapes.bad_frac` | 0.21853 |
| `color.shapes.largest_blob` | 0.02073 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 23 |
| `complexity.shape_count_fg` | 15 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 381 |
| `complexity.stroke_paths` | 59 |
| `complexity.stroke_anchors` | 196 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 29185 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.27381 |
| `boundary.all.precision` | 0.81893 |
| `boundary.all.f1` | 0.41041 |
| `boundary.all.ref_px` | 28450 |
| `boundary.all.cand_px` | 10863 |
| `boundary.shapes.recall` | 0.22035 |
| `boundary.shapes.precision` | 0.77668 |
| `boundary.shapes.f1` | 0.3433 |
| `boundary.shapes.ref_px` | 28450 |
| `boundary.shapes.cand_px` | 8217 |
| `boundary.strokes.recall` | 0.11627 |
| `boundary.strokes.precision` | 0.95442 |
| `boundary.strokes.f1` | 0.20729 |
| `boundary.strokes.ref_px` | 28450 |
| `boundary.strokes.cand_px` | 3006 |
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
| `consistency.final.mean` | 0.00456 |
| `consistency.final.frac_gt_005` | 0.02131 |
| `consistency.shapes.mean` | 0.00262 |
| `consistency.shapes.frac_gt_005` | 0.01091 |

### tile（蓝砖，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09498 |
| `color.full.p90` | 0.21646 |
| `color.full.bad_frac` | 0.32294 |
| `color.full.largest_blob` | 0.08096 |
| `color.shapes.mean` | 0.09407 |
| `color.shapes.p90` | 0.21498 |
| `color.shapes.bad_frac` | 0.31902 |
| `color.shapes.largest_blob` | 0.10851 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 38 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 584 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 61680 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.55039 |
| `boundary.all.precision` | 0.86682 |
| `boundary.all.f1` | 0.67328 |
| `boundary.all.ref_px` | 19259 |
| `boundary.all.cand_px` | 15318 |
| `boundary.shapes.recall` | 0.30235 |
| `boundary.shapes.precision` | 0.77413 |
| `boundary.shapes.f1` | 0.43486 |
| `boundary.shapes.ref_px` | 19259 |
| `boundary.shapes.cand_px` | 8080 |
| `boundary.strokes.recall` | 0.44426 |
| `boundary.strokes.precision` | 0.97316 |
| `boundary.strokes.f1` | 0.61003 |
| `boundary.strokes.ref_px` | 19259 |
| `boundary.strokes.cand_px` | 8086 |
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
| `consistency.final.mean` | 0.00896 |
| `consistency.final.frac_gt_005` | 0.04992 |
| `consistency.shapes.mean` | 0.00214 |
| `consistency.shapes.frac_gt_005` | 0.01068 |

### beach（海滩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0664 |
| `color.full.p90` | 0.15499 |
| `color.full.bad_frac` | 0.19751 |
| `color.full.largest_blob` | 0.04692 |
| `color.shapes.mean` | 0.06439 |
| `color.shapes.p90` | 0.15026 |
| `color.shapes.bad_frac` | 0.18947 |
| `color.shapes.largest_blob` | 0.04674 |
| `complexity.shape_count` | 33 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 26 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 604 |
| `complexity.stroke_paths` | 146 |
| `complexity.stroke_anchors` | 447 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 57190 |
| `boundary.tau` | 2.937 |
| `boundary.all.recall` | 0.59879 |
| `boundary.all.precision` | 0.71413 |
| `boundary.all.f1` | 0.65139 |
| `boundary.all.ref_px` | 17133 |
| `boundary.all.cand_px` | 17879 |
| `boundary.shapes.recall` | 0.36042 |
| `boundary.shapes.precision` | 0.57931 |
| `boundary.shapes.f1` | 0.44437 |
| `boundary.shapes.ref_px` | 17133 |
| `boundary.shapes.cand_px` | 11241 |
| `boundary.strokes.recall` | 0.43804 |
| `boundary.strokes.precision` | 0.94247 |
| `boundary.strokes.f1` | 0.5981 |
| `boundary.strokes.ref_px` | 17133 |
| `boundary.strokes.cand_px` | 7370 |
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
| `consistency.final.mean` | 0.00827 |
| `consistency.final.frac_gt_005` | 0.0432 |
| `consistency.shapes.mean` | 0.00223 |
| `consistency.shapes.frac_gt_005` | 0.0112 |

### toy（潮玩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07093 |
| `color.full.p90` | 0.15855 |
| `color.full.bad_frac` | 0.17346 |
| `color.full.largest_blob` | 0.0237 |
| `color.shapes.mean` | 0.06871 |
| `color.shapes.p90` | 0.14557 |
| `color.shapes.bad_frac` | 0.16427 |
| `color.shapes.largest_blob` | 0.02494 |
| `complexity.shape_count` | 47 |
| `complexity.shape_count_bg` | 10 |
| `complexity.shape_count_fg` | 37 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 740 |
| `complexity.stroke_paths` | 173 |
| `complexity.stroke_anchors` | 520 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 67970 |
| `boundary.tau` | 2.943 |
| `boundary.all.recall` | 0.77998 |
| `boundary.all.precision` | 0.83202 |
| `boundary.all.f1` | 0.80516 |
| `boundary.all.ref_px` | 19098 |
| `boundary.all.cand_px` | 21967 |
| `boundary.shapes.recall` | 0.53147 |
| `boundary.shapes.precision` | 0.77473 |
| `boundary.shapes.f1` | 0.63045 |
| `boundary.shapes.ref_px` | 19098 |
| `boundary.shapes.cand_px` | 14276 |
| `boundary.strokes.recall` | 0.47623 |
| `boundary.strokes.precision` | 0.93836 |
| `boundary.strokes.f1` | 0.63181 |
| `boundary.strokes.ref_px` | 19098 |
| `boundary.strokes.cand_px` | 8955 |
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
| `consistency.final.mean` | 0.00906 |
| `consistency.final.frac_gt_005` | 0.04865 |
| `consistency.shapes.mean` | 0.00271 |
| `consistency.shapes.frac_gt_005` | 0.01468 |

### mj01_felt_wolf（毛氈狼，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07255 |
| `color.full.p90` | 0.19137 |
| `color.full.bad_frac` | 0.24096 |
| `color.full.largest_blob` | 0.03182 |
| `color.shapes.mean` | 0.07228 |
| `color.shapes.p90` | 0.19004 |
| `color.shapes.bad_frac` | 0.23795 |
| `color.shapes.largest_blob` | 0.03628 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 15 |
| `complexity.shape_count_fg` | 27 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 585 |
| `complexity.stroke_paths` | 122 |
| `complexity.stroke_anchors` | 337 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 48526 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.5984 |
| `boundary.all.precision` | 0.79982 |
| `boundary.all.f1` | 0.6846 |
| `boundary.all.ref_px` | 16676 |
| `boundary.all.cand_px` | 14097 |
| `boundary.shapes.recall` | 0.39248 |
| `boundary.shapes.precision` | 0.73674 |
| `boundary.shapes.f1` | 0.51213 |
| `boundary.shapes.ref_px` | 16676 |
| `boundary.shapes.cand_px` | 10070 |
| `boundary.strokes.recall` | 0.2921 |
| `boundary.strokes.precision` | 0.95759 |
| `boundary.strokes.f1` | 0.44765 |
| `boundary.strokes.ref_px` | 16676 |
| `boundary.strokes.cand_px` | 4339 |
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
| `consistency.final.mean` | 0.00569 |
| `consistency.final.frac_gt_005` | 0.03308 |
| `consistency.shapes.mean` | 0.00191 |
| `consistency.shapes.frac_gt_005` | 0.01137 |

### mj02_ink_cartoon（藍墨漫畫，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06183 |
| `color.full.p90` | 0.23194 |
| `color.full.bad_frac` | 0.16726 |
| `color.full.largest_blob` | 0.00992 |
| `color.shapes.mean` | 0.06008 |
| `color.shapes.p90` | 0.22088 |
| `color.shapes.bad_frac` | 0.16323 |
| `color.shapes.largest_blob` | 0.00991 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 2 |
| `complexity.shape_count_fg` | 36 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 748 |
| `complexity.stroke_paths` | 150 |
| `complexity.stroke_anchors` | 416 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 62303 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.59825 |
| `boundary.all.precision` | 0.67899 |
| `boundary.all.f1` | 0.63607 |
| `boundary.all.ref_px` | 20926 |
| `boundary.all.cand_px` | 21968 |
| `boundary.shapes.recall` | 0.4643 |
| `boundary.shapes.precision` | 0.59488 |
| `boundary.shapes.f1` | 0.52154 |
| `boundary.shapes.ref_px` | 20926 |
| `boundary.shapes.cand_px` | 17106 |
| `boundary.strokes.recall` | 0.29666 |
| `boundary.strokes.precision` | 0.97351 |
| `boundary.strokes.f1` | 0.45475 |
| `boundary.strokes.ref_px` | 20926 |
| `boundary.strokes.cand_px` | 5588 |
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
| `consistency.final.mean` | 0.01135 |
| `consistency.final.frac_gt_005` | 0.0389 |
| `consistency.shapes.mean` | 0.00683 |
| `consistency.shapes.frac_gt_005` | 0.01992 |

### mj03_piano_portrait（暗場鋼琴，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04519 |
| `color.full.p90` | 0.12126 |
| `color.full.bad_frac` | 0.14149 |
| `color.full.largest_blob` | 0.03063 |
| `color.shapes.mean` | 0.04494 |
| `color.shapes.p90` | 0.12033 |
| `color.shapes.bad_frac` | 0.14034 |
| `color.shapes.largest_blob` | 0.03043 |
| `complexity.shape_count` | 48 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 41 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 578 |
| `complexity.stroke_paths` | 37 |
| `complexity.stroke_anchors` | 108 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 31146 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.43687 |
| `boundary.all.precision` | 0.68515 |
| `boundary.all.f1` | 0.53354 |
| `boundary.all.ref_px` | 14311 |
| `boundary.all.cand_px` | 10100 |
| `boundary.shapes.recall` | 0.37586 |
| `boundary.shapes.precision` | 0.64543 |
| `boundary.shapes.f1` | 0.47507 |
| `boundary.shapes.ref_px` | 14311 |
| `boundary.shapes.cand_px` | 8901 |
| `boundary.strokes.recall` | 0.11348 |
| `boundary.strokes.precision` | 0.97378 |
| `boundary.strokes.f1` | 0.20327 |
| `boundary.strokes.ref_px` | 14311 |
| `boundary.strokes.cand_px` | 1335 |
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
| `consistency.final.mean` | 0.00284 |
| `consistency.final.frac_gt_005` | 0.01666 |
| `consistency.shapes.mean` | 0.00192 |
| `consistency.shapes.frac_gt_005` | 0.01072 |

### mj04_silk_dancer（絲綢舞者，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0761 |
| `color.full.p90` | 0.15504 |
| `color.full.bad_frac` | 0.27806 |
| `color.full.largest_blob` | 0.04009 |
| `color.shapes.mean` | 0.07542 |
| `color.shapes.p90` | 0.15361 |
| `color.shapes.bad_frac` | 0.27489 |
| `color.shapes.largest_blob` | 0.04 |
| `complexity.shape_count` | 35 |
| `complexity.shape_count_bg` | 6 |
| `complexity.shape_count_fg` | 29 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 602 |
| `complexity.stroke_paths` | 36 |
| `complexity.stroke_anchors` | 93 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 32015 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.27553 |
| `boundary.all.precision` | 0.62518 |
| `boundary.all.f1` | 0.38249 |
| `boundary.all.ref_px` | 20484 |
| `boundary.all.cand_px` | 10701 |
| `boundary.shapes.recall` | 0.24605 |
| `boundary.shapes.precision` | 0.58434 |
| `boundary.shapes.f1` | 0.34628 |
| `boundary.shapes.ref_px` | 20484 |
| `boundary.shapes.cand_px` | 9563 |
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
| `consistency.final.mean` | 0.00293 |
| `consistency.final.frac_gt_005` | 0.0168 |
| `consistency.shapes.mean` | 0.00178 |
| `consistency.shapes.frac_gt_005` | 0.01008 |

### mj05_sofa_girls（沙發女孩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.097 |
| `color.full.p90` | 0.22291 |
| `color.full.bad_frac` | 0.35164 |
| `color.full.largest_blob` | 0.06713 |
| `color.shapes.mean` | 0.09565 |
| `color.shapes.p90` | 0.2197 |
| `color.shapes.bad_frac` | 0.34734 |
| `color.shapes.largest_blob` | 0.09477 |
| `complexity.shape_count` | 39 |
| `complexity.shape_count_bg` | 11 |
| `complexity.shape_count_fg` | 28 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 692 |
| `complexity.stroke_paths` | 144 |
| `complexity.stroke_anchors` | 482 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 61763 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.59647 |
| `boundary.all.precision` | 0.76561 |
| `boundary.all.f1` | 0.67054 |
| `boundary.all.ref_px` | 23743 |
| `boundary.all.cand_px` | 22829 |
| `boundary.shapes.recall` | 0.38142 |
| `boundary.shapes.precision` | 0.65887 |
| `boundary.shapes.f1` | 0.48314 |
| `boundary.shapes.ref_px` | 23743 |
| `boundary.shapes.cand_px` | 14710 |
| `boundary.strokes.recall` | 0.40627 |
| `boundary.strokes.precision` | 0.95954 |
| `boundary.strokes.f1` | 0.57084 |
| `boundary.strokes.ref_px` | 23743 |
| `boundary.strokes.cand_px` | 9195 |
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
| `consistency.final.mean` | 0.00816 |
| `consistency.final.frac_gt_005` | 0.0472 |
| `consistency.shapes.mean` | 0.0029 |
| `consistency.shapes.frac_gt_005` | 0.01439 |

### mj06_jaguar_skull（豹頭骨，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07873 |
| `color.full.p90` | 0.20399 |
| `color.full.bad_frac` | 0.32115 |
| `color.full.largest_blob` | 0.02883 |
| `color.shapes.mean` | 0.07681 |
| `color.shapes.p90` | 0.1989 |
| `color.shapes.bad_frac` | 0.3133 |
| `color.shapes.largest_blob` | 0.02772 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 3 |
| `complexity.shape_count_fg` | 35 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 705 |
| `complexity.stroke_paths` | 166 |
| `complexity.stroke_anchors` | 492 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 65220 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.81674 |
| `boundary.all.precision` | 0.84538 |
| `boundary.all.f1` | 0.83081 |
| `boundary.all.ref_px` | 14793 |
| `boundary.all.cand_px` | 19493 |
| `boundary.shapes.recall` | 0.57466 |
| `boundary.shapes.precision` | 0.77509 |
| `boundary.shapes.f1` | 0.65999 |
| `boundary.shapes.ref_px` | 14793 |
| `boundary.shapes.cand_px` | 11969 |
| `boundary.strokes.recall` | 0.61543 |
| `boundary.strokes.precision` | 0.96124 |
| `boundary.strokes.f1` | 0.75041 |
| `boundary.strokes.ref_px` | 14793 |
| `boundary.strokes.cand_px` | 8900 |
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
| `consistency.final.mean` | 0.01177 |
| `consistency.final.frac_gt_005` | 0.06137 |
| `consistency.shapes.mean` | 0.00423 |
| `consistency.shapes.frac_gt_005` | 0.01929 |

### mj07_tiger_samurai（白虎武士，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.08318 |
| `color.full.p90` | 0.1893 |
| `color.full.bad_frac` | 0.27488 |
| `color.full.largest_blob` | 0.01874 |
| `color.shapes.mean` | 0.08194 |
| `color.shapes.p90` | 0.18481 |
| `color.shapes.bad_frac` | 0.27038 |
| `color.shapes.largest_blob` | 0.01906 |
| `complexity.shape_count` | 40 |
| `complexity.shape_count_bg` | 21 |
| `complexity.shape_count_fg` | 19 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 542 |
| `complexity.stroke_paths` | 143 |
| `complexity.stroke_anchors` | 463 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 53216 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.38529 |
| `boundary.all.precision` | 0.79143 |
| `boundary.all.f1` | 0.51827 |
| `boundary.all.ref_px` | 34187 |
| `boundary.all.cand_px` | 18339 |
| `boundary.shapes.recall` | 0.22225 |
| `boundary.shapes.precision` | 0.69046 |
| `boundary.shapes.f1` | 0.33626 |
| `boundary.shapes.ref_px` | 34187 |
| `boundary.shapes.cand_px` | 11740 |
| `boundary.strokes.recall` | 0.2276 |
| `boundary.strokes.precision` | 0.97097 |
| `boundary.strokes.f1` | 0.36876 |
| `boundary.strokes.ref_px` | 34187 |
| `boundary.strokes.cand_px` | 7131 |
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
| `consistency.final.mean` | 0.00723 |
| `consistency.final.frac_gt_005` | 0.04165 |
| `consistency.shapes.mean` | 0.00283 |
| `consistency.shapes.frac_gt_005` | 0.01302 |

### mj08_jar_still_life（香氛靜物，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.11179 |
| `color.full.p90` | 0.32079 |
| `color.full.bad_frac` | 0.32008 |
| `color.full.largest_blob` | 0.07535 |
| `color.shapes.mean` | 0.1115 |
| `color.shapes.p90` | 0.32043 |
| `color.shapes.bad_frac` | 0.31784 |
| `color.shapes.largest_blob` | 0.06015 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 21 |
| `complexity.shape_count_fg` | 17 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 724 |
| `complexity.stroke_paths` | 193 |
| `complexity.stroke_anchors` | 570 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 70675 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.65372 |
| `boundary.all.precision` | 0.78589 |
| `boundary.all.f1` | 0.71374 |
| `boundary.all.ref_px` | 23530 |
| `boundary.all.cand_px` | 21297 |
| `boundary.shapes.recall` | 0.39086 |
| `boundary.shapes.precision` | 0.68268 |
| `boundary.shapes.f1` | 0.49711 |
| `boundary.shapes.ref_px` | 23530 |
| `boundary.shapes.cand_px` | 13343 |
| `boundary.strokes.recall` | 0.4017 |
| `boundary.strokes.precision` | 0.95695 |
| `boundary.strokes.f1` | 0.56587 |
| `boundary.strokes.ref_px` | 23530 |
| `boundary.strokes.cand_px` | 8641 |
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
| `consistency.final.mean` | 0.01027 |
| `consistency.final.frac_gt_005` | 0.04921 |
| `consistency.shapes.mean` | 0.00374 |
| `consistency.shapes.frac_gt_005` | 0.01591 |

### mj09_bubblegum（泡泡糖，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.06111 |
| `color.full.p90` | 0.13573 |
| `color.full.bad_frac` | 0.15419 |
| `color.full.largest_blob` | 0.02799 |
| `color.shapes.mean` | 0.0604 |
| `color.shapes.p90` | 0.13282 |
| `color.shapes.bad_frac` | 0.15069 |
| `color.shapes.largest_blob` | 0.02816 |
| `complexity.shape_count` | 29 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 22 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 512 |
| `complexity.stroke_paths` | 57 |
| `complexity.stroke_anchors` | 169 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 33595 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.38938 |
| `boundary.all.precision` | 0.64928 |
| `boundary.all.f1` | 0.48681 |
| `boundary.all.ref_px` | 15607 |
| `boundary.all.cand_px` | 10946 |
| `boundary.shapes.recall` | 0.2602 |
| `boundary.shapes.precision` | 0.53531 |
| `boundary.shapes.f1` | 0.35019 |
| `boundary.shapes.ref_px` | 15607 |
| `boundary.shapes.cand_px` | 8128 |
| `boundary.strokes.recall` | 0.21029 |
| `boundary.strokes.precision` | 0.97724 |
| `boundary.strokes.f1` | 0.3461 |
| `boundary.strokes.ref_px` | 15607 |
| `boundary.strokes.cand_px` | 3120 |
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
| `consistency.final.mean` | 0.00463 |
| `consistency.final.frac_gt_005` | 0.02556 |
| `consistency.shapes.mean` | 0.00276 |
| `consistency.shapes.frac_gt_005` | 0.01145 |

### mj10_neon_car（霓虹跑車，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09274 |
| `color.full.p90` | 0.18035 |
| `color.full.bad_frac` | 0.32035 |
| `color.full.largest_blob` | 0.04292 |
| `color.shapes.mean` | 0.09138 |
| `color.shapes.p90` | 0.17612 |
| `color.shapes.bad_frac` | 0.31762 |
| `color.shapes.largest_blob` | 0.04301 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 35 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 669 |
| `complexity.stroke_paths` | 100 |
| `complexity.stroke_anchors` | 292 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 47884 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.48651 |
| `boundary.all.precision` | 0.80197 |
| `boundary.all.f1` | 0.60562 |
| `boundary.all.ref_px` | 21015 |
| `boundary.all.cand_px` | 15063 |
| `boundary.shapes.recall` | 0.3398 |
| `boundary.shapes.precision` | 0.72727 |
| `boundary.shapes.f1` | 0.46319 |
| `boundary.shapes.ref_px` | 21015 |
| `boundary.shapes.cand_px` | 10538 |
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
| `consistency.final.mean` | 0.00581 |
| `consistency.final.frac_gt_005` | 0.03897 |
| `consistency.shapes.mean` | 0.00209 |
| `consistency.shapes.frac_gt_005` | 0.01311 |

### mj11_seaside_garden（海邊花園，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09574 |
| `color.full.p90` | 0.21356 |
| `color.full.bad_frac` | 0.36232 |
| `color.full.largest_blob` | 0.13893 |
| `color.shapes.mean` | 0.09466 |
| `color.shapes.p90` | 0.20993 |
| `color.shapes.bad_frac` | 0.35947 |
| `color.shapes.largest_blob` | 0.12634 |
| `complexity.shape_count` | 53 |
| `complexity.shape_count_bg` | 0 |
| `complexity.shape_count_fg` | 53 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 729 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 66958 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.47971 |
| `boundary.all.precision` | 0.6915 |
| `boundary.all.f1` | 0.56646 |
| `boundary.all.ref_px` | 20310 |
| `boundary.all.cand_px` | 15410 |
| `boundary.shapes.recall` | 0.25928 |
| `boundary.shapes.precision` | 0.54498 |
| `boundary.shapes.f1` | 0.35139 |
| `boundary.shapes.ref_px` | 20310 |
| `boundary.shapes.cand_px` | 9949 |
| `boundary.strokes.recall` | 0.32866 |
| `boundary.strokes.precision` | 0.95704 |
| `boundary.strokes.f1` | 0.48929 |
| `boundary.strokes.ref_px` | 20310 |
| `boundary.strokes.cand_px` | 5912 |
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
| `consistency.final.mean` | 0.00656 |
| `consistency.final.frac_gt_005` | 0.04243 |
| `consistency.shapes.mean` | 0.00244 |
| `consistency.shapes.frac_gt_005` | 0.01484 |
