# 保真度指標 2026-12-03

渲染器：resvg_py 0.5.0 (resvg 0.48.1)；模式：set:all。指標說明見 `docs/metrics/README.md`。

## 摘要

| 樣張 | 集 | ΔE均值 | ΔE p90 | >0.10 | 最大壞塊 | 邊界召回 | 邊界精確 | 色塊召回 | 路徑 | 閉合率 | 懸空端點 | 墨線召回 | 色塊 | 錨點 | SVG KB | 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 骑士 | tune | 0.075 | 0.157 | 0.220 | 0.021 | 0.279 | 0.829 | 0.226 | 435 | 0.023 | 483 | 0.735 | 38 | 381 | 28.6 | 0.005 |
| 蓝砖 | tune | 0.087 | 0.189 | 0.279 | 0.026 | 0.571 | 0.871 | 0.354 | 291 | 0.021 | 340 | 0.720 | 42 | 580 | 60.3 | 0.010 |
| 海滩 | tune | 0.066 | 0.154 | 0.196 | 0.047 | 0.602 | 0.721 | 0.367 | 255 | 0.031 | 247 | 0.714 | 33 | 604 | 55.9 | 0.008 |
| 潮玩 | tune | 0.071 | 0.158 | 0.173 | 0.024 | 0.781 | 0.840 | 0.539 | 242 | 0.012 | 282 | 0.700 | 47 | 740 | 66.5 | 0.009 |
| 毛氈狼 | holdout | 0.072 | 0.187 | 0.239 | 0.031 | 0.607 | 0.812 | 0.404 | 276 | 0.018 | 326 | 0.681 | 42 | 585 | 47.4 | 0.006 |
| 藍墨漫畫 | tune | 0.055 | 0.205 | 0.157 | 0.004 | 0.608 | 0.684 | 0.487 | 350 | 0.063 | 469 | 0.693 | 38 | 748 | 61.1 | 0.012 |
| 暗場鋼琴 | tune | 0.045 | 0.120 | 0.139 | 0.030 | 0.440 | 0.692 | 0.379 | 231 | 0.026 | 284 | 0.727 | 48 | 578 | 30.4 | 0.003 |
| 絲綢舞者 | holdout | 0.076 | 0.155 | 0.278 | 0.040 | 0.276 | 0.626 | 0.246 | 337 | 0.018 | 496 | 0.708 | 35 | 602 | 31.3 | 0.003 |
| 沙發女孩 | tune | 0.094 | 0.216 | 0.344 | 0.069 | 0.600 | 0.789 | 0.389 | 342 | 0.023 | 334 | 0.726 | 39 | 692 | 60.4 | 0.008 |
| 豹頭骨 | tune | 0.077 | 0.200 | 0.319 | 0.029 | 0.825 | 0.861 | 0.594 | 214 | 0.061 | 260 | 0.757 | 38 | 705 | 64.1 | 0.012 |
| 白虎武士 | holdout | 0.081 | 0.184 | 0.269 | 0.019 | 0.393 | 0.807 | 0.237 | 575 | 0.016 | 637 | 0.761 | 42 | 549 | 52.7 | 0.007 |
| 香氛靜物 | tune | 0.098 | 0.264 | 0.267 | 0.059 | 0.670 | 0.830 | 0.426 | 369 | 0.030 | 347 | 0.718 | 38 | 724 | 69.3 | 0.010 |
| 泡泡糖 | holdout | 0.055 | 0.119 | 0.131 | 0.028 | 0.385 | 0.698 | 0.257 | 211 | 0.028 | 249 | 0.827 | 29 | 512 | 32.9 | 0.004 |
| 霓虹跑車 | tune | 0.092 | 0.177 | 0.318 | 0.043 | 0.491 | 0.810 | 0.344 | 340 | 0.041 | 373 | 0.715 | 42 | 669 | 46.9 | 0.006 |
| 海邊花園 | holdout | 0.091 | 0.202 | 0.334 | 0.059 | 0.485 | 0.714 | 0.264 | 411 | 0.029 | 412 | 0.689 | 53 | 729 | 65.7 | 0.006 |
| 均值·調參集（10） |  | 0.076 | 0.184 | 0.241 | 0.035 | 0.587 | 0.793 | 0.410 | 307 | 0.033 | 342 | 0.720 | 40 | 642 | 54.4 | 0.008 |
| 均值·留出集（5） |  | 0.075 | 0.170 | 0.250 | 0.035 | 0.429 | 0.731 | 0.282 | 362 | 0.022 | 424 | 0.733 | 40 | 595 | 46.0 | 0.005 |
| 均值·全部（15） |  | 0.076 | 0.179 | 0.244 | 0.035 | 0.534 | 0.772 | 0.367 | 325 | 0.029 | 369 | 0.725 | 40 | 627 | 51.6 | 0.007 |

## 全部數值

### knight（骑士，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07496 |
| `color.full.p90` | 0.1571 |
| `color.full.bad_frac` | 0.21982 |
| `color.full.largest_blob` | 0.02056 |
| `color.shapes.mean` | 0.0742 |
| `color.shapes.p90` | 0.15465 |
| `color.shapes.bad_frac` | 0.21768 |
| `color.shapes.largest_blob` | 0.02073 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 23 |
| `complexity.shape_count_fg` | 15 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 381 |
| `complexity.stroke_paths` | 59 |
| `complexity.stroke_anchors` | 196 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 29301 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.27856 |
| `boundary.all.precision` | 0.8289 |
| `boundary.all.f1` | 0.41699 |
| `boundary.all.ref_px` | 28450 |
| `boundary.all.cand_px` | 10947 |
| `boundary.shapes.recall` | 0.2258 |
| `boundary.shapes.precision` | 0.78898 |
| `boundary.shapes.f1` | 0.35111 |
| `boundary.shapes.ref_px` | 28450 |
| `boundary.shapes.cand_px` | 8279 |
| `boundary.strokes.recall` | 0.11719 |
| `boundary.strokes.precision` | 0.95476 |
| `boundary.strokes.f1` | 0.20875 |
| `boundary.strokes.ref_px` | 28450 |
| `boundary.strokes.cand_px` | 3028 |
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
| `consistency.final.mean` | 0.00458 |
| `consistency.final.frac_gt_005` | 0.02143 |
| `consistency.shapes.mean` | 0.00263 |
| `consistency.shapes.frac_gt_005` | 0.01099 |

### tile（蓝砖，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.08698 |
| `color.full.p90` | 0.18878 |
| `color.full.bad_frac` | 0.27904 |
| `color.full.largest_blob` | 0.02588 |
| `color.shapes.mean` | 0.08585 |
| `color.shapes.p90` | 0.18488 |
| `color.shapes.bad_frac` | 0.27319 |
| `color.shapes.largest_blob` | 0.03906 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 4 |
| `complexity.shape_count_fg` | 38 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 580 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 61719 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.57142 |
| `boundary.all.precision` | 0.87058 |
| `boundary.all.f1` | 0.68997 |
| `boundary.all.ref_px` | 19259 |
| `boundary.all.cand_px` | 16481 |
| `boundary.shapes.recall` | 0.35386 |
| `boundary.shapes.precision` | 0.79463 |
| `boundary.shapes.f1` | 0.48967 |
| `boundary.shapes.ref_px` | 19259 |
| `boundary.shapes.cand_px` | 9349 |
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
| `consistency.final.mean` | 0.00951 |
| `consistency.final.frac_gt_005` | 0.05164 |
| `consistency.shapes.mean` | 0.00232 |
| `consistency.shapes.frac_gt_005` | 0.012 |

### beach（海滩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.0661 |
| `color.full.p90` | 0.15437 |
| `color.full.bad_frac` | 0.19647 |
| `color.full.largest_blob` | 0.04697 |
| `color.shapes.mean` | 0.06407 |
| `color.shapes.p90` | 0.14955 |
| `color.shapes.bad_frac` | 0.18828 |
| `color.shapes.largest_blob` | 0.0468 |
| `complexity.shape_count` | 33 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 26 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 604 |
| `complexity.stroke_paths` | 146 |
| `complexity.stroke_anchors` | 447 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 57218 |
| `boundary.tau` | 2.937 |
| `boundary.all.recall` | 0.60229 |
| `boundary.all.precision` | 0.72056 |
| `boundary.all.f1` | 0.65614 |
| `boundary.all.ref_px` | 17133 |
| `boundary.all.cand_px` | 17900 |
| `boundary.shapes.recall` | 0.36654 |
| `boundary.shapes.precision` | 0.59016 |
| `boundary.shapes.f1` | 0.45222 |
| `boundary.shapes.ref_px` | 17133 |
| `boundary.shapes.cand_px` | 11275 |
| `boundary.strokes.recall` | 0.43804 |
| `boundary.strokes.precision` | 0.94246 |
| `boundary.strokes.f1` | 0.5981 |
| `boundary.strokes.ref_px` | 17133 |
| `boundary.strokes.cand_px` | 7369 |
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
| `consistency.final.frac_gt_005` | 0.04325 |
| `consistency.shapes.mean` | 0.00224 |
| `consistency.shapes.frac_gt_005` | 0.01128 |

### toy（潮玩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07077 |
| `color.full.p90` | 0.15819 |
| `color.full.bad_frac` | 0.17288 |
| `color.full.largest_blob` | 0.02366 |
| `color.shapes.mean` | 0.06855 |
| `color.shapes.p90` | 0.14518 |
| `color.shapes.bad_frac` | 0.16373 |
| `color.shapes.largest_blob` | 0.02494 |
| `complexity.shape_count` | 47 |
| `complexity.shape_count_bg` | 10 |
| `complexity.shape_count_fg` | 37 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 740 |
| `complexity.stroke_paths` | 173 |
| `complexity.stroke_anchors` | 520 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 68137 |
| `boundary.tau` | 2.943 |
| `boundary.all.recall` | 0.78087 |
| `boundary.all.precision` | 0.84032 |
| `boundary.all.f1` | 0.8095 |
| `boundary.all.ref_px` | 19098 |
| `boundary.all.cand_px` | 21825 |
| `boundary.shapes.recall` | 0.53875 |
| `boundary.shapes.precision` | 0.787 |
| `boundary.shapes.f1` | 0.63963 |
| `boundary.shapes.ref_px` | 19098 |
| `boundary.shapes.cand_px` | 14150 |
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
| `consistency.final.mean` | 0.00901 |
| `consistency.final.frac_gt_005` | 0.04851 |
| `consistency.shapes.mean` | 0.00272 |
| `consistency.shapes.frac_gt_005` | 0.01475 |

### mj01_felt_wolf（毛氈狼，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07162 |
| `color.full.p90` | 0.18711 |
| `color.full.bad_frac` | 0.23949 |
| `color.full.largest_blob` | 0.03131 |
| `color.shapes.mean` | 0.07133 |
| `color.shapes.p90` | 0.18561 |
| `color.shapes.bad_frac` | 0.23647 |
| `color.shapes.largest_blob` | 0.03558 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 15 |
| `complexity.shape_count_fg` | 27 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 585 |
| `complexity.stroke_paths` | 122 |
| `complexity.stroke_anchors` | 337 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 48557 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.60656 |
| `boundary.all.precision` | 0.81238 |
| `boundary.all.f1` | 0.69454 |
| `boundary.all.ref_px` | 16676 |
| `boundary.all.cand_px` | 14167 |
| `boundary.shapes.recall` | 0.40351 |
| `boundary.shapes.precision` | 0.75476 |
| `boundary.shapes.f1` | 0.52588 |
| `boundary.shapes.ref_px` | 16676 |
| `boundary.shapes.cand_px` | 10141 |
| `boundary.strokes.recall` | 0.29222 |
| `boundary.strokes.precision` | 0.95756 |
| `boundary.strokes.f1` | 0.44778 |
| `boundary.strokes.ref_px` | 16676 |
| `boundary.strokes.cand_px` | 4336 |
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
| `consistency.final.mean` | 0.00571 |
| `consistency.final.frac_gt_005` | 0.03313 |
| `consistency.shapes.mean` | 0.00196 |
| `consistency.shapes.frac_gt_005` | 0.01157 |

### mj02_ink_cartoon（藍墨漫畫，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05542 |
| `color.full.p90` | 0.20484 |
| `color.full.bad_frac` | 0.15697 |
| `color.full.largest_blob` | 0.00381 |
| `color.shapes.mean` | 0.0536 |
| `color.shapes.p90` | 0.19353 |
| `color.shapes.bad_frac` | 0.15274 |
| `color.shapes.largest_blob` | 0.00382 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 2 |
| `complexity.shape_count_fg` | 36 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 748 |
| `complexity.stroke_paths` | 150 |
| `complexity.stroke_anchors` | 416 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 62587 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.6081 |
| `boundary.all.precision` | 0.68433 |
| `boundary.all.f1` | 0.64397 |
| `boundary.all.ref_px` | 20926 |
| `boundary.all.cand_px` | 22451 |
| `boundary.shapes.recall` | 0.48657 |
| `boundary.shapes.precision` | 0.60505 |
| `boundary.shapes.f1` | 0.53938 |
| `boundary.shapes.ref_px` | 20926 |
| `boundary.shapes.cand_px` | 17640 |
| `boundary.strokes.recall` | 0.29853 |
| `boundary.strokes.precision` | 0.97365 |
| `boundary.strokes.f1` | 0.45695 |
| `boundary.strokes.ref_px` | 20926 |
| `boundary.strokes.cand_px` | 5616 |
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
| `consistency.final.mean` | 0.01191 |
| `consistency.final.frac_gt_005` | 0.04059 |
| `consistency.shapes.mean` | 0.00712 |
| `consistency.shapes.frac_gt_005` | 0.02074 |

### mj03_piano_portrait（暗場鋼琴，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.04467 |
| `color.full.p90` | 0.11966 |
| `color.full.bad_frac` | 0.1389 |
| `color.full.largest_blob` | 0.02989 |
| `color.shapes.mean` | 0.04442 |
| `color.shapes.p90` | 0.11873 |
| `color.shapes.bad_frac` | 0.13775 |
| `color.shapes.largest_blob` | 0.02968 |
| `complexity.shape_count` | 48 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 41 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 578 |
| `complexity.stroke_paths` | 37 |
| `complexity.stroke_anchors` | 108 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 31155 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.44001 |
| `boundary.all.precision` | 0.69211 |
| `boundary.all.f1` | 0.53799 |
| `boundary.all.ref_px` | 14311 |
| `boundary.all.cand_px` | 10075 |
| `boundary.shapes.recall` | 0.37901 |
| `boundary.shapes.precision` | 0.65322 |
| `boundary.shapes.f1` | 0.47969 |
| `boundary.shapes.ref_px` | 14311 |
| `boundary.shapes.cand_px` | 8876 |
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
| `consistency.final.mean` | 0.00286 |
| `consistency.final.frac_gt_005` | 0.01683 |
| `consistency.shapes.mean` | 0.00194 |
| `consistency.shapes.frac_gt_005` | 0.01089 |

### mj04_silk_dancer（絲綢舞者，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07604 |
| `color.full.p90` | 0.15487 |
| `color.full.bad_frac` | 0.27781 |
| `color.full.largest_blob` | 0.04009 |
| `color.shapes.mean` | 0.07536 |
| `color.shapes.p90` | 0.15345 |
| `color.shapes.bad_frac` | 0.27465 |
| `color.shapes.largest_blob` | 0.04 |
| `complexity.shape_count` | 35 |
| `complexity.shape_count_bg` | 6 |
| `complexity.shape_count_fg` | 29 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 602 |
| `complexity.stroke_paths` | 36 |
| `complexity.stroke_anchors` | 93 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 32079 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.27558 |
| `boundary.all.precision` | 0.6256 |
| `boundary.all.f1` | 0.38262 |
| `boundary.all.ref_px` | 20484 |
| `boundary.all.cand_px` | 10681 |
| `boundary.shapes.recall` | 0.24605 |
| `boundary.shapes.precision` | 0.5849 |
| `boundary.shapes.f1` | 0.34638 |
| `boundary.shapes.ref_px` | 20484 |
| `boundary.shapes.cand_px` | 9547 |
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
| `consistency.final.mean` | 0.00292 |
| `consistency.final.frac_gt_005` | 0.01675 |
| `consistency.shapes.mean` | 0.00176 |
| `consistency.shapes.frac_gt_005` | 0.01002 |

### mj05_sofa_girls（沙發女孩，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09366 |
| `color.full.p90` | 0.21628 |
| `color.full.bad_frac` | 0.34428 |
| `color.full.largest_blob` | 0.06861 |
| `color.shapes.mean` | 0.09228 |
| `color.shapes.p90` | 0.21303 |
| `color.shapes.bad_frac` | 0.33995 |
| `color.shapes.largest_blob` | 0.09777 |
| `complexity.shape_count` | 39 |
| `complexity.shape_count_bg` | 11 |
| `complexity.shape_count_fg` | 28 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 692 |
| `complexity.stroke_paths` | 144 |
| `complexity.stroke_anchors` | 482 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 61854 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.60001 |
| `boundary.all.precision` | 0.78913 |
| `boundary.all.f1` | 0.6817 |
| `boundary.all.ref_px` | 23743 |
| `boundary.all.cand_px` | 22327 |
| `boundary.shapes.recall` | 0.38946 |
| `boundary.shapes.precision` | 0.69315 |
| `boundary.shapes.f1` | 0.49871 |
| `boundary.shapes.ref_px` | 23743 |
| `boundary.shapes.cand_px` | 14261 |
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
| `consistency.final.mean` | 0.00834 |
| `consistency.final.frac_gt_005` | 0.04781 |
| `consistency.shapes.mean` | 0.003 |
| `consistency.shapes.frac_gt_005` | 0.01459 |

### mj06_jaguar_skull（豹頭骨，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.07696 |
| `color.full.p90` | 0.19981 |
| `color.full.bad_frac` | 0.3188 |
| `color.full.largest_blob` | 0.02884 |
| `color.shapes.mean` | 0.07481 |
| `color.shapes.p90` | 0.19457 |
| `color.shapes.bad_frac` | 0.31082 |
| `color.shapes.largest_blob` | 0.02773 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 3 |
| `complexity.shape_count_fg` | 35 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 705 |
| `complexity.stroke_paths` | 166 |
| `complexity.stroke_anchors` | 492 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 65606 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.82485 |
| `boundary.all.precision` | 0.86055 |
| `boundary.all.f1` | 0.84232 |
| `boundary.all.ref_px` | 14793 |
| `boundary.all.cand_px` | 19434 |
| `boundary.shapes.recall` | 0.59366 |
| `boundary.shapes.precision` | 0.80052 |
| `boundary.shapes.f1` | 0.68174 |
| `boundary.shapes.ref_px` | 14793 |
| `boundary.shapes.cand_px` | 11971 |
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
| `consistency.final.mean` | 0.01154 |
| `consistency.final.frac_gt_005` | 0.06077 |
| `consistency.shapes.mean` | 0.00417 |
| `consistency.shapes.frac_gt_005` | 0.01932 |

### mj07_tiger_samurai（白虎武士，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.08117 |
| `color.full.p90` | 0.18439 |
| `color.full.bad_frac` | 0.2688 |
| `color.full.largest_blob` | 0.01875 |
| `color.shapes.mean` | 0.07982 |
| `color.shapes.p90` | 0.1795 |
| `color.shapes.bad_frac` | 0.26376 |
| `color.shapes.largest_blob` | 0.01906 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 21 |
| `complexity.shape_count_fg` | 21 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 549 |
| `complexity.stroke_paths` | 143 |
| `complexity.stroke_anchors` | 463 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 53950 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.39328 |
| `boundary.all.precision` | 0.80709 |
| `boundary.all.f1` | 0.52886 |
| `boundary.all.ref_px` | 34187 |
| `boundary.all.cand_px` | 18335 |
| `boundary.shapes.recall` | 0.23667 |
| `boundary.shapes.precision` | 0.71735 |
| `boundary.shapes.f1` | 0.35591 |
| `boundary.shapes.ref_px` | 34187 |
| `boundary.shapes.cand_px` | 11838 |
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
| `consistency.final.mean` | 0.00721 |
| `consistency.final.frac_gt_005` | 0.04156 |
| `consistency.shapes.mean` | 0.00296 |
| `consistency.shapes.frac_gt_005` | 0.01341 |

### mj08_jar_still_life（香氛靜物，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09786 |
| `color.full.p90` | 0.26426 |
| `color.full.bad_frac` | 0.26732 |
| `color.full.largest_blob` | 0.05896 |
| `color.shapes.mean` | 0.09755 |
| `color.shapes.p90` | 0.26244 |
| `color.shapes.bad_frac` | 0.26489 |
| `color.shapes.largest_blob` | 0.06021 |
| `complexity.shape_count` | 38 |
| `complexity.shape_count_bg` | 21 |
| `complexity.shape_count_fg` | 17 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 724 |
| `complexity.stroke_paths` | 193 |
| `complexity.stroke_anchors` | 570 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 71003 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.67021 |
| `boundary.all.precision` | 0.82973 |
| `boundary.all.f1` | 0.74149 |
| `boundary.all.ref_px` | 23530 |
| `boundary.all.cand_px` | 21037 |
| `boundary.shapes.recall` | 0.42592 |
| `boundary.shapes.precision` | 0.75367 |
| `boundary.shapes.f1` | 0.54426 |
| `boundary.shapes.ref_px` | 23530 |
| `boundary.shapes.cand_px` | 13226 |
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
| `consistency.final.mean` | 0.01024 |
| `consistency.final.frac_gt_005` | 0.04912 |
| `consistency.shapes.mean` | 0.00376 |
| `consistency.shapes.frac_gt_005` | 0.01594 |

### mj09_bubblegum（泡泡糖，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.05451 |
| `color.full.p90` | 0.11941 |
| `color.full.bad_frac` | 0.1313 |
| `color.full.largest_blob` | 0.02799 |
| `color.shapes.mean` | 0.05379 |
| `color.shapes.p90` | 0.11709 |
| `color.shapes.bad_frac` | 0.12772 |
| `color.shapes.largest_blob` | 0.02816 |
| `complexity.shape_count` | 29 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 22 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 512 |
| `complexity.stroke_paths` | 57 |
| `complexity.stroke_anchors` | 169 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 33729 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.38489 |
| `boundary.all.precision` | 0.69764 |
| `boundary.all.f1` | 0.49609 |
| `boundary.all.ref_px` | 15607 |
| `boundary.all.cand_px` | 10031 |
| `boundary.shapes.recall` | 0.25726 |
| `boundary.shapes.precision` | 0.58873 |
| `boundary.shapes.f1` | 0.35805 |
| `boundary.shapes.ref_px` | 15607 |
| `boundary.shapes.cand_px` | 7224 |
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
| `consistency.final.mean` | 0.00449 |
| `consistency.final.frac_gt_005` | 0.02468 |
| `consistency.shapes.mean` | 0.00263 |
| `consistency.shapes.frac_gt_005` | 0.01057 |

### mj10_neon_car（霓虹跑車，tune）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09169 |
| `color.full.p90` | 0.17723 |
| `color.full.bad_frac` | 0.31816 |
| `color.full.largest_blob` | 0.04289 |
| `color.shapes.mean` | 0.09029 |
| `color.shapes.p90` | 0.17323 |
| `color.shapes.bad_frac` | 0.31536 |
| `color.shapes.largest_blob` | 0.04294 |
| `complexity.shape_count` | 42 |
| `complexity.shape_count_bg` | 7 |
| `complexity.shape_count_fg` | 35 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 669 |
| `complexity.stroke_paths` | 100 |
| `complexity.stroke_anchors` | 292 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 48023 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.49113 |
| `boundary.all.precision` | 0.81036 |
| `boundary.all.f1` | 0.61159 |
| `boundary.all.ref_px` | 21015 |
| `boundary.all.cand_px` | 15013 |
| `boundary.shapes.recall` | 0.34375 |
| `boundary.shapes.precision` | 0.73877 |
| `boundary.shapes.f1` | 0.46919 |
| `boundary.shapes.ref_px` | 21015 |
| `boundary.shapes.cand_px` | 10481 |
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
| `consistency.final.mean` | 0.0058 |
| `consistency.final.frac_gt_005` | 0.03898 |
| `consistency.shapes.mean` | 0.00205 |
| `consistency.shapes.frac_gt_005` | 0.01295 |

### mj11_seaside_garden（海邊花園，holdout）

| 指標 | 值 |
|---|---|
| `color.full.mean` | 0.09105 |
| `color.full.p90` | 0.20189 |
| `color.full.bad_frac` | 0.33419 |
| `color.full.largest_blob` | 0.05897 |
| `color.shapes.mean` | 0.08991 |
| `color.shapes.p90` | 0.19809 |
| `color.shapes.bad_frac` | 0.33102 |
| `color.shapes.largest_blob` | 0.0486 |
| `complexity.shape_count` | 53 |
| `complexity.shape_count_bg` | 0 |
| `complexity.shape_count_fg` | 53 |
| `complexity.shape_count_other` | 0 |
| `complexity.shape_anchors` | 729 |
| `complexity.stroke_paths` | 171 |
| `complexity.stroke_anchors` | 483 |
| `complexity.ground_rects` | 1 |
| `complexity.svg_bytes` | 67309 |
| `boundary.tau` | 3.072 |
| `boundary.all.recall` | 0.48469 |
| `boundary.all.precision` | 0.71392 |
| `boundary.all.f1` | 0.57738 |
| `boundary.all.ref_px` | 20310 |
| `boundary.all.cand_px` | 15041 |
| `boundary.shapes.recall` | 0.2642 |
| `boundary.shapes.precision` | 0.57372 |
| `boundary.shapes.f1` | 0.3618 |
| `boundary.shapes.ref_px` | 20310 |
| `boundary.shapes.cand_px` | 9583 |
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
| `consistency.final.mean` | 0.00645 |
| `consistency.final.frac_gt_005` | 0.04221 |
| `consistency.shapes.mean` | 0.00241 |
| `consistency.shapes.frac_gt_005` | 0.01494 |
