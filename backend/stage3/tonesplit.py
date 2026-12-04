"""色调分离分区（T-1）：先按等值线切出完整的形状，再用已有的手段收干净。

固有色分区（material.py）从几百个小块往上合并，并且刻意忽略明暗；靠柔和明暗立形的画面因此丢掉形体。
这里走另一条路（用户在 Photoshop 里的试验，见 docs/ROADMAP.md 第 2g 节）：在提过对比、保边平滑的分析图上
把明度分成少数几个区、色相分成少数几类，取连通块——边界都是平滑图的等值线，天然光滑、闭合，
一样东西只要与旁边有明暗或色相的台阶就被切出来，不依赖合并时的取舍。之后再收拾：

- 一：分析图。明度按本图的 1%–99% 分位拉伸到 [0, 1]（每张图都提对比，与用户的「亮度 / 对比度」一步对应），
  再做一部分「按边缘加权的均衡」（stage3/tone.py 的 density）：有轮廓的明度段拉开，大片平坦、缓渐变的明度段
  （天空、虚化背景）压紧。等值线本身不随单调曲线改变，量化的阈值也从数据里选，所以这一步只决定「台阶」的尺度：
  去色带、碎块对比用的门槛都在归一化后的明度上量，暗图、灰图和亮图用同一套门槛。
  然后是「空间上宽、数值上严」的保边平滑（表面模糊）：半径约为长边的 1.5%，只平均与中心相差很小的像素，
  平坦和缓渐变的地方抹平，台阶保住。
- 二：量化，两个尺度（用户的做法：先 2 档得大色块，再约 12 档得全部细节，相近的相邻块并成一色）。
  明度的切点取在「沿等值线的梯度积分」（共面积公式：梯度平方在明度直方图上的和）的峰上：切点落在画面里有台阶的
  明度上，而不是缓渐变的中间；细尺度最多 ts_zones 区，切点之间至少隔 ts_zone_gap；得分最高、彼此隔开 ts_coarse_gap 的
  ts_coarse 个切点是粗尺度的切点（替代用户手调亮度 / 对比度后在中灰处一刀切）。
  色度：近中性与彩色的分界在 [ts_neutral_lo, ts_neutral_hi] 里同样按等值线对比选；彩色像素再按色度等值线分至多
  ts_chromas 档（灰褐的毛和饱和的红底），并按色相直方图（按色度加权，环形平滑）的谷切成至多 ts_hues 个色系。
  细类别 = 明度区 × (近中性 | 色系) × 色度档，众数滤波（Photoshop 的「中间值」）后取连通块（阶段二线稿把同类的块切开），
  就是原始格子；粗分区 = 粗明度区 × 色系，是合并时的硬结构。
- 三：收拾（在格子的邻接图上合并）：
  · 去色带：相邻两格的共享边界两侧贴边（各约 3 像素）的颜色差不到 ts_band（或原图上不到 ts_band_orig），并且只差一档、
    色系相同（或同一粗分区里差不到 ts_soft），说明边界上没有真实的边，只是一片渐变被等值线切开，并回去（纹理区门槛放宽）；
    边界大半落在线稿上的不并。整片长渐变（天空）并成一块后，在第四步按明暗一刀切成至多两块。
  · 按颜色：同一粗分区里相邻、原图平均色相差不到 ts_merge 的并成一块（跨粗分区不并）。
  · 碎块：面积不到门槛的格子并给颜色最近的邻居；门槛在主体上、与周围对比强时放宽（眼、眉、嘴、手指留下），
    在纹理区（原图与去纹理图差得多）收紧（织物、毛、岩石不碎）。
  · 总数（P-3，块数预算跟着画面走）：按「(色差² + 台阶²) × √质量」最小的一对继续合并，主体上的块（× 1 + ts_cap_sal·主体度）、
    线稿压着的边界、跨粗分区的合并贵，同一表面上只差明暗的两块（皮肤、天空的色调）便宜；色差在分析图上量（明度按本图拉伸），
    暗图和亮图用同一把尺子。多于 ts_max_regions（硬上限）时照并；之后最便宜的一对代价达到 ts_budget 就停（至少留
    ts_min_regions 块）。所以主体复杂、对比清楚的图留得多，背景、平淡的图留得少；ts_budget=0 是旧做法（正好并到上限）。
  · 合并之前先把格子的边界贴回真实的边（snap，ts_snap 轮）：大半径的表面模糊让弱边上的等值线偏开几个像素。
- 四：之后与固有色分区完全相同（复用 material.py）：线性光照比的阴影检验和投射阴影推理把受光 / 背光并成同一材质，
  每个材质最多 shade_levels 块阴影（kind "shade"，不描线；区域多时至少给最大的 ts_shade_reserve 个材质留名额）；
  线稿闭合分区（lc_ball）、细节层（dt_levels，ts_total > 0 时只用区域数之外剩下的名额）照常；
  只有一块细区域的材质（并成一块的长渐变）按原始格子的明度二分，类间方差比不低于 ts_shade_bimodal 即可。
  区域颜色取原图（未去纹理、未做影调校正，轻度平滑后的中位数），从不用量化的类别色。返回与 material.build 相同的结构。

reference_chain 复现用户的 Photoshop 操作（亮度对比度 → 彩块化 → 中间值 → 表面模糊 → 色调分离 2 档），只供对照。
"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import label as cc_label

from stage3 import detail, linecells, texture
from stage3.edge_routing import raster_dams
from stage3.material import (
    MT_DEFAULTS,
    _band_sums,
    _boundary_preview,
    _cross,
    _describe,
    _linear,
    _means,
    _medians,
    _pack,
    _pair_dams,
    _region_stats,
    _shade_parts,
    _shadow_groups,
)
from stage3.rd_partition import RD_DEFAULTS, _relabel
from stage3.recursive_ucm import _paint
from stage3.tone import density as tone_density
from stage3.tone import edge_weights

# ts_eq 按边缘加权均衡的强度（0 只拉伸）；ts_blur 表面模糊的半径（占长边）；ts_blur_tol 表面模糊的数值门槛
# （归一化明度，色度同尺度）；ts_blur_iters 表面模糊的轮数；
# ts_zones 明度最多几区；ts_zone_gap 明度切点的最小间隔；ts_zone_rel 切点得分不低于最高得分的这个比例；
# ts_hues 最多几个色系；ts_hue_min 色系的最小份额（占彩色像素的色度权重）；ts_hue_valley 谷底与较矮峰之比高于它的谷不切；
# ts_chromas 彩色像素最多分几档色度，ts_chroma_gap 色度切点的最小间隔（也是离近中性分界的最小距离）；
# ts_neutral_lo / ts_neutral_hi 近中性分界的搜索范围（OKLab 色度）；ts_majority 类别图众数滤波的半径（像素，长边 896 时）；
# ts_coarse 粗分区（大色块）用得分最高的几个明度切点，ts_coarse_gap 粗切点之间的最小间隔；ts_merge 同一粗分区里原图平均色相差不到它的相邻区域并成一块；
# ts_band 去色带的近边带色差上限（只差一档明度、色系相同）；ts_soft 任何类别都并的近边带色差上限；
# ts_shade_bimodal 单块细区域的材质分阴影时类间方差比的下限（material 的 mt_shade_bimodal 在这里的对应值）；
# ts_band_orig 只差一档、色系相同时，原图上贴边色差不到它也并（0 关闭）；ts_tex_band 纹理区去色带门槛的放宽倍数（纹理强度满时门槛乘 1 + 它）；ts_band_span 去色带时两块的原图平均色差的上限（渐变太长时停下，留两三块）；ts_dam 边界落在线稿上的比例达到它就不并；
# ts_speck 碎块的面积门槛（占画布），ts_speck_floor 门槛的下限；门槛除以 1 + ts_relax·主体度·(1 + 对比度超出部分)，
# 对比度超出部分 = 与周围的色差 / ts_contrast − 1（截在 0–4；只在主体上起作用）；
# ts_texture 纹理区门槛的最大倍数，ts_tex_lo / ts_tex_hi 纹理强度（原图与去纹理图的局部色差）从 0 到满的区间；
# ts_raw_color 1 时区域颜色取原图（未去纹理）的中位数，0 时取去纹理图的中位数（与 material 相同）；
# ts_ink_cut 1 时阶段二线稿把同一类别的连通块切开（线两侧是不同的格子，0 关闭）；
# ts_max_regions 合并后的区域数上限（硬上限，工作台的滑杆）；ts_cap_ink 合并时边界落在线稿上的比例每满一份代价乘 1 + 它；
# ts_cap_sal 合并代价按两块里较高的主体度乘 1 + 它（主体上的块贵、背景上的便宜，块数花在主体上）；
# ts_budget 块数预算（P-3）：不多于 ts_max_regions 块后，按代价从小到大继续合并，直到最便宜的一对代价达到它
#   （代价 =（色差² + 台阶²）× √调和面积 × 权重，除以 √画布面积再乘 1000；0 = 旧做法，正好并到 ts_max_regions 块），
#   至少留 ts_min_regions 块；所以块数跟着画面走：主体复杂、对比清楚的图留得多，平淡的图留得少，ts_max_regions 只是上限；
# ts_cap_ana 1 时代价里的色差用分析图（明度按本图拉伸、做过影调校正），暗图、灰图与亮图用同一把尺子；0 时用原图的颜色；
# ts_tone_cost 同一表面上只差明暗的两块（ts_tone_ab、ts_tone_soft，见 _Graph.tone_step）合并代价乘它，先并掉，
#   之后每个材质照常至多分 shade_levels 块阴影（皮肤、天空不再占三四个色调）；1 关闭；
# ts_shade_reserve 区域多时至少给最大的这么多个材质留阴影块的名额；
# ts_snap 格子边界贴回真实边缘的轮数（0 关闭），ts_snap_beta 贴边时每个不同标签的四邻的代价（色差² 单位，越大边界越平滑）；
# ts_total 区域加细节的总块数（0 关闭）：细节层只用区域数之外剩下的名额。
TS_DEFAULTS = {
    "ts_eq": 0.5,
    "ts_blur": 0.015,
    "ts_blur_tol": 0.05,
    "ts_blur_iters": 2,
    "ts_zones": 10,
    "ts_zone_gap": 0.05,
    "ts_zone_rel": 0.12,
    "ts_hues": 6,
    "ts_hue_min": 0.03,
    "ts_hue_valley": 0.6,
    "ts_chromas": 3,
    "ts_chroma_gap": 0.03,
    "ts_neutral_lo": 0.02,
    "ts_neutral_hi": 0.06,
    "ts_majority": 2,
    "ts_coarse": 2,
    "ts_coarse_gap": 0.15,
    "ts_merge": 0.045,
    "ts_band": 0.04,
    "ts_soft": 0.02,
    "ts_band_span": 2.0,
    "ts_shade_bimodal": 0.6,
    "ts_band_orig": 0.025,
    "ts_tex_band": 1.5,
    "ts_dam": 0.5,
    "ts_speck": 0.0008,
    "ts_speck_floor": 0.00006,
    "ts_relax": 2.0,
    "ts_contrast": 0.08,
    "ts_texture": 6.0,
    "ts_tex_lo": 0.015,
    "ts_tex_hi": 0.05,
    "ts_max_regions": 160,
    "ts_cap_ink": 4.0,
    "ts_raw_color": 1.0,
    "ts_ink_cut": 1.0,
    "ts_shade_reserve": 16,
    "ts_cap_sal": 6.0,
    "ts_tone_cost": 0.3,
    "ts_tone_ab": 0.02,
    "ts_tone_soft": 0.6,
    "ts_budget": 10.0,
    "ts_cap_ana": 1.0,
    "ts_snap": 3,
    "ts_snap_beta": 0.006,
    "ts_total": 140,
    "ts_min_regions": 30,
}
TS_RANGES = {
    "ts_eq": (0.0, 1.0),
    "ts_blur": (0.0, 0.05),
    "ts_blur_tol": (0.005, 0.5),
    "ts_blur_iters": (0, 6),
    "ts_zones": (1, 16),
    "ts_zone_gap": (0.02, 0.5),
    "ts_zone_rel": (0.0, 1.0),
    "ts_hues": (1, 12),
    "ts_hue_min": (0.0, 0.5),
    "ts_hue_valley": (0.0, 1.0),
    "ts_chromas": (1, 6),
    "ts_chroma_gap": (0.005, 0.3),
    "ts_neutral_lo": (0.0, 0.2),
    "ts_neutral_hi": (0.0, 0.3),
    "ts_majority": (0, 8),
    "ts_coarse": (0, 8),
    "ts_coarse_gap": (0.0, 1.0),
    "ts_merge": (0.0, 0.5),
    "ts_band": (0.0, 0.5),
    "ts_soft": (0.0, 0.5),
    "ts_band_span": (0.0, 2.0),
    "ts_shade_bimodal": (0.0, 1.0),
    "ts_band_orig": (0.0, 0.5),
    "ts_tex_band": (0.0, 10.0),
    "ts_dam": (0.0, 1.0),
    "ts_speck": (0.0, 0.05),
    "ts_speck_floor": (0.0, 0.05),
    "ts_relax": (0.0, 20.0),
    "ts_contrast": (0.005, 1.0),
    "ts_texture": (0.0, 20.0),
    "ts_tex_lo": (0.0, 1.0),
    "ts_tex_hi": (0.0, 1.0),
    "ts_max_regions": (2, 2000),
    "ts_cap_ink": (0.0, 100.0),
    "ts_raw_color": (0.0, 1.0),
    "ts_ink_cut": (0.0, 1.0),
    "ts_shade_reserve": (0, 200),
    "ts_cap_sal": (0.0, 50.0),
    "ts_tone_cost": (0.0, 1.0),
    "ts_tone_ab": (0.0, 0.5),
    "ts_tone_soft": (0.0, 5.0),
    "ts_budget": (0.0, 1000.0),
    "ts_cap_ana": (0.0, 1.0),
    "ts_snap": (0, 20),
    "ts_snap_beta": (0.0, 1.0),
    "ts_total": (0, 2000),
    "ts_min_regions": (2, 2000),
}
TS_INTS = {"ts_coarse", "ts_blur_iters", "ts_zones", "ts_hues", "ts_chromas", "ts_majority", "ts_max_regions", "ts_shade_reserve", "ts_min_regions", "ts_snap", "ts_total"}

_TINY = 0.00002  # 量化后不到画布这么多的连通块直接归给最近的大块（只是去噪，不是取舍）


def build(
    lab: np.ndarray,
    saliency: np.ndarray,
    dams: list,
    params: dict,
    energy_norm: np.ndarray | None = None,
    cache_token: tuple | None = None,
    raw_lab: np.ndarray | None = None,
    paint_lab: np.ndarray | None = None,
    paint_raw: np.ndarray | None = None,
) -> dict:
    """与 material.build 相同的签名和返回结构。paint_lab / paint_raw 的含义也相同（影调校正时的原图）。"""
    _ = (energy_norm, cache_token)
    opts = {**RD_DEFAULTS, **MT_DEFAULTS, **TS_DEFAULTS}
    opts.update({key: params[key] for key in opts if key in params})
    lab = np.ascontiguousarray(lab, dtype=np.float32)
    height, width = lab.shape[:2]
    saliency = np.clip(np.asarray(saliency, dtype=np.float32), 0.0, 1.0)
    if saliency.shape[:2] != lab.shape[:2]:
        saliency = cv2.resize(saliency, (width, height), interpolation=cv2.INTER_LINEAR)
    raw = None
    if raw_lab is not None:
        raw = np.asarray(raw_lab, np.float32)
        if raw.shape[:2] != lab.shape[:2]:
            raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
    plab = lab if paint_lab is None else np.ascontiguousarray(paint_lab, dtype=np.float32)
    praw = raw if paint_lab is None else paint_raw
    # 一：分析图
    ana, norm = analysis(lab, opts)
    # 二：量化 → 原始格子
    zone, l_cuts, ranked = light_zones(ana[..., 0], opts)
    # 粗分区（大色块，对应用户的「色调分离 2 档」）：按得分从高到低取至多 ts_coarse 个明度切点（彼此至少隔 ts_coarse_gap）× 色系
    coarse_cuts: list[float] = []
    for cut in ranked:
        if len(coarse_cuts) >= int(opts["ts_coarse"]):
            break
        if all(abs(cut - other) >= float(opts["ts_coarse_gap"]) for other in coarse_cuts):
            coarse_cuts.append(cut)
    coarse_cuts.sort()
    lower = np.array([-1.0] + list(l_cuts), np.float64)
    zone_coarse = np.searchsorted(np.asarray(coarse_cuts, np.float64), lower + 1e-9, side="right").astype(np.int32)
    hue, hue_info = hue_classes(ana, opts)
    n_hue = int(hue_info["families"]) + 1
    sat, c_cuts = chroma_levels(ana, float(hue_info["neutral"]), opts)
    hue_info["chroma_cuts"] = [round(float(c), 4) for c in c_cuts]
    n_sat = len(c_cuts) + 1
    classes = ((zone * n_hue + hue) * n_sat + sat).astype(np.int32)
    classes = _majority(classes, int(round(float(opts["ts_majority"]) * max(height, width) / 896.0)))
    ink = raster_dams((height, width), dams) if dams else np.zeros((height, width), bool)
    cells = _components(classes, _TINY * height * width, ink if float(opts["ts_ink_cut"]) > 0 else None)
    if int(opts["ts_snap"]) > 0:
        cells = snap(cells, lab, int(opts["ts_snap"]), float(opts["ts_snap_beta"]))
    cell_n = int(cells.max()) + 1
    # 每个格子的类别取其中最多的（归进来的线稿像素、碎点可能是别的类别）
    n_class = int(classes.max()) + 1
    votes = np.bincount(cells.ravel().astype(np.int64) * n_class + classes.ravel(), minlength=cell_n * n_class)
    cell_class = votes.reshape(cell_n, n_class).argmax(axis=1).astype(np.int32)
    # 三：收拾
    tex = _texture_field(lab, raw)
    cell_zone = cell_class // (n_hue * n_sat)
    cell_hue = (cell_class // n_sat) % n_hue
    mass = zone_coarse[cell_zone] * n_hue + cell_hue
    graph = _Graph(cells, ana, plab, saliency, tex, cell_zone, cell_hue, cell_class % n_sat, mass, ink, opts, n_hue=n_hue)
    counts = {"cells": cell_n}
    graph.merge_soft()
    counts["after_bands"] = graph.alive
    graph.merge_color()
    counts["after_color"] = graph.alive
    graph.merge_specks()
    counts["after_specks"] = graph.alive
    # 代价按本图的明度跨度归一（色差² ∝ 跨度²）：灰暗、低对比的图与高对比的图用同一个门槛
    span = max(float(norm["l_hi"]) - float(norm["l_lo"]), 0.15) if float(opts["ts_cap_ana"]) <= 0 else 1.0
    graph.merge_cap(int(opts["ts_max_regions"]), float(opts["ts_budget"]) * span * span, int(opts["ts_min_regions"]))
    counts["fine"] = graph.alive
    budget_info = None
    if float(opts["ts_budget"]) > 0:
        budget_info = {"regions": graph.alive, "stop_cost": round(float(graph.stop_cost), 3),
                       "bound": int(opts["ts_max_regions"]), "floor": int(opts["ts_min_regions"])}
    fine = _relabel(graph.roots())
    fine_n = int(fine.max()) + 1
    basins = cells
    links = graph.links()
    fine_px = fine[basins]
    # 四：受光 / 背光并成同一材质（线性光照比、投射阴影，沿用 material），每个材质最多 shade_levels 块阴影
    rgb_lin = _linear(plab)
    cross = _cross(fine_px, rgb_lin, plab)
    stats = _region_stats(plab, fine_px, fine_n)
    group, evidence = _shadow_groups(fine_n, cross, stats, opts, _pair_dams(fine, links))
    # 单块细区域的材质按原始格子二分明暗：去色带把整片渐变（天空、球面）并成了一块，这里再按最好的一刀切成受光 / 背光两块
    # （至多 shade_levels 块阴影），不要求明显双峰（均匀渐变的类间方差比约 0.75）
    # 阴影块的名额：material 的 mt_max_shapes 是材质 + 阴影块的总数；这里的区域数随画面变（见 merge_cap），
    # 区域多时至少给最大的 ts_shade_reserve 个材质留阴影块（否则天空、墙面这类大渐变只剩一个平均色）
    shape_cap = max(int(opts["mt_max_shapes"]), int(group.max()) + 1 + int(opts["ts_shade_reserve"]))
    final_of_basin, kinds, parents, levels_of = _shade_parts(fine, group, basins, lab, links,
                                                             {**opts, "mt_shade_bimodal": float(opts["ts_shade_bimodal"]),
                                                              "mt_max_shapes": shape_cap})
    cells_info = linecells.analyse(lab.shape[:2], dams, opts)
    bands = None
    if cells_info is not None:
        bands = _band_sums(basins, lab)
        b_area = np.bincount(basins.ravel(), minlength=cell_n).astype(np.float64)
        mean0 = _means(lab, basins, cell_n).astype(np.float64)
        b_sal = np.bincount(basins.ravel(), weights=saliency.ravel().astype(np.float64), minlength=cell_n) / np.maximum(b_area, 1.0)
        final_of_basin = linecells.split(final_of_basin, linecells.basin_cells(basins, cells_info["cells"]), cells_info["walled"], links,
                                         b_area, mean0, opts, bands, b_sal)
        kinds, parents, levels_of = list(kinds), list(parents), list(levels_of)
        for new in range(len(kinds), int(final_of_basin.max()) + 1):
            kinds.append("material")
            parents.append(new)
            levels_of.append(0)
    final = final_of_basin[basins]
    region_n = int(final.max()) + 1
    colors = _medians(lab, final, region_n)
    paint = None
    if paint_lab is not None:
        paint = (plab, praw, _medians(plab, final, region_n))
    # 五：细节层（见 stage3/detail.py），颜色同样取原图。ts_total > 0 时细节只用总块数里剩下的名额：
    # 区域已经多的图（主体复杂、块数预算给得多）细节少取，区域少的图细节照常
    carve_opts = opts
    if int(opts["ts_total"]) > 0:
        room = max(int(opts["ts_total"]) - region_n, 0)
        first = min(int(opts["dt_budget"]), room)
        carve_opts = {**opts, "dt_budget": first, "dt_budget2": min(int(opts["dt_budget2"]), room - first)}
        if budget_info is not None:
            budget_info["detail_room"] = room
    final, colors, kinds, parents, levels_of, layers = detail.carve(final, colors, lab, raw, saliency, kinds, parents, levels_of, carve_opts, dams,
                                                                    paint=paint)
    region_n = len(colors)
    if float(opts["ts_raw_color"]) > 0 and praw is not None:
        # 区域颜色取未去纹理的原图（轻度平滑，与保真度尺子的参照图同一取法）的中位数：
        # 去纹理会把小而被包围的区域（脸被卷发围着）和周围抹在一起，中位数随之偏色
        src = np.asarray(praw, np.float32)
        if src.shape[:2] != final.shape:
            src = cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)
        sigma = 0.002 * max(height, width)
        if sigma > 0.3:
            src = cv2.GaussianBlur(src, (0, 0), sigma)
        colors = _medians(src, final, region_n)
    area = np.bincount(final.ravel(), minlength=region_n).astype(np.float64)
    smean = np.bincount(final.ravel(), weights=saliency.ravel().astype(np.float64), minlength=region_n) / np.maximum(area, 1.0)
    fine_final = np.bincount(fine * region_n + final_of_basin, weights=np.ones(len(fine)), minlength=fine_n * region_n)
    fine_final = fine_final.reshape(fine_n, region_n).argmax(axis=1)
    cast_edges = {
        (int(min(fine_final[ev["a"]], fine_final[ev["b"]])), int(max(fine_final[ev["a"]], fine_final[ev["b"]])))
        for ev in evidence
        if ev.get("cast")
    }
    extraction = _describe(plab, rgb_lin, final, region_n, colors, area, smean, kinds, parents, levels_of, opts, cast_edges, layers)
    extraction["fine_regions"] = fine_n
    if cells_info is not None:
        linecells.mark_boundaries(extraction["boundaries"], final, cells_info["walls"], opts)
        extraction["line_cells"] = int(cells_info["cells"].max()) + 1
    if texture.enabled(opts):
        tex_hist = texture.histograms(basins, texture.fields(plab if praw is None else np.asarray(praw, np.float32), opts))
        per_region = np.zeros((region_n, tex_hist.shape[1]), np.float64)
        np.add.at(per_region, final_of_basin, tex_hist)
        for item, row in zip(extraction["regions"], texture.describe(per_region, opts)):
            item["texture"] = [round(float(value), 3) for value in row]
    extraction["shadow_links"] = evidence
    extraction["tonesplit"] = {
        "normalise": norm,
        "light_cuts": [round(float(c), 4) for c in l_cuts],
        "coarse_cuts": [round(float(c), 4) for c in coarse_cuts],
        "hue": hue_info,
        "counts": counts,
        "budget": budget_info,
    }
    class_colors = _class_colors(ana, classes)
    previews = {
        "p0": _paint(cells, _means(plab, cells, cell_n)),
        # 色调分离本身：每一类涂成该类在分析图上的平均色（只是预览，输出颜色从不取它）
        "l0": class_colors,
        "l1": _paint(final, colors),
        "poster": class_colors,
        "level_fine": _paint(fine_px, _means(plab, fine_px, fine_n)),
        "materials": _paint(np.asarray(parents, np.int32)[final], colors),
        "boundaries": _boundary_preview(final, colors, extraction["boundaries"]),
    }
    if cells_info is not None:
        previews["line_cells"] = linecells.preview(cells_info, _paint(final, colors))
    return _pack(final, colors, area, smean, previews, cell_n, extraction)


# ---------------------------------------------------------------------------
# 一：分析图


def analysis(lab: np.ndarray, opts: dict) -> tuple[np.ndarray, dict]:
    """归一化（拉伸 + 按边缘加权的部分均衡）后做表面模糊。返回 (分析图 L′ a b, 归一化信息)。"""
    light = lab[..., 0].astype(np.float32)
    lo, hi = (float(v) for v in np.percentile(light, [1, 99]))
    span = max(hi - lo, 0.15)
    ln = np.clip((light - lo) / span, 0.0, 1.0)
    beta = float(opts["ts_eq"])
    if beta > 0:
        slope = tone_density(ln, edge_weights(ln), 3.0)
        knots = np.concatenate([[0.0], np.cumsum(slope) / len(slope)])
        curve = np.interp(ln, np.linspace(0.0, 1.0, len(knots)), knots)
        ln = ((1.0 - beta) * ln + beta * curve).astype(np.float32)
    # 色度与拉伸后的明度同尺度（拉伸倍数封顶 2，灰暗的图色度也一起提一点）
    gain = min(1.0 / span, 2.0)
    ana = np.dstack([ln, lab[..., 1] * gain, lab[..., 2] * gain]).astype(np.float32)
    ana = surface_blur(ana, float(opts["ts_blur"]) * max(lab.shape[:2]), float(opts["ts_blur_tol"]), int(opts["ts_blur_iters"]))
    return ana, {"l_lo": round(lo, 4), "l_hi": round(hi, 4), "chroma_gain": round(gain, 3), "eq": beta}


def surface_blur(img: np.ndarray, radius: float, tol: float, iters: int) -> np.ndarray:
    """空间上宽、数值上严的保边平滑（对应 Photoshop 的表面模糊）：窗口半径 radius，空间 σ 取半径，
    值域 σ 取 tol，做 iters 轮。只平均与中心相近的像素：平坦、缓渐变处抹平，台阶保住。"""
    out = np.ascontiguousarray(img, np.float32)
    if iters <= 0 or radius < 1.0:
        return out
    r = int(round(radius))
    for _ in range(iters):
        out = cv2.bilateralFilter(out, 2 * r + 1, tol, float(r))
    return out


# ---------------------------------------------------------------------------
# 二：量化


def _gradient(channel: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def _level_scores(values: np.ndarray, grad: np.ndarray, lo: float, hi: float, bins: int, sigma: float = 1.5):
    """共面积公式：明度（或色度）落在一格里的像素的梯度和 S1 ≈ 等值线长度 × 格宽，梯度平方和 S2 ≈ 沿等值线的梯度积分 × 格宽。
    返回 (格中心, S2：等值线上的总对比, S2/S1：等值线上的平均梯度, 每格像素数)。"""
    idx = np.clip(((values.ravel() - lo) / (hi - lo) * bins).astype(np.int64), 0, bins - 1)
    g = grad.ravel().astype(np.float64)
    s1 = np.bincount(idx, weights=g, minlength=bins)
    s2 = np.bincount(idx, weights=g * g, minlength=bins)
    cnt = np.bincount(idx, minlength=bins).astype(np.float64)
    taps = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    kern = np.exp(-0.5 * (taps / sigma) ** 2)
    kern /= kern.sum()
    s1 = np.convolve(s1, kern, mode="same")
    s2 = np.convolve(s2, kern, mode="same")
    centers = lo + (np.arange(bins) + 0.5) * (hi - lo) / bins
    return centers, s2, s2 / np.maximum(s1, 1e-12), cnt


def light_zones(light: np.ndarray, opts: dict) -> tuple[np.ndarray, list, list]:
    """明度切点：等值线总对比（S2）的峰，非极大抑制（间隔 ts_zone_gap），两侧各至少 0.5% 的像素。
    返回 (明度区, 升序的切点, 按得分从高到低的切点)；得分最高的几个是粗分区的切点。"""
    bins = 128
    centers, s2, _mean, cnt = _level_scores(light, _gradient(light), 0.0, 1.0, bins)
    cdf = np.cumsum(cnt) / max(cnt.sum(), 1.0)
    score = s2.copy()
    score[(cdf < 0.005) | (cdf > 0.995)] = 0.0
    top = float(score.max())
    cuts: list[float] = []
    gap = float(opts["ts_zone_gap"])
    while len(cuts) < int(opts["ts_zones"]) - 1 and top > 0:
        i = int(np.argmax(score))
        if score[i] < float(opts["ts_zone_rel"]) * top or score[i] <= 0:
            break
        # 峰要是局部极大（不是被抑制后留下的山坡）
        cuts.append(float(centers[i]))
        score[np.abs(centers - centers[i]) < gap] = 0.0
    ranked = list(cuts)
    cuts.sort()
    zone = np.searchsorted(np.asarray(cuts, np.float32), light, side="right").astype(np.int32)
    return zone, cuts, ranked


def hue_classes(ana: np.ndarray, opts: dict) -> tuple[np.ndarray, dict]:
    """0 为近中性，1..k 为色系。近中性的分界按色度等值线的对比选；色系是色相直方图（按色度加权）的谷之间的段。"""
    a, b = ana[..., 1], ana[..., 2]
    chroma = np.sqrt(a * a + b * b)
    lo_c, hi_c = float(opts["ts_neutral_lo"]), float(opts["ts_neutral_hi"])
    if hi_c > lo_c:
        centers, s2, _mean, _cnt = _level_scores(chroma, _gradient(chroma), 0.0, 0.2, 100)
        inside = (centers >= lo_c) & (centers <= hi_c)
        c_n = float(centers[inside][np.argmax(s2[inside])]) if np.any(inside) and s2[inside].max() > 0 else 0.5 * (lo_c + hi_c)
    else:
        c_n = lo_c
    colored = chroma >= c_n
    bins = 72
    hue = (np.degrees(np.arctan2(b, a)) % 360.0).astype(np.float32)
    hbin = np.clip((hue / 360.0 * bins).astype(np.int64), 0, bins - 1)
    hist = np.bincount(hbin[colored].ravel(), weights=chroma[colored].ravel().astype(np.float64), minlength=bins)
    total = float(hist.sum())
    out = np.zeros(chroma.shape, np.int32)
    info = {"neutral": round(c_n, 4), "families": 0, "cuts": []}
    if total <= 0:
        return out, info
    # 环形平滑
    sigma = 1.5
    taps = np.arange(-6, 7)
    kern = np.exp(-0.5 * (taps / sigma) ** 2)
    kern /= kern.sum()
    sm = np.convolve(np.concatenate([hist[-6:], hist, hist[:6]]), kern, mode="same")[6:-6]
    cuts = _hue_cuts(sm, opts)
    if not cuts:
        out[colored] = 1
        info["families"] = 1
        return out, info
    cuts = sorted(cuts)
    # 段号：从第一个谷开始顺时针编号
    seg = np.zeros(bins, np.int32)
    for i in range(bins):
        seg[i] = int(np.searchsorted(np.asarray(cuts), i, side="right")) % len(cuts)
    out[colored] = seg[hbin[colored]] + 1
    info["families"] = len(cuts)
    info["cuts"] = [round(c * 360.0 / bins, 1) for c in cuts]
    return out, info


def chroma_levels(ana: np.ndarray, neutral: float, opts: dict) -> tuple[np.ndarray, list]:
    """彩色像素的色度分档（灰褐的毛和饱和的红底同一色系、同一明度时靠它分开）：切点取色度等值线总对比的峰，
    都在近中性分界之上至少 ts_chroma_gap，最多 ts_chromas 档。近中性的像素记 0 档。"""
    chroma = np.sqrt(ana[..., 1] ** 2 + ana[..., 2] ** 2)
    n = int(opts["ts_chromas"])
    cuts: list[float] = []
    if n > 1:
        centers, s2, _mean, cnt = _level_scores(chroma, _gradient(chroma), 0.0, 0.4, 160)
        gap = float(opts["ts_chroma_gap"])
        cdf = np.cumsum(cnt) / max(cnt.sum(), 1.0)
        score = np.where((centers > neutral + gap) & (cdf > 0.005) & (cdf < 0.995), s2, 0.0)
        top = float(score.max())
        while len(cuts) < n - 1 and top > 0:
            i = int(np.argmax(score))
            if score[i] < float(opts["ts_zone_rel"]) * top or score[i] <= 0:
                break
            cuts.append(float(centers[i]))
            score[np.abs(centers - centers[i]) < gap] = 0.0
        cuts.sort()
    level = np.searchsorted(np.asarray(cuts, np.float32), chroma, side="right").astype(np.int32)
    level[chroma < neutral] = 0
    return level, cuts


def _hue_cuts(hist: np.ndarray, opts: dict) -> list[int]:
    """环形直方图的谷（格号）。从所有局部极小开始，反复去掉最浅的谷（谷底 / 两侧较矮峰之比最大）
    或份额太小的段，直到每个谷都够深、每段都够大、段数不超过 ts_hues。只剩一段时返回空表。"""
    n = len(hist)
    total = float(hist.sum())
    minima = [i for i in range(n) if hist[i] <= hist[i - 1] and hist[i] < hist[(i + 1) % n]]
    if len(minima) < 2:
        return []
    while len(minima) >= 2:
        k = len(minima)
        segs = []
        for j in range(k):
            s, e = minima[j], minima[(j + 1) % k]
            idx = [(s + t) % n for t in range(((e - s) % n) or n)]
            segs.append((float(hist[idx].sum()), float(hist[idx].max())))
        # 每个谷 j 在段 j-1 和段 j 之间
        worst, worst_score = None, -1.0
        for j in range(k):
            left, right = segs[j - 1], segs[j]
            ratio = float(hist[minima[j]]) / max(min(left[1], right[1]), 1e-12)
            small = min(left[0], right[0]) / total < float(opts["ts_hue_min"])
            score = ratio + (2.0 if small else 0.0)
            if score > worst_score:
                worst, worst_score = j, score
        if worst_score <= float(opts["ts_hue_valley"]) and k <= int(opts["ts_hues"]):
            break
        minima.pop(worst)
    return minima if len(minima) >= 2 else []


def _majority(classes: np.ndarray, radius: int) -> np.ndarray:
    """众数滤波（圆盘近似为方窗）：每个像素取窗口里最多的类别。"""
    if radius <= 0:
        return classes
    ids = np.unique(classes)
    if len(ids) <= 1:
        return classes
    best = np.full(classes.shape, -1.0, np.float32)
    out = classes.copy()
    k = 2 * radius + 1
    for c in ids.tolist():
        votes = cv2.boxFilter((classes == c).astype(np.float32), -1, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT)
        # 自己的类别略占优，平票时不变
        votes += np.where(classes == c, 0.5, 0.0).astype(np.float32)
        better = votes > best
        out[better] = c
        best[better] = votes[better]
    return out


def _components(classes: np.ndarray, tiny: float, cut: np.ndarray | None = None) -> np.ndarray:
    """同类别的四连通块；不到 tiny 像素的块归给最近的大块。cut：切开格子的线（阶段二线稿），线上的像素
    先不算、最后归给最近的格子，同色的两边因此是两个格子。返回 0..n-1 的标签图。"""
    work = classes if cut is None else np.where(cut, -1, classes)
    comp = cc_label(work, background=-1, connectivity=1).astype(np.int32)
    gone = comp == 0
    comp = np.maximum(comp - 1, 0)
    area = np.bincount(comp.ravel())
    small = (area[comp] < max(tiny, 1.0)) | gone
    if np.any(small) and not np.all(small):
        _d, (iy, ix) = ndimage.distance_transform_edt(small, return_indices=True)
        comp = comp[iy, ix]
    return _relabel(comp.ravel()).reshape(classes.shape)


def snap(cells: np.ndarray, lab: np.ndarray, rounds: int, beta: float) -> np.ndarray:
    """把格子的边界贴回真实的边：分析图做过大半径的表面模糊，弱边上的等值线会偏开几个像素。
    每轮只动边界像素：在自己和四邻的格子里选「与格子平均色（去纹理图，σ 1 像素）的色差² + beta × 四邻里标签不同的个数」最小的。
    格子平均色每轮重算。返回 0..n-1 的标签图（个别格子可能整块被邻居吃掉，按顺序重编号）。"""
    img = cv2.GaussianBlur(np.ascontiguousarray(lab, np.float32), (0, 0), 1.0)
    lab_px = img.reshape(-1, 3).astype(np.float64)
    out = cells.astype(np.int64)
    height, width = out.shape
    for _ in range(max(rounds, 0)):
        n = int(out.max()) + 1
        flat = out.ravel()
        cnt = np.maximum(np.bincount(flat, minlength=n), 1).astype(np.float64)
        means = np.stack([np.bincount(flat, weights=lab_px[:, c], minlength=n) / cnt for c in range(3)], axis=1)
        pad = np.pad(out, 1, mode="edge")
        nbrs = [pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]
        edge = np.zeros(out.shape, bool)
        for item in nbrs:
            edge |= item != out
        if not edge.any():
            break
        ys, xs = np.nonzero(edge)
        idx = ys * width + xs
        cands = [out[ys, xs]] + [item[ys, xs] for item in nbrs]
        around = [item[ys, xs] for item in nbrs]
        best = cands[0].copy()
        best_cost = np.full(len(idx), np.inf)
        for cand in cands:
            diff = lab_px[idx] - means[cand]
            cost = (diff * diff).sum(axis=1) + beta * sum((other != cand).astype(np.float64) for other in around)
            better = cost < best_cost - 1e-12
            best[better] = cand[better]
            best_cost[better] = cost[better]
        if np.array_equal(best, out[ys, xs]):
            break
        out[ys, xs] = best
    return _relabel(out.ravel()).reshape(height, width).astype(np.int32)


def _texture_field(lab: np.ndarray, raw: np.ndarray | None) -> np.ndarray:
    """纹理强度：原图与去纹理图的局部色差（高斯 σ 4 像素）。没有原图时为 0。"""
    if raw is None:
        return np.zeros(lab.shape[:2], np.float32)
    diff = np.sqrt(((raw - lab) ** 2).sum(axis=2)).astype(np.float32)
    return cv2.GaussianBlur(diff, (0, 0), 4.0)


def _class_colors(ana: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """预览：每一类涂成该类像素在分析图上的平均色（明度按拉伸后的值显示）。"""
    flat = classes.ravel()
    _u, inv = np.unique(flat, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.maximum(np.bincount(inv, minlength=n), 1)
    means = np.stack([np.bincount(inv, weights=ana[..., c].ravel().astype(np.float64), minlength=n) / cnt for c in range(3)], axis=1)
    return _paint(inv.reshape(classes.shape), means.astype(np.float32))


# ---------------------------------------------------------------------------
# 三：格子邻接图上的合并


class _Graph:
    """每个区域记面积、分析图颜色和、主体度和、纹理和、明度区范围；每对相邻区域记
    [共享边界长度, 其中「只差一档明度、色系相同」的长度, 落在线稿上的长度, 近边带样本数, {区域: 近边带颜色和}]。"""

    def __init__(self, cells, ana, paint, sal, tex, zone, hue, sat, mass, ink, opts, n_hue: int = 1):
        n = int(cells.max()) + 1
        self.n = n
        # 色系数（mass = 粗明度区 × n_hue + 色系）
        self.n_hue = max(int(n_hue), 1)
        self.stop_cost = 0.0
        self.opts = opts
        flat = cells.ravel()
        self.area = np.bincount(flat, minlength=n).astype(np.float64)
        self.total = float(self.area.sum())
        self.sums = [np.bincount(flat, weights=ana[..., c].ravel().astype(np.float64), minlength=n) for c in range(3)]
        self.sums = np.stack(self.sums, axis=1)
        # 原图颜色（去纹理、未做影调校正）：按颜色合并时比的是它，不是分析图
        self.paint = np.stack([np.bincount(flat, weights=paint[..., c].ravel().astype(np.float64), minlength=n) for c in range(3)], axis=1)
        # 每块所属的粗分区（大色块）；合并后取面积大的一侧
        self.mass = np.asarray(mass, np.int64).copy()
        self.sal = np.bincount(flat, weights=sal.ravel().astype(np.float64), minlength=n)
        self.tex = np.bincount(flat, weights=tex.ravel().astype(np.float64), minlength=n)
        self.parent = np.arange(n, dtype=np.int64)
        self.version = np.zeros(n, np.int64)
        self.alive = n
        self.adj: list[dict[int, list]] = [dict() for _ in range(n)]
        self.raw_pairs: dict = {}
        near = ink
        keys, comp_hits, dam_hits = [], [], []
        for a, b, na, nb in ((cells[:, :-1], cells[:, 1:], near[:, :-1], near[:, 1:]), (cells[:-1, :], cells[1:, :], near[:-1, :], near[1:, :])):
            mask = a != b
            lo = np.minimum(a[mask], b[mask]).astype(np.int64)
            hi = np.maximum(a[mask], b[mask]).astype(np.int64)
            keys.append(lo * n + hi)
            dam_hits.append((na[mask] | nb[mask]).astype(np.float64))
        key = np.concatenate(keys) if keys else np.zeros(0, np.int64)
        dam = np.concatenate(dam_hits) if dam_hits else np.zeros(0)
        uniq, inv = np.unique(key, return_inverse=True)
        length = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        dam_len = np.bincount(inv, weights=dam, minlength=len(uniq))
        # 近边带颜色和：前三个通道是分析图，后三个是原图（量「原图上有没有边」）
        bands = _band_sums(cells, np.dstack([ana, paint]).astype(np.float32))
        for k, item in enumerate(uniq.tolist()):
            lo, hi = item // n, item % n
            near = abs(int(zone[lo]) - int(zone[hi])) + abs(int(sat[lo]) - int(sat[hi])) <= 1
            compat = length[k] if (hue[lo] == hue[hi] and near) else 0.0
            band = bands.get((lo, hi))
            if band is None:
                rec = [float(length[k]), compat, float(dam_len[k]), 0.0, {}]
            else:
                rec = [float(length[k]), compat, float(dam_len[k]), band[0], {lo: np.asarray(band[1]), hi: np.asarray(band[2])}]
            self.adj[lo][hi] = rec
            self.adj[hi][lo] = rec
            step = self._step_raw(rec, lo, hi)
            self.raw_pairs[(lo, hi)] = (step, float(dam_len[k]) / max(float(length[k]), 1.0), float(length[k]))

    # -- 基本量

    def mean(self, r: int) -> np.ndarray:
        return self.sums[r] / max(self.area[r], 1.0)

    def color(self, r: int) -> np.ndarray:
        return self.paint[r] / max(self.area[r], 1.0)

    def color_de(self, r: int, s: int) -> float:
        return float(np.linalg.norm(self.color(r) - self.color(s)))

    def _step_raw(self, rec, r, s, original: bool = False) -> float:
        """边界两侧贴边的颜色差：分析图上（默认）或原图上。"""
        if rec[3] >= 4:
            d = (rec[4][r] - rec[4][s]) / rec[3]
            d = d[3:] if original else d[:3]
            return float(np.sqrt((d * d).sum()))
        d = (self.color(r) - self.color(s)) if original else (self.mean(r) - self.mean(s))
        return float(np.sqrt((d * d).sum()))

    def step(self, r: int, s: int) -> float:
        return self._step_raw(self.adj[r][s], r, s)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = int(self.parent[i])
        return int(i)

    def roots(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(self.n)], np.int64)

    def unite(self, r: int, s: int) -> int:
        if len(self.adj[r]) < len(self.adj[s]):
            r, s = s, r
        if self.area[s] > self.area[r]:
            self.mass[r] = self.mass[s]
        self.area[r] += self.area[s]
        self.sums[r] += self.sums[s]
        self.paint[r] += self.paint[s]
        self.sal[r] += self.sal[s]
        self.tex[r] += self.tex[s]
        self.parent[s] = r
        self.alive -= 1
        self.adj[r].pop(s, None)
        for other, item in self.adj[s].items():
            if other == r:
                continue
            self.adj[other].pop(s, None)
            sides = item[4]
            moved = {r: sides[s], other: sides[other]} if sides else {}
            prev = self.adj[r].get(other)
            if prev is None:
                merged = [item[0], item[1], item[2], item[3], moved]
            else:
                both = dict(prev[4])
                for key, val in moved.items():
                    both[key] = val if key not in both else both[key] + val
                merged = [prev[0] + item[0], prev[1] + item[1], prev[2] + item[2], prev[3] + item[3], both]
            self.adj[r][other] = merged
            self.adj[other][r] = merged
        self.adj[s] = {}
        self.version[r] += 1
        self.version[s] += 1
        return r

    def links(self) -> dict:
        """原始格子之间的邻接（material 的流域邻接格式）：{(lo, hi): (近边带色差, 线稿比例, 长度)}。"""
        return dict(self.raw_pairs)

    # -- 去色带

    def _soft_ok(self, r: int, s: int, step: float) -> bool:
        rec = self.adj[r][s]
        if rec[2] >= float(self.opts["ts_dam"]) * rec[0]:
            return False
        # 一片渐变并到两头颜色差得太远时停下（天空从深蓝到近白，最多分成两三块，而不是一块平均色）
        if self.color_de(r, s) > float(self.opts["ts_band_span"]):
            return False
        # 纹理区（格纹、织物、毛）里贴边的颜色差本来就大：门槛按两块里纹理较弱的一块放宽
        scale = 1.0 + float(self.opts["ts_tex_band"]) * min(self.texture(r), self.texture(s))
        if step < float(self.opts["ts_soft"]) * scale and self.mass[r] == self.mass[s]:
            return True
        # 原图上没有边（贴边色差不到 ts_band_orig，与假轮廓尺子同一思路）：拉开对比后才看得见的台阶仍是渐变
        if float(self.opts["ts_band_orig"]) > 0 and rec[1] >= 0.5 * rec[0] and \
                self._step_raw(rec, r, s, original=True) < float(self.opts["ts_band_orig"]) * scale:
            return True
        return step < float(self.opts["ts_band"]) * scale and rec[1] >= 0.5 * rec[0]

    def _soft_key(self, r: int, s: int) -> float:
        """去色带的排序键：分析图上的台阶 / ts_band 与原图上的台阶 / ts_band_orig 中较小者（越小越像渐变）。"""
        rec = self.adj[r][s]
        key = self._step_raw(rec, r, s) / max(float(self.opts["ts_band"]), 1e-6)
        if float(self.opts["ts_band_orig"]) > 0:
            key = min(key, self._step_raw(rec, r, s, original=True) / float(self.opts["ts_band_orig"]))
        return key

    def merge_soft(self) -> None:
        limit = 1.0 + float(self.opts["ts_tex_band"])
        heap = []
        for r in range(self.n):
            for s in self.adj[r]:
                if r < s:
                    heap.append((self._soft_key(r, s), r, s, 0, 0))
        heapq.heapify(heap)
        while heap:
            key, r, s, vr, vs = heapq.heappop(heap)
            if key >= limit:
                break
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            if not self._soft_ok(r, s, self.step(r, s)):
                continue
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                heapq.heappush(heap, (self._soft_key(keep, other), keep, other, int(self.version[keep]), int(self.version[other])))

    # -- 按颜色合并（同一粗分区里）

    def merge_color(self) -> None:
        """同一粗分区里相邻、原图平均色相差不到 ts_merge 的区域并成一块，色差从小到大，合并后更新颜色；
        跨粗分区不并（大色块是硬结构）；边界大半落在线稿上的不并。"""
        limit = float(self.opts["ts_merge"])
        if limit <= 0:
            return
        heap = []
        for r in range(self.n):
            if self.parent[r] != r:
                continue
            for s in self.adj[r]:
                if r < s and self.mass[r] == self.mass[s]:
                    heap.append((self.color_de(r, s), r, s, int(self.version[r]), int(self.version[s])))
        heapq.heapify(heap)
        dam = float(self.opts["ts_dam"])
        while heap:
            de, r, s, vr, vs = heapq.heappop(heap)
            if de > limit:
                break
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            rec = self.adj[r][s]
            if rec[2] >= dam * rec[0]:
                continue
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                if self.mass[other] == self.mass[keep]:
                    heapq.heappush(heap, (self.color_de(keep, other), keep, other, int(self.version[keep]), int(self.version[other])))

    # -- 碎块

    def _contrast(self, r: int) -> float:
        """与周围（按共享边界长度加权的邻居平均色）的色差。"""
        total = 0.0
        acc = np.zeros(3)
        for other, rec in self.adj[r].items():
            acc += rec[0] * self.mean(other)
            total += rec[0]
        if total <= 0:
            return 0.0
        return float(np.linalg.norm(self.mean(r) - acc / total))

    def texture(self, r: int) -> float:
        """纹理强度归一到 [0, 1]（ts_tex_lo 以下 0，ts_tex_hi 以上 1）。"""
        o = self.opts
        tex = self.tex[r] / max(self.area[r], 1.0)
        lo, hi = float(o["ts_tex_lo"]), max(float(o["ts_tex_hi"]), float(o["ts_tex_lo"]) + 1e-6)
        return min(max((tex - lo) / (hi - lo), 0.0), 1.0)

    def need(self, r: int) -> float:
        o = self.opts
        area = max(self.area[r], 1.0)
        tex_k = 1.0 + float(o["ts_texture"]) * self.texture(r)
        sal = self.sal[r] / area
        # 对比度只在主体上放宽：背景里同样大小、同样深的斑点（噪点、纹理）照样并掉
        excess = min(max(self._contrast(r) / float(o["ts_contrast"]) - 1.0, 0.0), 4.0)
        relax = 1.0 + float(o["ts_relax"]) * sal * (1.0 + excess)
        return max(float(o["ts_speck_floor"]) * self.total, float(o["ts_speck"]) * self.total * tex_k / relax)

    def _absorber(self, r: int) -> int | None:
        best, best_cost = None, math.inf
        perim = sum(rec[0] for rec in self.adj[r].values())
        for other, rec in self.adj[r].items():
            d = self.color_de(r, other) * (1.0 if self.mass[other] == self.mass[r] else 2.0)
            cost = d / math.sqrt(rec[0] / max(perim, 1.0) + 0.05)
            if cost < best_cost:
                best, best_cost = other, cost
        return best

    def merge_specks(self) -> None:
        heap = [(self.area[r], r, 0) for r in range(self.n) if self.parent[r] == r]
        heapq.heapify(heap)
        while heap:
            area, r, ver = heapq.heappop(heap)
            if self.parent[r] != r or ver != self.version[r]:
                continue
            if area >= float(self.opts["ts_speck"]) * self.total * (1.0 + float(self.opts["ts_texture"])):
                break
            if area >= self.need(r):
                continue
            other = self._absorber(r)
            if other is None:
                continue
            keep = self.unite(r, other)
            heapq.heappush(heap, (self.area[keep], keep, int(self.version[keep])))

    # -- 总数上限

    def _cap_cost(self, r: int, s: int) -> float:
        o = self.opts
        if float(o["ts_cap_ana"]) > 0:
            d = self.mean(r) - self.mean(s)
        else:
            d = self.color(r) - self.color(s)
        d = d * (1.0 if self.mass[r] == self.mass[s] else 2.0)
        step = self.step(r, s)
        ar, as_ = self.area[r], self.area[s]
        hm = ar * as_ / max(ar + as_, 1.0)
        sal = max(self.sal[r] / max(ar, 1.0), self.sal[s] / max(as_, 1.0))
        rec = self.adj[r][s]
        # 线稿压着的边界贵（多半是物体轮廓或内部的结构线）
        lined = rec[2] / max(rec[0], 1.0)
        cost = (float((d * d).sum()) + step * step) * math.sqrt(hm) * (1.0 + float(o["ts_cap_sal"]) * sal) * (1.0 + float(o["ts_cap_ink"]) * lined)
        if float(o["ts_tone_cost"]) < 1.0 and self.tone_step(r, s, lined):
            # 同一种颜色只差明暗、边界上没有真实的边（皮肤、天空的色调）：便宜，先并；之后按材质重新分至多 shade_levels 块阴影
            cost *= float(o["ts_tone_cost"])
        return cost

    def tone_step(self, r: int, s: int, lined: float) -> bool:
        """r、s 是不是同一表面上的两档明暗：同一色系，原图平均色的色度差（a、b）不到 ts_tone_ab，
        并且边界上的原图台阶不到两块平均色差的 ts_tone_soft 倍（渐变，不是一条边），边界不在线稿上。"""
        o = self.opts
        if self.mass[r] % self.n_hue != self.mass[s] % self.n_hue or lined >= 0.25:
            return False
        cr, cs = self.color(r), self.color(s)
        if float(np.hypot(cr[1] - cs[1], cr[2] - cs[2])) >= float(o["ts_tone_ab"]):
            return False
        de = float(np.linalg.norm(cr - cs))
        return self._step_raw(self.adj[r][s], r, s, original=True) < float(o["ts_tone_soft"]) * max(de, 1e-6)

    def merge_cap(self, target: int, budget: float = 0.0, floor: int = 2) -> None:
        """合并到 target 块以下；budget > 0 时继续合并，直到最便宜的一对代价达到 budget（或剩 floor 块）。"""
        if budget > 0:
            self._merge_until(target, budget, floor)
            return
        if self.alive <= target:
            return
        heap = []
        for r in range(self.n):
            if self.parent[r] != r:
                continue
            for s in self.adj[r]:
                if r < s:
                    heap.append((self._cap_cost(r, s), r, s, int(self.version[r]), int(self.version[s])))
        heapq.heapify(heap)
        while heap and self.alive > target:
            _c, r, s, vr, vs = heapq.heappop(heap)
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                heapq.heappush(heap, (self._cap_cost(keep, other), keep, other, int(self.version[keep]), int(self.version[other])))

    def _merge_until(self, target: int, budget: float, floor: int) -> None:
        """按代价从小到大合并：多于 target 块时照并（target 是硬上限，比 floor 优先）；不多于 target 块后，
        最便宜的一对代价（除以 √画布面积 × 1000，与画布尺寸无关）达到 budget 就停，至少留 floor 块。记下停下时的代价。"""
        scale = 1000.0 / math.sqrt(max(self.total, 1.0))
        heap = []
        for r in range(self.n):
            if self.parent[r] != r:
                continue
            for s in self.adj[r]:
                if r < s:
                    heap.append((self._cap_cost(r, s), r, s, int(self.version[r]), int(self.version[s])))
        heapq.heapify(heap)
        self.stop_cost = 0.0
        while heap and self.alive > 1:
            c, r, s, vr, vs = heapq.heappop(heap)
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            # 上限 target 总是做到；不多于上限之后，代价到了预算或只剩 floor 块就停
            if self.alive <= target and (self.alive <= floor or c * scale >= budget):
                self.stop_cost = c * scale
                break
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                heapq.heappush(heap, (self._cap_cost(keep, other), keep, other, int(self.version[keep]), int(self.version[other])))


# ---------------------------------------------------------------------------
# 对照：用户的 Photoshop 操作


def reference_chain(rgb: np.ndarray, contrast: float = 1.3, brightness: float = 0.05, levels: int = 2) -> np.ndarray:
    """复现用户在 Photoshop 里的操作链（只供对照，不进管线）：亮度 / 对比度 → 彩块化 → 中间值 2 像素 →
    表面模糊（半径约长边的 1.5%，门槛 10 级）→ 色调分离（每通道 levels 档）。输入、输出都是 uint8 RGB。"""
    img = np.asarray(rgb)
    img = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
    img = np.clip((img - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    u8 = np.round(img[..., :3] * 255.0).astype(np.uint8)
    # 彩块化：相近颜色的像素聚成小平块（均值漂移，小半径）
    u8 = cv2.pyrMeanShiftFiltering(u8, 3, 12)
    u8 = cv2.medianBlur(u8, 5)
    radius = max(2, int(round(0.015 * max(u8.shape[:2]))))
    f = u8.astype(np.float32)
    # 表面模糊：半径内只平均与中心相差不到门槛的像素（双边滤波，值域 σ 取门槛）
    f = cv2.bilateralFilter(f, 2 * radius + 1, 10.0, radius)
    f = cv2.bilateralFilter(f, 2 * radius + 1, 10.0, radius)
    step = 255.0 / (levels - 1)
    q = np.floor(f / 256.0 * levels) * step
    return np.clip(q, 0, 255).astype(np.uint8)
