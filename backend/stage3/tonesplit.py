"""色调分离分区（T-1，T-2 改写）：先把画面切成颜色上很细的格子，再把相邻、颜色相近的格子并成完整的色块。

用户在 Photoshop 里的做法（docs/ROADMAP.md 第 2g 节）：保边平滑 → 色调分离约 12 档得到全部细节 → 相邻且颜色差别小的
色块并成一个色，得到完整的色块。T-2 的复核表明，决定画面完整的是最后这一步的颜色门槛，而不是块数：门槛在 0.045–0.06
（OKLab）时不同的东西保持分开，块数只是结果（简单的画几十块，复杂的两三百块）。所以这里的块数由颜色门槛定，
ts_max_regions 只是上限。T-1 的格子只按明度切细、色相只分少数几个色系、彩度至多 3 档，之后的去色带不限跨度、碎块门槛
在纹理区放大到 7 倍、再按代价预算合并，这几步把颜色明显不同的邻居（奶白毛衣、粉格抱枕、皮肤）并在一起；T-2 把它们换成下面的做法。

- 一：分析图。明度按本图的 1%–99% 分位拉伸到 [0, 1]，再做一部分「按边缘加权的均衡」（stage3/tone.py 的 density）：
  有轮廓的明度段拉开，大片平坦、缓渐变的明度段压紧；色度与拉伸后的明度同尺度。然后是「空间上宽、数值上严」的
  保边平滑（表面模糊，半径约为长边的 1.5%），平坦和缓渐变的地方抹平，台阶保住。
- 二：格子。明度切点取在「沿等值线的梯度积分」（共面积公式）的峰上（至多 ts_zones 区，切点落在画面里有台阶的明度上，
  而不是缓渐变的中间）；a、b 两个色度通道各按 ts_ab_step 等距分档（相当于草稿里每个通道细分）。
  明度区 × a 档 × b 档的四连通块就是格子；之后把格子的边界贴回真实的边（snap）。
- 三：合并（格子邻接图上，每块记面积、原图平均色、主体度、纹理强度、所含格子平均色的包围盒）：
  · 去色带：边界两侧贴边（各约 3 像素）的原图色差不到 ts_band_orig（纹理区按纹理强度放宽到至多 1 + ts_tex_band 倍）
    说明边界上没有真实的边，只是一片渐变被切开，并回去；但并完之后一块里各格子平均色的跨度（包围盒对角线）不超过
    ts_band_span——渐变只并到「整块涂一个平均色仍不失真」为止，天空留几条宽色带，不会一路串到别的东西上。
  · 按颜色：相邻两块平均色（原图，σ 1 像素平滑）的色差不到 ts_merge 就并，从最近的一对开始，合并后更新平均色
    （草稿的做法）。色差里 a、b 乘 ts_ab_weight：色相、彩度不同（肤色对浅蓝天空、奶白对粉色）比只差明暗更像两样东西。
    这是「相邻两种颜色差多少才分开」的那一个门槛（工作台的滑杆）。
  · 碎块：面积不到 ts_speck（纹理区按纹理强度放大到至多 1 + ts_texture 倍）的块并给颜色最近的邻居，之后再按颜色并一遍。
  · 上限：还多于 ts_max_regions 块时按「色差² × √调和面积」最小的一对继续并，主体上的块（× 1 + ts_cap_sal·主体度）、
    线稿压着的边界（× 1 + ts_cap_ink·压线比例）贵。
- 四：之后与固有色分区相同（复用 material.py）：线性光照比的阴影检验和投射阴影推理把受光 / 背光并成同一材质，每个材质
  最多 shade_levels 块阴影（kind "shade"）；但边界上原图有清楚台阶（贴边色差 / 平均色差 ≥ ts_shade_edge）的两块是两样东西，
  不当作同一材质的明暗（否则奶白毛衣会被当成皮肤的亮面）。只有一块细区域的材质（并成一块的渐变）按原始格子的明度二分，
  类间方差比不低于 ts_shade_bimodal 即可。线稿闭合分区（lc_ball）、细节层（dt_levels，ts_total > 0 时只用区域数之外剩下的名额）
  照常；阶段二的线稿在这里起作用（不再切格子、也不挡合并）。区域颜色取原图（未去纹理、未做影调校正，轻度平滑后的中位数）。
  返回与 material.build 相同的结构。
- 边缘支持（T-3，mark_support）：每条边界的像素对里原图两侧有台阶或压着线稿的比例，
  提取本身不用它，留给绘制层的去无边色块（palette.fuse，pal_fuse）。

reference_chain 复现用户的 Photoshop 操作（亮度对比度 → 彩块化 → 中间值 → 表面模糊 → 色调分离 2 档），只供对照。
"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import label as cc_label

from stage3 import cues, detail, diffuse, linecells, objectmap, region_barrier, texture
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
# ts_diffuse_strength 部分抵消缓慢照明的强度（0 关闭，1 为完整抵消估计照明）；ts_barrier 原图多尺度台阶分水岭阈值（0 关闭）。
# ts_zones 明度最多几区；ts_zone_gap 明度切点的最小间隔；ts_zone_rel 切点得分不低于最高得分的这个比例；
# ts_ab_step 分析图上 a、b 通道的分档宽度（格子在色相、彩度上的细度）；
# ts_merge 相邻两块平均色（原图）的色差不到它就并成一块（工作台滑杆「颜色差多少才分开」）；ts_ab_weight 色差里 a、b 的权重；
# ts_band_orig 去色带：边界两侧贴边的原图色差不到它算没有真实的边；ts_tex_band 纹理区去色带门槛的放宽倍数
#   （纹理强度满时门槛乘 1 + 它）；ts_band_span 去色带后一块里各格子平均色的最大跨度（OKLab）；
# ts_cue_apart 综合线索（C-1，见 stage3/cues.py）有把握「是两样东西」的相邻两块，色差最多加这么多（0 关闭综合线索）；
# ts_speck 碎块的面积门槛（占画布）；ts_texture 纹理区碎块门槛的最大放大倍数（纹理强度满时乘 1 + 它），
# ts_tex_lo / ts_tex_hi 纹理强度（原图与去纹理图的局部色差）从 0 到满的区间；
# ts_max_regions 区域数的上限（工作台的滑杆）；ts_cap_sal / ts_cap_ink 超过上限时合并代价按主体度、压线比例加权；
# ts_shade_edge 贴边色差 / 平均色差不小于它的相邻两块不当作同一材质的受光 / 背光（0 关闭）；
# ts_shade_bimodal 单块细区域的材质分阴影时类间方差比的下限（material 的 mt_shade_bimodal 在这里的对应值）；
# ts_shade_reserve 区域多时至少给最大的这么多个材质留阴影块的名额；
# ts_raw_color 1 时区域颜色取原图（未去纹理）的中位数，0 时取去纹理图的中位数（与 material 相同）；
# ts_snap 格子边界贴回真实边缘的轮数（0 关闭），ts_snap_beta 贴边时每个不同标签的四邻的代价（色差² 单位，越大边界越平滑）；
# ts_total 区域加细节的总块数（0 关闭）：细节层只用区域数之外剩下的名额。
TS_DEFAULTS = {
    "ts_diffuse_strength": 0.0,
    "ts_barrier": 0.0,
    "ts_eq": 0.5,
    "ts_blur": 0.015,
    "ts_blur_tol": 0.05,
    "ts_blur_iters": 1,
    "ts_zones": 10,
    "ts_zone_gap": 0.05,
    "ts_zone_rel": 0.12,
    "ts_ab_step": 0.04,
    "ts_merge": 0.065,
    "ts_ab_weight": 1.5,
    "ts_band_orig": 0.025,
    "ts_tex_band": 1.5,
    "ts_band_span": 0.10,
    "ts_cue_apart": 0.0,
    "ts_speck": 0.0004,
    "ts_texture": 2.0,
    "ts_tex_lo": 0.015,
    "ts_tex_hi": 0.05,
    "ts_max_regions": 300,
    "ts_cap_sal": 6.0,
    "ts_cap_ink": 4.0,
    "ts_shade_edge": 0.4,
    "ts_shade_bimodal": 0.6,
    "ts_shade_reserve": 16,
    "ts_raw_color": 1.0,
    "ts_snap": 3,
    "ts_snap_beta": 0.006,
    "ts_total": 300,
}
TS_RANGES = {
    "ts_diffuse_strength": (0.0, 1.0),
    "ts_barrier": (0.0, 0.1),
    "ts_eq": (0.0, 1.0),
    "ts_blur": (0.0, 0.05),
    "ts_blur_tol": (0.005, 0.5),
    "ts_blur_iters": (0, 6),
    "ts_zones": (1, 16),
    "ts_zone_gap": (0.02, 0.5),
    "ts_zone_rel": (0.0, 1.0),
    "ts_ab_step": (0.01, 0.2),
    "ts_merge": (0.0, 0.3),
    "ts_ab_weight": (0.5, 4.0),
    "ts_band_orig": (0.0, 0.5),
    "ts_tex_band": (0.0, 10.0),
    "ts_band_span": (0.0, 1.0),
    "ts_cue_apart": (0.0, 0.5),
    "ts_speck": (0.0, 0.05),
    "ts_texture": (0.0, 20.0),
    "ts_tex_lo": (0.0, 1.0),
    "ts_tex_hi": (0.0, 1.0),
    "ts_max_regions": (2, 2000),
    "ts_cap_sal": (0.0, 50.0),
    "ts_cap_ink": (0.0, 100.0),
    "ts_shade_edge": (0.0, 5.0),
    "ts_shade_bimodal": (0.0, 1.0),
    "ts_shade_reserve": (0, 200),
    "ts_raw_color": (0.0, 1.0),
    "ts_snap": (0, 20),
    "ts_snap_beta": (0.0, 1.0),
    "ts_total": (0, 2000),
}
TS_INTS = {"ts_blur_iters", "ts_zones", "ts_max_regions", "ts_shade_reserve", "ts_snap", "ts_total"}
ILLUSTRATION_TONE_VERSION = 7
# 三个插画预设用同一套提取：同一份场景可以在它们之间直接重画
ILLUSTRATION_PRESETS = frozenset({"illustration", "flat", "poster"})

# 综合线索「是两样东西」的把握（cues.odds）从 _CUE_DOUBT 起色差开始加，到 _CUE_SURE 加满、去色带也不并
_CUE_DOUBT, _CUE_SURE = 0.45, 0.80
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
    objects: dict | None = None,
) -> dict:
    """与 material.build 相同的签名和返回结构。paint_lab / paint_raw 的含义也相同（影调校正时的原图）。
    objects：可选的物体标签图（工作尺寸，objectmap.fit 的输出），ob_walls=1 时物体边界在合并中当墙，见 stage3/objectmap.py；不给时与之前逐位相同。"""
    _ = (energy_norm, cache_token)
    opts = {**RD_DEFAULTS, **MT_DEFAULTS, **TS_DEFAULTS, **objectmap.OB_EXTRACT}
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
    illustration_style = params.get("preset") in ILLUSTRATION_PRESETS
    analysis_lab = lab
    diffuse_strength = float(opts["ts_diffuse_strength"])
    if illustration_style and diffuse_strength > 0:
        # 只在量化时抵消缓慢照明。OKLab 随线性光照的立方根变化。
        intrinsic = diffuse.decompose(plab)
        analysis_lab = lab / np.power(intrinsic.shading, diffuse_strength / 3.0)[..., None]
    ana, norm = analysis(analysis_lab, opts)
    # 二：格子 = 明度区 × a 档 × b 档的连通块
    zone, l_cuts, _ranked = light_zones(ana[..., 0], opts)
    classes = _classes(zone, ana, float(opts["ts_ab_step"]))
    cells = _components(classes, _TINY * height * width)
    if int(opts["ts_snap"]) > 0:
        cells = snap(cells, lab, int(opts["ts_snap"]), float(opts["ts_snap_beta"]))
    # 三：合并。比颜色用原图（未去纹理、未做影调校正，σ 1 像素平滑）；没有原图时用去纹理图
    col = plab
    if praw is not None:
        col = cv2.GaussianBlur(np.asarray(praw, np.float32), (0, 0), 1.0)
        if col.shape[:2] != (height, width):
            col = cv2.resize(col, (width, height), interpolation=cv2.INTER_AREA)
    ink = raster_dams((height, width), dams) if dams else np.zeros((height, width), bool)
    tex_field = _texture_field(lab, raw)
    weak_edges = None
    if illustration_style and float(opts["ts_ab_weight"]) > 1.0:
        # 用原始 OKLab 量台阶，避免影调校正放大暗部的纹理。取色仍沿用上面的原图。
        weak_edges = _weak_material_edges(col)
    barrier = float(opts["ts_barrier"])
    if illustration_style and barrier > 0:
        classes, supported = region_barrier.overlay(cells, col, barrier)
        if supported is not None:
            # Reconnect only cells crossed by a watershed boundary. Reopening
            # unchanged cells can split islands that snap had already assigned.
            cell_count = int(cells.max()) + 1
            smallest = np.full(cell_count, classes.max(), dtype=np.int64)
            largest = np.zeros(cell_count, dtype=np.int64)
            np.minimum.at(smallest, cells, classes)
            np.maximum.at(largest, cells, classes)
            split = smallest[cells] != largest[cells]
            if np.any(split):
                components = _components(classes, _TINY * height * width)
                # Tiny components can choose the same nearby component from
                # different old cells. Scope new labels to their original cell.
                scoped = components.astype(np.int64) * cell_count + cells
                refined = np.where(split, scoped + cell_count, cells)
                cells = _relabel(refined.ravel()).reshape(cells.shape)
            weak_edges = supported if weak_edges is None else tuple(a | b for a, b in zip(weak_edges, supported))
    walls = subject = owner_px = None
    if objects is not None and int(opts["ob_walls"]) > 0:
        # 物体边界当墙：格子先按物体切开（不留细条），之后跨物体的两块不并
        pieces, owner_of = objectmap.assign(cells, objects["labels"], col)
        cells = _components(pieces, _TINY * height * width)
        subject = objectmap.standing(objects["labels"], saliency, objects["parent"])
        votes = np.zeros((int(cells.max()) + 1, len(subject)), np.int64)
        np.add.at(votes, (cells.ravel(), owner_of[pieces].ravel()), 1)
        owner = votes.argmax(axis=1)
        owner_px = owner[cells]
        walls = objectmap.Walls(owner, votes.sum(axis=1), subject, opts)
    cell_n = int(cells.max()) + 1
    # 综合线索：同样只看原图（col）和线稿
    clues = cues.fields(col) if float(opts["ts_cue_apart"]) > 0 else None
    graph = _Graph(cells, plab, col, saliency, tex_field, ink, opts, weak_edges, clues, walls)
    counts = {"cells": cell_n}
    graph.merge_bands()
    counts["after_bands"] = graph.alive
    graph.merge_color()
    counts["after_color"] = graph.alive
    graph.merge_specks()
    counts["after_specks"] = graph.alive
    graph.merge_color()
    counts["after_recolor"] = graph.alive
    graph.merge_cap(int(opts["ts_max_regions"]))
    counts["fine"] = graph.alive
    fine = _relabel(graph.roots())
    fine_n = int(fine.max()) + 1
    basins = cells
    links = graph.links()
    fine_px = fine[basins]
    # 四：受光 / 背光并成同一材质（线性光照比、投射阴影，沿用 material），每个材质最多 shade_levels 块阴影
    rgb_lin = _linear(plab)
    cross = _cross(fine_px, rgb_lin, plab)
    stats = _region_stats(plab, fine_px, fine_n)
    pair_dams = _pair_dams(fine, links)
    if float(opts["ts_shade_edge"]) > 0:
        # 边界上原图有清楚台阶的相邻两块是两样东西：在阴影检验里当作被线稿隔开（material 的 mt_shadow_dam），不并成同一材质
        roots = np.unique(graph.roots())
        for r in roots.tolist():
            for s, rec in graph.adj[r].items():
                if r < s and (graph.material_edge(r, s) or
                              (rec[2] >= 4 and graph.edge_ratio(r, s) >= float(opts["ts_shade_edge"]))):
                    a, b = int(np.searchsorted(roots, r)), int(np.searchsorted(roots, s))
                    key = (min(a, b), max(a, b))
                    if key in pair_dams:
                        pair_dams[key][1] = pair_dams[key][0]
    if walls is not None:
        # 两个物体不会是同一材质的受光 / 背光
        roots = np.unique(graph.roots())
        for r in roots.tolist():
            for s in graph.adj[r]:
                if r < s and not walls.same(r, s):
                    key = (int(np.searchsorted(roots, r)), int(np.searchsorted(roots, s)))
                    if key in pair_dams:
                        pair_dams[key][1] = pair_dams[key][0]
    group, evidence = _shadow_groups(fine_n, cross, stats, opts, pair_dams)
    # 单块细区域的材质按原始格子二分明暗：去色带把整片渐变（天空、球面）并成了一块，这里再按最好的一刀切成受光 / 背光两块
    # （至多 shade_levels 块阴影），不要求明显双峰（均匀渐变的类间方差比约 0.75）
    # 阴影块的名额：material 的 mt_max_shapes 是材质 + 阴影块的总数；这里的区域数随画面变（由颜色门槛定），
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
    # 区域已经多的图（颜色分得多）细节少取，区域少的图细节照常
    carve_opts = opts
    if int(opts["ts_total"]) > 0:
        room = max(int(opts["ts_total"]) - region_n, 0)
        first = min(int(opts["dt_budget"]), room)
        carve_opts = {**opts, "dt_budget": first, "dt_budget2": min(int(opts["dt_budget2"]), room - first)}
    final, colors, kinds, parents, levels_of, layers = detail.carve(final, colors, lab, raw, saliency, kinds, parents, levels_of, carve_opts, dams,
                                                                    paint=paint)
    if illustration_style and detail.enabled(carve_opts):
        source = np.asarray(praw, np.float32) if praw is not None else plab
        if source.shape[:2] != final.shape:
            source = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        final, colors = detail.recover_tonal(final, colors, source, saliency, kinds, parents, levels_of, layers, carve_opts)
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
    # 每条边界上有真实边缘支持的长度（绘制层的去无边色块 pal_fuse 用它，提取本身不看）
    mark_support(extraction["boundaries"], final, plab if praw is None else np.asarray(praw, np.float32), ink, weak_edges)
    # 每条边界两侧是不是两样东西（绘制层的 pal_apart 用它，提取本身不看）
    if clues is not None:
        extraction["cues"] = cues.mark(extraction["boundaries"], final, plab, clues, ink)
    # 每个区域的纹理强度（与合并时的纹理判据同一取法，归一到 [0, 1]）：绘制层的去无边色块按它放宽纹理区的碎块（pal_tex），提取本身不看
    mark_texture(extraction["regions"], final, tex_field, opts)
    if walls is not None:
        objectmap.mark(extraction["regions"], extraction["boundaries"], final, owner_px, subject)
        extraction["objects"] = int(len(subject))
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
        "ab_step": float(opts["ts_ab_step"]),
        "merge": float(opts["ts_merge"]),
        "counts": counts,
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
# 二：格子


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


def _classes(zone: np.ndarray, ana: np.ndarray, step: float) -> np.ndarray:
    """明度区 × a 档 × b 档（a、b 取分析图上的值，按 step 等距分档）编成一个类别号。"""
    qa = np.floor(ana[..., 1] / step).astype(np.int64)
    qb = np.floor(ana[..., 2] / step).astype(np.int64)
    qa -= qa.min()
    qb -= qb.min()
    nb = int(qb.max()) + 1
    n_ab = (int(qa.max()) + 1) * nb
    return (zone.astype(np.int64) * n_ab + qa * nb + qb).astype(np.int32)


def _components(classes: np.ndarray, tiny: float) -> np.ndarray:
    """同类别的四连通块；不到 tiny 像素的块归给最近的大块。返回 0..n-1 的标签图。"""
    comp = cc_label(classes, background=-1, connectivity=1).astype(np.int32)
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


def mark_texture(regions: list, labels: np.ndarray, tex: np.ndarray, opts: dict) -> None:
    """在提取信息的区域上记纹理强度（原地修改）：tex 为区域内纹理场（_texture_field）的均值，
    按 ts_tex_lo（0）到 ts_tex_hi（1）归一并截断，与 _Graph.texture 相同。厚涂的笔触、毛毡、岩石、碎石接近 1，平涂、皮肤、虚化的背景为 0。"""
    count = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    total = np.bincount(labels.ravel(), weights=np.asarray(tex, np.float64).ravel(), minlength=count)
    lo, hi = float(opts["ts_tex_lo"]), max(float(opts["ts_tex_hi"]), float(opts["ts_tex_lo"]) + 1e-6)
    strength = np.clip((total / np.maximum(area, 1.0) - lo) / (hi - lo), 0.0, 1.0)
    for item in regions:
        r = int(item["id"])
        item["tex"] = round(float(strength[r]), 4) if r < count else 0.0


_EDGE_DE = 0.03  # 边界两侧（法向各约 5 像素处）原图色差至少这么大才算这一点上有真实的边
_EDGE_ALONG = 0.015  # 取样窗口沿边界方向的长度（占长边，至少 9 像素）：把细纹理平均掉，只留两侧的系统性差别


def _weak_material_edges(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按横、纵邻接方向寻找弱色度台阶。窄、宽采样应看到方向和幅度一致的色差。"""
    long_side = max(lab.shape[:2])
    near = max(2, round(0.004 * long_side))
    far = near * 2 + 1
    along = max(5, round(0.009 * long_side)) | 1
    hits = []
    for source in (lab, lab.transpose(1, 0, 2)):
        width = source.shape[1]
        result = np.zeros((source.shape[0], width - 1), bool)
        hits.append(result)
        if width < 2 * (far + 1):
            continue
        smooth = cv2.blur(source, (3, along), borderType=cv2.BORDER_REFLECT)
        inner_left = smooth[:, far - near : width - far - near]
        inner_right = smooth[:, far + near : width - far + near]
        outer_left = smooth[:, : width - 2 * far]
        outer_right = smooth[:, 2 * far :]

        def chroma_step(left, right):
            # 线性光照倍增会同比缩放 L、a、b。只保留无法用该比例解释的色度变化。
            relative_light = (right[..., :1] - left[..., :1]) / np.maximum(right[..., :1] + left[..., :1], 0.12)
            return right[..., 1:] - left[..., 1:] - relative_light * (right[..., 1:] + left[..., 1:])

        fine, coarse = chroma_step(inner_left, inner_right), chroma_step(outer_left, outer_right)
        fine2 = np.einsum("...c,...c->...", fine, fine)
        coarse2 = np.einsum("...c,...c->...", coarse, coarse)
        dot = np.einsum("...c,...c->...", fine, coarse)
        result[:, far - 1 : width - far - 1] = (
            (fine2 >= 0.012**2) & (fine2 >= 0.49 * coarse2) & (coarse2 >= 0.49 * fine2)
            & (dot > 0) & (dot * dot >= 0.85**2 * fine2 * coarse2)
        )
    return hits[0], hits[1].T


def mark_support(
    boundaries: list,
    labels: np.ndarray,
    img: np.ndarray,
    ink: np.ndarray | None,
    weak_edges: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """在提取信息的边界上记真实边缘的支持（原地修改）：edge_px 为边界的像素对数，supported_px 为其中有支持的个数，
    support 为两者之比。一个像素对有支持：原图（σ 为长边 0.2% 的高斯平滑）在边界法向两侧各约 5 像素处的窗口均值
    （法向 5 像素 × 切向 max(9, 长边 1.5%) 像素）色差不小于 _EDGE_DE，或者几个像素内压着线稿。
    渐变被切开的边界（天空、墙面上的色带）几乎处处没有支持；物体的轮廓即使很淡（浅色皮肤对浅色墙），大部分长度上也有。"""
    height, width = labels.shape
    src = np.asarray(img, np.float32)
    if src.shape[:2] != (height, width):
        src = cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)
    long_side = max(height, width)
    sigma = 0.002 * long_side
    if sigma > 0.3:
        src = cv2.GaussianBlur(src, (0, 0), sigma)
    tau = max(2.0, 0.003 * long_side)
    s = int(round(tau)) + 2
    along = max(9, int(round(_EDGE_ALONG * long_side))) | 1
    near = None
    if ink is not None and np.any(ink):
        near = cv2.distanceTransform(np.where(ink, 0, 255).astype(np.uint8), cv2.DIST_L2, 3) <= tau
    count = int(labels.max()) + 1
    keys, hits = [], []
    for axis in (1, 0):
        a = labels[:, :-1] if axis == 1 else labels[:-1, :]
        b = labels[:, 1:] if axis == 1 else labels[1:, :]
        ys, xs = np.nonzero(a != b)
        if len(ys) == 0:
            continue
        box = cv2.blur(src, (5, along) if axis == 1 else (along, 5), borderType=cv2.BORDER_REFLECT)
        if axis == 1:
            p, q = (ys, np.clip(xs - s + 1, 0, width - 1)), (ys, np.clip(xs + s, 0, width - 1))
        else:
            p, q = (np.clip(ys - s + 1, 0, height - 1), xs), (np.clip(ys + s, 0, height - 1), xs)
        ok = np.sqrt(((box[p] - box[q]) ** 2).sum(axis=1)) >= _EDGE_DE
        if weak_edges is not None:
            ok |= weak_edges[1 - axis][ys, xs]
        if near is not None:
            ok |= near[ys, xs]
        lo = np.minimum(a[ys, xs], b[ys, xs]).astype(np.int64)
        hi = np.maximum(a[ys, xs], b[ys, xs]).astype(np.int64)
        keys.append(lo * count + hi)
        hits.append(ok.astype(np.float64))
    if not keys:
        return
    uniq, inv = np.unique(np.concatenate(keys), return_inverse=True)
    total = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    good = np.bincount(inv, weights=np.concatenate(hits), minlength=len(uniq))
    found = {int(k): (float(t), float(g)) for k, t, g in zip(uniq.tolist(), total, good)}
    for item in boundaries:
        lo, hi = min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"]))
        t, g = found.get(lo * count + hi, (0.0, 0.0))
        item["edge_px"] = t
        item["supported_px"] = g
        item["support"] = round(g / t, 4) if t > 0 else 1.0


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
    """每块记面积、去纹理图颜色和（paint）、原图颜色和（col，比颜色用）、主体度和、纹理和、所含格子平均色的包围盒（lo、hi）；
    每对相邻块记 [共享边界长度, 其中落在线稿上的长度, 近边带样本数, {块: 近边带去纹理图颜色和}, 弱材质边长度, 有明显边的长度]。
    clues（cues.fields 的底图）给了才用综合线索，最后一项也才有值。
    累计量都是普通的列表和浮点数：合并时一次只算两块，逐个元素取 numpy 数组比算本身慢几倍。"""

    def __init__(self, cells, paint, col, sal, tex, ink, opts, weak_edges=None, clues=None, walls=None):
        n = int(cells.max()) + 1
        self.walls = walls  # 物体边界（objectmap.Walls），None 时不起作用
        self.n = n
        self.opts = opts
        self.ab_weight = float(opts["ts_ab_weight"])
        flat = cells.ravel()
        area = np.bincount(flat, minlength=n).astype(np.float64)

        def sums(layer):
            return np.bincount(flat, weights=layer.ravel().astype(np.float64), minlength=n)

        color = np.stack([sums(col[..., c]) for c in range(3)], axis=1)
        self.area = area.tolist()
        self.total = float(area.sum())
        self.paint = np.stack([sums(paint[..., c]) for c in range(3)], axis=1).tolist()
        self.col = color.tolist()
        self.lo = (color / np.maximum(area[:, None], 1.0)).tolist()
        self.hi = [list(item) for item in self.lo]
        self.sal = sums(sal).tolist()
        self.tex = sums(tex).tolist()
        self.parent = list(range(n))
        self.version = [0] * n
        self.alive = n
        self.adj: list[dict[int, list]] = [dict() for _ in range(n)]
        self.raw_pairs: dict = {}
        keys, dam_hits, weak_hits = [], [], []
        sides = ((cells[:, :-1], cells[:, 1:], ink[:, :-1], ink[:, 1:]),
                 (cells[:-1, :], cells[1:, :], ink[:-1, :], ink[1:, :]))
        for axis, (a, b, na, nb) in enumerate(sides):
            mask = a != b
            lo = np.minimum(a[mask], b[mask]).astype(np.int64)
            hi = np.maximum(a[mask], b[mask]).astype(np.int64)
            keys.append(lo * n + hi)
            dam_hits.append((na[mask] | nb[mask]).astype(np.float64))
            if weak_edges is not None:
                weak_hits.append(weak_edges[axis][mask])
        key = np.concatenate(keys) if keys else np.zeros(0, np.int64)
        dam = np.concatenate(dam_hits) if dam_hits else np.zeros(0)
        uniq, inv = np.unique(key, return_inverse=True)
        length = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        dam_len = np.bincount(inv, weights=dam, minlength=len(uniq))
        weak_len = np.bincount(inv, weights=np.concatenate(weak_hits), minlength=len(uniq)) if weak_hits else np.zeros(len(uniq))
        # 近边带颜色和（去纹理图）：量「边界上有没有真实的边」
        bands = _band_sums(cells, np.ascontiguousarray(paint, np.float32))
        self.cues, clear = None, np.zeros(len(uniq))
        if clues is not None:
            found = cues.table(cells, clues, ink)  # 相邻对按同样的键排序，与 uniq 逐行对应
            self.cues, clear = cues.Tracker(found), found.edge[:, 2]
        for k, item in enumerate(uniq.tolist()):
            lo, hi = item // n, item % n
            band = bands.get((lo, hi))
            if band is None:
                rec = [float(length[k]), float(dam_len[k]), 0.0, {}, float(weak_len[k]), float(clear[k])]
            else:
                rec = [float(length[k]), float(dam_len[k]), float(band[0]), {lo: [float(v) for v in band[1]], hi: [float(v) for v in band[2]]},
                       float(weak_len[k]), float(clear[k])]
            self.adj[lo][hi] = rec
            self.adj[hi][lo] = rec
            self.raw_pairs[(lo, hi)] = (self.step(lo, hi), float(dam_len[k]) / max(float(length[k]), 1.0), float(length[k]))

    # -- 基本量

    def step(self, r: int, s: int) -> float:
        """边界两侧贴边的去纹理图色差（样本太少时退回两块的平均色差）。"""
        rec = self.adj[r][s]
        count = rec[2]
        if count >= 4:
            a, b = rec[3][r], rec[3][s]
            x, y, z = (a[0] - b[0]) / count, (a[1] - b[1]) / count, (a[2] - b[2]) / count
        else:
            a, b, na, nb = self.paint[r], self.paint[s], max(self.area[r], 1.0), max(self.area[s], 1.0)
            x, y, z = a[0] / na - b[0] / nb, a[1] / na - b[1] / nb, a[2] / na - b[2] / nb
        return math.sqrt(x * x + y * y + z * z)

    def merge_de(self, r: int, s: int) -> float:
        """两块原图平均色的色差，a、b 乘 ts_ab_weight。"""
        a, b, na, nb = self.col[r], self.col[s], max(self.area[r], 1.0), max(self.area[s], 1.0)
        x, y, z = a[0] / na - b[0] / nb, a[1] / na - b[1] / nb, a[2] / na - b[2] / nb
        k = self.ab_weight
        return math.sqrt(x * x + k * k * (y * y + z * z))

    def edge_ratio(self, r: int, s: int) -> float:
        """贴边色差 / 平均色差：渐变被切开时远小于 1，真实的边接近或大于 1。"""
        return self.step(r, s) / max(self.merge_de(r, s), 1e-6)

    def material_edge(self, r: int, s: int) -> bool:
        rec = self.adj[r][s]
        return rec[4] >= max(12.0, 0.70 * rec[0])

    def apart(self, r: int, s: int) -> float:
        """综合线索：两块是两样东西的把握（0–1）；没开时为 0。"""
        if self.cues is None:
            return 0.0
        rec = self.adj[r][s]
        return self.cues.odds(r, s, rec[0], rec[1], rec[5], self.step(r, s))

    def _color_key(self, r: int, s: int) -> float:
        de = self.merge_de(r, s)
        if self.material_edge(r, s):
            de += 0.07 * (self.ab_weight - 1.0)
        if self.cues is not None:
            # 综合线索只负责把两样东西分开，不促成合并：把「同一样东西」的小块并得更狠会丢掉鼻子、嘴这类小东西（试过，见 ROADMAP 2j）
            t = min(max((self.apart(r, s) - _CUE_DOUBT) / (_CUE_SURE - _CUE_DOUBT), 0.0), 1.0)
            de += float(self.opts["ts_cue_apart"]) * t * t * (3.0 - 2.0 * t)
        return de if self.walls is None else self.walls.adjust(r, s, de)

    def saliency(self, r: int) -> float:
        return self.sal[r] / max(self.area[r], 1.0)

    def texture(self, r: int) -> float:
        """纹理强度归一到 [0, 1]（ts_tex_lo 以下 0，ts_tex_hi 以上 1）。"""
        o = self.opts
        tex = self.tex[r] / max(self.area[r], 1.0)
        lo, hi = float(o["ts_tex_lo"]), max(float(o["ts_tex_hi"]), float(o["ts_tex_lo"]) + 1e-6)
        return min(max((tex - lo) / (hi - lo), 0.0), 1.0)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def roots(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(self.n)], np.int64)

    def unite(self, r: int, s: int) -> int:
        if len(self.adj[r]) < len(self.adj[s]):
            r, s = s, r
        if self.walls is not None:
            self.walls.unite(r, s, self.area[r], self.area[s])
        self.area[r] += self.area[s]
        self.paint[r] = [x + y for x, y in zip(self.paint[r], self.paint[s])]
        self.col[r] = [x + y for x, y in zip(self.col[r], self.col[s])]
        self.lo[r] = [min(x, y) for x, y in zip(self.lo[r], self.lo[s])]
        self.hi[r] = [max(x, y) for x, y in zip(self.hi[r], self.hi[s])]
        self.sal[r] += self.sal[s]
        self.tex[r] += self.tex[s]
        self.parent[s] = r
        self.alive -= 1
        shared = self.adj[r].pop(s, None)
        if self.cues is not None:
            self.cues.unite(r, s, shared[0] if shared is not None else 0.0)
        for other, item in self.adj[s].items():
            if other == r:
                continue
            self.adj[other].pop(s, None)
            sides = item[3]
            moved = {r: sides[s], other: sides[other]} if sides else {}
            prev = self.adj[r].get(other)
            if prev is None:
                merged = [item[0], item[1], item[2], moved, item[4], item[5]]
            else:
                both = dict(prev[3])
                for key, val in moved.items():
                    both[key] = val if key not in both else [x + y for x, y in zip(both[key], val)]
                merged = [prev[0] + item[0], prev[1] + item[1], prev[2] + item[2], both, prev[4] + item[4], prev[5] + item[5]]
            self.adj[r][other] = merged
            self.adj[other][r] = merged
        self.adj[s] = {}
        self.version[r] += 1
        self.version[s] += 1
        return r

    def links(self) -> dict:
        """原始格子之间的邻接（material 的流域邻接格式）：{(lo, hi): (近边带色差, 线稿比例, 长度)}。"""
        return dict(self.raw_pairs)

    def _greedy(self, key_of, limit: float, allowed=None) -> None:
        """按键从小到大合并相邻两块（键在 limit 以下才并），每次合并后重算新块与邻居的键。allowed(r, s) 为假的跳过。"""
        heap = []
        for r in range(self.n):
            if self.parent[r] != r:
                continue
            for s in self.adj[r]:
                if r < s:
                    heap.append((key_of(r, s), r, s, self.version[r], self.version[s]))
        heapq.heapify(heap)
        while heap:
            key, r, s, vr, vs = heapq.heappop(heap)
            if key >= limit:
                break
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            if allowed is not None and not allowed(r, s):
                continue
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                heapq.heappush(heap, (key_of(keep, other), keep, other, self.version[keep], self.version[other]))

    # -- 去色带

    def _band_key(self, r: int, s: int) -> float:
        """贴边色差 / ts_band_orig（纹理区按两块里纹理较弱的一块放宽）；小于 1 说明边界上没有真实的边。"""
        scale = 1.0 + float(self.opts["ts_tex_band"]) * min(self.texture(r), self.texture(s))
        return self.step(r, s) / max(float(self.opts["ts_band_orig"]) * scale, 1e-9)

    def _band_fits(self, r: int, s: int) -> bool:
        """并完之后一块里各格子平均色的跨度不超过 ts_band_span（整块涂平均色仍不失真）。"""
        if self.material_edge(r, s) or self.apart(r, s) > _CUE_SURE or (self.walls is not None and not self.walls.same(r, s)):
            return False
        x, y, z = (max(a, b) - min(c, d) for a, b, c, d in zip(self.hi[r], self.hi[s], self.lo[r], self.lo[s]))
        return math.sqrt(x * x + y * y + z * z) <= float(self.opts["ts_band_span"])

    def merge_bands(self) -> None:
        if float(self.opts["ts_band_orig"]) <= 0:
            return
        self._greedy(self._band_key, 1.0, self._band_fits)

    # -- 按颜色

    def merge_color(self) -> None:
        """相邻两块原图平均色的色差（merge_de）不到 ts_merge 就并，从最近的一对开始，合并后更新平均色。"""
        if float(self.opts["ts_merge"]) <= 0:
            return
        self._greedy(self._color_key, float(self.opts["ts_merge"]) + 1e-12)

    # -- 碎块

    def need(self, r: int) -> float:
        """碎块门槛：ts_speck × 画布，纹理区按纹理强度放大到至多 1 + ts_texture 倍（织物、毛、岩石不碎成点）。"""
        base = float(self.opts["ts_speck"]) * self.total * (1.0 + float(self.opts["ts_texture"]) * self.texture(r))
        if self.walls is None:
            return base
        # 物体的最后一块不并掉（瞳孔、纽扣）；背景物体里的碎块门槛放大
        return 0.0 if self.walls.last(r) else base * float(self.walls.speck[self.walls.owner[r]])

    def _absorber(self, r: int) -> int | None:
        best, best_cost = None, math.inf
        perim = sum(rec[0] for rec in self.adj[r].values())
        for other, rec in self.adj[r].items():
            cost = self._color_key(r, other) / math.sqrt(rec[0] / max(perim, 1.0) + 0.05)
            if cost < best_cost:
                best, best_cost = other, cost
        return best

    def merge_specks(self) -> None:
        heap = [(self.area[r], r, 0) for r in range(self.n) if self.parent[r] == r]
        heapq.heapify(heap)
        largest = float(self.opts["ts_speck"]) * self.total * (1.0 + float(self.opts["ts_texture"]))
        if self.walls is not None:
            largest *= float(self.walls.speck.max())
        while heap:
            area, r, ver = heapq.heappop(heap)
            if self.parent[r] != r or ver != self.version[r]:
                continue
            if area >= largest:
                break
            if area >= self.need(r):
                continue
            other = self._absorber(r)
            if other is None:
                continue
            keep = self.unite(r, other)
            heapq.heappush(heap, (self.area[keep], keep, self.version[keep]))

    # -- 上限

    def _cap_cost(self, r: int, s: int) -> float:
        ar, as_ = self.area[r], self.area[s]
        hm = ar * as_ / max(ar + as_, 1.0)
        sal = max(self.saliency(r), self.saliency(s))
        rec = self.adj[r][s]
        lined = rec[1] / max(rec[0], 1.0)
        de = self._color_key(r, s)
        return de * de * math.sqrt(hm) * (1.0 + float(self.opts["ts_cap_sal"]) * sal) * (1.0 + float(self.opts["ts_cap_ink"]) * lined)

    def merge_cap(self, target: int) -> None:
        """多于 target 块时按代价从小到大合并到 target 块（主体上的块、线稿压着的边界贵）。"""
        if self.alive <= target:
            return
        heap = []
        for r in range(self.n):
            if self.parent[r] != r:
                continue
            for s in self.adj[r]:
                if r < s:
                    heap.append((self._cap_cost(r, s), r, s, self.version[r], self.version[s]))
        heapq.heapify(heap)
        while heap and self.alive > target:
            _c, r, s, vr, vs = heapq.heappop(heap)
            if self.parent[r] != r or self.parent[s] != s or vr != self.version[r] or vs != self.version[s]:
                continue
            keep = self.unite(r, s)
            for other in self.adj[keep]:
                heapq.heappush(heap, (self._cap_cost(keep, other), keep, other, self.version[keep], self.version[other]))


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
