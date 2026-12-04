"""固有色分区（E-2）与明暗分档（E-3）。

- 一：区域模型改为「分片仿射、限斜率」：区域内每个通道可以是一片平缓的平面 v ≈ v̄ + g·(p − p̄)，
  合并代价是仿射拟合残差平方和的增量。平滑渐变几乎免费并掉，阶跃因斜率封顶仍要付全价。
  矩（Σ1、Σx、Σy、Σxx、Σxy、Σyy，每通道 Σv、Σxv、Σyv、Σvv）可加，合并 O(1)。
  稠密流域、流域颜色二分、线稿保护、发灰项、强边 / 堤坝系数、主体权重都沿用 rd_partition。
- 二：同一材质的受光 / 背光：相邻两块在线性 RGB 下暗侧 ≈ 亮侧 × 一个比例（三通道都更暗、比例相近、
  沿边界一致），且亮侧是彩色的，就视为同一材质，边界记为阴影边。两侧都近中性时色度不带信息，不并。
- 三：每个材质区域内最多 shade_levels 块阴影：流域对数明度加权二分，明暗差、面积占比够大，
  暗部取最大的连通一块，作为材质的子区域。
- 四：误差停止（加钳制），而不是固定块数；合并树在几个块数上的切面作为多层级预览。
- 四（E-7）：线稿闭合分区。阶段二线稿用困球填充封住缺口、围成格子；按颜色分好的区域里被线稿隔开、
  原图上又看得出边的几部分切开，各自成为一种材质（颜色太近、按颜色并掉的东西由线稿来分），见 stage3/linecells.py。
- 暗部：合并代价按两块所在亮度带的相对对比度计（暗对暗的差别不再因为绝对色差小而白送）；
  给了原图时，暗部亮度带里的统计改用原图（阶段一去纹理会把暗部低对比的结构抹平）。
- 阴影检验是保守的：线稿支持的闭合边界、暗侧比亮侧大很多的不算阴影；近中性表面的投射阴影要有正面证据
  （同一片暗区对几种不同表面的光照比一致，或在材质边上被切开的两块各自对两侧表面的比例一致）。
"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np

from color_space import oklab_to_srgb, srgb_to_linear
from multiband import luminance_weights
from stage3 import detail, linecells, texture
from stage3.edge_routing import lab_to_hex
from stage3.rd_partition import RD_DEFAULTS, _overseg, _relabel
from stage3.recursive_ucm import _paint

# shade_levels 每个材质最多几块阴影（0 纯固有色）；mt_seed_regions 先按 Ward 代价合到这么多块（去噪点和纹理）。
# 之后是自适应的停止准则（块数随画面复杂度变化）：合并代价除以 hm^p·T^(1-p)（hm 为两块的 Ward 质量因子，T 全图权重，
# p = mt_size_power），即「单位面积的失真增量」再按大小放宽：p=0 是纯 Ward（小块先并），p=1 与大小无关；
# 队首代价超过 mt_rate × (本图色彩离散度/参照值)^mt_rate_rel 就停（不少于 mt_min_regions）。主体度通过权重进入 hm。
# mt_speck 斑点：面积不到画布这么多的块先并给代价最低的邻居，主体度 s 处门槛除以 1 + mt_speck_sal·s；
# 仍多于 mt_max_regions 时按 Ward 代价钳到上限；mt_max_shapes 材质加阴影的总块数上限；mt_rate 为 0 时直接钳到上限；
# mt_slope_l / mt_slope_ab 明度、色度平面的斜率上限（每个对角线长度的 OKLab 变化），mt_ridge 斜率的岭罚
# （以对角线²计的长度尺度：比它小的区域基本拿不到斜率）；mt_refine 边界流域改投轮数；
# mt_contrast 边界两侧近边带的色差低于它时合并代价按 (色差/它)² 打折，不低于 mt_contrast_floor（没有真实边缘的边界便宜）；
# mt_jump 边界跳变项的系数（近边带色差按局部 Ward 代价计，堵住「一片斜平面连起两种颜色」）；
# mt_shadow_step 阴影边的最小对数光照比，mt_shadow_hue 两侧色相角的最大差（度），mt_shadow_sat 两侧 C/L 之比的容差倍数，
# mt_shadow_agree 沿边界样本里三通道都更暗的最低比例，mt_neutral 近中性的彩度门槛；
# mt_shade_step 阴影块与受光部的最小对数明度差，mt_shade_min 阴影块的最小面积占比，
# mt_shade_area 可以分阴影的材质的最小面积（占画布）；mt_shade_bimodal 大津二分的类间方差占总方差的最低比例
# （均匀分布 0.75、正态 0.64，明显双峰才接近 1）；mt_shade_fit 由几块细区域组成的材质分阴影时，明度离所在一档的代表
# 超过 mt_shade_fit × mt_shade_step 的细区域保留为独立材质（0 关闭）。
# mt_rel_ref / mt_rel_c 相对对比度：两块中较亮者的明度 A 低于 mt_rel_ref 时，合并代价（含近边带跳变）按
# ((mt_rel_ref+c)/(A+c))² 放大（韦伯式，暗部的差别按它所在的亮度带衡量；0 关闭）；
# mt_shadow_dam 共享边界落在线稿上的比例达到它就不算阴影边（闭合的物体轮廓）；mt_shadow_area 暗侧面积超过亮侧的这么多倍不并；
# mt_cast_tol 近中性投射阴影：各边对数光照比的容差（0 关闭），mt_cast_chroma 暗侧彩度上限，
# mt_cast_share 同一比例的边占暗区全部「更暗」边界的最低比例；
# mt_raw 给了原图时，合并统计在暗部亮度带里改用原图（高斯 σ，0 关闭），mt_raw_band 为 0 时全图都用原图。
MT_DEFAULTS = {
    "shade_levels": 1,
    "mt_size_power": 0.25,
    "mt_rate": 0.001,
    "mt_rate_rel": 1.0,
    "mt_speck": 0.0003,
    "mt_speck_sal": 2.0,
    "mt_min_regions": 2,
    "mt_seed_regions": 600,
    "mt_max_regions": 80,
    "mt_max_shapes": 100,
    "mt_slope_l": 0.5,
    "mt_slope_ab": 0.15,
    "mt_ridge": 0.0004,
    "mt_refine": 3,
    "mt_contrast": 0.04,
    "mt_contrast_floor": 0.05,
    "mt_jump": 1.0,
    "mt_shadow_step": 0.1,
    "mt_shadow_hue": 12.0,
    "mt_shadow_sat": 1.35,
    "mt_shadow_agree": 0.6,
    "mt_neutral": 0.04,
    "mt_shade_step": 0.18,
    "mt_shade_min": 0.1,
    "mt_shade_bimodal": 0.8,
    "mt_shade_area": 0.004,
    "mt_shade_fit": 1.0,
    "mt_rel_ref": 0.0,
    "mt_rel_c": 0.05,
    "mt_shadow_dam": 0.9,
    "mt_shadow_area": 4.0,
    "mt_cast_tol": 0.15,
    "mt_cast_chroma": 0.06,
    "mt_cast_share": 0.6,
    "mt_raw": 0.0,
    "mt_raw_band": 1.0,
    # 纹理线索（E-6），参数见 stage3/texture.py
    **texture.TX_DEFAULTS,
    # 细节层（F-1，两轮提取的第二轮），参数见 stage3/detail.py；dt_levels=0（默认）关闭
    **detail.DT_DEFAULTS,
    # 线稿闭合分区（E-7），参数见 stage3/linecells.py；lc_ball=0（默认）关闭
    **linecells.LC_DEFAULTS,
}

_LEVELS = (20, 5)
_SPREAD_REF = 0.04  # 色彩离散度（OKLab 各通道方差之和）的参照值，约为样张的中位数
_SPREAD_RANGE = (0.25, 4.0)  # 折算倍数的上下限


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
    """paint_lab / paint_raw：影调校正（stage3/tone.py）时传入的原图（去纹理图 / 原图，未校正），
    这时 lab / raw_lab 是校正过的分析用副本：合并、阴影块、细节在分析副本上判断；区域、细节的颜色，
    以及按线性光照比的阴影检验（受光 / 背光的物理比例，非线性的影调曲线会破坏它）都用原图。不给时与之前逐位相同。"""
    opts = {**RD_DEFAULTS, **MT_DEFAULTS}
    opts.update({key: params[key] for key in opts if key in params})
    lab = np.ascontiguousarray(lab, dtype=np.float32)
    saliency = np.clip(np.asarray(saliency, dtype=np.float32), 0.0, 1.0)
    if saliency.shape[:2] != lab.shape[:2]:
        saliency = cv2.resize(saliency, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)
    split = float(opts["rd_split"])
    token = None
    if cache_token is not None:
        token = (*cache_token, int(opts["rd_seeds"]), round(float(opts["rd_edge_light"]), 4), round(split, 4))
    heavy = _overseg(lab, saliency, dams, params, energy_norm, int(opts["rd_seeds"]), float(opts["rd_edge_light"]), token, split)
    basins = heavy["labels"]
    count = int(basins.max()) + 1
    weight = (float(opts["rd_sal_floor"]) + saliency).astype(np.float64)
    feat = lab
    if raw_lab is not None and float(opts["mt_raw"]) > 0:
        # 合并统计改用轻度平滑的原图：去纹理会把暗部低对比的结构（盾面、盔甲）抹进背景。
        raw = cv2.GaussianBlur(np.asarray(raw_lab, np.float32), (0, 0), float(opts["mt_raw"]))
        if raw.shape[:2] != lab.shape[:2]:
            raw = cv2.resize(raw, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_AREA)
        if float(opts["mt_raw_band"]) > 0:
            # 只在暗部亮度带里用原图（阶段一的暗部 / 中调 / 高光窗，按本图明度分位数定）。
            shadow = luminance_weights(lab[..., 0], {})["shadow"][..., None]
            feat = (shadow * raw + (1.0 - shadow) * lab).astype(np.float32)
        else:
            feat = raw
    bands = _band_sums(basins, feat)
    tex_hist = None
    plab = lab if paint_lab is None else np.ascontiguousarray(paint_lab, dtype=np.float32)
    praw = raw_lab if paint_lab is None else paint_raw
    if texture.enabled(opts):
        # 纹理取自原图（去纹理的图里纹样已被抹掉）；没给原图时退回去纹理的图。纹理门槛按原图标定，不用校正过的副本。
        source = plab
        if praw is not None:
            source = np.asarray(praw, np.float32)
            if source.shape[:2] != lab.shape[:2]:
                source = cv2.resize(source, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_AREA)
        tex_hist = texture.histograms(basins, texture.fields(source, opts))
    tree = _AffineTree(basins, feat, weight, heavy["links"], opts, bands, tex_hist)
    # 细层级：Ward 去噪到 mt_seed_regions；斑点先并；再按单位面积的失真增量停止（块数随画面变化）。
    tree.merge_to(int(opts["mt_seed_regions"]))
    if float(opts["mt_rate"]) > 0:
        tree.normalize(speck=float(opts["mt_speck"]), speck_sal=float(opts["mt_speck_sal"]))
        # 门槛按本图的色彩离散度折算（对比度适应：低调、灰暗的画面里，同样的色差更显眼）；适应有限度，
        # 近乎单色的画面不会因此把缓渐变切成色带。
        spread = float(lab.reshape(-1, lab.shape[2]).var(axis=0).sum()) / _SPREAD_REF
        spread = min(max(spread, _SPREAD_RANGE[0]), _SPREAD_RANGE[1])
        tree.merge_to(int(opts["mt_min_regions"]), float(opts["mt_rate"]) * spread ** float(opts["mt_rate_rel"]))
    # 仍多于上限时按 Ward 代价强制合并（大块不会因为「可分辨度」排在前面而被并掉）。
    tree.normalize(False)
    tree.merge_to(int(opts["mt_max_regions"]))
    fine_root = tree.roots()
    fine_rms = math.sqrt(max(tree.sse, 0.0) / max(tree.total, 1e-9))
    if int(opts["mt_refine"]) > 0:
        fine_root = _refine(fine_root, tree, heavy["links"], int(opts["mt_refine"]))
    levels = {"fine": _relabel(fine_root)}
    for size in _LEVELS:
        tree.merge_to(size)
        levels[str(size)] = _relabel(tree.roots())
    fine = levels["fine"]
    fine_n = int(fine.max()) + 1
    fine_px = fine[basins]
    # 二：受光 / 背光并成同一材质。
    rgb_lin = _linear(plab)
    cross = _cross(fine_px, rgb_lin, plab)
    stats = _region_stats(plab, fine_px, fine_n)
    group, evidence = _shadow_groups(fine_n, cross, stats, opts, _pair_dams(fine, heavy["links"]))
    # 三：每个材质里分出阴影块。
    final_of_basin, kinds, parents, levels_of = _shade_parts(fine, group, basins, lab, heavy["links"], opts)
    # 四：线稿闭合分区（E-7）：被线稿围住（允许有缺口）的格子；按颜色分好的区域里被线隔开的几部分切开，
    # 切出来的部分各自成为一种材质（见 stage3/linecells.py）。颜色已经分开的地方本来就是不同区域，不受影响
    cells = linecells.analyse(lab.shape[:2], dams, opts)
    if cells is not None:
        w0 = np.maximum(tree.mom0[:, 0], 1e-12)
        mean0 = tree.mom0[:, [6 + 4 * c for c in range(len(tree.caps))]] / w0[:, None] / tree.scale[None, :]
        b_area = np.bincount(basins.ravel(), minlength=len(fine)).astype(np.float64)
        b_sal = np.bincount(basins.ravel(), weights=saliency.ravel().astype(np.float64), minlength=len(fine)) / np.maximum(b_area, 1.0)
        final_of_basin = linecells.split(final_of_basin, linecells.basin_cells(basins, cells["cells"]), cells["walled"], heavy["links"],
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
    # 五：第二轮（细节层）：平涂与原图差得多、成片的地方挖成细节，叠在所属色块上（见 stage3/detail.py）
    final, colors, kinds, parents, levels_of, layers = detail.carve(final, colors, lab, raw_lab, saliency, kinds, parents, levels_of, opts, dams,
                                                                    paint=paint)
    region_n = len(colors)
    area = np.bincount(final.ravel(), minlength=region_n).astype(np.float64)
    smean = np.bincount(final.ravel(), weights=saliency.ravel().astype(np.float64), minlength=region_n) / np.maximum(area, 1.0)
    # 投射阴影的其余几条边（阴影落在另一种材质上）：区域不并，边界类型仍记为阴影边。
    fine_final = np.bincount(fine * region_n + final_of_basin, weights=np.ones(len(fine)), minlength=fine_n * region_n)
    fine_final = fine_final.reshape(fine_n, region_n).argmax(axis=1)
    cast_edges = {
        (int(min(fine_final[ev["a"]], fine_final[ev["b"]])), int(max(fine_final[ev["a"]], fine_final[ev["b"]])))
        for ev in evidence
        if ev.get("cast")
    }
    extraction = _describe(plab, rgb_lin, final, region_n, colors, area, smean, kinds, parents, levels_of, opts, cast_edges, layers)
    extraction["fine_regions"] = fine_n
    if cells is not None:
        # 线支持：每对相邻区域的共享边界贴着墙的比例；达到 lc_line 的边记为有线支持（两侧同色也描线，见 stage3/outline.py）
        linecells.mark_boundaries(extraction["boundaries"], final, cells["walls"], opts)
        extraction["line_cells"] = int(cells["cells"].max()) + 1
    if tex_hist is not None:
        # 每个最终区域的纹理强度（细、中、粗三个尺度，0 为无纹理），记在区域信息里供绘制层（如纹样规整）使用。
        per_region = np.zeros((region_n, tex_hist.shape[1]), np.float64)
        np.add.at(per_region, final_of_basin, tex_hist)
        for item, row in zip(extraction["regions"], texture.describe(per_region, opts)):
            item["texture"] = [round(float(value), 3) for value in row]
    extraction["fine_rms"] = round(fine_rms, 5)
    extraction["shadow_links"] = evidence
    previews = {
        "p0": heavy["p0_rgb"],
        "l0": _paint(levels["20"][basins], _means(plab, levels["20"][basins], int(levels["20"].max()) + 1)),
        "l1": _paint(final, colors),
        "level_5": _paint(levels["5"][basins], _means(plab, levels["5"][basins], int(levels["5"].max()) + 1)),
        "level_20": _paint(levels["20"][basins], _means(plab, levels["20"][basins], int(levels["20"].max()) + 1)),
        "level_fine": _paint(fine_px, _means(plab, fine_px, fine_n)),
        # 纯固有色：阴影块涂成所属材质的颜色（材质的标签就是它自己受光部的标签）
        "materials": _paint(np.asarray(parents, np.int32)[final], colors),
        "boundaries": _boundary_preview(final, colors, extraction["boundaries"]),
    }
    if cells is not None:
        previews["line_cells"] = linecells.preview(cells, _paint(final, colors))
    return _pack(final, colors, area, smean, previews, count, extraction)


# ---------------------------------------------------------------------------
# 一：分片仿射、限斜率的合并树


def _moments(basins: np.ndarray, lab: np.ndarray, weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    height, width = basins.shape
    diag = math.hypot(height, width)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    x = (xx - 0.5 * (width - 1)) / diag
    y = (yy - 0.5 * (height - 1)) / diag
    flat = basins.ravel()
    count = int(flat.max()) + 1
    w = weight.astype(np.float64)
    cols = [w, w * x, w * y, w * x * x, w * x * y, w * y * y]
    for c in range(lab.shape[2]):
        v = lab[..., c].astype(np.float64) * float(scale[c])
        cols += [w * v, w * x * v, w * y * v, w * v * v]
    return np.stack([np.bincount(flat, weights=col.ravel(), minlength=count) for col in cols], axis=1)


def _band_sums(basins: np.ndarray, lab: np.ndarray, step: int = 3) -> dict:
    """每条流域边界两侧近边带（距边界约 step 像素）的 OKLab 和：{(lo, hi): (样本数, lo 侧和, hi 侧和)}。"""
    count = int(basins.max()) + 1
    gap = 2 * step
    keys, lo_vals, hi_vals = [], [], []
    for axis in (0, 1):
        if basins.shape[axis] <= gap:
            continue
        if axis == 0:
            a, b, mid = basins[:-gap, :], basins[gap:, :], basins[step:-step, :]
            ka, kb = lab[:-gap, :], lab[gap:, :]
        else:
            a, b, mid = basins[:, :-gap], basins[:, gap:], basins[:, step:-step]
            ka, kb = lab[:, :-gap], lab[:, gap:]
        mask = (a != b) & ((mid == a) | (mid == b))
        aa = a[mask].astype(np.int64)
        bb = b[mask].astype(np.int64)
        flip = (aa > bb)[:, None]
        va, vb = ka[mask].astype(np.float64), kb[mask].astype(np.float64)
        keys.append(np.minimum(aa, bb) * count + np.maximum(aa, bb))
        lo_vals.append(np.where(flip, vb, va))
        hi_vals.append(np.where(flip, va, vb))
    if not keys:
        return {}
    key = np.concatenate(keys)
    lo_v = np.concatenate(lo_vals)
    hi_v = np.concatenate(hi_vals)
    uniq, inverse = np.unique(key, return_inverse=True)
    n = np.bincount(inverse).astype(np.float64)
    lo_s = np.stack([np.bincount(inverse, weights=lo_v[:, c]) for c in range(lo_v.shape[1])], axis=1)
    hi_s = np.stack([np.bincount(inverse, weights=hi_v[:, c]) for c in range(lo_v.shape[1])], axis=1)
    out = {}
    for index, item in enumerate(uniq.tolist()):
        out[(item // count, item % count)] = (float(n[index]), lo_s[index].tolist(), hi_s[index].tolist())
    return out


def _resid(m, ridge: float, caps) -> float:
    """限斜率仿射拟合的残差平方和（含岭罚）。热路径，纯 Python 浮点。"""
    w = m[0]
    if w <= 1e-12:
        return 0.0
    mx = m[1] / w
    my = m[2] / w
    rid = ridge * w
    axx = m[3] - w * mx * mx + rid
    axy = m[4] - w * mx * my
    ayy = m[5] - w * my * my + rid
    det = axx * ayy - axy * axy
    if det <= 1e-30:
        det = 1e-30
    total = 0.0
    for c in range(len(caps)):
        base = 6 + 4 * c
        sv = m[base]
        rx = m[base + 1] - mx * sv
        ry = m[base + 2] - my * sv
        s = m[base + 3] - sv * sv / w
        gx = (ayy * rx - axy * ry) / det
        gy = (axx * ry - axy * rx) / det
        cap = caps[c]
        g2 = gx * gx + gy * gy
        if g2 > cap * cap:
            f = cap / math.sqrt(g2)
            gx *= f
            gy *= f
        j = s - 2.0 * (gx * rx + gy * ry) + gx * gx * axx + 2.0 * gx * gy * axy + gy * gy * ayy
        if j > 0.0:
            total += j
    return total


def _plane(m, ridge: float, caps):
    """区域的仿射平面：(均值, 斜率 gx, gy, 质心)，每通道一组。"""
    w = max(m[0], 1e-12)
    mx = m[1] / w
    my = m[2] / w
    rid = ridge * w
    axx = m[3] - w * mx * mx + rid
    axy = m[4] - w * mx * my
    ayy = m[5] - w * my * my + rid
    det = max(axx * ayy - axy * axy, 1e-30)
    out = []
    for c in range(len(caps)):
        base = 6 + 4 * c
        sv = m[base]
        rx = m[base + 1] - mx * sv
        ry = m[base + 2] - my * sv
        gx = (ayy * rx - axy * ry) / det
        gy = (axx * ry - axy * rx) / det
        g2 = gx * gx + gy * gy
        if g2 > caps[c] * caps[c]:
            f = caps[c] / math.sqrt(g2)
            gx *= f
            gy *= f
        out.append((sv / w, gx, gy))
    return out, mx, my


class _AffineTree:
    """仿射 Ward 合并。边记录长度、强度×长度、堤坝×长度；另记每块的面积、周长和落在堤坝上的周长（线稿保护用）。"""

    def __init__(self, basins, lab, weight, links, opts, bands=None, tex_hist=None):
        count = int(basins.max()) + 1
        self.n = count
        # 纹理线索：每块的 log 能量直方图（可加）和由它算出的各尺度纹理强度
        self.tex_opts = opts
        self.tex_edge = float(opts["mt_tex_edge"])
        self.tex_hist = None if tex_hist is None else np.array(tex_hist, np.float64)
        self.tex_t = None if tex_hist is None else texture.describe(self.tex_hist, opts).tolist()
        self.scale = np.array([float(opts["rd_light"])] + [1.0] * (lab.shape[2] - 1), np.float64)
        self.mom0 = _moments(basins, lab, weight, self.scale)
        self.mom = [list(row) for row in self.mom0.tolist()]
        self.ridge = float(opts["mt_ridge"])
        self.caps = (
            float(opts["mt_slope_l"]) * float(self.scale[0]),
            float(opts["mt_slope_ab"]),
            float(opts["mt_slope_ab"]),
        ) + (float(opts["mt_slope_ab"]),) * (lab.shape[2] - 3)
        self.res = [_resid(row, self.ridge, self.caps) for row in self.mom]
        self.sse = float(sum(self.res))
        self.total = float(self.mom0[:, 0].sum())
        self.area = np.bincount(basins.ravel(), minlength=count).astype(np.float64)
        self.total_area = float(self.area.sum())
        self.edge_k = float(opts["rd_edge"])
        self.dam_k = float(opts["rd_dam"])
        self.mud = float(opts["rd_mud"])
        self.veto = float(opts["rd_veto"])
        self.veto_dam = float(opts["rd_veto_dam"])
        self.veto_de2 = float(opts["rd_veto_de"]) ** 2
        self.veto_enclose = float(opts["rd_veto_enclose"])
        self.veto_elong = float(opts["rd_veto_elong"])
        self.contrast = float(opts["mt_contrast"])
        self.floor = float(opts["mt_contrast_floor"])
        self.jump = float(opts["mt_jump"])
        self.light = float(self.scale[0])
        self.rel_ref = float(opts["mt_rel_ref"])
        self.rel_c = float(opts["mt_rel_c"])
        self.parent = np.arange(count, dtype=np.int32)
        self.alive = count
        self.version = np.zeros(count, np.int64)
        self.adj: list[dict[int, list]] = [dict() for _ in range(count)]
        self.perim = np.zeros(count, np.float64)
        self.dam_len = np.zeros(count, np.float64)
        bands = bands or {}
        for (left, right), (strength, dam, length) in links.items():
            # [长度, 强度×长度, 堤坝×长度, 近边带样本数, {块: 近边带 OKLab 和}]
            band = bands.get((left, right))
            if band is None:
                item = [float(length), float(strength) * float(length), float(dam) * float(length), 0.0, {}]
            else:
                item = [float(length), float(strength) * float(length), float(dam) * float(length), band[0], {left: band[1], right: band[2]}]
            self.adj[left][right] = item
            self.adj[right][left] = item
            for side in (left, right):
                self.perim[side] += item[0]
                self.dam_len[side] += item[2]
        self.normalized = False
        self.size_power = float(opts["mt_size_power"])
        self.sal_floor = float(opts["rd_sal_floor"])
        self.speck = 0.0
        self.speck_sal = 0.0
        self.heap: list[tuple[float, int, int, int, int]] = []
        for left in range(count):
            for right in self.adj[left]:
                if left < right:
                    self._push(left, right)

    def _mean(self, index: int):
        m = self.mom[index]
        w = max(m[0], 1e-12)
        return m[6] / w, m[10] / w, m[14] / w, m[0]

    def gain(self, left: int, right: int) -> float:
        both = [a + b for a, b in zip(self.mom[left], self.mom[right])]
        return max(_resid(both, self.ridge, self.caps) - self.res[left] - self.res[right], 0.0)

    def price(self, left: int, right: int) -> float:
        length, strength_sum, dam_sum = self.adj[left][right][:3]
        strength = strength_sum / max(length, 1e-6)
        dam = dam_sum / max(length, 1e-6)
        keep = 1.0 + self.edge_k * strength + self.dam_k * dam
        l_l, a_l, b_l, m_l = self._mean(left)
        l_r, a_r, b_r, m_r = self._mean(right)
        dist2 = (l_l - l_r) ** 2 + (a_l - a_r) ** 2 + (b_l - b_r) ** 2
        if self.veto > 0 and dam >= self.veto_dam and dist2 >= self.veto_de2 and self._outlined(left, right, m_l, m_r):
            keep += self.veto
        jump2 = self._jump2(left, right)
        rel = self._relative(l_l, l_r)
        if jump2 is not None:
            jump2 *= rel
        cost = self.gain(left, right) * rel * self._discount(jump2)
        if self.jump > 0:
            # 边界跳变项：仿射平面能「解释」一个阶跃（沿渐变方向把相邻的另一种颜色也连上），
            # 但边界两侧贴边的颜色仍然不同；按局部 Ward 代价 h·跳变² 计。
            both = max(m_l + m_r, 1e-9)
            cost += self.jump * (m_l * m_r / both) * (dist2 * rel if jump2 is None else jump2)
        if self.mud > 0:
            both = max(m_l + m_r, 1e-9)
            mixed = math.hypot((a_l * m_l + a_r * m_r) / both, (b_l * m_l + b_r * m_r) / both)
            loss = (math.hypot(a_l, b_l) * m_l + math.hypot(a_r, b_r) * m_r) / both - mixed
            cost += self.mud * both * loss * loss
        if self.tex_t is not None:
            # 纹理线索：纹理相近（且两边都有纹理）时颜色部分打折；纹理明显不同时加一项按 Ward 质量计的纹理代价。
            share, excess2 = texture.terms(self.tex_t[left], self.tex_t[right], dist2, self.tex_opts)
            if excess2 > 0.0 and self.tex_edge > 0:
                # 纹理不同只在有真实边缘的边界上算数：纹理强弱渐变（景深、运动模糊）的地方没有边，切开只会多出假轮廓。
                excess2 *= min(1.0, strength / self.tex_edge)
            if share != 1.0 or excess2 > 0.0:
                cost = cost * share + (m_l * m_r / max(m_l + m_r, 1e-9)) * excess2
        return cost * keep

    def _relative(self, l_l: float, l_r: float) -> float:
        """相对对比度：色差按两块所在的明度水平折算（韦伯式，ΔE/(A+c)），A 取两块明度的较大者；
        A 不低于 mt_rel_ref 时为 1（中、亮调不变），越暗放大越多。返回色差²的倍数。"""
        if self.rel_ref <= 0:
            return 1.0
        level = max(l_l, l_r) / max(self.light, 1e-9)
        if level >= self.rel_ref:
            return 1.0
        ratio = (self.rel_ref + self.rel_c) / (max(level, 0.0) + self.rel_c)
        return ratio * ratio

    def _jump2(self, left: int, right: int) -> float | None:
        """边界两侧近边带（各约 3 像素）均值的色差²；没有样本时返回 None。"""
        item = self.adj[left][right]
        n = item[3]
        if n < 4:
            return None
        s_l = item[4][left]
        s_r = item[4][right]
        d_l = (s_l[0] - s_r[0]) / n * self.light
        total = d_l * d_l
        for c in range(1, len(s_l)):
            d = (s_l[c] - s_r[c]) / n
            total += d * d
        return total

    def _discount(self, jump2: float | None) -> float:
        """近边带色差小于 mt_contrast 时打折：两块之间没有真实边缘，多半是同一片渐变。"""
        if self.contrast <= 0 or jump2 is None:
            return 1.0
        return min(1.0, max(self.floor, jump2 / (self.contrast * self.contrast)))

    def _outlined(self, left: int, right: int, m_l: float, m_r: float) -> bool:
        small = left if m_l <= m_r else right
        perim = max(self.perim[small], 1e-6)
        if perim * perim < self.veto_elong * 4.0 * np.pi * max(self.area[small], 1.0):
            return False
        return self.dam_len[small] >= self.veto_enclose * perim

    def _push(self, left: int, right: int) -> None:
        price = self.price(left, right)
        if self.normalized:
            m_l, m_r = self.mom[left][0], self.mom[right][0]
            price /= max(m_l * m_r / max(m_l + m_r, 1e-12), 1e-12) ** self.size_power * self.total ** (1.0 - self.size_power)
            if self.speck > 0 and self._is_speck(left if self.area[left] <= self.area[right] else right):
                price -= 1e12
        heapq.heappush(self.heap, (price, left, right, int(self.version[left]), int(self.version[right])))

    def _is_speck(self, index: int) -> bool:
        """面积不到 speck（占画布）的块；主体度高处门槛按 1/(1+speck_sal·主体度) 降低。"""
        sal = max(self.mom[index][0] / max(self.area[index], 1.0) - self.sal_floor, 0.0)
        return self.area[index] < self.speck * self.total_area / (1.0 + self.speck_sal * sal)

    def normalize(self, on: bool = True, speck: float = 0.0, speck_sal: float = 0.0) -> None:
        """on 时代价除以 hm^p·T^(1-p)（hm 为 Ward 质量因子 m_l·m_r/(m_l+m_r)，T 为全图权重；p=1 与大小无关，
        p=0 为单位面积的 Ward 代价）；speck > 0 时斑点先并给代价最低的邻居。否则回到 Ward 代价。"""
        self.normalized = on
        self.speck = speck if on else 0.0
        self.speck_sal = speck_sal
        self.heap = []
        for left in range(self.n):
            if self.parent[left] != left:
                continue
            for right in self.adj[left]:
                if left < right:
                    self._push(left, right)

    def merge_to(self, target: int, limit: float = 0.0) -> None:
        """合并到 target 块；limit > 0 时队首代价超过它便停下。"""
        target = max(1, int(target))
        while self.alive > target and self.heap:
            item = heapq.heappop(self.heap)
            price, left, right, v_left, v_right = item
            if v_left != self.version[left] or v_right != self.version[right]:
                continue
            if self.parent[left] != left or self.parent[right] != right:
                continue
            if limit > 0 and price > limit:
                heapq.heappush(self.heap, item)
                return
            gain = self.gain(left, right)
            self.sse += gain
            self._unite(left, right)

    def _unite(self, left: int, right: int) -> None:
        if len(self.adj[left]) < len(self.adj[right]):
            left, right = right, left
        self.mom[left] = [a + b for a, b in zip(self.mom[left], self.mom[right])]
        self.res[left] = _resid(self.mom[left], self.ridge, self.caps)
        self.area[left] += self.area[right]
        if self.tex_hist is not None:
            self.tex_hist[left] += self.tex_hist[right]
            self.tex_t[left] = texture.describe(self.tex_hist[left], self.tex_opts)[0].tolist()
        shared = self.adj[left].get(right)
        if shared is not None:
            self.perim[left] += self.perim[right] - 2.0 * shared[0]
            self.dam_len[left] += self.dam_len[right] - 2.0 * shared[2]
        self.parent[right] = left
        self.alive -= 1
        self.adj[left].pop(right, None)
        for other, item in self.adj[right].items():
            if other == left:
                continue
            self.adj[other].pop(right, None)
            prev = self.adj[left].get(other)
            sides = item[4]
            moved = {left: sides[right], other: sides[other]} if sides else {}
            if prev is None:
                merged = [item[0], item[1], item[2], item[3], moved]
            else:
                both = dict(prev[4])
                for key, val in moved.items():
                    old = both.get(key)
                    both[key] = val if old is None else [a + b for a, b in zip(old, val)]
                # 没有近边带样本的一段（太短）不贡献样本，不能把另一段的样本作废。
                merged = [prev[0] + item[0], prev[1] + item[1], prev[2] + item[2], prev[3] + item[3], both]
            self.adj[left][other] = merged
            self.adj[other][left] = merged
        self.adj[right] = {}
        self.version[left] += 1
        self.version[right] += 1
        for other in self.adj[left]:
            self._push(min(left, other), max(left, other))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = int(self.parent[index])
        return int(index)

    def roots(self) -> np.ndarray:
        return np.array([self.find(index) for index in range(self.n)], dtype=np.int32)


def _refine(root: np.ndarray, tree: _AffineTree, links: dict, rounds: int) -> np.ndarray:
    """边界流域改投：流域均值离相邻区域的平面（在流域质心处的取值）更近、且不拆断原区域时才移动。"""
    root = root.copy()
    mom0 = tree.mom0
    nbr: list[list[int]] = [[] for _ in range(tree.n)]
    for left, right in links:
        nbr[left].append(right)
        nbr[right].append(left)
    w0 = np.maximum(mom0[:, 0], 1e-12)
    mean0 = mom0[:, [6 + 4 * c for c in range(len(tree.caps))]] / w0[:, None]
    cx = mom0[:, 1] / w0
    cy = mom0[:, 2] / w0
    members: dict[int, set[int]] = {}
    for index, item in enumerate(root.tolist()):
        members.setdefault(item, set()).add(index)
    for _ in range(rounds):
        planes = {}
        for key, val in members.items():
            m = mom0[list(val)].sum(axis=0).tolist()
            planes[key] = _plane(m, tree.ridge, tree.caps)
        moved = 0
        for index in range(tree.n):
            own = int(root[index])
            if len(members[own]) <= 1:
                continue
            others = {int(root[item]) for item in nbr[index]} - {own}
            if not others:
                continue

            def miss(key):
                (chan, mx, my) = planes[key]
                dx, dy = cx[index] - mx, cy[index] - my
                return sum((mean0[index, c] - (chan[c][0] + chan[c][1] * dx + chan[c][2] * dy)) ** 2 for c in range(len(chan)))

            here = miss(own)
            best = min(others, key=miss)
            if miss(best) >= 0.7 * here or not _stays_connected(members[own], index, nbr):
                continue
            members[own].discard(index)
            members[best].add(index)
            root[index] = best
            moved += 1
        if not moved:
            break
    return root


def _stays_connected(group: set[int], removed: int, nbr: list[list[int]]) -> bool:
    rest = group - {removed}
    if not rest:
        return False
    start = next(iter(rest))
    seen = {start}
    stack = [start]
    while stack:
        item = stack.pop()
        for other in nbr[item]:
            if other in rest and other not in seen:
                seen.add(other)
                stack.append(other)
    return len(seen) == len(rest)


# ---------------------------------------------------------------------------
# 二：边界两侧的光照比


def _linear(lab: np.ndarray) -> np.ndarray:
    return np.maximum(srgb_to_linear(oklab_to_srgb(lab)), 1e-4).astype(np.float32)


def _cross(labels: np.ndarray, rgb_lin: np.ndarray, lab: np.ndarray, step: int = 4) -> dict:
    """跨边界的成对样本：沿 x、y 方向相距 2·step、中点落在两侧之一的像素对。
    返回 {(lo, hi): 统计}，对数比按 hi 侧减 lo 侧取向。"""
    count = int(labels.max()) + 1
    logs = np.log(rgb_lin)
    gap = 2 * step
    keys, deltas, labs_lo, labs_hi = [], [], [], []
    for axis in (0, 1):
        if labels.shape[axis] <= gap:
            continue
        if axis == 0:
            a, b, mid = labels[:-gap, :], labels[gap:, :], labels[step:-step, :]
            la, lb = logs[:-gap, :], logs[gap:, :]
            ka, kb = lab[:-gap, :], lab[gap:, :]
        else:
            a, b, mid = labels[:, :-gap], labels[:, gap:], labels[:, step:-step]
            la, lb = logs[:, :-gap], logs[:, gap:]
            ka, kb = lab[:, :-gap], lab[:, gap:]
        mask = (a != b) & ((mid == a) | (mid == b))
        if not np.any(mask):
            continue
        aa = a[mask].astype(np.int64)
        bb = b[mask].astype(np.int64)
        flip = aa > bb
        d = lb[mask] - la[mask]
        d[flip] = -d[flip]
        lo_lab = np.where(flip[:, None], kb[mask], ka[mask])
        hi_lab = np.where(flip[:, None], ka[mask], kb[mask])
        keys.append(np.minimum(aa, bb) * count + np.maximum(aa, bb))
        deltas.append(d)
        labs_lo.append(lo_lab)
        labs_hi.append(hi_lab)
    out: dict = {}
    if not keys:
        return out
    key = np.concatenate(keys)
    delta = np.concatenate(deltas)
    lab_lo = np.concatenate(labs_lo)
    lab_hi = np.concatenate(labs_hi)
    order = np.argsort(key, kind="stable")
    key, delta, lab_lo, lab_hi = key[order], delta[order], lab_lo[order], lab_hi[order]
    uniq, start = np.unique(key, return_index=True)
    stops = np.append(start[1:], len(key))
    for item, lo_i, hi_i in zip(uniq.tolist(), start.tolist(), stops.tolist()):
        out[(item // count, item % count)] = {
            "delta": delta[lo_i:hi_i],
            "lab_lo": np.median(lab_lo[lo_i:hi_i], axis=0),
            "lab_hi": np.median(lab_hi[lo_i:hi_i], axis=0),
        }
    return out


def _evidence(sample: dict, opts: dict) -> dict:
    """一条边界的阴影证据（都按「暗侧相对亮侧」）：
    k 线性 RGB 对数光照比的三通道均值（<0）；dev 三通道对数比相对 k 的最大偏差（纯强度变化为 0）；
    agree 沿边界的样本里三通道都更暗的比例；hue 两侧 OKLab 色相角差（度）；sat 两侧 C/L 之比（纯强度变化为 1）。"""
    delta = sample["delta"]
    med = np.median(delta, axis=0)
    k = float(med.mean())
    # k < 0 时 hi 侧本来就更暗。
    sign = 1.0 if k < 0 else -1.0
    med_d = med * sign
    per = delta * sign
    bright = sample["lab_lo"] if sign > 0 else sample["lab_hi"]
    dark = sample["lab_hi"] if sign > 0 else sample["lab_lo"]
    c_b = float(math.hypot(bright[1], bright[2]))
    c_d = float(math.hypot(dark[1], dark[2]))
    hue = abs(math.degrees(math.atan2(bright[2], bright[1]) - math.atan2(dark[2], dark[1])))
    hue = min(hue, 360.0 - hue)
    sat = (c_d / max(float(dark[0]), 1e-3)) / max(c_b / max(float(bright[0]), 1e-3), 1e-6)
    return {
        "k": -abs(k),
        "dev": float(np.max(np.abs(med_d + abs(k)))),
        "agree": float(np.mean(np.all(per < 0, axis=1))) if len(per) else 0.0,
        "darker_all": bool(np.all(med_d < 0)),
        "hue": hue,
        "sat": sat,
        "bright_chroma": c_b,
        "dark_chroma": c_d,
        "dark_l": float(dark[0]),
        "bright_l": float(bright[0]),
        "samples": int(len(delta)),
        "bright_side": "lo" if sign > 0 else "hi",
    }


def _is_shadow(ev: dict, opts: dict) -> bool:
    """暗侧三通道都更暗、沿边界一致、色相基本不变、C/L 之比接近 1，且暗侧不是太黑（色度还可信）。"""
    sat_tol = float(opts["mt_shadow_sat"])
    return (
        ev["samples"] >= 12
        and ev["darker_all"]
        and -ev["k"] >= float(opts["mt_shadow_step"])
        and ev["agree"] >= float(opts["mt_shadow_agree"])
        and ev["hue"] <= float(opts["mt_shadow_hue"])
        and 1.0 / sat_tol <= ev["sat"] <= sat_tol
        and ev["dark_l"] >= 0.12
    )


def _region_stats(lab: np.ndarray, labels: np.ndarray, count: int) -> dict:
    return {"mean": _means(lab, labels, count), "area": np.bincount(labels.ravel(), minlength=count).astype(np.float64)}


def _same_hue(left: np.ndarray, right: np.ndarray, hue_tol: float, sat_tol: float) -> bool:
    """两个 OKLab（可以是未归一的加权和）色相差不超过 hue_tol 度、C/L 之比在 [1/sat_tol, sat_tol] 内。"""
    hue = abs(math.degrees(math.atan2(left[2], left[1]) - math.atan2(right[2], right[1])))
    hue = min(hue, 360.0 - hue)
    s_l = math.hypot(left[1], left[2]) / max(left[0], 1e-9)
    s_r = math.hypot(right[1], right[2]) / max(right[0], 1e-9)
    ratio = s_l / max(s_r, 1e-9)
    return hue <= hue_tol and 1.0 / sat_tol <= ratio <= sat_tol


def _pair_dams(fine: np.ndarray, links: dict) -> dict:
    """细区域之间共享边界的 [长度, 落在堤坝（二阶段笔画）上的长度]，由流域边汇总。"""
    out: dict = {}
    for (left, right), (_strength, dam, length) in links.items():
        a, b = int(fine[left]), int(fine[right])
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        item = out.setdefault(key, [0.0, 0.0])
        item[0] += float(length)
        item[1] += float(dam) * float(length)
    return out


def _cast_pairs(evidence: list, means: np.ndarray, opts: dict) -> set:
    """近中性表面上的投射阴影（正面证据）：一块暗区与两块以上互不相同的亮区相邻，每条边都像光照变化
    （三通道都更暗、沿边界一致、暗侧不太黑），且各边的对数光照比相近（同一片阴影落在几种表面上）。
    黑色物体贴着深灰物体只有一个亮邻居，或者对不同亮邻居的比例不同，不会通过。返回证据下标集合。"""
    tol = float(opts["mt_cast_tol"])
    if tol <= 0:
        return set()
    by_dark: dict[int, list[int]] = {}
    darker_len: dict[int, float] = {}
    for index, ev in enumerate(evidence):
        if -ev["k"] >= float(opts["mt_shadow_step"]):
            darker_len[ev["dark"]] = darker_len.get(ev["dark"], 0.0) + ev["samples"]
        if ev["chromatic"] or ev["lined"] or ev["samples"] < 12 or not ev["darker_all"]:
            continue
        if -ev["k"] < float(opts["mt_shadow_step"]) or ev["agree"] < float(opts["mt_shadow_agree"]):
            continue
        # 户外天光补光下投射阴影很少暗过受光面的 1/10（对数比 -2.3）；更暗的多半是黑色物体。
        if ev["dark_l"] < 0.12 or ev["dark_chroma"] > float(opts["mt_cast_chroma"]) or -ev["k"] > 2.3:
            continue
        by_dark.setdefault(ev["dark"], []).append(index)
    share = float(opts["mt_cast_share"])
    adjacent = {(ev["a"], ev["b"]) for ev in evidence}

    def distinct(p: int, q: int) -> bool:
        return p != q and float(np.linalg.norm(means[p] - means[q])) >= 0.03

    def accept(pool: dict[int, list[int]]) -> set:
        accepted: dict[int, set[int]] = {}
        # 一：同一块暗区对两块以上互不相同的亮区，比例相近（只取样本最多的一组比例）。
        for dark, items in pool.items():
            best, best_n = None, 0.0
            for i in items:
                group = [j for j in items if abs(evidence[j]["k"] - evidence[i]["k"]) <= tol]
                n = sum(evidence[j]["samples"] for j in group)
                ok = any(distinct(evidence[p]["bright"], evidence[q]["bright"]) for p in group for q in group if p < q)
                if ok and n > best_n:
                    best, best_n = group, n
            if best:
                accepted.setdefault(dark, set()).update(best)
        # 二：阴影在材质边上被切成两块（交汇处）：相邻的两块暗区各自对相邻的两种亮区，比例相近。
        for a, b in adjacent:
            for i in pool.get(a, ()):
                for j in pool.get(b, ()):
                    bi, bj = evidence[i]["bright"], evidence[j]["bright"]
                    pair = (bi, bj) if bi < bj else (bj, bi)
                    if abs(evidence[i]["k"] - evidence[j]["k"]) <= tol and distinct(bi, bj) and pair in adjacent:
                        accepted.setdefault(a, set()).add(i)
                        accepted.setdefault(b, set()).add(j)
        out: set = set()
        for dark, items in accepted.items():
            # 同一比例的边要占暗区所有「更暗」边界的大半：黑色物体对不同邻居的比例各不相同。
            if sum(evidence[index]["samples"] for index in items) >= share * darker_len.get(dark, 0.0):
                out.update(items)
        return out

    # 阴影落在受光面上：亮侧本身在（已认定的）较深阴影里的边不算，否则黑色物体会经由「阴影的阴影」链进来。
    # 交汇处材质边和阴影边的比例关系对称，材质边也可能被认作一片浅「阴影」，所以只看比这条边的一半更深的阴影。
    pool = by_dark
    out = accept(pool)
    for _ in range(3):
        depth: dict[int, float] = {}
        for index in out:
            dark = evidence[index]["dark"]
            depth[dark] = max(depth.get(dark, 0.0), -evidence[index]["k"])
        trimmed = {
            dark: [i for i in items if depth.get(evidence[i]["bright"], 0.0) < 0.5 * -evidence[i]["k"]]
            for dark, items in by_dark.items()
        }
        if trimmed == pool:
            break
        pool = trimmed
        out = accept(pool)
    return out


def _shadow_groups(count: int, cross: dict, stats: dict, opts: dict, dams: dict | None = None):
    """彩色材质的受光 / 背光两侧并成同一组；近中性的两侧只在有投射阴影的正面证据时并。
    保守：共享边界大半落在线稿上（闭合的物体轮廓）的不算阴影；暗侧比亮侧大太多的不算（大片暗背景不是小块亮面的阴影）。"""
    neutral = float(opts["mt_neutral"])
    group = np.arange(count, dtype=np.int32)
    evidence = []
    cands = []
    dams = dams or {}
    lined_at = float(opts["mt_shadow_dam"])
    for (lo, hi), sample in cross.items():
        ev = _evidence(sample, opts)
        ev.update({"a": int(lo), "b": int(hi)})
        ev["bright"] = int(lo) if ev["bright_side"] == "lo" else int(hi)
        ev["dark"] = int(hi) if ev["bright_side"] == "lo" else int(lo)
        length, dam_len = dams.get((lo, hi), (0.0, 0.0))
        ev["dam"] = dam_len / length if length > 0 else 0.0
        ev["lined"] = bool(lined_at > 0 and ev["dam"] >= lined_at)
        shadow = _is_shadow(ev, opts)
        chromatic = ev["bright_chroma"] >= neutral and ev["dark_chroma"] >= 0.5 * neutral
        ev["shadow"] = bool(shadow)
        ev["chromatic"] = bool(chromatic)
        ev["merged"] = False
        ev["cast"] = False
        evidence.append(ev)
        if shadow and chromatic and not ev["lined"]:
            cands.append((ev["hue"], len(evidence) - 1))
    cast = _cast_pairs(evidence, stats["mean"], opts)
    for index in cast:
        evidence[index]["cast"] = True
    # 投射阴影只并到共享边界最长的那块亮区（阴影块只属于一种材质），其余几条边在边界类型里记为阴影边。
    best_cast: dict[int, int] = {}
    for index in cast:
        ev = evidence[index]
        length = dams.get((ev["a"], ev["b"]), (0.0, 0.0))[0]
        prev = best_cast.get(ev["dark"])
        if prev is None or length > dams.get((evidence[prev]["a"], evidence[prev]["b"]), (0.0, 0.0))[0]:
            best_cast[ev["dark"]] = index
    cast_main = set(best_cast.values())

    def find(item: int) -> int:
        while group[item] != item:
            group[item] = group[group[item]]
            item = int(group[item])
        return item

    # 组级检查：两组面积加权的平均色也要色相相近、C/L 之比接近，防止链式并到别的材质。
    sums = stats["mean"].astype(np.float64) * stats["area"][:, None]
    areas = stats["area"].astype(np.float64).copy()
    hue_tol = 1.5 * float(opts["mt_shadow_hue"])
    sat_tol = float(opts["mt_shadow_sat"]) ** 1.5
    ratio = float(opts["mt_shadow_area"])
    order = sorted(cands) + [(0.0, index) for index in sorted(cast_main)]
    for _score, index in order:
        ev = evidence[index]
        ra, rb = find(ev["a"]), find(ev["b"])
        if ra == rb:
            ev["merged"] = True
            continue
        rd, rl = (ra, rb) if find(ev["dark"]) == ra else (rb, ra)
        if ratio > 0 and areas[rd] > ratio * areas[rl]:
            continue
        if not ev["cast"] and not _same_hue(sums[ra], sums[rb], hue_tol, sat_tol):
            continue
        group[rb] = ra
        sums[ra] += sums[rb]
        areas[ra] += areas[rb]
        ev["merged"] = True
    # 主边没有并成（面积不合理等）的投射阴影，其余几条边也不记为阴影边。
    for index in cast:
        main = best_cast.get(evidence[index]["dark"])
        if main is None or not evidence[main]["merged"]:
            evidence[index]["cast"] = False
    roots = np.array([find(item) for item in range(count)], dtype=np.int32)
    return _relabel(roots), evidence


# ---------------------------------------------------------------------------
# 三：阴影块


def _shade_parts(fine: np.ndarray, group: np.ndarray, basins: np.ndarray, lab: np.ndarray, links: dict, opts: dict):
    """返回 (流域 → 最终区域, kinds, parents, levels)。

    由几块细区域并成的材质（受光 / 背光两侧）按细区域二分，边界就是原来的阴影边；
    只有一块细区域的材质按流域二分（柔和的明暗交界）。暗部只留最大的连通一块作阴影；
    细区域粒度下剩下的暗块、与受光主体断开的亮块退回成独立材质（不硬涂成受光色）。"""
    levels_max = int(opts["shade_levels"])
    nb = len(fine)
    flat = basins.ravel()
    area_b = np.bincount(flat, minlength=nb).astype(np.float64)
    luma_b = np.bincount(flat, weights=np.clip(lab[..., 0], 0.0, 1.0).ravel().astype(np.float64), minlength=nb)
    ell_b = np.log(np.maximum(luma_b / np.maximum(area_b, 1.0), 0.03))
    nbr_b: list[list[int]] = [[] for _ in range(nb)]
    fine_n = int(fine.max()) + 1
    area_f = np.bincount(fine, weights=area_b, minlength=fine_n)
    ell_f = np.log(np.maximum(np.bincount(fine, weights=luma_b, minlength=fine_n) / np.maximum(area_f, 1.0), 0.03))
    nbr_f: list[set[int]] = [set() for _ in range(fine_n)]
    for left, right in links:
        nbr_b[left].append(right)
        nbr_b[right].append(left)
        if fine[left] != fine[right]:
            nbr_f[fine[left]].add(int(fine[right]))
            nbr_f[fine[right]].add(int(fine[left]))
    nbr_f_list = [sorted(item) for item in nbr_f]
    mat_n = int(group.max()) + 1
    total = float(area_b.sum())
    out = group[fine].astype(np.int32)
    kinds = ["material"] * mat_n
    parents = list(range(mat_n))
    levels = [0] * mat_n
    fines_of: list[list[int]] = [[] for _ in range(mat_n)]
    for index, item in enumerate(group.tolist()):
        fines_of[item].append(index)
    basins_of: list[list[int]] = [[] for _ in range(fine_n)]
    for index, item in enumerate(fine.tolist()):
        basins_of[item].append(index)
    budget = int(opts["mt_max_shapes"]) - mat_n
    min_area = float(opts["mt_shade_area"]) * total
    # 大材质优先分阴影，总块数不超过 mt_max_shapes。
    for mat in sorted(range(mat_n), key=lambda item: -float(area_f[fines_of[item]].sum())):
        units = fines_of[mat]
        coarse = len(units) >= 2
        if not coarse:
            units = basins_of[units[0]]
        for level in range(1, levels_max + 1):
            area_u, ell_u, nbr_u = (area_f, ell_f, nbr_f_list) if coarse else (area_b, ell_b, nbr_b)
            if budget <= 0 or float(area_u[units].sum()) < min_area:
                break
            dark, extras = _dark_part(units, area_u, ell_u, nbr_u, opts, coarse=coarse)
            if not dark:
                break
            for unit in extras:
                label = len(kinds)
                kinds.append("material")
                parents.append(label)
                levels.append(0)
                for index in basins_of[unit]:
                    out[index] = label
                budget -= 1
            dark_basins = [index for unit in dark for index in basins_of[unit]] if coarse else dark
            label = len(kinds)
            kinds.append("shade")
            parents.append(mat)
            levels.append(level)
            for index in dark_basins:
                out[index] = label
            budget -= 1
            # 下一层在这块阴影里面再分
            if coarse and len(dark) >= 2:
                units = dark
            else:
                units, coarse = dark_basins, False
    return out, kinds, parents, levels


def _dark_part(pool, area, ell, nbr, opts: dict, coarse: bool):
    """单元（流域或细区域）对数明度的加权大津二分，返回 (阴影单元, 退回成独立材质的单元)。
    流域粒度要求明显双峰，暗部取最大连通块，与受光主体断开的小亮块并进暗部；
    细区域粒度（本来就是分开的块）不要求双峰，主暗块、主亮块以外的块退回成独立材质。"""
    idx = np.asarray(pool)
    values = ell[idx]
    weights = area[idx]
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    cv = np.cumsum(w * v)
    total_w, total_v = cw[-1], cv[-1]
    w0 = cw[:-1]
    w1 = total_w - w0
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return [], []
    m0 = cv[:-1] / np.maximum(w0, 1e-12)
    m1 = (total_v - cv[:-1]) / np.maximum(w1, 1e-12)
    between = np.where(valid, w0 * w1 * (m1 - m0) ** 2, -1.0)
    cut = int(np.argmax(between))
    spread = float((w * (v - total_v / total_w) ** 2).sum())
    if not coarse and (spread <= 0 or float(between[cut]) / total_w / spread < float(opts["mt_shade_bimodal"])):
        return [], []
    dark_set = set(idx[order[: cut + 1]].tolist())
    pool_set = set(idx.tolist())
    comps = _components(dark_set, nbr)
    if not comps:
        return [], []
    comps.sort(key=lambda comp: -float(area[list(comp)].sum()))
    main = set(comps[0])
    extras: set[int] = set()
    if coarse:
        for comp in comps[1:]:
            extras |= comp
    lit = pool_set - main - extras
    lit_comps = _components(lit, nbr)
    if lit_comps:
        lit_comps.sort(key=lambda comp: -float(area[list(comp)].sum()))
        lit_area = float(area[list(lit)].sum())
        for comp in lit_comps[1:]:
            if coarse:
                extras |= comp
            elif float(area[list(comp)].sum()) < 0.25 * lit_area:
                main |= comp
    lit = pool_set - main - extras
    if coarse and lit and float(opts["mt_shade_fit"]) > 0:
        # 一块阴影只表示两档明度：明度离所在一档的代表（该档面积最大的单元）太远的细区域保留为独立材质，
        # 不涂成受光色或阴影色。
        gap = float(opts["mt_shade_fit"]) * float(opts["mt_shade_step"])
        for part in (lit, main):
            ref = ell[max(part, key=lambda u: area[u])]
            far = {u for u in part if abs(ell[u] - ref) > gap}
            part -= far
            extras |= far
        # 去掉之后各自只留最大的连通一块
        kept = []
        for part in (main, lit):
            comps = sorted(_components(part, nbr), key=lambda comp: -float(area[list(comp)].sum()))
            if not comps:
                return [], []
            kept.append(set(comps[0]))
            for comp in comps[1:]:
                extras |= comp
        main = kept[0]
    lit = pool_set - main - extras
    if not lit:
        return [], []
    a_dark = float(area[list(main)].sum())
    a_lit = float(area[list(lit)].sum())
    share = a_dark / (a_dark + a_lit)
    m_dark = float((ell[list(main)] * area[list(main)]).sum()) / a_dark
    m_lit = float((ell[list(lit)] * area[list(lit)]).sum()) / a_lit
    if m_lit - m_dark < float(opts["mt_shade_step"]):
        return [], []
    # 流域粒度才限制面积占比；细区域粒度的暗块本来就是一块独立的区域，再小也要保留（否则会被涂成受光色）。
    if not coarse and (share < float(opts["mt_shade_min"]) or share > 1.0 - float(opts["mt_shade_min"])):
        return [], []
    return sorted(main), sorted(extras)


def _components(items: set[int], nbr: list[list[int]]) -> list[set[int]]:
    seen: set[int] = set()
    comps = []
    for start in items:
        if start in seen:
            continue
        comp = {start}
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            for other in nbr[cur]:
                if other in items and other not in seen:
                    seen.add(other)
                    comp.add(other)
                    stack.append(other)
        comps.append(comp)
    return comps


# ---------------------------------------------------------------------------
# 输出


def _means(lab: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    flat = labels.ravel()
    area = np.maximum(np.bincount(flat, minlength=count).astype(np.float64), 1.0)
    out = np.stack([np.bincount(flat, weights=lab[..., c].ravel().astype(np.float64), minlength=count) for c in range(3)], axis=1)
    return (out / area[:, None]).astype(np.float32)


def _medians(lab: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """代表色：每个区域逐通道中位数（对零星高光、暗缝稳健）。"""
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(count + 1))
    pixels = lab.reshape(-1, 3)[order]
    out = np.zeros((count, 3), np.float32)
    for index in range(count):
        lo, hi = bounds[index], bounds[index + 1]
        if hi > lo:
            out[index] = np.median(pixels[lo:hi], axis=0)
    return out


def _describe(lab, rgb_lin, final, count, colors, area, smean, kinds, parents, levels, opts, cast_edges=frozenset(),
              layers=None) -> dict:
    """新增的画面信息：每个区域的类型、所属材质、色度和明度统计；每对相邻区域的边界类型和证据。
    layers：每个区域的分层信息（layer 基础色块 / 细节、parent 父区域、detail_level 层级，见 stage3/detail.py）。"""
    flat = final.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(count + 1))
    luma = lab[..., 0].ravel()[order]
    regions = []
    for index in range(count):
        lo, hi = bounds[index], bounds[index + 1]
        vals = luma[lo:hi] if hi > lo else np.zeros(1, np.float32)
        color = colors[index]
        light = max(float(color[0]), 1e-3)
        regions.append(
            {
                "id": index,
                "kind": kinds[index],
                "material": int(parents[index]),
                "shade_level": int(levels[index]),
                **(layers[index] if layers is not None else {}),
                "area": float(area[index]),
                "saliency": round(float(smean[index]), 4),
                "lab": [round(float(item), 4) for item in color],
                "hex": lab_to_hex(color),
                "chroma": round(float(math.hypot(color[1], color[2])), 4),
                "chromaticity": [round(float(color[1]) / light, 4), round(float(color[2]) / light, 4)],
                "lightness": {
                    "median": round(float(np.median(vals)), 4),
                    "p10": round(float(np.percentile(vals, 10)), 4),
                    "p90": round(float(np.percentile(vals, 90)), 4),
                },
            }
        )
    cross = _cross(final, rgb_lin, lab)
    lengths = _pair_lengths(final)
    boundaries = []
    for (lo, hi), sample in cross.items():
        ev = _evidence(sample, opts)
        same = parents[lo] == parents[hi] or (lo, hi) in cast_edges
        boundaries.append(
            {
                "a": int(lo),
                "b": int(hi),
                "type": "shadow" if same else "material",
                "length": float(lengths.get((lo, hi), 0.0)),
                "log_ratio": round(ev["k"], 4),
                "chroma_dev": round(ev["dev"], 4),
                "agree": round(ev["agree"], 4),
                "shadow_test": bool(_is_shadow(ev, opts)),
                "neutral": bool(ev["bright_chroma"] < float(opts["mt_neutral"])),
            }
        )
    for (lo, hi), length in lengths.items():
        if (lo, hi) not in cross:
            same = parents[lo] == parents[hi] or (lo, hi) in cast_edges
            boundaries.append({"a": int(lo), "b": int(hi), "type": "shadow" if same else "material", "length": float(length)})
    return {
        "regions": regions,
        "boundaries": boundaries,
        "materials": int(sum(1 for kind in kinds if kind == "material")),
        "shade_parts": int(sum(1 for kind in kinds if kind == "shade")),
        "details": int(sum(1 for kind in kinds if kind == "detail")),
    }


def _pair_lengths(labels: np.ndarray) -> dict:
    count = int(labels.max()) + 1
    out: dict = {}
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        mask = a != b
        lo = np.minimum(a[mask], b[mask]).astype(np.int64)
        hi = np.maximum(a[mask], b[mask]).astype(np.int64)
        keys, counts = np.unique(lo * count + hi, return_counts=True)
        for key, num in zip(keys.tolist(), counts.tolist()):
            pair = (key // count, key % count)
            out[pair] = out.get(pair, 0.0) + float(num)
    return out


def _boundary_preview(final: np.ndarray, colors: np.ndarray, boundaries: list) -> np.ndarray:
    """淡化的区域色上画边界：材质边黑色，阴影边蓝色。"""
    base = _paint(final, colors).astype(np.float32)
    base = (0.45 * base + 0.55 * 255.0).astype(np.uint8)
    count = int(final.max()) + 1
    shadow_keys = np.array([item["a"] * count + item["b"] for item in boundaries if item["type"] == "shadow"], np.int64)
    out = base.copy()
    for a, b, sl in ((final[:, :-1], final[:, 1:], np.s_[:, :-1]), (final[:-1, :], final[1:, :], np.s_[:-1, :])):
        mask = a != b
        key = np.minimum(a, b).astype(np.int64) * count + np.maximum(a, b)
        shadow = mask & np.isin(key, shadow_keys)
        view = out[sl]
        view[mask & ~shadow] = (0, 0, 0)
        view[shadow] = (40, 90, 255)
    return out


def _pack(final, colors, area, smean, previews, basin_count, extraction) -> dict:
    total = float(area.sum()) + 1e-6
    hexes = []
    buckets: dict[str, float] = {}
    for index, pixels in enumerate(area):
        hexes.append(lab_to_hex(colors[index]) if pixels > 0 else "#000000")
        if pixels > 0:
            buckets[hexes[-1]] = buckets.get(hexes[-1], 0.0) + float(pixels)
    palette = [{"hex": key, "ratio": round(value / total, 4)} for key, value in sorted(buckets.items(), key=lambda item: -item[1])]
    return {
        "labels": final.astype(np.int32),
        "fill": colors.astype(np.float32),
        "mean": colors.astype(np.float32),
        "area": area.astype(np.float64),
        "saliency": smean.astype(np.float32),
        "chroma": np.hypot(colors[:, 1], colors[:, 2]).astype(np.float32),
        "hex": hexes,
        "palette": palette,
        "previews": previews,
        "basins": int(basin_count),
        "region_count": int(np.count_nonzero(area > 0)),
        "extraction": extraction,
    }
