"""细节层（F-1）：两轮提取的第二轮。

第一轮（固有色分区）只管大色块。第二轮看第一轮的平涂与原图差在哪里：
- 一：残差。参照图取轻度平滑的原图（与保真度尺子相同的思路），检测用的图再平滑一点（压掉颗粒、织纹）。
  父区域本身是几种颜色混出来的（第一轮并错了）时，以其中面积最大的一种色调为父区域的颜色。
  与它相差超过门槛的一部分的像素是候选。
- 二：色调。候选像素按颜色做 k 均值（最多 3 类，相近的类并掉），每一类是一种「与父区域不同的颜色」；
  同一类里像素离这类颜色比离父区域颜色近的，在候选附近扩张一圈（边界落在两色的中间），再开闭、高斯圆顺、补洞
  （洞并进细节，留给下一层）。细节离父区域边界至少 dt_island 像素：细节是父区域里的「岛」，叠纸时父区域的轮廓不变。
- 三：筛选。每个连通块要：
  面积够大（门槛相对画布，主体度高、对比强处放宽，不低于 dt_area_floor）；与父区域颜色差够大（dt_contrast）；
  不是细条、不是贴着父区域边界的月牙（那是父区域的边界放错了位置）；
  颜色成片（块内颜色的离散不大于块与父区域的色差：纹理、噪点在检测平滑后要么消失，要么留下花斑，过不了这一条）；
  边缘是真的：块内贴边一圈与块外贴边一圈的平均色差不低于对比度的 dt_edge 倍，轮廓上 dt_support 以上有真实边缘或线稿
  （平滑渐变的等值线没有台阶）；例外是很强的渐变（天空到地平线、霓虹的光晕）：对比度达到门槛的 dt_band 倍、
  面积达到 dt_band_area 时收为一条「色带」，按只差明暗处理；
  不占掉父区域的大半。
- 四：预算。全部候选按 对比度 × √面积 × (1 + 2·主体度) × (0.5 + 轮廓贴着线稿的比例) 排序，从大到小收，
  总数不超过 dt_budget，每块父区域不超过 dt_per_parent（格子、条纹这类重复纹样因此只取最显著的几格，不会吃光预算）。
- 五：再递归一轮（dt_levels=2）：在收下的细节里面用同样的办法找细节的细节（眼里的瞳孔、嘴里的牙），
  对比门槛乘 dt_level2_contrast，预算 dt_budget2。
细节是父区域的子区域，叠在父区域上面（叠纸）；去掉细节就露出父区域的颜色（父区域挖掉细节后重新取色）。
每个区域记 layer（base / detail）、parent（父区域，基础色块为 -1，阴影块为所属材质）、detail_level（0 / 1 / 2）。
细节与父区域只差明暗（色相相近、C/L 之比相近，或两者都近中性）时归入父区域的材质，边界记为阴影边（不描线）；否则自成材质。
"""

from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

# dt_levels 细节层数（0 关闭，1 细节，2 再加细节的细节）；dt_contrast 细节与父区域的最小 OKLab 色差；
# dt_area 细节的最小面积（占画布），主体度和对比度高处按 1/(1 + dt_relax·(主体度 + 对比度超出部分)) 放宽，不低于 dt_area_floor；
# dt_budget、dt_budget2 第一、二层细节的总数上限；dt_per_parent 每块父区域最多几块细节；
# dt_edge 边缘台阶与对比度之比的下限；dt_spread 块内颜色离散（RMS）与对比度之比的上限；
# dt_smooth 检测用的平滑 σ（长边 1024 时的像素）；dt_open 开运算半径（像素，去细丝和斑点）；dt_round 掩膜圆顺的高斯 σ（像素）；dt_island 细节离父区域边界的最小距离（像素，0 不限）；
# dt_support 轮廓上有真实边缘的最低比例；dt_thick 细节最厚处的最小半宽（像素）；dt_hug 轮廓贴着父区域边界的最高比例；
# dt_band、dt_band_area 没有边缘台阶的「色带」（强渐变里的一段）只在对比度达到 dt_band × 门槛、面积达到 dt_band_area 时收下（0 不收）；
# dt_level2_contrast 第二层的对比门槛倍数；dt_max_cover 细节最多占父区域的比例。
DT_DEFAULTS = {
    "dt_levels": 0,
    "dt_contrast": 0.09,
    "dt_area": 0.0005,
    "dt_area_floor": 0.0002,
    "dt_relax": 1.5,
    "dt_budget": 40,
    "dt_budget2": 10,
    "dt_per_parent": 6,
    "dt_edge": 0.45,
    "dt_spread": 0.9,
    "dt_smooth": 2.5,
    "dt_open": 2,
    "dt_round": 2.0,
    "dt_island": 2,
    "dt_support": 0.9,
    "dt_thick": 3.0,
    "dt_hug": 0.5,
    "dt_band": 2.0,
    "dt_band_area": 0.012,
    "dt_level2_contrast": 1.2,
    "dt_max_cover": 0.6,
}
DT_RANGES = {
    "dt_levels": (0, 2),
    "dt_contrast": (0.02, 0.5),
    "dt_area": (0.0, 0.05),
    "dt_area_floor": (0.0, 0.05),
    "dt_relax": (0.0, 20.0),
    "dt_budget": (0, 400),
    "dt_budget2": (0, 400),
    "dt_per_parent": (1, 100),
    "dt_edge": (0.0, 2.0),
    "dt_spread": (0.0, 10.0),
    "dt_smooth": (0.0, 10.0),
    "dt_open": (0, 8),
    "dt_round": (0.0, 10.0),
    "dt_island": (0, 10),
    "dt_support": (0.0, 1.0),
    "dt_thick": (0.0, 20.0),
    "dt_hug": (0.0, 1.0),
    "dt_band": (0.0, 10.0),
    "dt_band_area": (0.0, 0.5),
    "dt_level2_contrast": (0.5, 4.0),
    "dt_max_cover": (0.05, 1.0),
}
DT_INTS = {"dt_levels", "dt_budget", "dt_budget2", "dt_per_parent", "dt_open", "dt_island"}

_HUE_TOL = 20.0  # 只差明暗：色相差（度）
_SAT_TOL = 1.6  # 只差明暗：C/L 之比的容差倍数
_NEUTRAL = 0.04  # 近中性的色度
_TONAL_CAP = 5


class _TonalCandidate(NamedTuple):
    score: float
    parent: int
    layer: int
    box: tuple[slice, slice]
    mask: np.ndarray
    color: np.ndarray
    contrast: float
    area: int
    sign: int
    center: tuple[float, float]


def enabled(opts: dict) -> bool:
    return int(opts.get("dt_levels", 0)) > 0 and int(opts.get("dt_budget", 0)) > 0


def references(lab: np.ndarray, raw_lab: np.ndarray | None, opts: dict) -> tuple[np.ndarray, np.ndarray]:
    """(参照图, 检测图)：参照图是轻度平滑的原图（σ = 0.002 × 长边，与保真度尺子相同），
    检测图再平滑到 dt_smooth；没有原图时用去纹理的图。"""
    src = lab if raw_lab is None else np.asarray(raw_lab, np.float32)
    if src.shape[:2] != lab.shape[:2]:
        src = cv2.resize(src, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_AREA)
    long_side = max(lab.shape[:2])
    sigma_ref = 0.002 * long_side
    ref = cv2.GaussianBlur(src, (0, 0), sigma_ref) if sigma_ref > 0.3 else src.copy()
    sigma_det = float(opts["dt_smooth"]) * long_side / 1024.0
    det = cv2.GaussianBlur(src, (0, 0), sigma_det) if sigma_det > 0.3 else ref
    return ref.astype(np.float32), det.astype(np.float32)


def carve(final, colors, lab, raw_lab, saliency, kinds, materials, levels, opts, dams=None, paint=None):
    """在最终标签图上挖出细节区域（新 id 接在后面）。

    返回 (标签图, 颜色, kinds, materials, shade_levels, layers)。layers 每个区域一项
    {"layer": base/detail, "parent": 父区域（-1 无）, "detail_level": 层级}。不改传入的数组。
    dams：阶段二笔画的折线（工作尺寸），轮廓落在笔画附近也算有边缘支持，并且优先收下。
    paint：影调校正时为 (原去纹理图, 原图, 各区域的原图颜色)，这时 lab / raw_lab / colors 是分析用副本：
    找细节、判对比都在副本上；返回的颜色从原图取，「只差明暗」的判断（色相、C/L 之比）也用原图颜色。"""
    count = len(colors)
    layers = [
        {"layer": "base", "parent": -1 if materials[i] == i else int(materials[i]), "detail_level": 0} for i in range(count)
    ]
    kinds, materials, levels = list(kinds), list(materials), list(levels)
    if not enabled(opts):
        return final, (colors if paint is None else paint[2]), kinds, materials, levels, layers
    ref, det = references(lab, raw_lab, opts)
    if paint is not None:
        p_lab, p_ref = paint[0], references(paint[0], paint[1], opts)[0]
        p_colors = np.asarray(paint[2], np.float32).copy()
    edge = _edge_map(ref, max(lab.shape[:2]))
    ink = np.zeros(lab.shape[:2], bool)
    if dams:
        from stage3.edge_routing import raster_dams

        ink = cv2.dilate(raster_dams(lab.shape[:2], dams).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    labels = final.astype(np.int32).copy()
    colors = np.asarray(colors, np.float32).copy()
    sal = np.clip(np.asarray(saliency, np.float32), 0.0, 1.0)
    total = float(labels.size)
    parents = list(range(count))
    budgets = [int(opts["dt_budget"]), int(opts["dt_budget2"])]
    contrast = float(opts["dt_contrast"])
    changed: set[int] = set()
    for level in range(1, min(int(opts["dt_levels"]), 2) + 1):
        budget = budgets[level - 1]
        if budget <= 0 or not parents:
            break
        tau = contrast * (1.0 if level == 1 else float(opts["dt_level2_contrast"]))
        cands = []
        for p in parents:
            cands.extend(_candidates(labels, p, colors[p], ref, det, (edge, ink), sal, total, tau, opts))
        cands.sort(key=lambda item: -item["score"])
        taken = np.zeros(labels.shape, bool)
        per: dict[int, int] = {}
        accepted = []
        for cand in cands:
            if len(accepted) >= budget:
                break
            p = cand["parent"]
            if per.get(p, 0) >= int(opts["dt_per_parent"]):
                continue
            y0, x0, y1, x1 = cand["box"]
            mask = cand["mask"] & ~taken[y0:y1, x0:x1] & (labels[y0:y1, x0:x1] == p)
            if int(mask.sum()) < 0.8 * cand["area"]:
                continue
            new = len(colors)
            labels[y0:y1, x0:x1][mask] = new
            taken[y0:y1, x0:x1] |= mask
            colors = np.vstack([colors, cand["color"][None, :].astype(np.float32)])
            if paint is not None:
                shown = np.median(p_ref[y0:y1, x0:x1][mask], axis=0).astype(np.float32)
                p_colors = np.vstack([p_colors, shown[None, :]])
            # 色带没有真实边缘，总按只差明暗处理（不描线）
            tonal = cand["band"] or (_tonal(cand["color"], colors[p]) if paint is None else _tonal(p_colors[new], p_colors[p]))
            kinds.append("detail")
            materials.append(int(materials[p]) if tonal else new)
            levels.append(0)
            layers.append({"layer": "detail", "parent": int(p), "detail_level": level, "contrast": round(cand["contrast"], 4),
                           "tonal": bool(tonal), "band": cand["band"]})
            per[p] = per.get(p, 0) + 1
            changed.add(p)
            accepted.append(new)
        parents = accepted
    # 父区域去掉细节后重取代表色（去纹理图的中位数，与第一轮相同的取法）
    for p in sorted(changed):
        if layers[p]["layer"] == "base":
            vals = lab[labels == p]
            if len(vals):
                colors[p] = np.median(vals, axis=0)
                if paint is not None:
                    p_colors[p] = np.median(p_lab[labels == p], axis=0)
    if paint is not None:
        colors = p_colors
    return labels, colors, kinds, materials, levels, layers


def _tonal(color, parent) -> bool:
    """只差明暗：两者都近中性，或色相差、C/L 之比都在容差内。"""
    c_d = math.hypot(float(color[1]), float(color[2]))
    c_p = math.hypot(float(parent[1]), float(parent[2]))
    if c_d < _NEUTRAL and c_p < _NEUTRAL:
        return True
    if c_d < _NEUTRAL or c_p < _NEUTRAL:
        return False
    hue = abs(math.degrees(math.atan2(color[2], color[1]) - math.atan2(parent[2], parent[1])))
    hue = min(hue, 360.0 - hue)
    ratio = (c_d / max(float(color[0]), 1e-3)) / max(c_p / max(float(parent[0]), 1e-3), 1e-6)
    return hue <= _HUE_TOL and 1.0 / _SAT_TOL <= ratio <= _SAT_TOL


def recover_tonal(labels, colors, source, saliency, kinds, materials, levels, layers, opts):
    """补回父区域中被量化吞掉的少数局部明暗块。使用未校正的亮度，不依赖笔画。"""
    scale = max(labels.shape) / 512.0
    light = np.ascontiguousarray(source[..., 0])
    fine = cv2.GaussianBlur(light, (0, 0), max(0.65, scale))
    middle = cv2.GaussianBlur(light, (0, 0), max(1.0, 1.55 * scale))
    low = cv2.GaussianBlur(light, (0, 0), max(2.0, 4.5 * scale))
    broad = cv2.GaussianBlur(light, (0, 0), max(3.0, 8.0 * scale))
    noise = cv2.GaussianBlur(np.abs(light - fine), (0, 0), max(1.0, 3.0 * scale))
    narrow, wide = fine - low, middle - broad
    min_contrast = max(0.055, float(opts["dt_contrast"]) - 0.035)
    min_area = max(14, round(20 * scale**2))
    max_area = round(360 * scale**2)
    radius = max(1, round(scale))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * radius + 1, 4 * radius + 1))
    area_of = np.bincount(labels.ravel(), minlength=len(colors))
    boundaries = np.zeros(labels.shape, np.float32)
    boundaries[:, :-1] += labels[:, :-1] != labels[:, 1:]
    boundaries[:-1] += labels[:-1] != labels[1:]
    neighborhood_size = max(5, round(35 * scale)) | 1
    boundary_density = cv2.blur(boundaries, (neighborhood_size, neighborhood_size))
    candidates: list[_TonalCandidate] = []
    for sign in (-1, 1):
        mask = ((sign * narrow > 0.031 + noise) & (sign * wide > 0.021 + noise)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            pad = 2 * radius
            if (not min_area <= area <= max_area or max(w, h) > 6 * min(w, h)
                    or min(x, y, labels.shape[1] - x - w, labels.shape[0] - y - h) < pad):
                continue
            box = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
            blob = components[box] == i
            home = labels[box]
            parent = int(np.bincount(home[blob]).argmax())
            layer = int(layers[parent]["detail_level"]) + 1
            base_parent = parent if layer == 1 else int(layers[parent]["parent"])
            if layer > int(opts["dt_levels"]) or area > 0.65 * area_of[parent] or area_of[base_parent] < 0.002 * labels.size:
                continue
            inside_parent = cv2.erode((home == parent).astype(np.uint8), small) > 0
            keep = blob & inside_parent
            size = np.count_nonzero(keep)
            if size < max(min_area, 0.75 * area):
                continue
            support = _tonal_support(keep, fine[box], home == parent, sign, ring)
            if support < 0.56:
                continue
            values = source[box][keep]
            color = np.median(values, axis=0)
            delta = sign * float(color[0] - colors[parent, 0])
            if delta < min_contrast:
                continue
            prominence = float(np.median(sign * narrow[box][keep]))
            sal = float(saliency[box][keep].mean())
            score = min(delta, 0.22) * min(prominence, 0.14) * math.sqrt(min(area, 100 * scale**2)) * support * (0.5 + sal)
            score *= math.sqrt(min(1.0, area_of[base_parent] / (0.02 * labels.size)))
            # 已经被许多边界描述的局部不抢占空白大色面里的名额。
            score /= 1.0 + 8.0 * float(boundary_density[box][keep].mean())
            candidates.append(_TonalCandidate(score, parent, layer, box, keep, color, delta, size, sign, (x + 0.5 * w, y + 0.5 * h)))
    if not candidates:
        return labels, colors
    remaining = {
        1: int(opts["dt_budget"]) - sum(item["detail_level"] == 1 for item in layers),
        2: int(opts["dt_budget2"]) - sum(item["detail_level"] == 2 for item in layers),
    }
    existing = np.bincount([item["parent"] + 1 for item in layers if item["layer"] == "detail"], minlength=len(colors) + 1)
    remaining_area = area_of.copy()
    labels = labels.copy()
    out_colors = list(colors)

    centers = [candidate.center for candidate in candidates]
    neighborhoods = cKDTree(centers).query_ball_point(centers, 48 * scale)
    ranked = []
    for i, candidate in enumerate(candidates):
        neighbors = [candidates[j] for j in neighborhoods[i] if j != i]
        repeats = sum(other.parent == candidate.parent and other.sign == candidate.sign
                      and 0.5 * candidate.area <= other.area <= 2 * candidate.area
                      and abs(other.contrast - candidate.contrast) < 0.035 for other in neighbors)
        if repeats >= 6:
            continue
        # 一明一暗相邻的两块经常共同定义轮廓，例如沟槽有暗壁和受光边。
        paired = [(other.score * math.exp(-(math.dist(other.center, candidate.center) / (25 * scale))**2), other)
                  for other in neighbors if candidate.sign != other.sign]
        pair_score, pair = max(paired, key=lambda item: item[0], default=(0.0, None))
        rank = (candidate.score + min(1.4 * pair_score, 2.0 * candidate.score)) * (1.0 + min(len(neighbors), 5) * 0.2)
        ranked.append((rank, candidate, pair if pair_score >= 0.24 * candidate.score else None))

    eligible = {id(candidate) for _, candidate, _ in ranked}
    ordered = []
    for _, candidate, pair in sorted(ranked, key=lambda item: -item[0]):
        for item in (candidate, pair):
            if id(item) in eligible:
                eligible.remove(id(item))
                ordered.append(item)
    for candidate in ordered:
        parent, layer, box = candidate.parent, candidate.layer, candidate.box
        if remaining[layer] <= 0 or existing[parent + 1] >= int(opts["dt_per_parent"]):
            continue
        keep = candidate.mask & (labels[box] == parent)
        size = np.count_nonzero(keep)
        if size < max(min_area, 0.9 * candidate.area) or remaining_area[parent] - size < 0.35 * area_of[parent]:
            continue
        new = len(out_colors)
        labels[box][keep] = new
        out_colors.append(candidate.color)
        # 只是明暗关系，使用阴影边绘制，不为这些色面另外描线。
        kinds.append("detail")
        materials.append(materials[parent])
        levels.append(0)
        layers.append({"layer": "detail", "parent": parent, "detail_level": layer, "contrast": round(candidate.contrast, 4),
                       "tonal": True, "band": False, "tonal_structure": True})
        existing[parent + 1] += 1
        remaining_area[parent] -= size
        remaining[layer] -= 1
        if len(out_colors) == len(colors) + _TONAL_CAP:
            break
    return labels, np.asarray(out_colors, np.float32)


def _tonal_support(mask, light, parent, sign, ring):
    """检查闭合色面的有向亮度台阶。有相同符号的边缘才计入支持。"""
    nearby = cv2.dilate(mask.astype(np.uint8), ring) > 0
    interior = cv2.erode(mask.astype(np.uint8), ring) > 0
    inner = mask & ~interior
    outside = parent & ~mask
    outer = nearby & outside
    if np.count_nonzero(outer) < np.count_nonzero(inner) * 0.7:
        return 0.0
    valid = cv2.dilate(outer.astype(np.uint8), ring) > 0
    # 对每个内边缘点，从其附近的父区采样，不给另一侧反向影调的边缘加分。
    weights = ring.astype(np.float32)
    sums = cv2.filter2D(np.where(outer, light, 0.0), -1, weights)
    counts = cv2.filter2D(outer.astype(np.float32), -1, weights)
    return float(np.mean((valid & (sign * (light - sums / np.maximum(counts, 1.0)) > 0.037))[inner]))


def _candidates(labels, p, base, ref, det, edge, sal, total, tau, opts) -> list[dict]:
    """父区域 p 里的细节候选：每个是 {"parent", "box", "mask"（框内）, "area", "color", "contrast", "score"}。"""
    floor = float(opts["dt_area_floor"]) * total
    ys, xs = np.nonzero(labels == p)
    if len(ys) < 2 * max(floor, 4.0):
        return []
    pad = 4
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, labels.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, labels.shape[1])
    own = labels[y0:y1, x0:x1] == p
    inner = own
    margin = int(opts["dt_island"])
    if margin > 0:
        # 细节是父区域里的「岛」：离父区域边界至少 margin 像素，叠纸时父区域的轮廓不变（画布边缘不算边界）
        padded = np.pad(own, margin, mode="edge").astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        inner = cv2.erode(padded, k)[margin:-margin, margin:-margin] > 0
    own_n = int(own.sum())
    d_img = det[y0:y1, x0:x1]
    r_img = ref[y0:y1, x0:x1]
    base = np.asarray(base, np.float32)
    # 父区域本身是两三种颜色的混合时（第一轮把差别大的东西并在了一起），代表色是混出来的、哪一种都不像：
    # 改以面积最大的一种色调为准，其余色调才是细节（挖掉细节后父区域重新取色）
    tones = _tones(d_img[own].astype(np.float32), 0.5 * tau)
    if len(tones) and float(np.linalg.norm(tones[0] - base)) > 0.5 * tau:
        base = tones[0].astype(np.float32)
    dist = np.linalg.norm(d_img - base, axis=2)
    seed = own & (dist > 0.75 * tau)
    if int(seed.sum()) < floor:
        return []
    # 二：色调聚类
    pts = d_img[seed].astype(np.float32)
    centers = _tones(pts, 0.5 * tau)
    if not len(centers):
        return []
    near = np.argmin(np.linalg.norm(d_img[..., None, :] - centers[None, None, :, :], axis=3), axis=2)
    radius = int(opts["dt_open"])
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)) if radius > 0 else None
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = []
    for k, center in enumerate(centers):
        core = seed & (near == k)
        if int(core.sum()) < 0.5 * floor:
            continue
        # 边界落在两色中间：离这类颜色比离父区域颜色近的像素，在候选附近扩张一圈
        closer = own & (np.linalg.norm(d_img - center, axis=2) < dist)
        mask = core | (closer & (cv2.dilate(core.astype(np.uint8), grow_k) > 0))
        mask = mask.astype(np.uint8)
        if open_k is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, open_k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
        if float(opts["dt_round"]) > 0:
            # 轮廓圆顺：掩膜高斯平滑后取半，台阶和毛刺抹掉（细节的轮廓要简单）
            mask = (cv2.GaussianBlur(mask.astype(np.float32), (0, 0), float(opts["dt_round"])) > 0.5).astype(np.uint8)
        mask = (mask > 0) & inner
        n, comp, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < floor or area > float(opts["dt_max_cover"]) * own_n:
                continue
            cx, cy, cw, ch = (int(v) for v in stats[c, :4])
            box = (max(cy - 3, 0), max(cx - 3, 0), min(cy + ch + 3, mask.shape[0]), min(cx + cw + 3, mask.shape[1]))
            sub = comp[box[0] : box[2], box[1] : box[3]] == c
            solid = sub.copy()
            # 补洞：细节里的洞（眼里的瞳孔）并进细节，留给下一层再挖出来，层级关系才对
            sub = _fill_small_holes(sub, area)
            sub &= inner[box[0] : box[2], box[1] : box[3]]
            area = int(sub.sum())
            edges = (edge[0][y0:y1, x0:x1], edge[1][y0:y1, x0:x1])
            item = _judge(sub, solid, box, own, r_img, d_img, edges, base, sal[y0:y1, x0:x1], area, total, floor, tau, opts)
            if item is None:
                continue
            item["parent"] = int(p)
            item["box"] = (box[0] + y0, box[1] + x0, box[2] + y0, box[3] + x0)
            item["mask"] = sub
            out.append(item)
    return out


def _judge(sub, solid, box, own, r_img, d_img, edge, base, sal, area, total, floor, tau, opts) -> dict | None:
    """三：面积、对比、颜色成片、形状、边缘。通过时返回 {"area", "color", "contrast", "score", "band", "support"}。"""
    sl = (slice(box[0], box[2]), slice(box[1], box[3]))
    r_sub = r_img[sl]
    # 颜色、对比、离散只看补洞之前的像素（洞里是下一层的东西）
    vals = r_sub[solid & sub]
    if len(vals) < 4:
        return None
    color = np.median(vals, axis=0)
    contrast = float(np.linalg.norm(color - base))
    if contrast < tau:
        return None
    s_mean = float(sal[sl][sub].mean())
    relax = 1.0 + float(opts["dt_relax"]) * (s_mean + max(contrast / tau - 1.0, 0.0))
    need = max(float(opts["dt_area"]) * total / relax, floor)
    if area < need:
        return None
    spread = float(np.sqrt(((vals - color) ** 2).sum(axis=1).mean()))
    if spread > float(opts["dt_spread"]) * contrast:
        return None
    # 边缘台阶：块内贴边一圈 vs 块外（父区域内）贴边一圈，用检测图
    k = np.ones((5, 5), np.uint8)
    m8 = sub.astype(np.uint8)
    inner = sub & ~(cv2.erode(m8, k) > 0)
    outer = (cv2.dilate(m8, k) > 0) & ~sub & own[sl]
    if int(outer.sum()) < 6 or int(inner.sum()) < 6:
        return None
    d_sub = d_img[sl]
    step = float(np.linalg.norm(d_sub[inner].mean(axis=0) - d_sub[outer].mean(axis=0)))
    # 形状：不要细条（最厚处不到 dt_thick 像素）；不要贴着父区域边界的月牙（那是父区域的边界放错了位置，不是细节）
    dist = cv2.distanceTransform(np.pad(m8, 1), cv2.DIST_L2, 3)
    if float(dist.max()) < float(opts["dt_thick"]):
        return None
    # 轮廓取补洞之前的（补进来的洞里若有别的区域，绕着它的一圈不算细节自己的轮廓）
    s8 = (solid & sub).astype(np.uint8)
    rim0 = (s8 > 0) & ~(cv2.erode(s8, np.ones((3, 3), np.uint8)) > 0)
    if np.any(rim0):
        reach = int(opts["dt_island"]) + 2
        near_edge = cv2.dilate((~own[sl]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0
        if float(near_edge[rim0].mean()) > float(opts["dt_hug"]):
            return None
    # 轮廓上有真实边缘的比例（与假轮廓尺子同一门槛）：一边有边、一边渐隐的块，渐隐的那段就是假轮廓
    rim = rim0
    edges, inks = edge
    support = float((edges[sl] | inks[sl])[rim].mean()) if np.any(rim) else 0.0
    inked = float(inks[sl][rim].mean()) if np.any(rim) else 0.0
    band = step < float(opts["dt_edge"]) * contrast or support < float(opts["dt_support"])
    if band and (float(opts["dt_band"]) <= 0 or contrast < float(opts["dt_band"]) * tau or area < float(opts["dt_band_area"]) * total):
        return None
    # 排序：对比度 × √面积 × (1 + 2·主体度)，有笔画（线稿）贴着的优先
    score = contrast * math.sqrt(area / total) * (1.0 + 2.0 * s_mean) * (0.5 + inked)
    return {"area": area, "color": color.astype(np.float32), "contrast": contrast, "score": score, "band": bool(band),
            "support": support}


def _edge_map(ref: np.ndarray, long_side: int) -> np.ndarray:
    """每个像素附近有没有真实边缘：(2s+1)² 窗口里 OKLab 各通道的极差合成色差 ≥ 0.06（窗口跨过边界时极差约为台阶加噪声，取尺子门槛 0.03 的两倍；s ≈ 0.003 × 长边 + 2，
    与假轮廓尺子的取样距离相当）。"""
    s = int(round(max(2.0, 0.003 * long_side))) + 1
    k = np.ones((2 * s + 1, 2 * s + 1), np.uint8)
    rng = cv2.dilate(ref, k) - cv2.erode(ref, k)
    return np.sqrt((rng * rng).sum(axis=2)) >= 0.06


def _tones(pts: np.ndarray, merge: float, k_max: int = 3) -> np.ndarray:
    """候选像素的颜色聚成至多 k_max 类，中心相距不到 merge 的类并掉。"""
    if len(pts) > 6000:
        step = len(pts) // 6000 + 1
        pts = pts[::step]
    k = min(k_max, len(pts))
    if k <= 1:
        return pts[:1].astype(np.float32) if len(pts) else np.zeros((0, 3), np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
    cv2.setRNGSeed(7)
    _c, assign, centers = cv2.kmeans(pts, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    assign = assign.ravel()
    weights = np.bincount(assign, minlength=k).astype(np.float64)
    order = list(np.argsort(-weights))
    kept: list[np.ndarray] = []
    kept_w: list[float] = []
    for i in order:
        if weights[i] <= 0:
            continue
        hit = None
        for j, c in enumerate(kept):
            if float(np.linalg.norm(c - centers[i])) < merge:
                hit = j
                break
        if hit is None:
            kept.append(centers[i].astype(np.float64))
            kept_w.append(float(weights[i]))
        else:
            w = kept_w[hit] + float(weights[i])
            kept[hit] = (kept[hit] * kept_w[hit] + centers[i] * weights[i]) / w
            kept_w[hit] = w
    return np.array(kept, np.float32)


def _fill_small_holes(mask: np.ndarray, limit: float) -> np.ndarray:
    """补掉面积小于 limit 的洞（贴着框边的不算洞）。"""
    inv = (~mask).astype(np.uint8)
    n, comp, stats, _c = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    h, w = mask.shape
    for c in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[c])
        if area >= limit or x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue
        out[comp == c] = True
    return out


# ---------------------------------------------------------------------------
# 绘制层：按层级去掉细节


def max_level(partition: dict) -> int:
    extraction = partition.get("extraction") or {}
    return max((int(item.get("detail_level", 0)) for item in extraction.get("regions", [])), default=0)


def at_level(partition: dict, level: int) -> dict:
    """只保留 detail_level ≤ level 的区域：更深的细节并回最近的一个够浅的祖先（露出它的颜色）。
    区域编号不变，去掉的区域面积记 0；没有要去掉的细节时原样返回同一个对象。"""
    extraction = partition.get("extraction")
    if extraction is None or max_level(partition) <= level:
        return partition
    regions = extraction["regions"]
    count = len(partition["area"])
    info = {int(item["id"]): item for item in regions}

    def ancestor(i: int) -> int:
        seen = 0
        while int(info.get(i, {}).get("detail_level", 0)) > level and seen < 8:
            i = int(info[i]["parent"])
            seen += 1
        return i

    target = np.array([ancestor(i) for i in range(count)], np.int64)
    lut = target.astype(np.int32)
    labels = lut[partition["labels"]]
    area = np.asarray(partition["area"], np.float64)
    sal = np.asarray(partition["saliency"], np.float64)
    new_area = np.bincount(target, weights=area, minlength=count)
    new_sal = np.bincount(target, weights=area * sal, minlength=count) / np.maximum(new_area, 1e-9)
    alive = new_area > 0
    from stage3.material import _paint  # 延迟导入：material 导入本模块

    hexes = list(partition["hex"])
    buckets: dict[str, float] = {}
    for i in np.where(alive)[0]:
        buckets[hexes[i]] = buckets.get(hexes[i], 0.0) + float(new_area[i])
    tot = float(new_area.sum()) + 1e-6
    palette = [{"hex": key, "ratio": round(value / tot, 4)} for key, value in sorted(buckets.items(), key=lambda item: -item[1])]
    keep_regions = []
    for item in regions:
        i = int(item["id"])
        if not alive[i]:
            continue
        new = dict(item)
        new["area"] = float(new_area[i])
        keep_regions.append(new)
    bounds: dict[tuple[int, int], dict] = {}
    for item in extraction["boundaries"]:
        a, b = int(target[item["a"]]), int(target[item["b"]])
        if a == b:
            continue
        pair = (min(a, b), max(a, b))
        prev = bounds.get(pair)
        if prev is None:
            new = dict(item)
            new["a"], new["b"] = pair
            bounds[pair] = new
        else:
            prev["length"] = float(prev.get("length", 0.0)) + float(item.get("length", 0.0))
            if item["type"] == "material":
                prev["type"] = "material"
    out = dict(partition)
    out.update(
        {
            "labels": labels,
            "area": new_area,
            "saliency": new_sal.astype(np.float32),
            "palette": palette,
            "region_count": int(np.count_nonzero(alive)),
            "previews": {**partition["previews"], "l1": _paint(labels, np.asarray(partition["fill"], np.float32))},
            "extraction": {
                **extraction,
                "regions": keep_regions,
                "boundaries": list(bounds.values()),
                "details": int(sum(1 for item in keep_regions if item.get("layer") == "detail")),
            },
        }
    )
    return out
