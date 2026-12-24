"""描线（D-4）：轮廓线就是共享边界弧本身，按边界类型挑选；再加上阶段二里真正落在区域内部的特征线。

- 每条弧分类：材质边、阴影边（材质与自己的阴影块，或提取层标成 shadow 的一对）、画布边。
- 材质弧画不画线：沿弧量原图边缘的实度（与 edge_routing.measure 同一公式：锐度 × 反差 × 主体度），
  或者被阶段二的实线笔画覆盖的比例，二者取大，不低于 line_gate 就画。阴影弧、画布边从不画线。
- 两侧配成同一种颜色的材质弧不描：平涂里那里看不出边界，只有阶段二真有笔画的地方才有线（按内部特征线画）。
- 形体明暗不描（D-7）：一条边要有它是物体轮廓或特征线的证据才描——色相或彩度不同、明度差得多、原图上是锐边、
  沿边有一道暗线、一侧是主体一侧是背景、一侧是小而暗的特征块（眼睛、鼻孔）。同一样东西上只差一档明度的软边
  （脸上、手臂上色调分离出的几个色调）不描，色块本身的明暗交代形体；按区域对判断，同一对区域之间的边结论一致。
  不按分区方式区分，固有色分区、色调分离分区走同一条路。
- 轮廓不断：轮廓线停在半路时，沿最顺的形体明暗弧接到下一段线上（_clean / _bridge）。
- 本身就是线的区域（整体细、又比邻居暗得多的细带，如墨线稿的墨带）旁边不描：按弧上的每一段判断，细的那几段不描。
- 比线宽宽不了多少的亮细带（白镜框）贴着暗邻居的一侧不描，只留另一侧一道线，细带不被两道线盖住。
- 画线的弧在交汇点处按切向接成长路径：直穿过去的一对优先，只剩两条时拐角也接上。
- 阶段二笔画：大半落在任何一条弧上的是重复（或阴影边），丢掉；纹理区里弯来弯去的乱线丢掉；其余是内部特征线，端点靠近线时吸附上去。
坐标均为显示像素。
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree

from stage3.arcs import _reverse
from stage3 import objectmap
from stage3.edge_routing import _bilinear, _bilinear_lab, _normals, _weighted_median, lab_to_hex, solidity_of

OUTLINE_DEFAULTS = {
    # 线稿来源："strokes" 阶段二笔画（旧行为）；"outline" 共享弧描线 + 内部特征线
    "line_mode": "strokes",
    # 材质弧画线门槛：max(弧下边缘的实度, 阶段二实线覆盖率) 不低于它才画
    "line_gate": 0.25,
    # 线宽：长边 1024 时的像素，按画面尺寸缩放；全部轮廓线同宽
    "line_width": 2.6,
    # 内部特征线线宽 / 轮廓线宽（1 = 同宽，只有一种线宽；默认细一档，主次分明）
    "line_inner_scale": 0.7,
    # 线色："black" 纯黑；"tinted" 按全图主色相染色的近黑；
    # "auto" 黑色，两侧填色都很暗（明度 < _DARK_SIDE）的轮廓线改用一种中灰线（_DARK_LINE），全图最多两种线色
    "line_color": "black",
    # 细带：整体像一道线（骨架上一半以上的宽度不超过 line_thin 倍线宽）、又比弧另一侧暗的区域，本身就是线；
    # 弧上贴着它细的那几段不描（0 关闭）
    "line_thin": 5.0,
    # 亮细带：整体宽度不超过 line_thin_light 倍线宽、又比弧另一侧亮的区域（白镜框贴着黑镜片），贴着暗的一侧不描，只留一道线（0 关闭）
    "line_thin_light": 2.0,
    # 乱线：周围别的内部线平均有 line_scribble_dense 条以上穿过、自己的多余转角又超过 line_scribble_turn（度 / 100 像素）
    # 的内部线是纹理里的乱线，不画（任一为 0 关闭）
    "line_scribble_dense": 0.5,
    "line_scribble_turn": 100.0,
    # 小块：等效边长（面积开方）不到 line_small 倍线宽的区域不描边，它自己就是一笔（0 关闭）。重点区域的局部场景用它：
    # 放大之后眼睛、虎纹、发丝都是独立的小块，再各描一圈就糊成一团
    "line_small": 0.0,
    # 形体明暗：两侧色相相同、明度比（亮 / 暗）不超过 line_form、原图上是软边、没有暗线、主体度相同的材质边不描（0 关闭）
    "line_form": 1.5,
}

OUTLINE_RANGES = {
    "line_form": (0.0, 4.0),
    "line_gate": (0.0, 1.0),
    "line_width": (0.5, 12.0),
    "line_inner_scale": (0.3, 1.0),
    "line_thin": (0.0, 10.0),
    "line_thin_light": (0.0, 10.0),
    "line_small": (0.0, 40.0),
    "line_scribble_dense": (0.0, 20.0),
    "line_scribble_turn": (0.0, 2000.0),
}

LINE_MODES = {"strokes", "outline"}
LINE_COLORS = {"black", "tinted", "auto"}

_REF_SIDE = 1024.0
# 交汇点处两条弧离开方向偏离 180° 不超过此角度，算一条边界穿过去（三条及以上画线弧相会时）
_CHAIN_DEG = 50.0
# 细带要比弧另一侧暗这么多（OKLab 明度）才读得出是一道线（墨对纸）
_THIN_DARK = 0.25
# auto 线色：两侧填色明度都低于 _DARK_SIDE 的线画成 _DARK_LINE
_DARK_SIDE = 0.33
_DARK_LINE = lab_to_hex((0.52, 0.0, 0.0))
# 量乱线时邻域的半径（占对角线）
_SCRIBBLE_R = 0.04
# 形体明暗的判据（见 form_shading）：色相差（度）、彩度差、彩度低于此值算无彩色、
# 原图边缘模糊宽度低于此值算锐边、暗线深度（OKLab 明度）、两侧主体度差
_FORM_HUE = 20.0
_FORM_CHROMA = 0.06
_FORM_NEUTRAL = 0.03
# 一侧无彩色、一侧有彩色时，无彩色的一侧要亮到这个明度才像高光（把颜色冲淡），否则是另一样东西（灰的剑对褐色的布）
_FORM_HIGHLIGHT = 0.7
_FORM_SHARP = 0.5
_FORM_VALLEY = 0.04
_FORM_FIGURE = 0.3
# 小暗块（特征）：面积不超过画面的这个比例、最暗的邻居也比它亮这么多倍（OKLab 明度之比）
_SPOT_AREA = 0.004
_SPOT_DARK = 1.15
# 两块均色的明度比超过这个值就是两样东西（毛毡、虚焦的边在交界处差得少，均色差得多）
_FORM_MEAN_RATIO = 2.0
# 接线头：至多走几条弧、总长至多多少（占对角线）
_BRIDGE_ARCS = 4
_BRIDGE_LEN = 0.035


def build(
    arc_data: dict,
    partition: dict,
    measured: list[dict],
    kept: list[dict],
    lab: np.ndarray,
    saliency: np.ndarray,
    params: dict,
    display_size: tuple[int, int],
) -> tuple[list[dict], dict]:
    """返回 (描边列表, 统计)。描边的字段与 edge_routing.select 的输出一致，可直接交给 assemble / rasterize。"""
    started = time.perf_counter()
    disp_w, disp_h = display_size
    long_side = float(max(disp_w, disp_h))
    diag = math.hypot(disp_w, disp_h)
    unit = long_side / _REF_SIDE
    tol = max(2.0, 3.0 * unit)
    arcs = arc_data["arcs"]
    kinds = classify(arcs, partition.get("extraction"))

    # ---- 弧的采样与证据 ----
    flats = [_flatten(arc["commands"], 1.0) for arc in arcs]
    stroke_flats = [_flatten(item["commands"], 1.0) for item in kept]
    cover = _coverage(flats, stroke_flats, tol)
    solid, sigma = _arc_solidity(flats, lab, saliency, display_size, _side_saliency(arcs, partition), with_sigma=True)
    gate = float(params["line_gate"])
    score = np.maximum(solid, cover)
    lengths = np.array([float(arc["length"]) for arc in arcs])
    # 两侧同色的材质弧：平涂里看不出这条边界，只在阶段二真有笔画的地方画（作内部线，见 _interior），弧本身不描
    same_hex = same_fill(arcs, partition)
    supported = line_supported(arcs, partition.get("extraction"))
    # 两侧同色、但被线稿隔开的边（线稿闭合分区留下的，如身体前面的手臂）仍按材质弧描线：同色且没有线支持才不描
    same = same_hex & ~supported
    material = np.array([kinds[i] == "material" and not same[i] for i in range(len(arcs))], bool)
    # 重点区域的局部分区（见 stage3/focus.py）：两侧都在接缝外面的弧不归这一份画
    # 按物体取舍（可选，ob_lines=1 且分区记了物体，见 stage3/objectmap.py）：跨物体的弧即使两侧同色也算可描
    rule = None
    if int(params.get("ob_lines", 0)) > 0 and objectmap.of_regions(partition.get("extraction"), len(partition["area"])) is not None:
        rule = objectmap.LineRule(partition)
        material |= rule.cross(arcs)
    below = partition.get("below")
    if below is not None:
        material &= np.array([any(k >= 0 and not below[k] for k in (arc["left"], arc["right"])) for arc in arcs], bool)
    # 形体明暗：同一样东西上的明暗台阶（色相相同、只差不大的一档明度、原图上是软边、没有暗线、主体度相同）不描，
    # 色块本身的明暗就交代了形体；物体轮廓和特征线（色相或彩度不同、明度差大、锐边、有暗线、主体与背景之间）照常描。
    # 同色而有线支持的边（上一条）不在此列
    form_ratio = float(params["line_form"])
    form = np.zeros(len(arcs), bool)
    valley = _valley(flats, lab, display_size) if form_ratio > 0 or rule is not None else None
    if form_ratio > 0:
        form = form_shading(arcs, partition, sigma, valley, form_ratio,
                            _edge_colors(arcs, flats, lab, partition["labels"], display_size))
    form &= material & ~(same_hex & supported)
    eligible = material & ~form
    must = np.zeros(len(arcs), bool)
    if rule is not None:
        must = material & rule.outline(arcs)
        eligible = must | (eligible & (rule.cross(arcs) | rule.inner(arcs, valley)))
        form &= ~must
    # 本身就是线的区域（局部宽度不超过 line_thin 倍线宽、又比另一侧暗的细带，如墨线稿的墨带）旁边不再描线。
    # 按弧上的每一段判断：一条弧整段贴着细带就不描，只有一部分贴着时只描其余部分
    width = float(params["line_width"]) * unit
    seg_thin = _thin_segments(arcs, partition, width * float(params["line_thin"]), display_size,
                              width * float(params["line_thin_light"]))
    thin = np.array([_thin_frac(arc, flags) for arc, flags in zip(arcs, seg_thin)])
    eligible &= thin < 1.0
    small_px = float(params.get("line_small", 0.0)) * width
    if small_px > 0:
        per_px = disp_w * disp_h / max(partition["labels"].size, 1)
        side = np.sqrt(np.asarray(partition["area"], np.float64) * per_px)
        if below is not None:
            side[below] = np.inf  # 接缝外侧的区域只剩贴着接缝的一条，面积不作数
        eligible &= np.array([min(side[k] for k in (arc["left"], arc["right"]) if k >= 0) >= small_px for arc in arcs], bool)
    lined = eligible & ((score >= gate) | must)
    # 补缺口时形体明暗弧也算可画：物体轮廓上夹在两段线之间的一小段照样接上；
    # 轮廓线停在半路（线头）时，沿最顺的形体明暗弧接到下一段线上，轮廓保持闭合
    lined = _clean(arcs, eligible, lined, lengths, diag, bridge=form & (thin < 1.0) & (score >= gate))

    # ---- 接成长路径 ----
    # auto 线色：两侧都很暗的轮廓弧改用一种中灰线（黑线在那里看不见），其余仍是黑色；两类各自接路径。内部线不变色
    color = line_color(params["line_color"], partition)
    auto = params["line_color"] == "auto"
    light = np.asarray(partition["fill"], np.float64)[:, 0]
    dark_arc = np.array([auto and min(arc["left"], arc["right"]) >= 0 and max(light[arc["left"]], light[arc["right"]]) < _DARK_SIDE
                         for arc in arcs], bool)
    pieces = _pieces(arcs, lined, seg_thin, 0.01 * diag)
    paths = []
    for dark in (False, True):
        group = [dict(p, id=k) for k, p in enumerate(p for p in pieces if bool(dark_arc[p["arc"]]) == dark)]
        paths += [(cmds, closed, dark) for cmds, closed in chain(group, [True] * len(group))]
    strokes = []
    for commands, closed, dark in paths:
        strokes.append(_stroke(commands, closed, width, _DARK_LINE if dark else color, "primary"))

    # ---- 内部特征线 ----
    inner_kinds = ["same" if same[i] and kinds[i] == "material" else kinds[i] for i in range(len(arcs))]
    if rule is not None and kept:
        depth = _valley(stroke_flats, lab, display_size)
        stay = [k for k in range(len(kept)) if rule.stroke(stroke_flats[k], float(depth[k]), display_size)]
        kept, stroke_flats = [kept[k] for k in stay], [stroke_flats[k] for k in stay]
    inner, reasons = _interior(kept, stroke_flats, flats, inner_kinds, lined, tol, diag, unit,
                               float(params["line_scribble_dense"]), float(params["line_scribble_turn"]))
    inner_w = width * float(params["line_inner_scale"])
    for commands, closed in inner:
        strokes.append(_stroke(commands, closed, inner_w, color, "secondary"))
    for index, item in enumerate(strokes):
        item["index"] = index

    mat = np.array([k == "material" for k in kinds])
    sha = np.array([k == "shadow" for k in kinds])
    path_len = [_length(_flatten(cmds, 1.0)) for cmds, _closed, _dark in paths]
    total = float(sum(path_len))
    stats = {
        "line_length_diag": round(total / diag, 3),
        "material_length_diag": round(float(lengths[mat].sum()) / diag, 3),
        "material_lined_share": round(float(lengths[mat & lined].sum() / max(lengths[mat].sum(), 1e-9)), 4),
        "shadow_length_diag": round(float(lengths[sha].sum()) / diag, 3),
        "shadow_lined_share": round(float(lengths[sha & lined].sum() / max(lengths[sha].sum(), 1e-9)), 4),
        # 两侧同色却画了线的弧长（对角线为单位）
        "same_fill_lined_diag": round(float(lengths[same & lined].sum()) / diag, 4),
        # 判为形体明暗而不描的材质弧长（对角线为单位）；补缺口时仍画上的那部分另记
        "form_skipped_diag": round(float(lengths[form & ~lined].sum()) / diag, 4),
        "form_lined_diag": round(float(lengths[form & lined].sum()) / diag, 4),
        # 因为一侧是细带（本身就是线）而不描的材质弧长
        "thin_skipped_diag": round(float((lengths * thin)[mat & ~same & (score >= gate)].sum()) / diag, 4),
        "arcs": {"material": int(mat.sum()), "shadow": int(sha.sum()), "border": int(sum(k == "border" for k in kinds)),
                 "lined": int(lined.sum())},
        "paths": len(paths),
        "median_path_diag": round(float(np.median(path_len)) / diag, 4) if path_len else 0.0,
        "long_path_share": round(float(sum(v for v in path_len if v > 0.1 * diag)) / max(total, 1e-9), 4),
        "width": round(width, 3),
        "inner_width": round(inner_w, 3),
        "color": color,
        # auto 线色时画成中灰线的轮廓线长（对角线为单位）
        "light_line_diag": round(float(sum(v for v, (_c, _z, dark) in zip(path_len, paths) if dark)) / diag, 4),
        "interior": reasons,
        "ms": round((time.perf_counter() - started) * 1000.0, 2),
    }
    return strokes, stats


# ---------- 弧的分类 ----------


def classify(arcs: list[dict], extraction: dict | None) -> list[str]:
    """material / shadow / border。没有提取信息（rd 分区）时全部区域边界都算材质边。"""
    pair_type: dict[tuple[int, int], str] = {}
    parent: dict[int, int] = {}
    if extraction is not None:
        for item in extraction["boundaries"]:
            pair_type[(min(item["a"], item["b"]), max(item["a"], item["b"]))] = item["type"]
        for item in extraction["regions"]:
            parent[int(item["id"])] = int(item["material"])
    out = []
    for arc in arcs:
        a, b = int(arc["left"]), int(arc["right"])
        if a < 0 or b < 0:
            out.append("border")
            continue
        if extraction is None:
            out.append("material")
            continue
        kind = pair_type.get((min(a, b), max(a, b)))
        if kind is None:
            kind = "shadow" if parent.get(a, a) == parent.get(b, b) else "material"
        out.append("shadow" if kind == "shadow" else "material")
    return out


def same_fill(arcs: list[dict], partition: dict) -> np.ndarray:
    """每条弧两侧区域是否填同一种颜色（按导出的十六进制色比较）；画布边记 False。"""
    hexes = partition.get("hex")
    out = np.zeros(len(arcs), bool)
    if hexes is None:
        return out
    for i, arc in enumerate(arcs):
        a, b = int(arc["left"]), int(arc["right"])
        if 0 <= a < len(hexes) and 0 <= b < len(hexes):
            out[i] = hexes[a] == hexes[b]
    return out


def line_supported(arcs: list[dict], extraction: dict | None) -> np.ndarray:
    """每条弧两侧区域的边界是否有线稿支持（提取信息里标了 lined 的一对，见 stage3/linecells.py）；没有这项信息时全为 False。"""
    out = np.zeros(len(arcs), bool)
    if extraction is None:
        return out
    pairs = {(min(item["a"], item["b"]), max(item["a"], item["b"])) for item in extraction["boundaries"] if item.get("lined")}
    if not pairs:
        return out
    for i, arc in enumerate(arcs):
        a, b = int(arc["left"]), int(arc["right"])
        out[i] = a >= 0 and b >= 0 and (min(a, b), max(a, b)) in pairs
    return out


# ---------- 证据 ----------


def _coverage(flats: list[np.ndarray], stroke_flats: list[np.ndarray], tol: float) -> np.ndarray:
    """每条弧被阶段二实线笔画（select 留下的）覆盖的长度比例。"""
    pts = [p for p in stroke_flats if len(p)]
    out = np.zeros(len(flats))
    if not pts:
        return out
    tree = cKDTree(np.concatenate(pts, axis=0))
    for index, flat in enumerate(flats):
        if len(flat) < 2:
            continue
        dist, _ = tree.query(flat, distance_upper_bound=tol + 1e-6)
        out[index] = float(np.mean(dist <= tol))
    return out


def _segments(arc: dict) -> list[np.ndarray]:
    """弧的每一段（M 之后的 L / C）各自展平；闭合弧的 Z 不单算。"""
    cmds = [c for c in arc["commands"] if c["op"] != "Z"]
    out = []
    for prev, seg in zip(cmds[:-1], cmds[1:]):
        out.append(_flatten([{"op": "M", "p": prev["p"]}, seg], 1.0))
    return out


def _thin_segments(arcs, partition, limit: float, display_size, light_limit: float = 0.0) -> list[np.ndarray]:
    """每条弧每一段是否贴着细带（该段一半以上的采样点是细带）。沿法向两边各量一次：离弧 1.5 工作像素处是哪个区域，
    再量这个区域沿法向有多宽。两种细带：
    - 暗细带：宽度不超过 limit（显示像素）、而且比弧另一侧暗 _THIN_DARK 以上，本身就是线；
    - 亮细带：宽度不超过 light_limit、而且比弧另一侧亮 _THIN_DARK 以上（白镜框贴着黑镜片），另一侧的暗色已经把边交代清楚，
      这一侧的线不描，免得两侧的线把细带盖掉（细带另一边的线照常描，只画一道）。light_limit 为 0 时不管亮细带。"""
    out = []
    labels = partition["labels"]
    height, width = labels.shape
    disp_w, disp_h = display_size
    sx, sy = width / max(disp_w, 1), height / max(disp_h, 1)
    light = np.asarray(partition["fill"], np.float64)[:, 0]
    scale = 0.5 * (sx + sy)
    step = 0.5
    reach = max(limit, light_limit)
    ts = np.arange(0.0, reach * scale + 4.0 + step, step, dtype=np.float32)  # 工作像素
    probe = 3
    idx = np.arange(len(ts))[None, :]
    widths = _band_widths(labels) if reach > 0 else np.full(len(light), np.inf)
    thin_dark = widths <= limit * scale if limit > 0 else np.zeros(len(light), bool)
    thin_light = widths <= light_limit * scale if light_limit > 0 else np.zeros(len(light), bool)
    for arc in arcs:
        segs = _segments(arc)
        flags = np.zeros(len(segs), bool)
        out.append(flags)
        a, b = int(arc["left"]), int(arc["right"])
        if reach <= 0 or a < 0 or b < 0 or not segs:
            continue
        # 每一侧若是细带，记下它的宽度上限
        band = {}
        for r, o in ((a, b), (b, a)):
            if thin_dark[r] and light[r] < light[o] - _THIN_DARK:
                band[r] = limit * scale
            elif thin_light[r] and light[r] > light[o] + _THIN_DARK:
                band[r] = light_limit * scale
        if not band:
            continue
        for k, flat in enumerate(segs):
            if len(flat) < 2:
                continue
            pts = (flat[::2] if len(flat) > 4 else flat).astype(np.float32)
            nrm = _normals(pts, False)
            hit = np.zeros(len(pts), bool)
            for sign in (1.0, -1.0):
                # 工作像素坐标上沿法向走；离弧 1.5 工作像素处的标签定这一边是哪个区域（规整后的弧与像素边界差一两个像素）
                xs = pts[:, None, 0] * sx + sign * nrm[:, None, 0] * ts[None, :]
                ys = pts[:, None, 1] * sy + sign * nrm[:, None, 1] * ts[None, :]
                ids = labels[np.clip(np.floor(ys).astype(np.int64), 0, height - 1), np.clip(np.floor(xs).astype(np.int64), 0, width - 1)]
                side = ids[:, probe]
                cap = np.array([band.get(int(r), -1.0) for r in side])
                # 从弧出发第一次离开该区域的位置；走到头还没离开的算宽
                gone = (idx >= probe) & (ids != side[:, None])
                span = np.argmax(gone, axis=1) * step
                hit |= (cap >= 0) & gone.any(axis=1) & (span <= cap)
            flags[k] = float(np.mean(hit)) >= 0.5
    return out


def _band_widths(labels: np.ndarray) -> np.ndarray:
    """每个区域骨架上局部宽度（两倍距离变换，工作像素）的中位数；中位数不超过某个上限的区域整体像一道线。"""
    count = int(labels.max()) + 1
    out = np.full(count, np.inf)
    for r, box in enumerate(ndimage.find_objects(labels + 1, max_label=count)):
        if box is None:
            continue
        mask = np.pad(labels[box] == r, 1)
        dist = ndimage.distance_transform_edt(mask)
        skel = skeletonize(mask > 0)
        if np.any(skel):
            out[r] = float(np.median(2.0 * dist[skel]))
    return out


def _thin_frac(arc: dict, flags: np.ndarray) -> float:
    """弧上贴着细带的段占弧长的比例。"""
    if len(flags) == 0 or not np.any(flags):
        return 0.0
    cmds = [c for c in arc["commands"] if c["op"] != "Z"]
    seg_len = np.array([float(np.hypot(*(np.asarray(b["p"]) - np.asarray(a["p"])))) for a, b in zip(cmds[:-1], cmds[1:])])
    return float(seg_len[flags].sum() / max(seg_len.sum(), 1e-9))


def _pieces(arcs: list[dict], lined, seg_thin, min_len: float) -> list[dict]:
    """供 chain 使用的画线弧：整条画的照旧；一部分贴着细带的，只留不贴的连续几段（太短的不要），
    切开处是新的端点编号，不与别的弧相接。"""
    out: list[dict] = []
    fresh = -1
    for arc, flags in zip(arcs, seg_thin):
        if not lined[arc["id"]]:
            continue
        if not np.any(flags):
            out.append({**arc, "id": len(out), "arc": arc["id"]})
            continue
        cmds = [c for c in arc["commands"] if c["op"] != "Z"]
        run: list[int] = []
        runs = []
        for k, flag in enumerate(flags):
            if flag:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append(k)
        if run:
            runs.append(run)
        for run in runs:
            segs = [dict(cmds[k + 1]) for k in run]
            pts = _flatten([{"op": "M", "p": cmds[run[0]]["p"]}, *segs], 1.0)
            if _length(pts) < min_len:
                continue
            first, last = run[0] == 0, run[-1] == len(flags) - 1
            start = arc["start"] if first and not arc["closed"] else fresh
            fresh -= 1
            end = arc["end"] if last and not arc["closed"] else fresh
            fresh -= 1
            out.append({"id": len(out), "commands": [{"op": "M", "p": list(cmds[run[0]]["p"])}, *segs], "closed": False,
                        "start": start, "end": end, "length": _length(pts), "arc": arc["id"]})
    return out


def _side_saliency(arcs: list[dict], partition: dict) -> np.ndarray:
    """弧两侧区域主体度的较大者：主体与背景之间的轮廓按主体算重要。"""
    sal = np.asarray(partition["saliency"], np.float64)
    out = np.zeros(len(arcs))
    for i, arc in enumerate(arcs):
        vals = [sal[k] for k in (arc["left"], arc["right"]) if 0 <= k < len(sal)]
        out[i] = max(vals) if vals else 0.0
    return out


def _arc_solidity(flats, lab, saliency, display_size, side_sal=None, with_sigma=False):
    """沿弧横截原图（去纹理的工作分辨率 OKLab）：模糊宽度、两侧色差、主体度，合成与笔画相同的实度。
    主体度取沿弧的主体场均值与两侧区域主体度（side_sal）的较大者。with_sigma 时另返回每条弧的模糊宽度（量不到的记 4）。"""
    disp_w, disp_h = display_size
    height, width = lab.shape[:2]
    sx, sy = width / max(disp_w, 1), height / max(disp_h, 1)
    samples, normals, index = [], [], []
    for i, flat in enumerate(flats):
        if len(flat) < 2:
            continue
        step = max(1, int(len(flat) // 48))
        sample = flat[::3] if len(flat) > 9 else flat
        if len(sample) > 64:
            sample = flat[:: max(3, step)]
        if len(sample) < 2:
            sample = flat[[0, -1]]
        samples.append(sample.astype(np.float32))
        normals.append(_normals(sample.astype(np.float32), False))
        index.append(i)
    out = np.zeros(len(flats))
    sigma = np.full(len(flats), 4.0)
    if samples:
        for i, (sigma_blur, delta_e, s_mean, side_l) in zip(index, _color_profile(samples, normals, lab, saliency, sx, sy)):
            if side_sal is not None:
                s_mean = max(s_mean, float(side_sal[i]))
            out[i] = solidity_of(sigma_blur, delta_e, s_mean, side_l)
            sigma[i] = sigma_blur
    return (out, sigma) if with_sigma else out


def _valley(flats, lab, display_size) -> np.ndarray:
    """沿弧横截原图明度：弧上 ±1.5 像素内的最暗处比两侧（±5、6 像素）较暗的一侧还暗多少（取沿弧中位数，负值记 0）。
    明显为正就是原图上沿这条边有一道暗线（眼皮、唇缝、衣褶、描好的墨线），是特征线的证据；单纯的明暗台阶接近 0。"""
    disp_w, disp_h = display_size
    height, width = lab.shape[:2]
    sx, sy = width / max(disp_w, 1), height / max(disp_h, 1)
    offsets = np.array([-6.0, -5.0, -1.5, 0.0, 1.5, 5.0, 6.0], np.float32)
    out = np.zeros(len(flats))
    for i, flat in enumerate(flats):
        if len(flat) < 3:
            continue
        pts = flat[::2].astype(np.float32)
        nrm = _normals(pts, False)
        xs = (pts[:, None, 0] + nrm[:, None, 0] * offsets[None, :]) * sx
        ys = (pts[:, None, 1] + nrm[:, None, 1] * offsets[None, :]) * sy
        light = _bilinear(lab[..., 0], xs.ravel(), ys.ravel()).reshape(len(pts), len(offsets))
        side = np.minimum(light[:, :2].mean(axis=1), light[:, -2:].mean(axis=1))
        out[i] = max(0.0, float(np.median(side - light[:, 2:5].min(axis=1))))
    return out


def _hue_gap(p: np.ndarray, q: np.ndarray) -> float:
    """两个 OKLab 色的色相差（度，0–180）。"""
    d = math.degrees(math.atan2(p[2], p[1]) - math.atan2(q[2], q[1]))
    return abs((d + 180.0) % 360.0 - 180.0)


def same_family(p, q) -> bool:
    """两个 OKLab 色是否像同一样东西的亮面与暗面：都有彩色时色相差不超过 _FORM_HUE、彩度差不超过 _FORM_CHROMA；
    都近于无彩色时算；一侧无彩色时，只有它是较亮的一侧、亮到 _FORM_HIGHLIGHT 以上（高光把颜色冲淡）、而且彩度差不大才算。"""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    if p[0] < q[0]:
        p, q = q, p
    cp, cq = math.hypot(p[1], p[2]), math.hypot(q[1], q[2])
    if abs(cp - cq) >= _FORM_CHROMA:
        return False
    if min(cp, cq) >= _FORM_NEUTRAL:
        return _hue_gap(p, q) <= _FORM_HUE
    if max(cp, cq) < _FORM_NEUTRAL:
        return True
    return cp < cq and p[0] >= _FORM_HIGHLIGHT


def _edge_colors(arcs, flats, lab, labels, display_size) -> dict[tuple[int, int], dict[int, np.ndarray]]:
    """每对相邻区域在交界处的原图颜色：沿这对区域之间的全部弧，在法向两边 5、6 像素处取样，
    按取样点落在哪个区域归到那一侧，各取中位数。某一侧取样太少（区域很窄）时不给，由调用方退回区域均色。"""
    disp_w, disp_h = display_size
    height, width = lab.shape[:2]
    lh, lw = labels.shape
    sx, sy = width / max(disp_w, 1), height / max(disp_h, 1)
    gx, gy = lw / max(disp_w, 1), lh / max(disp_h, 1)
    offsets = np.array([-6.0, -5.0, 5.0, 6.0], np.float32)
    pooled: dict[tuple[int, int], dict[int, list[np.ndarray]]] = {}
    for arc, flat in zip(arcs, flats):
        a, b = int(arc["left"]), int(arc["right"])
        if a < 0 or b < 0 or a == b or len(flat) < 2:
            continue
        pts = flat[::2].astype(np.float32) if len(flat) > 4 else flat.astype(np.float32)
        nrm = _normals(pts, False)
        xs = (pts[:, None, 0] + nrm[:, None, 0] * offsets[None, :]).ravel()
        ys = (pts[:, None, 1] + nrm[:, None, 1] * offsets[None, :]).ravel()
        cols = _bilinear_lab(lab, xs * sx, ys * sy)
        ids = labels[np.clip((ys * gy).astype(np.int64), 0, lh - 1), np.clip((xs * gx).astype(np.int64), 0, lw - 1)]
        slot = pooled.setdefault((min(a, b), max(a, b)), {a: [], b: []})
        for r in (a, b):
            slot[r].append(cols[ids == r])
    out = {}
    for key, sides in pooled.items():
        got = {r: np.concatenate(v, axis=0) for r, v in sides.items()}
        if all(len(v) >= 6 for v in got.values()):
            out[key] = {r: np.median(v, axis=0) for r, v in got.items()}
    return out


def _shade_step(p, q, ratio: float) -> bool:
    """两个颜色是否像同一样东西上相差一档的明暗：同一色系，明度比（亮 / 暗）不超过 ratio。"""
    lo, hi = sorted((float(p[0]), float(q[0])))
    return same_family(p, q) and hi / max(lo, 0.02) <= ratio


def _dark_spots(pairs, mean: np.ndarray, partition: dict) -> np.ndarray:
    """小而暗的孤立色块（比每个邻居都暗 _SPOT_DARK 倍以上、面积不超过画面的 _SPOT_AREA）：眼睛、鼻孔、嘴缝、纽扣这类特征，
    它们的轮廓是特征线，不按形体明暗处理。"""
    count = len(mean)
    labels = partition["labels"]
    area = np.bincount(labels.ravel(), minlength=count)[:count].astype(np.float64)
    total = float(labels.size)
    darkest_nb = np.full(count, np.inf)
    for a, b in pairs:
        darkest_nb[a] = min(darkest_nb[a], mean[b][0])
        darkest_nb[b] = min(darkest_nb[b], mean[a][0])
    light = mean[:, 0]
    return (area <= _SPOT_AREA * total) & np.isfinite(darkest_nb) & (darkest_nb >= _SPOT_DARK * np.maximum(light, 0.02))


def form_shading(arcs: list[dict], partition: dict, sigma: np.ndarray, valley: np.ndarray, ratio: float,
                 edge_colors: dict | None = None) -> np.ndarray:
    """每条弧是不是形体明暗（同一样东西上的明暗台阶），按区域对判断，同一对区域之间的弧结论相同（不会一条边描一半）。
    颜色看两处：这对区域在交界处的原图颜色（edge_colors，见 _edge_colors；量不到时用均色）按 ratio 判断，
    两块原图均色（partition["mean"]）的明度比也不能超过 max(ratio, _FORM_MEAN_RATIO)；
    模糊宽度和暗线深度按弧长加权取这对区域之间全部弧的平均。
    形体明暗 = 同一色系（same_family）、明度比（亮 / 暗）不超过 ratio、软边（模糊宽度不低于 _FORM_SHARP）、
    没有暗线（深度低于 _FORM_VALLEY）、两侧主体度差低于 _FORM_FIGURE（不是主体与背景之间）。ratio 为 0 时全为 False。"""
    out = np.zeros(len(arcs), bool)
    mean = partition.get("mean")
    if ratio <= 0 or mean is None:
        return out
    mean = np.asarray(mean, np.float64)
    sal = np.asarray(partition["saliency"], np.float64)
    edge_colors = edge_colors or {}
    pairs: dict[tuple[int, int], list[int]] = {}
    for i, arc in enumerate(arcs):
        a, b = int(arc["left"]), int(arc["right"])
        if a >= 0 and b >= 0 and a != b:
            pairs.setdefault((min(a, b), max(a, b)), []).append(i)
    spots = _dark_spots(pairs, mean, partition)
    for (a, b), idx in pairs.items():
        w = np.array([max(float(arcs[i]["length"]), 1e-3) for i in idx])
        blur = float(np.average(np.minimum(sigma[idx], 4.0), weights=w))
        dark = float(np.average(valley[idx], weights=w))
        # 交界处的颜色和两块的均色都得像同一样东西的明暗：边缘模糊（毛毡、虚焦）时交界处两侧差得少，均色才看得出是两样东西
        # 均色只用来认出明度差得很远的两样东西（明度比超过 _FORM_MEAN_RATIO），不跟交界处的颜色比同样严的门槛
        edge = edge_colors.get((a, b), {a: mean[a], b: mean[b]})
        out[idx] = (
            not (spots[a] or spots[b])
            and _shade_step(edge[a], edge[b], ratio)
            and max(mean[a][0], mean[b][0]) <= max(ratio, _FORM_MEAN_RATIO) * max(min(mean[a][0], mean[b][0]), 0.02)
            and blur >= _FORM_SHARP
            and dark < _FORM_VALLEY
            and abs(sal[a] - sal[b]) < _FORM_FIGURE
        )
    return out


def _color_profile(samples, normals, lab, saliency, sx, sy):
    """与 edge_routing._profile_batch 同样的锐度估计（细、粗两种高斯下的峰值梯度之比），
    但横截剖面取 OKLab 在两侧色差方向上的投影，而不只是明度：等明度的色相边（绿对白）也量得出锐度。"""
    pts = np.concatenate(samples, axis=0)
    nrm = np.concatenate(normals, axis=0)
    offsets = np.linspace(-10.0, 10.0, 17, dtype=np.float32)
    disp = pts[:, None, :] + nrm[:, None, :] * offsets[None, :, None]
    flat = disp.reshape(-1, 2)
    cube = _bilinear_lab(lab, flat[:, 0] * sx, flat[:, 1] * sy).reshape(len(pts), len(offsets), 3)
    left = _bilinear_lab(lab, (pts[:, 0] - nrm[:, 0] * 7.0) * sx, (pts[:, 1] - nrm[:, 1] * 7.0) * sy)
    right = _bilinear_lab(lab, (pts[:, 0] + nrm[:, 0] * 7.0) * sx, (pts[:, 1] + nrm[:, 1] * 7.0) * sy)
    diff = right - left
    delta = np.linalg.norm(diff, axis=1)
    axis = diff / np.maximum(delta, 1e-6)[:, None]
    prof = (cube * axis[:, None, :]).sum(axis=2)
    fine = gaussian_filter1d(prof, 0.8, axis=1, mode="nearest")
    coarse = gaussian_filter1d(prof, 2.2, axis=1, mode="nearest")
    spacing = float(offsets[1] - offsets[0])
    peak_fine = np.abs(np.gradient(fine, spacing, axis=1)).max(axis=1)
    peak_coarse = np.abs(np.gradient(coarse, spacing, axis=1)).max(axis=1)
    ratio = peak_fine / (peak_coarse + 1e-8)
    valid = (ratio > 1.05) & (peak_fine > 4e-4)
    sigma = np.full(len(pts), 4.0, np.float32)
    if np.any(valid):
        r2 = np.square(ratio[valid])
        num = 2.2**2 - r2 * (0.8**2)
        den = np.maximum(r2 - 1.0, 1e-4)
        sigma[valid] = np.sqrt(np.clip(num / den, 0.04, 36.0)).astype(np.float32)
        sigma[valid & (ratio > 2.7)] = 0.25
    centre = _bilinear(saliency, pts[:, 0] * sx, pts[:, 1] * sy)
    out = []
    cursor = 0
    for sample in samples:
        sl = slice(cursor, cursor + len(sample))
        cursor += len(sample)
        weights = np.clip(peak_fine[sl], 0.0, None)
        sigma_blur = 2.8 if float(weights.sum()) < 1e-6 else _weighted_median(sigma[sl], weights)
        out.append((
            float(sigma_blur),
            float(np.median(delta[sl])),
            float(np.clip(np.mean(centre[sl]), 0.0, 1.0)),
            (float(np.mean(left[sl, 0])), float(np.mean(right[sl, 0]))),
        ))
    return out


def _clean(arcs, eligible, lined, lengths, diag, bridge=None) -> np.ndarray:
    """补缺口：两端都接着画线弧的短弧（eligible：可画线的材质弧）也画；去孤点：两端都不接画线弧的很短的弧不画。
    接线头（bridge：可用来接的弧，如形体明暗弧）：画线弧停在一个交汇点、那里没有别的画线弧（线头）时，
    沿 bridge 里离开方向最顺（偏离直穿不超过 _CHAIN_DEG）的弧往前走，至多 _BRIDGE_ARCS 条、总长不超过 _BRIDGE_LEN 个对角线，
    走到一个已有画线弧的交汇点就把走过的弧都画上；走不到就不动。"""
    lined = lined.copy()
    ends: dict[int, list[int]] = {}
    for arc in arcs:
        if arc["closed"]:
            continue
        for j in (arc["start"], arc["end"]):
            ends.setdefault(j, []).append(arc["id"])

    def touches(arc, j) -> bool:
        return any(lined[k] for k in ends.get(j, ()) if k != arc["id"])

    short = 0.012 * diag
    for arc in arcs:
        i = arc["id"]
        if lined[i] or not eligible[i] or arc["closed"] or lengths[i] > short:
            continue
        if touches(arc, arc["start"]) and touches(arc, arc["end"]):
            lined[i] = True
    if bridge is not None and np.any(bridge):
        lined = _bridge(arcs, ends, lined, bridge, lengths, _BRIDGE_LEN * diag)
    speck = 0.006 * diag
    for arc in arcs:
        i = arc["id"]
        if not lined[i] or lengths[i] > speck:
            continue
        if arc["closed"] or not (touches(arc, arc["start"]) or touches(arc, arc["end"])):
            lined[i] = False
    return lined


def _bridge(arcs, ends, lined, bridge, lengths, max_len: float) -> np.ndarray:
    """见 _clean：从每个线头沿最顺的 bridge 弧往前走，接到下一段线上。"""
    by_id = {arc["id"]: arc for arc in arcs}
    limit = math.cos(math.radians(_CHAIN_DEG))
    base = lined.copy()
    out = lined.copy()

    def leave(aid: int, j: int) -> np.ndarray:
        arc = by_id[aid]
        return _end_dir(arc, arc["start"] == j)

    for arc in arcs:
        i = arc["id"]
        if not base[i] or arc["closed"]:
            continue
        for j in (arc["start"], arc["end"]):
            if any(base[k] for k in ends.get(j, ()) if k != i):
                continue
            # 线头：沿最顺的弧往前走
            came, at, path, total = i, j, [], 0.0
            for _step in range(_BRIDGE_ARCS):
                d_in = leave(came, at)
                best, best_s = -1, limit
                for k in ends.get(at, ()):
                    if k == came or not bridge[k] or out[k] or k in path or by_id[k]["start"] == by_id[k]["end"]:
                        continue
                    s = -float(np.dot(d_in, leave(k, at)))
                    if s >= best_s:
                        best, best_s = k, s
                if best < 0:
                    break
                path.append(best)
                total += float(lengths[best])
                if total > max_len:
                    break
                nxt = by_id[best]["end"] if by_id[best]["start"] == at else by_id[best]["start"]
                if any(base[k] or out[k] for k in ends.get(nxt, ()) if k != best):
                    out[path] = True
                    break
                came, at = best, nxt
    return out


# ---------- 接成长路径 ----------


def _end_dir(arc: dict, at_start: bool) -> np.ndarray:
    """弧在某一端离开交汇点的单位切向。"""
    cmds = [c for c in arc["commands"] if c["op"] != "Z"]
    if at_start:
        p0 = np.asarray(cmds[0]["p"], np.float64)
        seg = cmds[1]
        q = np.asarray(seg["h1"] if seg["op"] == "C" else seg["p"], np.float64)
        if math.hypot(*(q - p0)) < 1e-6:
            q = np.asarray(seg["p"], np.float64)
        vec = q - p0
    else:
        p1 = np.asarray(cmds[-1]["p"], np.float64)
        seg = cmds[-1]
        prev = np.asarray(cmds[-2]["p"], np.float64)
        q = np.asarray(seg["h2"], np.float64) if seg["op"] == "C" else prev
        if math.hypot(*(q - p1)) < 1e-6:
            q = prev
        vec = q - p1
    norm = math.hypot(vec[0], vec[1])
    return vec / norm if norm > 1e-9 else np.array([1.0, 0.0])


def chain(arcs: list[dict], lined) -> list[tuple[list[dict], bool]]:
    """画线弧在交汇点处两两配对接成路径：离开方向最接近相反的一对先接（偏离 ≤ _CHAIN_DEG），
    一个交汇点只剩两条画线弧时不论角度都接上（拐角处由圆角连接）。返回 [(命令, 是否闭合)]。"""
    by_id = {arc["id"]: arc for arc in arcs}
    at: dict[int, list[tuple[int, int]]] = {}
    out: list[tuple[list[dict], bool]] = []
    for arc in arcs:
        if not lined[arc["id"]]:
            continue
        if arc["closed"]:
            out.append(([dict(c) for c in arc["commands"]], True))
            continue
        at.setdefault(arc["start"], []).append((arc["id"], 0))
        at.setdefault(arc["end"], []).append((arc["id"], 1))
    partner: dict[tuple[int, int], tuple[int, int]] = {}
    limit = math.cos(math.radians(_CHAIN_DEG))
    for _j, items in at.items():
        if len(items) < 2:
            continue
        dirs = {item: _end_dir(by_id[item[0]], item[1] == 0) for item in items}
        cands = []
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                a, b = items[x], items[y]
                straight = -float(np.dot(dirs[a], dirs[b]))  # 1 = 正好相反（直穿）
                cands.append((straight, a, b))
        cands.sort(key=lambda c: -c[0])
        free = set(items)
        for straight, a, b in cands:
            if a not in free or b not in free:
                continue
            if straight >= limit or len(free) == 2:
                partner[a], partner[b] = b, a
                free -= {a, b}
    done: set[int] = set()

    def walk(arc_id: int, enter: int) -> tuple[list[dict], bool]:
        commands: list[dict] = []
        first = (arc_id, enter)
        cur = first
        closed = False
        while True:
            aid, end = cur
            done.add(aid)
            arc = by_id[aid]
            cmds = arc["commands"]
            start, segs = cmds[0]["p"], [c for c in cmds[1:] if c["op"] != "Z"]
            if end == 1:
                start, segs = _reverse(start, segs)
            if not commands:
                commands.append({"op": "M", "p": list(start)})
            commands.extend(dict(s) for s in segs)
            leave = (aid, 1 - end)
            nxt = partner.get(leave)
            if nxt is None:
                break
            if nxt == first:
                closed = True
                break
            if nxt[0] in done:
                break
            cur = nxt
        if closed:
            commands.append({"op": "Z"})
        return commands, closed

    ends = sorted(at.items())
    for _j, items in ends:
        for aid, end in items:
            if aid in done or (aid, end) in partner:
                continue
            out.append(walk(aid, end))
    for arc in arcs:
        if lined[arc["id"]] and not arc["closed"] and arc["id"] not in done:
            out.append(walk(arc["id"], 0))
    return out


# ---------- 内部特征线 ----------


def _interior(kept, stroke_flats, flats, kinds, lined, tol, diag, unit=1.0, dense=0.0, wiggle=0.0):
    """阶段二实线笔画里，大半不沿任何弧走的才留作内部特征线；沿弧的是重复，压在阴影边上的丢掉；
    纹理区里弯来弯去的乱线（_scribbles）丢掉。"""
    reasons = {"kept": 0, "duplicate": 0, "shadow": 0, "short": 0, "scribble": 0, "snapped_ends": 0, "same_fill": 0}
    groups = {"material": [], "shadow": [], "border": [], "same": []}
    lined_pts = []
    for flat, kind, on in zip(flats, kinds, lined):
        if len(flat):
            groups[kind].append(flat)
            if on:
                lined_pts.append(flat)
    trees = {k: cKDTree(np.concatenate(v, axis=0)) for k, v in groups.items() if v}
    lined_tree = cKDTree(np.concatenate(lined_pts, axis=0)) if lined_pts else None
    lined_xy = np.concatenate(lined_pts, axis=0) if lined_pts else None
    out = []
    same_len = 0.0
    min_len = 0.008 * diag
    snap = 2.5 * tol
    cands = []
    for item, pts in zip(kept, stroke_flats):
        if len(pts) < 2:
            continue
        near = {}
        for k, tree in trees.items():
            d, _ = tree.query(pts, distance_upper_bound=tol + 1e-6)
            near[k] = d <= tol
        on_any = np.zeros(len(pts), bool)
        for k, v in near.items():
            if k != "same":  # 沿同色弧的笔画不算重复：那条弧不描，笔画就是那里唯一的线
                on_any |= v
        if "shadow" in near and float(np.mean(near["shadow"])) >= 0.3:
            reasons["shadow"] += 1
            continue
        if float(np.mean(on_any)) >= 0.5:
            reasons["duplicate"] += 1
            continue
        length = _length(pts)
        if length < min_len:
            reasons["short"] += 1
            continue
        cands.append((item, pts, length, float(np.mean(near["same"])) if "same" in near else 0.0))
    keep = _scribbles([c[1] for c in cands], diag, unit, dense, wiggle)
    for (item, pts, length, on_same), ok in zip(cands, keep):
        if not ok:
            reasons["scribble"] += 1
            continue
        commands = [dict(c) for c in item["commands"]]
        closed = bool(item["closed"])
        if not closed and lined_tree is not None:
            reasons["snapped_ends"] += _snap(commands, lined_tree, lined_xy, snap)
        reasons["kept"] += 1
        if on_same > 0:
            reasons["same_fill"] += 1
            same_len += length * on_same
        out.append((commands, closed))
    reasons["same_fill_length_diag"] = round(same_len / diag, 4)
    return out, reasons


def _scribbles(pts_list: list[np.ndarray], diag: float, unit: float, dense: float, wiggle: float) -> np.ndarray:
    """纹理区里的乱线（头发、岩石、草编、格纹）：周围线密、自己又弯来弯去的内部线。返回每条线留不留。
    - 线密：半径 _SCRIBBLE_R（占对角线）的邻域里别的内部线的长度，除以邻域直径（≈ 穿过邻域的别的线有几条），沿线取均值；
    - 弯来弯去：多余转角（总绝对转角减去净转角，度 / 100 像素）。光滑的弧（眼睛、嘴、衣褶、鞋帮）多余转角接近 0，
      不论多密都留；孤立的线不论多弯都留。dense 或 wiggle 为 0 时不过滤。"""
    n = len(pts_list)
    keep = np.ones(n, bool)
    if n < 2 or dense <= 0 or wiggle <= 0:
        return keep
    radius = _SCRIBBLE_R * diag
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(pts_list)])
    tree = cKDTree(np.concatenate(pts_list, axis=0))
    for i, pts in enumerate(pts_list):
        if _excess_turn(pts, 3.0 * max(unit, 0.25)) < wiggle:
            continue
        hits = tree.query_ball_point(pts[::3], radius)
        crowd = float(np.mean([np.count_nonzero(owner[h] != i) for h in hits])) / (2.0 * radius)
        keep[i] = crowd < dense
    return keep


def _excess_turn(pts: np.ndarray, step: float) -> float:
    """多余转角（度 / 100 像素）：按 step 重采样后，各处转角绝对值之和减去净转角。"""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] < 2.0 * step:
        return 0.0
    t = np.arange(0.0, arc[-1], step)
    x, y = np.interp(t, arc, pts[:, 0]), np.interp(t, arc, pts[:, 1])
    ang = np.arctan2(np.diff(y), np.diff(x))
    turn = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
    return math.degrees(float(np.abs(turn).sum() - abs(turn.sum()))) / float(arc[-1]) * 100.0


def _snap(commands: list[dict], tree, xy, radius: float) -> int:
    """开放笔画的端点离画线弧不超过 radius 时挪到弧上最近处，相邻控制点同步平移。"""
    moved = 0
    body = [i for i, c in enumerate(commands) if c["op"] in ("M", "L", "C")]
    if len(body) < 2:
        return 0
    first, last = body[0], body[-1]
    for index, handle in ((first, "next"), (last, "prev")):
        p = np.asarray(commands[index]["p"], np.float64)
        d, k = tree.query(p, distance_upper_bound=radius + 1e-6)
        if not np.isfinite(d) or d < 1e-3:
            continue
        delta = xy[k] - p
        commands[index] = dict(commands[index], p=[float(xy[k][0]), float(xy[k][1])])
        if handle == "next":
            nxt = commands[body[1]]
            if nxt["op"] == "C":
                commands[body[1]] = dict(nxt, h1=[float(nxt["h1"][0] + delta[0]), float(nxt["h1"][1] + delta[1])])
        elif commands[index]["op"] == "C":
            c = commands[index]
            commands[index] = dict(c, h2=[float(c["h2"][0] + delta[0]), float(c["h2"][1] + delta[1])])
        moved += 1
    return moved


# ---------- 线色与描边记录 ----------


def line_color(mode: str, partition: dict) -> str:
    if mode != "tinted":
        return "#000000"
    fill = np.asarray(partition["fill"], np.float64)
    area = np.asarray(partition["area"], np.float64)
    chroma = np.hypot(fill[:, 1], fill[:, 2])
    weight = area * chroma * (chroma > 0.03)
    if float(weight.sum()) <= 0:
        return lab_to_hex((0.18, 0.0, 0.0))
    hue = math.atan2(float((weight * np.sin(np.arctan2(fill[:, 2], fill[:, 1]))).sum()),
                     float((weight * np.cos(np.arctan2(fill[:, 2], fill[:, 1]))).sum()))
    return lab_to_hex((0.18, 0.035 * math.cos(hue), 0.035 * math.sin(hue)))


def _stroke(commands: list[dict], closed: bool, width: float, color: str, tier: str) -> dict:
    return {
        "commands": _round(commands),
        "closed": closed,
        "paint_tier": tier,
        "paint_width": float(width),
        "opacity": 1.0,
        "hex": color,
        "mode": "outline",
        "darker_lab": np.zeros(3, np.float32),
    }


def _round(commands: list[dict]) -> list[dict]:
    out = []
    for cmd in commands:
        item = {"op": cmd["op"]}
        for k in ("p", "h1", "h2"):
            if cmd.get(k) is not None:
                item[k] = [round(float(cmd[k][0]), 2), round(float(cmd[k][1]), 2)]
        out.append(item)
    return out


def _flatten(commands: list[dict], step: float) -> np.ndarray:
    """与 edge_routing._flatten 相同的展平（M/L/C/Z），按段向量化。"""
    parts: list[np.ndarray] = []
    cursor = start = None
    for cmd in commands:
        op = cmd.get("op")
        if op == "M":
            cursor = np.asarray(cmd["p"], np.float32)
            start = cursor
            parts.append(cursor[None])
        elif cursor is None:
            continue
        elif op in ("L", "Z"):
            end = np.asarray(cmd["p"], np.float32) if op == "L" else start
            count = max(1, int(math.ceil(float(np.hypot(*(end - cursor))) / step)))
            ts = (np.arange(1, count + 1, dtype=np.float32) / count)[:, None]
            parts.append(cursor + (end - cursor) * ts)
            cursor = end
        elif op == "C":
            end = np.asarray(cmd["p"], np.float32)
            h1 = np.asarray(cmd["h1"], np.float32)
            h2 = np.asarray(cmd["h2"], np.float32)
            span = float(np.hypot(*(end - cursor)) + np.hypot(*(h1 - cursor)) + np.hypot(*(end - h2)))
            count = max(2, int(math.ceil(span / step / 2.0)))
            t = np.linspace(0.0, 1.0, count, dtype=np.float32)[1:, None]
            u = 1.0 - t
            parts.append(u * u * u * cursor + 3 * u * u * t * h1 + 3 * u * t * t * h2 + t * t * t * end)
            cursor = end
    return np.concatenate(parts, axis=0).astype(np.float32) if parts else np.zeros((0, 2), np.float32)


def _length(pts: np.ndarray) -> float:
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
