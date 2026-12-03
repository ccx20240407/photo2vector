"""描线（D-4）：轮廓线就是共享边界弧本身，按边界类型挑选；再加上阶段二里真正落在区域内部的特征线。

- 每条弧分类：材质边、阴影边（材质与自己的阴影块，或提取层标成 shadow 的一对）、画布边。
- 材质弧画不画线：沿弧量原图边缘的实度（与 edge_routing.measure 同一公式：锐度 × 反差 × 主体度），
  或者被阶段二的实线笔画覆盖的比例，二者取大，不低于 line_gate 就画。阴影弧、画布边从不画线。
- 画线的弧在交汇点处按切向接成长路径：直穿过去的一对优先，只剩两条时拐角也接上。
- 阶段二笔画：大半落在任何一条弧上的是重复（或阴影边），丢掉；其余是内部特征线，端点靠近线时吸附上去。
坐标均为显示像素。
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from stage3.arcs import _reverse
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
    # 线色："black" 纯黑；"tinted" 按全图主色相染色的近黑
    "line_color": "black",
}

OUTLINE_RANGES = {
    "line_gate": (0.0, 1.0),
    "line_width": (0.5, 12.0),
    "line_inner_scale": (0.3, 1.0),
}

LINE_MODES = {"strokes", "outline"}
LINE_COLORS = {"black", "tinted"}

_REF_SIDE = 1024.0
# 交汇点处两条弧离开方向偏离 180° 不超过此角度，算一条边界穿过去（三条及以上画线弧相会时）
_CHAIN_DEG = 50.0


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
    solid = _arc_solidity(flats, lab, saliency, display_size, _side_saliency(arcs, partition))
    gate = float(params["line_gate"])
    score = np.maximum(solid, cover)
    lengths = np.array([float(arc["length"]) for arc in arcs])
    lined = np.array([kinds[i] == "material" and score[i] >= gate for i in range(len(arcs))], bool)
    lined = _clean(arcs, kinds, lined, lengths, diag)

    # ---- 接成长路径 ----
    width = float(params["line_width"]) * unit
    color = line_color(params["line_color"], partition)
    paths = chain(arcs, lined)
    strokes = []
    for commands, closed in paths:
        strokes.append(_stroke(commands, closed, width, color, "primary"))

    # ---- 内部特征线 ----
    inner, reasons = _interior(kept, stroke_flats, flats, kinds, lined, tol, diag)
    inner_w = width * float(params["line_inner_scale"])
    for commands, closed in inner:
        strokes.append(_stroke(commands, closed, inner_w, color, "secondary"))
    for index, item in enumerate(strokes):
        item["index"] = index

    mat = np.array([k == "material" for k in kinds])
    sha = np.array([k == "shadow" for k in kinds])
    path_len = [_length(_flatten(cmds, 1.0)) for cmds, _closed in paths]
    total = float(sum(path_len))
    stats = {
        "line_length_diag": round(total / diag, 3),
        "material_length_diag": round(float(lengths[mat].sum()) / diag, 3),
        "material_lined_share": round(float(lengths[mat & lined].sum() / max(lengths[mat].sum(), 1e-9)), 4),
        "shadow_length_diag": round(float(lengths[sha].sum()) / diag, 3),
        "shadow_lined_share": round(float(lengths[sha & lined].sum() / max(lengths[sha].sum(), 1e-9)), 4),
        "arcs": {"material": int(mat.sum()), "shadow": int(sha.sum()), "border": int(sum(k == "border" for k in kinds)),
                 "lined": int(lined.sum())},
        "paths": len(paths),
        "median_path_diag": round(float(np.median(path_len)) / diag, 4) if path_len else 0.0,
        "long_path_share": round(float(sum(v for v in path_len if v > 0.1 * diag)) / max(total, 1e-9), 4),
        "width": round(width, 3),
        "inner_width": round(inner_w, 3),
        "color": color,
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


def _side_saliency(arcs: list[dict], partition: dict) -> np.ndarray:
    """弧两侧区域主体度的较大者：主体与背景之间的轮廓按主体算重要。"""
    sal = np.asarray(partition["saliency"], np.float64)
    out = np.zeros(len(arcs))
    for i, arc in enumerate(arcs):
        vals = [sal[k] for k in (arc["left"], arc["right"]) if 0 <= k < len(sal)]
        out[i] = max(vals) if vals else 0.0
    return out


def _arc_solidity(flats, lab, saliency, display_size, side_sal=None) -> np.ndarray:
    """沿弧横截原图（去纹理的工作分辨率 OKLab）：模糊宽度、两侧色差、主体度，合成与笔画相同的实度。
    主体度取沿弧的主体场均值与两侧区域主体度（side_sal）的较大者。"""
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
    if not samples:
        return out
    for i, (sigma_blur, delta_e, s_mean, side_l) in zip(index, _color_profile(samples, normals, lab, saliency, sx, sy)):
        if side_sal is not None:
            s_mean = max(s_mean, float(side_sal[i]))
        out[i] = solidity_of(sigma_blur, delta_e, s_mean, side_l)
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


def _clean(arcs, kinds, lined, lengths, diag) -> np.ndarray:
    """补缺口：两端都接着画线弧的短材质弧也画；去孤点：两端都不接画线弧的很短的弧不画。"""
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
        if lined[i] or kinds[i] != "material" or arc["closed"] or lengths[i] > short:
            continue
        if touches(arc, arc["start"]) and touches(arc, arc["end"]):
            lined[i] = True
    speck = 0.006 * diag
    for arc in arcs:
        i = arc["id"]
        if not lined[i] or lengths[i] > speck:
            continue
        if arc["closed"] or not (touches(arc, arc["start"]) or touches(arc, arc["end"])):
            lined[i] = False
    return lined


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


def _interior(kept, stroke_flats, flats, kinds, lined, tol, diag):
    """阶段二实线笔画里，大半不沿任何弧走的才留作内部特征线；沿弧的是重复，压在阴影边上的丢掉。"""
    reasons = {"kept": 0, "duplicate": 0, "shadow": 0, "short": 0, "snapped_ends": 0}
    groups = {"material": [], "shadow": [], "border": []}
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
    min_len = 0.008 * diag
    snap = 2.5 * tol
    for item, pts in zip(kept, stroke_flats):
        if len(pts) < 2:
            continue
        near = {}
        for k, tree in trees.items():
            d, _ = tree.query(pts, distance_upper_bound=tol + 1e-6)
            near[k] = d <= tol
        on_any = np.zeros(len(pts), bool)
        for v in near.values():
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
        commands = [dict(c) for c in item["commands"]]
        closed = bool(item["closed"])
        if not closed and lined_tree is not None:
            reasons["snapped_ends"] += _snap(commands, lined_tree, lined_xy, snap)
        reasons["kept"] += 1
        out.append((commands, closed))
    return out, reasons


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
