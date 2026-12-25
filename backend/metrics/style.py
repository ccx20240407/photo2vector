"""风格指标（绘制层）：配色结构、假轮廓（色带）、造型规整度、线条、平涂程度。

和保真度指标不同，这些数不是"越像照片越好"，而是描述画面是否具有扁平插画的性质。
只读 SVG 文字、独立渲染、原图和（可选）阶段一墨线骨架；不含任何神经网络。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import ImageColor

from metrics import render as svg_render, svggeom
from metrics.boundary import FILL_EDGE_DE, thin, tolerance
from metrics.color import delta_e, to_lab

# ---- 配色 ----
MERGE_DE = 0.03  # 填色之间 OKLab 色差小于它视作同一种颜色（贪心合并，种子按面积从大到小）
CORE_AREA = 0.001  # 色系、明度档只统计面积 ≥ 0.1% 画布的颜色，去掉零星小点
NEUTRAL_C = 0.03  # OKLab 色度低于它算无彩色（中性色系）
HUE_SIGMA = 10.0  # 色相直方图的圆周高斯平滑（度）；相距约 25° 以上的色相才会分成两个色系
L_STEP = 0.04  # 同一色系内明度差小于它算同一档
# ---- 假轮廓 ----
EDGE_DE = 0.03  # 原图在边界两侧的色差至少这么大，才算真实边缘
EDGE_BOX = 5  # 取样窗口沿法向宽 5 px
EDGE_ALONG = 0.015  # 沿边界方向长 max(9, 0.015 × 长边) px：把砖缝、织纹这类细纹理平均掉，只留两侧的系统性差别
# ---- 几何 ----
STRAIGHT_TOL = 0.25  # 曲线控制点离弦线不超过 0.25 px 视作直线
ARC_KAPPA_VAR = 0.15  # 三次曲线 (κmax − κmin) / |κ均值| ≤ 0.15 且不变号，视作圆弧
RUN_MIN = 0.01  # 连续同类线段合成一段"图元"，总长 ≥ 1% 对角线才计入直线/圆弧占比
LINE_MERGE_DEG = 2.0  # 相邻直线方向差 ≤ 2° 合并为同一直线
HV_DEG = 2.0  # 水平/垂直判定
SAMPLE_STEP = 2.0  # 量弯折时的弧长采样步长（px）
TURN_EPS = math.radians(0.05)  # 小于它的转角当作 0（直线上不计拐点）
# ---- 位图模式 ----
FLAT_STD = 0.012  # 5×5 窗口里 OKLab 标准差低于它算平涂像素
QUANT = 0.01  # OKLab 量化步长
DARK_L = 0.35  # 位图模式里"线"的明度上限
LINE_MAX_W = 0.004  # 粗于 2 × 0.004 × 长边的暗色区域不算线


# ====================== 配色 ======================


def palette_structure(lab: np.ndarray, area: np.ndarray) -> dict:
    """颜色（OKLab）及其面积 → 配色结构。area 会归一化。"""
    lab = np.asarray(lab, np.float64).reshape(-1, 3)
    area = np.asarray(area, np.float64).ravel()
    keep = area > 0
    lab, area = lab[keep], area[keep] / max(area[keep].sum(), 1e-12)
    centres, sizes = _greedy_merge(lab, area, MERGE_DE)
    order = np.argsort(-sizes, kind="stable")
    centres, sizes = centres[order], sizes[order]
    out = {
        "colors": int(len(sizes)),
        "colors_90": _cover(sizes, 0.90),
        "colors_95": _cover(sizes, 0.95),
    }
    core = sizes >= CORE_AREA
    fam = hue_families(centres[core], sizes[core])
    out.update(fam["summary"])
    out["families_detail"] = fam["detail"]
    return out


def _greedy_merge(lab: np.ndarray, area: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """按面积从大到小取种子，种子 radius 内的颜色并入；中心取面积加权均值。"""
    order = np.argsort(-area, kind="stable")
    lab, area = lab[order], area[order]
    free = np.ones(len(area), bool)
    centres, sizes = [], []
    for i in range(len(area)):
        if not free[i]:
            continue
        member = free & (np.sqrt(np.sum((lab - lab[i]) ** 2, axis=1)) < radius)
        w = area[member]
        centres.append((lab[member] * w[:, None]).sum(0) / w.sum())
        sizes.append(w.sum())
        free &= ~member
    if not sizes:
        return np.zeros((0, 3)), np.zeros(0)
    return np.array(centres), np.array(sizes)


def _cover(sizes_desc: np.ndarray, frac: float) -> int:
    if len(sizes_desc) == 0:
        return 0
    total = sizes_desc.sum()
    return int(np.searchsorted(np.cumsum(sizes_desc), frac * total - 1e-12) + 1)


def hue_families(lab: np.ndarray, area: np.ndarray) -> dict:
    """色系 = 中性 + 色相聚类。色相用面积加权的 1° 圆周直方图，σ=10° 平滑后按爬山归到各自的峰，
    不用固定分扇区，所以一个色系不会被扇区边界切开。每个色系内再按明度贪心分档。"""
    chroma = np.hypot(lab[:, 1], lab[:, 2]) if len(lab) else np.zeros(0)
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0 if len(lab) else np.zeros(0)
    label = np.full(len(lab), -1, int)  # -1 = 中性
    chromatic = chroma >= NEUTRAL_C
    if np.any(chromatic):
        hist = np.zeros(360)
        np.add.at(hist, np.floor(hue[chromatic]).astype(int) % 360, area[chromatic])
        offs = np.arange(-45, 46)
        kern = np.exp(-0.5 * (offs / HUE_SIGMA) ** 2)
        smooth = np.zeros(360)
        for o, k in zip(offs, kern):
            smooth += k * np.roll(hist, o)
        peak_of = np.arange(360)
        for b in range(360):  # 爬山：每个 1° 格沿上坡走到峰
            cur = b
            while True:
                left, right = (cur - 1) % 360, (cur + 1) % 360
                nxt = cur
                if smooth[left] > smooth[nxt]:
                    nxt = left
                if smooth[right] > smooth[nxt]:
                    nxt = right
                if nxt == cur:
                    break
                cur = nxt
            peak_of[b] = cur
        peaks = sorted(set(peak_of[hist > 0].tolist()))
        parent = {p: p for p in peaks}

        def find(p: int) -> int:
            while parent[p] != p:
                p = parent[p]
            return p

        if len(peaks) > 1:  # 平台上并列的峰（之间的谷不低于较低峰值的 99%）合并
            for i, p in enumerate(peaks):
                q = peaks[(i + 1) % len(peaks)]
                arc = smooth[(p + np.arange((q - p) % 360 + 1)) % 360]
                if arc.min() >= 0.99 * min(smooth[p], smooth[q]):
                    parent[find(q)] = find(p)
        peak_of = np.array([find(p) if p in parent else p for p in peak_of.tolist()])
        label[chromatic] = peak_of[np.floor(hue[chromatic]).astype(int) % 360]
    detail = []
    for fam in sorted(set(label.tolist()), key=lambda f: -area[label == f].sum()):
        sel = label == fam
        steps = _lightness_steps(lab[sel, 0], area[sel])
        detail.append({
            "hue": None if fam < 0 else int(fam),
            "area": round(float(area[sel].sum()), 4),
            "colors": int(sel.sum()),
            "steps": steps,
        })
    fam_area = np.array([d["area"] for d in detail]) if detail else np.zeros(0)
    steps = np.array([d["steps"] for d in detail]) if detail else np.zeros(0)
    summary = {
        "families": len(detail),
        "families_95": _cover(np.sort(fam_area)[::-1], 0.95) if detail else 0,
        "neutral_share": round(float(area[label < 0].sum() / max(area.sum(), 1e-12)), 4) if len(area) else 0.0,
        "steps_mean": round(float((steps * fam_area).sum() / max(fam_area.sum(), 1e-12)), 3) if detail else 0.0,
        "steps_max": int(steps.max()) if detail else 0,
    }
    return {"summary": summary, "detail": detail}


def _lightness_steps(lightness: np.ndarray, area: np.ndarray) -> int:
    """按面积从大到小取种子，明度差 < L_STEP 的并入同一档（不链式传递，渐变色带会被数成多档）。"""
    order = np.argsort(-area, kind="stable")
    seeds: list[float] = []
    for i in order:
        if not any(abs(lightness[i] - s) < L_STEP for s in seeds):
            seeds.append(float(lightness[i]))
    return len(seeds)


def render_palette(crisp_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无抗锯齿渲染 → (标签图, 各标签 OKLab, 各标签像素数)。crisp 渲染只含 SVG 声明的填色。"""
    flat = crisp_rgb.reshape(-1, 3)
    key = (flat[:, 0].astype(np.int32) << 16) | (flat[:, 1].astype(np.int32) << 8) | flat[:, 2].astype(np.int32)
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.uint8)
    lab = to_lab(rgb[None])[0]
    return inv.reshape(crisp_rgb.shape[:2]), lab, counts


def declared_fills(els: list[dict]) -> tuple[int, int]:
    """(声明的不同填色数, 渐变等非纯色填充数)。"""
    seen, paint_servers = set(), 0
    for el in els:
        if svggeom.is_filled(el) and not el["stroke_layer"]:
            value = el["fill"].strip().lower()
            if value.startswith("url("):
                paint_servers += 1
            else:
                seen.add(_rgb(value))
    seen.discard(None)
    return len(seen), paint_servers


def _rgb(value: str):
    try:
        return tuple(ImageColor.getrgb(value)[:3])
    except (ValueError, AttributeError):
        return None


# ====================== 假轮廓 ======================


def false_contours(labels: np.ndarray, label_lab: np.ndarray, reference: np.ndarray, size: tuple[int, int],
                   ink_skel: np.ndarray | None = None) -> tuple[dict, dict]:
    """色块边界（相邻像素填色色差 > 0.02）里，原图在该处没有真实边缘的长度占比。

    真实边缘：边界法向两侧各 s = round(τ)+2 像素处取窗口均值（法向 5 px × 切向 max(9, 0.015 × 长边) px），
    平滑原图的 OKLab 色差 ≥ EDGE_DE。
    有墨线时，τ 内有墨线骨架也算有支持。长度按 Cauchy–Crofton 折算（像素对数 × π/4）。
    """
    tau = tolerance(size)
    s = int(round(tau)) + 2
    lab = to_lab(reference)
    along = max(9, int(round(EDGE_ALONG * max(size)))) | 1
    refs = {  # 竖直边界（左右像素对）用高窗口，水平边界用宽窗口
        1: cv2.blur(lab, (EDGE_BOX, along), borderType=cv2.BORDER_REFLECT),
        0: cv2.blur(lab, (along, EDGE_BOX), borderType=cv2.BORDER_REFLECT),
    }
    h, w = labels.shape
    ink_near = None
    if ink_skel is not None and np.any(ink_skel):
        dist = cv2.distanceTransform(np.where(ink_skel, 0, 255).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ink_near = dist <= tau
    maps = {"edge": np.zeros((h, w), bool), "img": np.zeros((h, w), bool), "ink": np.zeros((h, w), bool)}
    total = sup_img = sup_any = 0
    for axis in (1, 0):
        a = labels[:, :-1] if axis == 1 else labels[:-1, :]
        b = labels[:, 1:] if axis == 1 else labels[1:, :]
        differ = a != b
        ys, xs = np.nonzero(differ)
        if len(ys) == 0:
            continue
        fill_de = np.sqrt(np.sum((label_lab[a[ys, xs]] - label_lab[b[ys, xs]]) ** 2, axis=1))
        keep = fill_de > FILL_EDGE_DE
        ys, xs = ys[keep], xs[keep]
        if axis == 1:
            p, q = (ys, np.clip(xs - s + 1, 0, w - 1)), (ys, np.clip(xs + s, 0, w - 1))
        else:
            p, q = (np.clip(ys - s + 1, 0, h - 1), xs), (np.clip(ys + s, 0, h - 1), xs)
        ref = refs[axis]
        step = np.sqrt(np.sum((ref[p] - ref[q]) ** 2, axis=1))
        img_ok = step >= EDGE_DE
        any_ok = img_ok | (ink_near[ys, xs] if ink_near is not None else False)
        total += len(ys)
        sup_img += int(img_ok.sum())
        sup_any += int(np.sum(any_ok))
        maps["edge"][ys, xs] = True
        maps["img"][ys, xs] |= img_ok
        maps["ink"][ys, xs] |= any_ok
    diag = float(math.hypot(*size))
    k = math.pi / 4.0
    out = {
        "edge_de": EDGE_DE,
        "boundary_per_diag": round(k * total / diag, 3),
        "unsupported_share": round(1.0 - sup_any / total, 4) if total else 0.0,
        "unsupported_per_diag": round(k * (total - sup_any) / diag, 3),
        "supported_per_diag": round(k * sup_any / diag, 3),
        "unsupported_share_image_only": round(1.0 - sup_img / total, 4) if total else 0.0,
        "ink_used": ink_near is not None,
    }
    return out, maps


# 碎斑：同一种颜色、只差明暗的分界（a、b 相差不到 _PATCH_HUE，看得见：色差不小于 _PATCH_STEP）挤在一起
_PATCH_HUE, _PATCH_STEP = 0.06, 0.015
_PATCH_NEAR = 14.0  # 看多大一片：高斯的 σ（长边 1024 时的像素）
_PATCH_LINES, _PATCH_DENSE = 1.8, 2.6  # 附近挤着相当于几条直线的分界，算碎斑、算很碎


def patches(labels: np.ndarray, label_lab: np.ndarray) -> dict:
    """碎斑占画面多少：卷发、格子布、石头被纹理切成迷彩似的一片，分界挤成一团。单独一个影子、一道明暗交界不算。
    只看成品，不分是纹理还是真有那么多细节（驾驶舱、盔甲也会高），所以只拿来比同一张图的两种画法。"""
    line = np.zeros(labels.shape, np.float32)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        d = label_lab[labels[a]] - label_lab[labels[b]]
        half = 0.5 * ((np.hypot(d[..., 1], d[..., 2]) <= _PATCH_HUE) & (np.linalg.norm(d, axis=-1) >= _PATCH_STEP))
        line[a] += half
        line[b] += half
    sigma = _PATCH_NEAR * max(labels.shape) / 1024.0
    # 像素边长 → 线长（斜线的台阶多算四分之一）→ 折成附近有几条直线
    dense = cv2.GaussianBlur(line / 1.27, (0, 0), sigma, borderType=cv2.BORDER_REFLECT) * math.sqrt(2.0 * math.pi) * sigma
    return {"area": round(float((dense > _PATCH_LINES).mean()), 4), "dense_area": round(float((dense > _PATCH_DENSE).mean()), 4)}


def false_contour_panel(reference: np.ndarray, shapes_rgb: np.ndarray, maps: dict) -> np.ndarray:
    """两栏：平滑原图 | 只看色块渲染（淡化）上的边界：绿 = 原图有边缘，蓝 = 只有墨线支持，红 = 无支持（假轮廓）。"""
    ref_u8 = np.clip(np.round(reference * 255.0), 0, 255).astype(np.uint8)
    base = (0.45 * shapes_rgb.astype(np.float32) + 0.55 * 235.0).astype(np.uint8)
    kernel = np.ones((2, 2), np.uint8)
    edge = maps["edge"]
    layers = [
        (edge & ~maps["ink"], (230, 0, 40)),
        (edge & maps["ink"] & ~maps["img"], (40, 90, 255)),
        (edge & maps["img"], (0, 160, 60)),
    ]
    for mask, rgb in layers:
        base[cv2.dilate(mask.astype(np.uint8), kernel) > 0] = rgb
    gap = np.full((ref_u8.shape[0], 6, 3), 16, np.uint8)
    return np.hstack([ref_u8, gap, base])


# ====================== 几何 ======================


def _classify(seg) -> dict:
    pts = svggeom.sample_seg(seg, 1.0)
    length = svggeom.poly_length(pts)
    info = {"kind": "curve", "len": length, "pts": pts}
    if length < 1e-9:
        info["kind"] = "zero"
        return info
    kind = seg[0]
    if kind == "L":
        d = seg[2] - seg[1]
        info.update(kind="line", ang=math.atan2(d[1], d[0]))
        return info
    if kind == "C":
        p0, c1, c2, p1 = seg[1:]
        chord = p1 - p0
        cl = float(np.linalg.norm(chord))
        if cl > 1e-9:
            n = np.array([-chord[1], chord[0]]) / cl
            u = chord / cl
            dev = max(abs(float(np.dot(c - p0, n))) for c in (c1, c2))
            proj = [float(np.dot(c - p0, u)) for c in (c1, c2)]
            if dev <= STRAIGHT_TOL and min(proj) >= -STRAIGHT_TOL and max(proj) <= cl + STRAIGHT_TOL:
                info.update(kind="line", ang=math.atan2(chord[1], chord[0]))
                return info
        kap = svggeom.cubic_curvature(seg)
        if np.all(np.isfinite(kap)):
            mean = float(np.mean(kap))
            if abs(mean) > 1e-9 and np.all(np.sign(kap) == np.sign(mean)) and (kap.max() - kap.min()) / abs(mean) <= ARC_KAPPA_VAR:
                r = 1.0 / abs(mean)
                mid = svggeom.bezier(seg, np.array([0.5]))[0]
                tangent = pts[min(len(pts) - 1, len(pts) // 2 + 1)] - pts[max(0, len(pts) // 2 - 1)]
                normal = np.array([-tangent[1], tangent[0]]) / max(np.linalg.norm(tangent), 1e-12)
                centre = mid + normal * r * np.sign(mean)
                info.update(kind="arc", centre=centre, r=r, sign=np.sign(mean))
        return info
    _k, _p0, _p1, cx, cy, rx, ry, _phi, _t1, dt = seg
    if abs(rx - ry) <= 0.02 * max(rx, ry):
        info.update(kind="arc", centre=np.array([cx, cy]), r=0.5 * (rx + ry), sign=np.sign(dt))
    else:
        info.update(kind="conic")
    return info


def _compatible(run: dict, seg: dict) -> bool:
    if run["kind"] != seg["kind"]:
        return False
    if seg["kind"] == "line":
        diff = abs((seg["ang"] - run["ang"] + math.pi) % (2 * math.pi) - math.pi)
        return diff <= math.radians(LINE_MERGE_DEG)
    if seg["kind"] == "arc":
        tol = max(1.0, 0.05 * run["r"])
        return seg["sign"] == run["sign"] and abs(seg["r"] - run["r"]) <= tol and np.linalg.norm(seg["centre"] - run["centre"]) <= tol
    return False


def _on_border(seg, size) -> bool:
    """两端都贴着画布同一条边（1 px 内）的直线是裁切边，不是造型。"""
    if size is None or seg[0] != "L":
        return False
    (x0, y0), (x1, y1) = seg[1], seg[2]
    w, h = size
    return (max(x0, x1) <= 1 or min(x0, x1) >= w - 1 or max(y0, y1) <= 1 or min(y0, y1) >= h - 1)


def geometry(subs: list[dict], diag: float, size: tuple[int, int] | None = None) -> dict:
    """一组子路径的造型规整度。贴画布边的直线（裁切边）不计入。"""
    total = 0.0
    nseg = 0
    straight_raw = arc_raw = 0.0
    straight = arc = 0.0
    line_runs: list[tuple[float, float]] = []  # (方向 0..180°, 长度)
    inflections = 0
    abs_turn = net_excess = path_len = 0.0
    min_run = RUN_MIN * diag
    for sub in subs:
        pairs = [(seg, _classify(seg)) for seg in sub["segs"]]
        pairs = [(seg, info) for seg, info in pairs if info["kind"] != "zero"]
        every = [info for _seg, info in pairs]
        if not every:
            continue
        pts = np.vstack([every[0]["pts"][:1]] + [i["pts"][1:] for i in every])
        inf, at, net = _turning(pts, sub["closed"])
        inflections += inf
        abs_turn += at
        net_excess += at - abs(net)
        path_len += sum(i["len"] for i in every)
        infos = [info for seg, info in pairs if not _on_border(seg, size)]
        if not infos:
            continue
        nseg += len(infos)
        runs: list[dict] = []
        for info in infos:
            total += info["len"]
            if info["kind"] == "line":
                straight_raw += info["len"]
            elif info["kind"] in {"arc", "conic"}:
                arc_raw += info["len"]
            if runs and _compatible(runs[-1], info):
                runs[-1]["len"] += info["len"]
            else:
                runs.append(dict(info))
        for run in runs:
            if run["len"] < min_run and not (run["kind"] == "conic"):
                continue
            if run["kind"] == "line":
                straight += run["len"]
                line_runs.append((math.degrees(run["ang"]) % 180.0, run["len"]))
            elif run["kind"] in {"arc", "conic"}:
                arc += run["len"]
    out = {
        "contour_length": round(total, 1),
        "segments": nseg,
        "straight_share": round(straight / total, 4) if total else 0.0,
        "arc_share": round(arc / total, 4) if total else 0.0,
        "primitive_share": round((straight + arc) / total, 4) if total else 0.0,
        "straight_share_raw": round(straight_raw / total, 4) if total else 0.0,
        "arc_share_raw": round(arc_raw / total, 4) if total else 0.0,
        "inflections_per_100px": round(100.0 * inflections / path_len, 3) if path_len else 0.0,
        "excess_turn_deg_per_100px": round(100.0 * math.degrees(net_excess) / path_len, 2) if path_len else 0.0,
        "mean_segment_len_diag": round(total / nseg / diag, 5) if nseg else 0.0,
    }
    out.update(_directions(line_runs))
    return out


def _turning(pts: np.ndarray, closed: bool) -> tuple[int, float, float]:
    """弧长重采样后的转角：拐点数（显著转角的变号次数）、总绝对转角、净转角。"""
    if closed and np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
        pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = cum[-1]
    if length < 2 * SAMPLE_STEP:
        return 0, 0.0, 0.0
    n = max(3, int(length / SAMPLE_STEP))
    s = np.linspace(0.0, length, n + 1)
    if closed:
        s = s[:-1]
    rs = np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], axis=1)
    d = np.diff(np.vstack([rs, rs[:1]]) if closed else rs, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.diff(np.concatenate([ang, ang[:1]]) if closed else ang)
    turn = (turn + math.pi) % (2 * math.pi) - math.pi
    sig = np.sign(turn[np.abs(turn) > TURN_EPS])
    changes = int(np.count_nonzero(sig[1:] != sig[:-1])) if len(sig) > 1 else 0
    if closed and len(sig) > 1 and sig[0] != sig[-1]:
        changes += 1
    return changes, float(np.abs(turn).sum()), float(turn.sum())


def _directions(runs: list[tuple[float, float]]) -> dict:
    """直线方向：水平/垂直（±2°）占比；最重的 4 个方向（各 ±2° 窗口，贪心取）承担的长度占比。"""
    if not runs:
        return {"hv_share": None, "parallel_top4": None}
    ang = np.array([r[0] for r in runs])
    w = np.array([r[1] for r in runs])
    total = w.sum()
    dist_h = np.minimum(ang, 180.0 - ang)
    dist_v = np.abs(ang - 90.0)
    hv = w[(dist_h <= HV_DEG) | (dist_v <= HV_DEG)].sum() / total
    hist = np.zeros(360)  # 0.5° 一格
    np.add.at(hist, np.floor(ang * 2).astype(int) % 360, w)
    taken = 0.0
    for _ in range(4):
        window = sum(np.roll(hist, k) for k in range(-4, 5))
        c = int(np.argmax(window))
        if window[c] <= 0:
            break
        taken += window[c]
        for k in range(-4, 5):
            hist[(c + k) % 360] = 0.0
    return {"hv_share": round(float(hv), 4), "parallel_top4": round(float(taken / total), 4)}


# ====================== 线条与平涂 ======================


def line_style(els: list[dict], scale: float, stroke_geo: dict, lab_of) -> dict:
    widths, lengths, colors, opac = [], [], [], 0
    envelopes = 0
    for el in els:
        if el["envelope"] and svggeom.is_filled(el):
            envelopes += 1
        if not svggeom.is_stroked(el):
            continue
        width = svggeom._num(el.get("stroke-width"), 1.0) * scale
        length = sum(svggeom.poly_length(svggeom.sample_seg(sg, 2.0)) for sub in svggeom.subpaths(el, scale) for sg in sub["segs"])
        widths.append(width)
        lengths.append(length)
        if el["opacity"] * svggeom._num(el.get("stroke-opacity"), 1.0) < 0.999:
            opac += 1
        rgb = _rgb(el["stroke"].strip().lower())
        if rgb is not None:
            colors.append(rgb)
    out = {"count": len(widths), "envelopes": envelopes, "opacity_lt1": opac}
    if widths:
        w = np.round(np.array(widths), 1)
        L = np.array(lengths) + 1e-9
        uniq = np.unique(w)
        mode = uniq[int(np.argmax([L[w == u].sum() for u in uniq]))]
        mean = float((w * L).sum() / L.sum())
        out.update(
            widths_distinct=int(len(uniq)),
            width_modal=float(mode),
            width_modal_share=round(float(L[np.abs(w - mode) <= 0.1 * mode].sum() / L.sum()), 4),
            width_cv=round(float(math.sqrt(((w - mean) ** 2 * L).sum() / L.sum()) / max(mean, 1e-9)), 4),
            total_length_diag=round(float(L.sum()) / stroke_geo["diag"], 3),
        )
        if colors:
            lab = lab_of(np.array(colors, np.uint8))
            out["colors"] = int(len(_greedy_merge(lab, np.ones(len(lab)), MERGE_DE)[1]))
    return out


def stroke_alignment(boundary_mask: np.ndarray, stroke_cover: np.ndarray, size: tuple[int, int]) -> dict:
    """色块边界有多少被描边覆盖（τ 内）；描边中心线有多少落在色块边界上（τ 内），其余在色块内部。"""
    tau = tolerance(size)
    out = {}
    centre = thin(stroke_cover)
    if np.any(stroke_cover) and np.any(boundary_mask):
        d_stroke = cv2.distanceTransform(np.where(stroke_cover, 0, 255).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_edge = cv2.distanceTransform(np.where(boundary_mask, 0, 255).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        out["boundary_stroked_share"] = round(float(np.mean(d_stroke[boundary_mask] <= tau)), 4)
        out["stroke_on_boundary_share"] = round(float(np.mean(d_edge[centre] <= tau)), 4) if np.any(centre) else 0.0
    else:
        out["boundary_stroked_share"] = 0.0
        out["stroke_on_boundary_share"] = 0.0
    return out


def flatness(svg_text: str, els: list[dict]) -> dict:
    counts = {"gradients": 0, "filters": 0, "masks": 0, "patterns": 0, "images": 0}
    for node in ET.fromstring(svg_text).iter():
        if not isinstance(node.tag, str):
            continue
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in {"linearGradient", "radialGradient"}:
            counts["gradients"] += 1
        elif tag == "filter":
            counts["filters"] += 1
        elif tag == "mask":
            counts["masks"] += 1
        elif tag == "pattern":
            counts["patterns"] += 1
        elif tag == "image":
            counts["images"] += 1
    counts["fill_opacity_lt1"] = sum(
        1 for el in els
        if svggeom.is_filled(el) and not el["stroke_layer"] and el["opacity"] * svggeom._num(el.get("fill-opacity"), 1.0) < 0.999
    )
    counts["paint_server_fills"] = declared_fills(els)[1]
    return counts


# ====================== 位图模式 ======================


def raster_style(rgb: np.ndarray) -> dict:
    """只有位图时能量的风格性质：平涂像素占比、平涂像素的配色结构、细暗线估计。"""
    lab = to_lab(np.asarray(rgb)).astype(np.float32)
    h, w = lab.shape[:2]
    mean = cv2.blur(lab, (5, 5), borderType=cv2.BORDER_REFLECT)
    sq = cv2.blur(lab * lab, (5, 5), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(np.sum(sq - mean * mean, axis=2), 0.0))
    flat = std < FLAT_STD
    out = {"flat_share": round(float(flat.mean()), 4)}
    q = np.clip(np.round(lab[flat] / QUANT).astype(np.int64) + np.array([0, 64, 64]), 0, 127)
    if len(q):
        counts = np.bincount((q[:, 0] << 14) | (q[:, 1] << 7) | q[:, 2], minlength=1 << 21)
        keys = np.flatnonzero(counts)
        bins = np.stack([keys >> 14, (keys >> 7) & 127, keys & 127], axis=1) - np.array([0, 64, 64])
        out["palette"] = palette_structure(bins.astype(np.float64) * QUANT, counts[keys].astype(np.float64))
    out["lines"] = _raster_lines(lab, (w, h))
    return out


def _raster_lines(lab: np.ndarray, size: tuple[int, int]) -> dict:
    """细暗线：明度 < DARK_L、且用半径 r 的圆盘开运算会被去掉的部分（宽度 ≤ 2r）。"""
    dark = (lab[:, :, 0] < DARK_L).astype(np.uint8)
    r = max(2, int(round(LINE_MAX_W * max(size))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    thin_dark = ((dark > 0) & ~(cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel) > 0)).astype(np.uint8)
    # 再用 2×2 开运算去掉粗暗块边缘的一像素毛边；因此宽度不到 2 px 的线测不到
    thin_dark = cv2.morphologyEx(thin_dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    out = {"dark_share": round(float(dark.mean()), 4), "thin_dark_share": round(float(thin_dark.mean()), 4)}
    if np.any(thin_dark):
        skel = int(np.count_nonzero(thin(thin_dark)))
        out["thin_dark_length_diag"] = round(skel / math.hypot(*size), 3)
        out["thin_dark_width_px"] = round(float(np.count_nonzero(thin_dark)) / max(skel, 1), 2)  # 面积 / 中心线长
    return out


# ====================== 汇总 ======================


def _palette_image(svg_text: str, size: tuple[int, int]) -> np.ndarray | None:
    """Count the designed fills of gradient paths while retaining spatial scores."""
    if "data-palette-fill=" not in svg_text:
        return None
    root = ET.fromstring(svg_text)
    changed = False
    for node in root.iter():
        color = node.get("data-palette-fill", "")
        if node.get("fill", "").startswith("url(") and _rgb(color) is not None:
            node.set("fill", color)
            changed = True
    if not changed:
        return None
    snapshot = svg_render.shapes_only(ET.tostring(root, encoding="unicode"))
    return svg_render.render(snapshot, size, crisp=True)


def style_metrics(svg_text: str, size: tuple[int, int], reference: np.ndarray, crisp_shapes: np.ndarray,
                  crisp_full: np.ndarray, full: np.ndarray, ink_skel: np.ndarray | None = None) -> tuple[dict, dict]:
    """返回 (style 指标块, 附带图像)。reference 为平滑原图（float [0,1]，画布尺寸）。"""
    diag = float(math.hypot(*size))
    els, scale, _canvas = svggeom.elements(svg_text, (float(size[0]), float(size[1])))
    labels, label_lab, counts = render_palette(crisp_shapes)
    pal = palette_structure(label_lab, counts.astype(np.float64))
    pal = {"fills": int(len(counts)), "fills_declared": declared_fills(els)[0], **pal}

    fc, maps = false_contours(labels, label_lab, reference, size, ink_skel)

    shape_subs, stroke_subs, ground = [], [], 0
    prims = {"circle": 0, "ellipse": 0, "rect": 0}
    prim_area = 0.0
    shape_count = 0
    for el in els:
        if svggeom.is_filled(el) and not el["stroke_layer"]:
            if svggeom.is_ground(el, size, scale):
                ground += 1
                continue
            shape_count += 1
            shape_subs += svggeom.subpaths(el, scale)
            if el["tag"] in prims:
                prims[el["tag"]] += 1
                prim_area += _primitive_area(el, scale)
        if svggeom.is_stroked(el) and not el["envelope"]:
            stroke_subs += svggeom.subpaths(el, scale)
    geo_shapes = geometry(shape_subs, diag, size)
    anchors = sum(len(sub["segs"]) + (0 if sub["closed"] else 1) for sub in shape_subs)
    geo_shapes["anchors_per_shape"] = round(anchors / shape_count, 2) if shape_count else 0.0
    geo = {
        "shapes": geo_shapes,
        "strokes": geometry(stroke_subs, diag, size),
        "primitives": {**prims, "area_share": round(min(prim_area / (size[0] * size[1]), 1.0), 4)},
    }

    stroke_cover = delta_e(to_lab(crisp_full), to_lab(crisp_shapes)) > FILL_EDGE_DE
    lines = line_style(els, scale, {"diag": diag}, lambda rgb: to_lab(rgb[None])[0])
    lines.update(stroke_alignment(maps["edge"], stroke_cover, size))

    record = {
        "palette": pal,
        "false_contour": fc,
        "patches": patches(labels, label_lab),
        "geometry": geo,
        "lines": lines,
        "flat": flatness(svg_text, els),
        "raster": raster_style(full),
    }
    designed = _palette_image(svg_text, size)
    if designed is not None:
        _, designed_lab, designed_counts = render_palette(designed)
        record["designed_palette"] = {
            "fills": int(len(designed_counts)),
            **palette_structure(designed_lab, designed_counts.astype(np.float64)),
        }
    return record, {"false_contour": false_contour_panel(reference, crisp_shapes, maps)}


def _primitive_area(el: dict, scale: float) -> float:
    a = el["node"].attrib
    n = svggeom._num
    if el["tag"] == "circle":
        return math.pi * (n(a.get("r"), 0.0) * scale) ** 2
    if el["tag"] == "ellipse":
        return math.pi * n(a.get("rx"), 0.0) * n(a.get("ry"), 0.0) * scale * scale
    return n(a.get("width"), 0.0) * n(a.get("height"), 0.0) * scale * scale
