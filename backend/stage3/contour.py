"""轮廓规整（S-1）：像人画插画那样定轮廓——直的画直，尖角留住，弯的一笔带过。

旧的拟合（regularize.py）先找角、再在两个角之间一段段接弧，前后强制切线连续；转折不到 70° 的角被漏掉时，
直线只能甩出一道弧去迁就，窗框被弯、尖角被磨圆。这里倒过来：

1. 连线：在交汇点上几乎直着穿过去的两段边界连成一条长链一起拟合（桌沿被桌腿隔成三截，仍是一条直线）。
2. 骨架：每条链用最少的直线和抛物线弧覆盖，偏离不超过容差（顶点之间动态规划）。
3. 对齐：长直线的方向对齐到水平、竖直和画面里反复出现的方向（窗格、书脊互相平行）。
4. 判角：转折集中在几个像素之内、两侧都够长的才是角，落在两条直线的交点上；转折摊开的是曲线。
5. 曲线：两个角或两条直线之间的弯段，能当一段椭圆弧就画椭圆弧，否则一条三次曲线，放不下才在偏得最远处断开（切线连续）。
6. 交汇点落在画好的线上：别的边界在这里碰上来时，端点跟着走，不留缝。

输入输出与 regularize.regularize 相同，arcs.build_shapes 按 geo_fit 选用哪一个。坐标均为显示像素。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_closing

from stage3.regularize import _bez, _fit_cubic, _unit, area_violations, bounded_smooth, chain_tangents, crossing_arcs, half_widths, interior_distance

_EASE = 0.8  # 偏离容差 = 它 × 概括尺度（geo_scale）在这一点上允许的偏移
_ARC_COST = 1.55  # 一段弧顶几段直线：弧只在省得下线段时用
_ARC_TOL = 0.8  # 弧的容差是直线的这么多倍：为了简单可以把线画直，但不能为了省一段，把末端有个小缺口的长直边拉成弧
_VERTS = 90  # 一条链最多几个候选顶点
_LINK_DEG = 30.0  # 交汇点上转折不到它的两段边界连成一条
_LINK_REACH = 9.0  # 量交汇点处方向时看多远
_CORNER_DEG, _CORNER_SOLID = 22.0, 0.62  # 角：总转折至少这么大，且几个像素内就转过其中的这么多
_ARM, _ARM_SURE, _CORNER_SHORT = 1.6, 4.0, 25.0  # 角的两侧至少 _ARM × 尺度长；不到 _ARM_SURE × 尺度的，转折要再大些（最多加 _CORNER_SHORT 度）
_CALM, _CALM_FIT = 0.7, 0.45  # 弯段先抹平：挪动不超过 _CALM × 容差；抹平之后按 _CALM_FIT × 容差拟合
_LINE_MIN, _LINE_FLAT = 18.0, 0.012  # 当作直线的最短长度、最大拱高（占长度）
_SNAP_DEG, _SNAP_AXIS = 3.0, 1.2  # 长直线的方向吸到画面里反复出现的方向、吸到水平竖直的范围（度）
_ELLIPSE_SWEEP = 75.0  # 弯过这么多度的弯段才试椭圆弧


# ---------- 点列 ----------


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a[0] * b[0] + a[1] * b[1])))))


def _norm(v: np.ndarray) -> np.ndarray:
    found = _unit(v)
    return np.array([1.0, 0.0]) if found is None else found


def _smooth(raw: np.ndarray, closed: bool) -> np.ndarray:
    """去掉像素台阶，每点挪动不超过 0.6 像素；开链的两端不动。"""
    if len(raw) < 5:
        return raw.copy()
    out = gaussian_filter1d(raw, 1.3, axis=0, mode="wrap" if closed else "nearest")
    out = np.clip(out, raw - 0.6, raw + 0.6)
    if not closed:
        out[0], out[-1] = raw[0], raw[-1]
    return out


def _vertices(P: np.ndarray) -> np.ndarray:
    """候选顶点：Douglas–Peucker，太多就放宽。"""
    eps = 0.55
    while True:
        keep = np.zeros(len(P), bool)
        keep[[0, -1]] = True
        stack = [(0, len(P) - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            d = P[b] - P[a]
            length = math.hypot(d[0], d[1])
            q = P[a + 1 : b] - P[a]
            r = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / length if length > 1e-9 else np.hypot(q[:, 0], q[:, 1])
            k = int(r.argmax())
            if r[k] > eps:
                keep[a + 1 + k] = True
                stack += [(a, a + 1 + k), (a + 1 + k, b)]
        found = np.flatnonzero(keep)
        if len(found) <= _VERTS:
            return found
        eps *= 1.4


def _toward(P: np.ndarray, cum: np.ndarray, i: int, reach: float, side: int) -> np.ndarray:
    """第 i 点往前（side=1）或往后（-1）reach 像素内的走向，都指向前进方向。"""
    if side > 0:
        j = min(int(np.searchsorted(cum, cum[i] + reach)), len(P) - 1)
    else:
        j = max(int(np.searchsorted(cum, cum[i] - reach, side="right")) - 1, 0)
    if j == i:
        j = min(max(i + side, 0), len(P) - 1)
    return _norm((P[j] - P[i]) * side)


def _unhook(P: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """拉直开链两端的小钩：边界在交汇点、画布边上常在最后几个像素拐一下，紧挨着的一段却是直的。
    不拉直的话首尾连线被带歪，整条直边会被当成弯的。端点落在直线的延长线上，交汇点之后跟着挪（_settle）。"""
    out = P.copy()
    for Q, room in ((out, tol), (out[::-1], tol[::-1])):
        cum = _length(Q)
        size = float(room[0])
        reach = min(_ARM * size, 0.2 * cum[-1])
        i, j = int(np.searchsorted(cum, reach)), min(int(np.searchsorted(cum, 5.0 * reach)), len(Q) - 1)
        if i < 1 or j - i < 6:
            continue
        side = Q[i : j + 1]
        middle = side.mean(axis=0)
        along = np.linalg.svd(side - middle, full_matrices=False)[2][0]
        across = np.array([-along[1], along[0]])
        off = (Q[: i + 1] - middle) @ across
        if np.abs((side - middle) @ across).max() <= 0.2 * size and 0.4 * size < np.abs(off).max() <= 1.5 * size:
            Q[: i + 1] -= off[:, None] * across
    return out


def _length(P: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))


# ---------- 骨架 ----------


_SAMPLES = np.arange(41)


def _covers(P: np.ndarray, tol: np.ndarray, a: int, ends: np.ndarray) -> list[list[tuple[float, str, tuple]]]:
    """从 a 到 ends 里每个终点 b，用一条直线或一段抛物线弧盖住 P[a..b] 的代价；盖不住（有点超出容差）的为空。
    一批终点一起算：每段最多取 41 个点，短的段有几个点取几个。"""
    span = (ends - a)[:, None]
    short = span <= 40
    live = np.where(~short | (_SAMPLES <= span), 1.0, 0.0)
    pick = np.where(short, np.minimum(a + _SAMPLES, ends[:, None]), np.rint(a + span * (_SAMPLES / 40.0)).astype(np.int64))
    n = live.sum(axis=1)
    A = P[a]
    d = P[ends] - A
    length = np.hypot(d[:, 0], d[:, 1])
    safe = np.maximum(length, 1e-6)[:, None]
    q = P[pick] - A
    s = (q[..., 0] * d[:, :1] + q[..., 1] * d[:, 1:]) / safe
    h = (q[..., 1] * d[:, :1] - q[..., 0] * d[:, 1:]) / safe
    t = live / tol[pick]
    ms, mh = (s * live).sum(axis=1) / n, (h * live).sum(axis=1) / n
    ds = (s - ms[:, None]) * live
    slope = np.where(n >= 5, (ds * (h - mh[:, None])).sum(axis=1) / np.maximum((ds * ds).sum(axis=1), 1e-9), 0.0)
    shift = np.where(n >= 5, mh - slope * ms, 0.0)
    r = np.abs(h - slope[:, None] * s - shift[:, None]) * t
    line = np.where((r.max(axis=1) <= 1.0) & (np.abs(slope) < 0.3) & (length >= 1e-6), 1.0 + 0.25 * (r * r).sum(axis=1) / n, np.inf)
    w = np.clip(s / safe, 0.0, 1.0)
    bump = 4.0 * w * (1.0 - w) * live
    rise = (h * bump).sum(axis=1) / np.maximum((bump * bump).sum(axis=1), 1e-9)
    r = np.abs(h - rise[:, None] * bump) * t / _ARC_TOL
    inside = (np.where(live > 0, s, 0.0).min(axis=1) > -0.12 * length) & (np.where(live > 0, s, 0.0).max(axis=1) < 1.12 * length)
    arc = np.where((r.max(axis=1) <= 1.0) & (np.abs(rise) < 0.62 * length) & inside & (n >= 6) & (length >= 1e-6),
                   _ARC_COST + 0.25 * (r * r).sum(axis=1) / n, np.inf)
    out = []
    for k in range(len(ends)):
        found = []
        if line[k] < np.inf:
            found.append((float(line[k]), "L", (float(slope[k]), float(shift[k]))))
        if arc[k] < np.inf:
            found.append((float(arc[k]), "A", (float(rise[k]),)))
        out.append(found)
    return out


def _straight(s: np.ndarray, h: np.ndarray, length: float) -> tuple[float, float] | None:
    """这一段画成直线时的 (斜率, 截距)（以弦为横轴）；中间拱起来、该当成弯的返回 None。
    只看中间八成：两头的角常被磨圆，拿首尾连线量，整条直边都会显得是弯的。"""
    core = np.abs(s - 0.5 * length) <= 0.4 * length
    if np.count_nonzero(core) < 5:
        core = np.ones(len(s), bool)
    s, h = s[core], h[core]
    ds = s - s.mean()
    slope = float((ds * h).sum() / max(float((ds * ds).sum()), 1e-9))
    shift = float(h.mean() - slope * s.mean())
    v = ds / max(float(np.abs(ds).max()), 1e-9)
    hump = 1.0 - v * v
    hump -= hump.mean()
    arch = float(((h - slope * s - shift) * hump).sum() / max(float((hump * hump).sum()), 1e-9))
    # 同一段弧只看中间八成，拱高是全长的 0.64 倍
    return (slope, shift) if abs(arch) <= 0.64 * max(_LINE_FLAT * length, 0.45) else None


def skeleton(P: np.ndarray, tol: np.ndarray) -> list[dict]:
    """最少的直线和弧盖住整条链。每段：下标范围 a..b、长度、两端走向 d0 / d1、弦向 u；真直线另有中点 mid。
    首尾同一点的闭合链至少在离起点最远处断开一次。"""
    verts = _vertices(P)
    if math.hypot(*(P[-1] - P[0])) < 1e-6:
        verts = np.union1d(verts, [int(np.hypot(*(P - P[0]).T).argmax())])
    count = len(verts)
    best = [0.0] + [math.inf] * (count - 1)
    back: list = [None] * count
    for i in range(count - 1):
        misses = 0
        batch: list = []
        for j in range(i + 1, count):
            if not batch:
                batch = _covers(P, tol, int(verts[i]), verts[j : j + 12])[::-1]
            found = batch.pop()
            if not found:
                if j > i + 1:
                    misses += 1
                    if misses > 6:
                        break
                    continue
                found = [(1.2, "L", (0.0, 0.0))]
            misses = 0
            for cost, kind, par in found:
                if best[i] + cost < best[j] - 1e-9:
                    best[j], back[j] = best[i] + cost, (i, kind, par)
    pieces = []
    j = count - 1
    while j > 0:
        i, kind, par = back[j]
        a, b = int(verts[i]), int(verts[j])
        A = P[a]
        chord = P[b] - A
        length = math.hypot(chord[0], chord[1])
        u = _norm(chord)
        n = np.array([-u[1], u[0]])
        q = P[a : b + 1] - A
        w = np.clip(q @ u / max(length, 1e-9), 0.0, 1.0)
        bump = 4.0 * w * (1.0 - w)
        rise = float(((q @ n) * bump).sum() / max((bump * bump).sum(), 1e-9))
        lean = math.atan2(4.0 * rise, max(length, 1e-9))
        item = {"a": a, "b": b, "len": length, "u": u, "line": False,
                "d0": u * math.cos(lean) + n * math.sin(lean), "d1": u * math.cos(lean) - n * math.sin(lean)}
        straight = _straight(q @ u, q @ n, length) if kind == "L" and length >= _LINE_MIN else None
        if straight is not None:
            slope, shift = straight
            tilt = math.atan(slope)
            d = u * math.cos(tilt) + n * math.sin(tilt)
            item.update(line=True, d0=d, d1=d, mid=A + u * (length / 2) + n * (slope * length / 2 + shift))
        pieces.append(item)
        j = i
    return pieces[::-1]


def main_directions(lines: list[dict]) -> list[tuple[np.ndarray, float]]:
    """长直线可以吸附的方向和各自的范围：画面里反复出现的方向（至少三条、总长占直线总长 6% 以上，窗格、书脊互相平行），
    范围 _SNAP_DEG；水平、竖直只吸 _SNAP_AXIS 以内的——斜两三度的边多半真是斜的，硬掰平了会与别的边不平行。"""
    axes = [(np.array([1.0, 0.0]), _SNAP_AXIS), (np.array([0.0, 1.0]), _SNAP_AXIS)]
    if not lines:
        return axes
    out = []
    angle = np.array([math.degrees(math.atan2(item["d0"][1], item["d0"][0])) % 180.0 for item in lines])
    weight = np.array([item["len"] for item in lines])
    left = np.ones(len(lines), bool)
    for _ in range(5):
        if left.sum() < 3:
            break
        gap = np.abs((angle[:, None] - angle[None, :] + 90.0) % 180.0 - 90.0)
        near = (gap <= 2.0) & left[None, :]
        mass = (near * weight[None, :]).sum(axis=1) * left
        k = int(mass.argmax())
        group = near[k]
        if group.sum() < 3 or mass[k] < 0.06 * weight.sum():
            break
        offset = (angle[group] - angle[k] + 90.0) % 180.0 - 90.0
        mean = float(angle[k] + (offset * weight[group]).sum() / weight[group].sum())
        square = 90.0 * round(mean / 90.0)
        if abs(mean - square) <= 0.5 * _SNAP_AXIS:
            mean = square
        out.append((np.array([math.cos(math.radians(mean)), math.sin(math.radians(mean))]), _SNAP_DEG))
        left &= ~group
    return out + axes


def _align(pieces: list[dict], tol: np.ndarray, directions: list[tuple[np.ndarray, float]]) -> None:
    for item in pieces:
        if not item["line"]:
            continue
        best = None
        for d, reach in directions:
            side = d if float(d @ item["d0"]) > 0 else -d
            gap = _angle(side, item["d0"])
            if gap <= reach and 0.5 * item["len"] * math.sin(math.radians(gap)) <= float(tol[item["a"] : item["b"] + 1].mean()):
                if best is None or gap < best[0]:
                    best = (gap, side)
        if best is not None:
            item["d0"] = item["d1"] = best[1]


# ---------- 曲线 ----------


def _line(p0, p1, a: int, b: int) -> dict | None:
    return None if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6 else {"kind": "L", "p0": np.asarray(p0, float), "p1": np.asarray(p1, float), "a": a, "b": b}


def _cubic(p0, h1, h2, p1, a: int, b: int, kind: str = "curve") -> dict:
    return {"kind": "C", "p0": np.asarray(p0, float), "h1": np.asarray(h1, float), "h2": np.asarray(h2, float), "p1": np.asarray(p1, float),
            "a": a, "b": b, "name": kind}


def _along(piece: dict, ts: np.ndarray) -> np.ndarray:
    if piece["kind"] == "L":
        return piece["p0"] + ts[:, None] * (piece["p1"] - piece["p0"])
    return _bez(ts, piece["p0"], piece["h1"], piece["h2"], piece["p1"])


def _off(pts: np.ndarray, piece: dict) -> np.ndarray:
    """每个点到这一段的距离（在这一段上密取样）。"""
    dense = _along(piece, np.linspace(0.0, 1.0, 49))
    a, d = dense[:-1], np.diff(dense, axis=0)
    size = np.maximum((d * d).sum(axis=1), 1e-12)
    rel = pts[:, None, :] - a[None]
    t = np.clip((rel * d[None]).sum(axis=2) / size[None], 0.0, 1.0)
    gap = rel - t[..., None] * d[None]
    return np.sqrt((gap * gap).sum(axis=2).min(axis=1))


def _ellipse(pts: np.ndarray, q0, q1, t0, t1, tol: np.ndarray, a: int, b: int) -> list[dict] | None:
    """弯段近似一段椭圆弧时，画成真的椭圆弧（每段不超过 90°）；两端平移到 q0 / q1。"""
    if len(pts) < 12:
        return None
    work = pts[np.linspace(0, len(pts) - 1, min(len(pts), 80)).round().astype(int)]
    try:
        (cx, cy), (w, h), turn = cv2.fitEllipseDirect(work.astype(np.float32).reshape(-1, 1, 2))
    except cv2.error:
        return None
    if not all(map(math.isfinite, (cx, cy, w, h, turn))):
        return None
    ra, rb = w / 2.0, h / 2.0
    run = float(_length(pts)[-1])
    if min(ra, rb) < 2.0 or min(ra, rb) < 0.1 * max(ra, rb) or max(ra, rb) > 1.5 * run:
        return None
    phi = math.radians(turn)
    ex, ey = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
    center = np.array([cx, cy])
    rel = work - center
    x, y = rel @ ex / ra, rel @ ey / rb
    theta = np.unwrap(np.arctan2(y, x))
    sweep = float(theta[-1] - theta[0])
    if abs(sweep) < math.radians(_ELLIPSE_SWEEP) or abs(sweep) > 2.0 * math.pi + 0.2:
        return None

    def at(v):
        return center + ra * math.cos(v) * ex + rb * math.sin(v) * ey

    def slope(v):
        return -ra * math.sin(v) * ex + rb * math.cos(v) * ey

    ring = np.array([at(v) for v in theta])
    allow = tol[np.linspace(0, len(pts) - 1, len(work)).round().astype(int)]
    if float((np.hypot(*(ring - work).T) / allow).max()) > 1.0:
        return None
    sense = 1.0 if sweep > 0 else -1.0
    for want, have in ((t0, slope(theta[0]) * sense), (t1, slope(theta[-1]) * sense)):
        if want is not None and _angle(np.asarray(want), _norm(have)) > 14.0:
            return None
    count = max(1, int(math.ceil(abs(sweep) / (0.5 * math.pi) - 1e-6)))
    step = sweep / count
    k = 4.0 / 3.0 * math.tan(step / 4.0)
    d0, d1 = np.asarray(q0) - at(theta[0]), np.asarray(q1) - at(theta[-1])
    out = []
    for i in range(count):
        v0, v1 = theta[0] + step * i, theta[0] + step * (i + 1)
        f0, f1 = i / count, (i + 1) / count
        ctrl = [at(v0), at(v0) + k * slope(v0), at(v1) - k * slope(v1), at(v1)]
        mix = [d0 * (1 - f) + d1 * f for f in (f0, (2 * f0 + f1) / 3, (f0 + 2 * f1) / 3, f1)]
        out.append(_cubic(*[c + m for c, m in zip(ctrl, mix)], a + round((b - a) * f0), a + round((b - a) * f1), "arc"))
    out[0]["p0"], out[-1]["p1"] = np.asarray(q0, float), np.asarray(q1, float)
    for left, right in zip(out[:-1], out[1:]):
        right["p0"] = left["p1"]
    return out


def _bend(P, cum, a, b, q0, q1, t0, t1, tol, out, depth=0) -> None:
    """一条连续的弯段：一条三次曲线放得下就一条，否则在偏得最远处断开，断点切线连续。"""
    loop = math.hypot(q1[0] - q0[0], q1[1] - q0[1]) < 1e-6
    if b - a < 3 and not (loop and b - a == 2):
        found = _line(q0, q1, a, b)
        if found is not None:
            out.append(found)
        return
    pts = P[a : b + 1]

    def middle(m: int) -> np.ndarray:
        reach = max(5.0, 1.6 * float(tol[a : b + 1].mean()))
        return _norm(_toward(P, cum, m, reach, 1) + _toward(P, cum, m, reach, -1))

    if loop:
        # 首尾同一点的环（小到一个像素也有）：先从离起点最远处断开
        m = a + int(np.clip(int(np.hypot(*(pts - pts[0]).T).argmax()), 1, b - a - 1))
        t = middle(m)
        _bend(P, cum, a, m, q0, P[m], t0, t, tol, out, depth + 1)
        _bend(P, cum, m, b, P[m], q1, t, t1, tol, out, depth + 1)
        return
    fit = _fit_cubic(pts, np.asarray(q0, float), t0, np.asarray(q1, float), t1)
    if fit is None:
        found = _line(q0, q1, a, b)
        if found is not None:
            out.append(found)
        return
    piece = _cubic(q0, fit["h1"], fit["h2"], q1, a, b)
    rate = _off(pts, piece) / tol[a : b + 1]
    if depth >= 6 or b - a < 10 or float(rate.max()) <= 1.0:
        out.append(piece)
        return
    m = a + int(np.clip(int(rate.argmax()), 0.25 * (b - a), 0.75 * (b - a)))
    t = middle(m)
    _bend(P, cum, a, m, q0, P[m], t0, t, tol, out, depth + 1)
    _bend(P, cum, m, b, P[m], q1, t, t1, tol, out, depth + 1)


# ---------- 一条链 ----------


class _Chain:
    """连起来的一串弧：arcs 每项 (弧号, 是否倒着走, 起点下标, 终点下标)；nodes：内部交汇点 {下标: 交汇点号}；
    ends：两端的交汇点号（闭合的链为 None）。闭合链的 P 首尾是同一点。"""

    def __init__(self, P, tol, arcs, nodes, ends, ease=_EASE):
        self.P, self.tol, self.arcs, self.nodes, self.ends = P, tol, arcs, nodes, ends
        self.closed = ends is None
        self.ease = ease
        if not self.closed:
            self.P = _unhook(P, tol)
        self.cum = _length(self.P)
        if self.closed:
            self._rotate()
        self.pieces: list[dict] = []

    def _rotate(self) -> None:
        """闭合链从最尖的地方起笔：起点就是角，或者至少是弯得最急处。"""
        ring, tol = self.P[:-1], self.tol[:-1]
        count = len(ring)
        k = max(3, min(count // 6, 9))
        ahead, behind = np.roll(ring, -k, axis=0) - ring, ring - np.roll(ring, k, axis=0)
        cos = (ahead * behind).sum(axis=1) / np.maximum(np.hypot(*ahead.T) * np.hypot(*behind.T), 1e-9)
        s = int(cos.argmin())
        self.P = np.vstack([np.roll(ring, -s, axis=0), ring[s : s + 1]])
        self.tol = np.append(np.roll(tol, -s), tol[s])
        self.cum = _length(self.P)
        self.shift, self.count = s, count
        self.nodes = {(i - s) % count: j for i, j in self.nodes.items()}

    def limit(self) -> np.ndarray:
        return np.maximum(self.tol * self.ease, 0.6)

    def find_skeleton(self) -> None:
        self.bones = skeleton(self.P, self.limit())

    def _corner(self, p: dict, q: dict, i: int, tol: np.ndarray) -> bool:
        big = _angle(p["d1"] if p["line"] else p["u"], q["d0"] if q["line"] else q["u"])
        arm, size = min(p["len"], q["len"]), float(self.tol[i])
        short = min(max((_ARM_SURE * size - arm) / ((_ARM_SURE - _ARM) * size), 0.0), 1.0)
        if arm < _ARM * size or big < _CORNER_DEG + _CORNER_SHORT * short:
            return False
        reach = max(2.5, min(9.0, 0.45 * arm))
        P, cum = self.P, self.cum
        if self.closed and (i == 0 or i == len(P) - 1):
            small = _angle(_toward(P, cum, len(P) - 1, reach, -1), _toward(P, cum, 0, reach, 1))
        else:
            small = _angle(_toward(P, cum, i, reach, -1), _toward(P, cum, i, reach, 1))
        return small >= max(_CORNER_SOLID * big, 18.0)

    def _joint(self, p: dict, q: dict, tol: np.ndarray):
        """相邻两段接在哪里、是不是角、不是角时的公共切线。"""
        i = p["b"]
        x = self.P[i].copy()
        reach = 1.8 * float(tol[i]) + 1.5

        def foot(item):
            return item["mid"] + item["d0"] * float((x - item["mid"]) @ item["d0"])

        if self._corner(p, q, i, tol):
            if p["line"] and q["line"]:
                cross = p["d0"][0] * q["d0"][1] - p["d0"][1] * q["d0"][0]
                if abs(cross) > 0.12:
                    w = q["mid"] - p["mid"]
                    y = p["mid"] + p["d0"] * ((w[0] * q["d0"][1] - w[1] * q["d0"][0]) / cross)
                    if math.hypot(*(y - x)) <= reach:
                        x = y
            elif p["line"]:
                x = foot(p)
            elif q["line"]:
                x = foot(q)
            return x, True, None
        if p["line"] and q["line"]:
            return x, _angle(p["d0"], q["d0"]) > 6.0, None
        if p["line"]:
            return foot(p), False, p["d0"]
        if q["line"]:
            return foot(q), False, q["d0"]
        near = max(6.0, 1.6 * float(tol[i]))
        if self.closed and (i == 0 or i == len(self.P) - 1):
            return x, False, _norm(_toward(self.P, self.cum, len(self.P) - 1, near, -1) + _toward(self.P, self.cum, 0, near, 1))
        return x, False, _norm(_toward(self.P, self.cum, i, near, -1) + _toward(self.P, self.cum, i, near, 1))

    def trace(self) -> None:
        """按骨架画出这条链：self.pieces，首尾相接。"""
        P, tol, bones = self.P, self.limit(), self.bones
        joints = [self._joint(p, q, tol) for p, q in zip(bones[:-1], bones[1:])]
        x0, x1, t0, t1 = P[0].copy(), P[-1].copy(), None, None
        if self.closed:
            x, corner, tangent = self._joint(bones[-1], bones[0], tol) if len(bones) > 1 else (P[0].copy(), False, None)
            x0 = x1 = x
            if not corner:
                reach = max(6.0, 1.6 * float(tol[0]))
                t0 = t1 = tangent if tangent is not None else _norm(
                    _toward(P, self.cum, len(P) - 1, reach, -1) + _toward(P, self.cum, 0, reach, 1))
        else:
            # 直线的端点落在直线上；交汇点再决定最后停在哪里
            if bones[0]["line"]:
                x0 = bones[0]["mid"] + bones[0]["d0"] * float((x0 - bones[0]["mid"]) @ bones[0]["d0"])
            if bones[-1]["line"]:
                x1 = bones[-1]["mid"] + bones[-1]["d0"] * float((x1 - bones[-1]["mid"]) @ bones[-1]["d0"])
        out: list[dict] = []
        i = 0
        while i < len(bones):
            start, ta = (x0, t0) if i == 0 else (joints[i - 1][0], joints[i - 1][2])
            if bones[i]["line"]:
                stop = x1 if i == len(bones) - 1 else joints[i][0]
                found = _line(start, stop, bones[i]["a"], bones[i]["b"])
                if found is not None:
                    out.append(found)
                i += 1
                continue
            j = i
            while j + 1 < len(bones) and not joints[j][1] and not bones[j + 1]["line"]:
                j += 1
            stop, tb = (x1, t1) if j == len(bones) - 1 else (joints[j][0], joints[j][2])
            a, b = bones[i]["a"], bones[j]["b"]
            arc = _ellipse(P[a : b + 1], start, stop, ta, tb, tol[a : b + 1], a, b)
            if arc is not None:
                out += arc
            else:
                # 弯段先按概括尺度抹平（两端钉住），毛刺不进曲线
                calm = P.copy()
                if b - a >= 8:
                    size = float(self.tol[a : b + 1].mean())
                    calm[a : b + 1] = bounded_smooth(P[a : b + 1], np.zeros(b + 1 - a, bool), False, max(1.3, size), _CALM * tol[a : b + 1])
                _bend(calm, self.cum, a, b, start, stop, ta, tb, np.maximum(_CALM_FIT * tol, 0.6), out)
            i = j + 1
        self.corners = sum(1 for item in joints if item[1])
        self.pieces = out

    # -- 交汇点

    def on_curve(self, index: int, near: np.ndarray):
        """下标 index 所在的那一段上离 near 最近的点：(段号, 参数, 点)。"""
        best = None
        for k, piece in enumerate(self.pieces):
            if piece["a"] - 6 <= index <= piece["b"] + 6:
                ts = np.linspace(0.0, 1.0, 65)
                pts = _along(piece, ts)
                d = np.hypot(*(pts - near).T)
                m = int(d.argmin())
                lo, hi = ts[max(m - 1, 0)], ts[min(m + 1, 64)]
                fine = np.linspace(lo, hi, 33)
                pts = _along(piece, fine)
                d = np.hypot(*(pts - near).T)
                m = int(d.argmin())
                if best is None or d[m] < best[0]:
                    best = (float(d[m]), k, float(fine[m]), pts[m])
        return None if best is None else best[1:]

    def tip(self, at_start: bool):
        """这一头是够长的直线时，返回 (直线上一点, 朝外的方向)。"""
        piece = self.pieces[0 if at_start else -1]
        if piece["kind"] != "L":
            return None
        d = piece["p1"] - piece["p0"]
        length = math.hypot(*d)
        if length < 8.0:
            return None
        return (piece["p0"], -d / length) if at_start else (piece["p1"], d / length)

    def move_end(self, at_start: bool, x: np.ndarray) -> None:
        piece = self.pieces[0 if at_start else -1]
        name, hand = ("p0", "h1") if at_start else ("p1", "h2")
        if piece["kind"] == "C":
            piece[hand] = piece[hand] + (x - piece[name])
        piece[name] = np.asarray(x, float).copy()


def _split(piece: dict, t: float) -> tuple[dict, dict]:
    m = piece["a"] + round((piece["b"] - piece["a"]) * t)
    if piece["kind"] == "L":
        x = piece["p0"] + t * (piece["p1"] - piece["p0"])
        return ({"kind": "L", "p0": piece["p0"], "p1": x, "a": piece["a"], "b": m}, {"kind": "L", "p0": x, "p1": piece["p1"], "a": m, "b": piece["b"]})
    p0, p1, p2, p3 = piece["p0"], piece["h1"], piece["h2"], piece["p1"]
    q0, q1, q2 = p0 + t * (p1 - p0), p1 + t * (p2 - p1), p2 + t * (p3 - p2)
    r0, r1 = q0 + t * (q1 - q0), q1 + t * (q2 - q1)
    x = r0 + t * (r1 - r0)
    return _cubic(p0, q0, r0, x, piece["a"], m, piece["name"]), _cubic(x, r1, q2, p3, m, piece["b"], piece["name"])


# ---------- 连线 ----------


def _link(pm: dict, pts: list[np.ndarray], frame: list[bool]) -> dict:
    """交汇点上几乎直着穿过去的两个弧端配成对：{(弧号, 端): (弧号, 端)}，端 0 = 起点、1 = 终点。"""
    at: dict[int, list] = {}
    for arc in pm["arcs"]:
        k = arc["id"]
        if arc["closed"] or frame[k]:
            continue
        P = pts[k]
        cum = _length(P)
        for end in (0, 1):
            d = _toward(P, cum, 0, _LINK_REACH, 1) if end == 0 else -_toward(P, cum, len(P) - 1, _LINK_REACH, -1)
            at.setdefault(arc["start"] if end == 0 else arc["end"], []).append((k, end, d, float(cum[-1])))
    link: dict = {}
    for items in at.values():
        found = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][0] == items[j][0]:
                    continue
                turn = _angle(-items[i][2], items[j][2])
                # 很短的弧方向量不准，放宽一些
                if turn <= (_LINK_DEG if min(items[i][3], items[j][3]) >= 6.0 else 1.5 * _LINK_DEG):
                    found.append((turn, i, j))
        used: set[int] = set()
        for _turn, i, j in sorted(found):
            if i in used or j in used:
                continue
            used |= {i, j}
            a, b = items[i][:2], items[j][:2]
            link[a], link[b] = b, a
    return link


def _chains(pm: dict, pts: list[np.ndarray], tols: list[np.ndarray], frame: list[bool], ease: float) -> list[_Chain]:
    link = _link(pm, pts, frame)
    arcs = pm["arcs"]
    done: set[int] = set()
    out = []

    def build(first: tuple[int, int], loop: bool) -> _Chain:
        """从弧端 first 起笔（端 0：正着走这条弧）。"""
        members, nodes, xs, ts = [], {}, [], []
        cur, at = first, 0
        while True:
            k, end = cur
            done.add(k)
            P, tol = (pts[k], tols[k]) if end == 0 else (pts[k][::-1], tols[k][::-1])
            if xs:
                nodes[at] = arcs[k]["start"] if end == 0 else arcs[k]["end"]
                P, tol = P[1:], tol[1:]
            members.append((k, end == 1, at, at + len(pts[k]) - 1))
            xs.append(P)
            ts.append(tol)
            at += len(pts[k]) - 1
            ahead = link.get((k, 1 - end))
            if ahead is None or ahead[0] in done:
                break
            cur = ahead
        head = arcs[first[0]]["start"] if first[1] == 0 else arcs[first[0]]["end"]
        last, rev = members[-1][0], members[-1][1]
        tail = arcs[last]["start"] if rev else arcs[last]["end"]
        if loop:
            nodes[0] = head
        return _Chain(np.vstack(xs), np.concatenate(ts), members, nodes, None if loop else (head, tail), ease)

    for arc in arcs:
        k = arc["id"]
        if arc["closed"]:
            done.add(k)
            out.append(_Chain(pts[k], tols[k], [(k, False, 0, len(pts[k]) - 1)], {}, None, ease))
    for arc in arcs:
        k = arc["id"]
        for end in (0, 1):
            if k not in done and not frame[k] and (k, end) not in link:
                out.append(build((k, end), False))
    for arc in arcs:
        k = arc["id"]
        if k not in done and not frame[k]:
            out.append(build((k, 0), True))  # 剩下的首尾相连成环
    return out


# ---------- 总装 ----------


def _tolerances(pm: dict, labels: np.ndarray, scale, display_size, opts: dict) -> list[np.ndarray]:
    """每条弧每个点允许的偏离：概括尺度，细的地方不超过半宽的一个比例，小区域不超过边长的一个比例（同 regularize）。"""
    sx, sy = scale
    msc = 0.5 * (sx + sy)
    size = float(opts["geo_scale"]) * max(display_size) / 1024.0
    thin = float(opts["geo_thin"])
    dist = interior_distance(labels)
    reach = int(math.ceil(size / msc / max(thin, 1e-3))) + 2
    win = 2 * int(math.ceil(float(opts["geo_thin_len"]) * size / msc)) + 1
    side = np.sqrt(np.bincount(labels.ravel()) * (sx * sy))
    out = []
    for arc in pm["arcs"]:
        raw = arc["pts"].astype(np.float64)
        ring = raw[:-1] if arc["closed"] else raw
        h = half_widths(ring, chain_tangents(ring, bool(arc["closed"]), 3), labels, dist, arc["left"], arc["right"], reach)
        if win > 1 and len(h) > 2:
            finite = np.where(np.isfinite(h), h, 1.0e6)
            h = grey_closing(finite, size=min(win, len(h) if len(h) % 2 else len(h) - 1), mode="wrap" if arc["closed"] else "nearest")
        cap = min(side[k] if 0 <= k < len(side) else np.inf for k in (arc["left"], arc["right"])) * float(opts["geo_small"])
        tol = np.minimum(np.minimum(size, thin * h * msc), max(cap, 0.6))
        tol = np.maximum(tol, 1.0)
        out.append(np.append(tol, tol[0]) if arc["closed"] else tol)
    return out


def outline(pm: dict, labels: np.ndarray, scale: tuple[float, float], display_size: tuple[int, int], opts: dict, base_fit=None):
    """与 regularize.regularize 相同的接口：返回 (fitted, jxy, info)。"""
    factor = np.array(scale, np.float64)
    width, height = pm["size"]
    arcs = pm["arcs"]
    frame = [arc["left"] < 0 or arc["right"] < 0 for arc in arcs]
    pts = []
    for arc in arcs:
        raw = arc["pts"].astype(np.float64) * factor
        if arc["closed"]:
            ring = _smooth(raw[:-1], True)
            pts.append(np.vstack([ring, ring[:1]]))
        else:
            pts.append(_smooth(raw, False))
    chains = _chains(pm, pts, _tolerances(pm, labels, scale, display_size, opts), frame, float(opts.get("geo_ease", _EASE)))
    owner = {k: chain for chain in chains for k, *_rest in chain.arcs}
    raw_jxy = pm["junctions"].astype(np.float64) * factor
    jc = pm["junctions"]
    # 画布边上的交汇点只能沿着边滑：axis = 固定的坐标轴，2 = 两个都固定（画布角）
    on_x, on_y = (jc[:, 0] <= 0) | (jc[:, 0] >= width), (jc[:, 1] <= 0) | (jc[:, 1] >= height)
    pinned = np.where(on_x & on_y, 2, np.where(on_x, 0, np.where(on_y, 1, -1)))
    info = {"circle": 0, "ellipse": 0, "quad": 0, "through": 0, "fallback": 0, "unsafe": 0, "chains": len(chains)}
    directions = None
    redo = list(chains)
    fitted: list[dict] = []
    jxy = raw_jxy
    level = [0] * len(arcs)
    for _round in range(4):
        for chain in redo:
            chain.find_skeleton()
        if directions is None:
            floor = 0.03 * math.hypot(*display_size)
            directions = main_directions([b for c in chains for b in c.bones if b["line"] and b["len"] >= floor]) if opts.get("geo_align", True) else []
        for chain in redo:
            _align(chain.bones, chain.limit(), directions)
            chain.trace()
            chain.traced = chain.pieces
        for chain in chains:
            # 定交汇点会改动各段：每轮从描好的那份重新开始，没有出问题的链不必重描
            chain.pieces = [dict(piece) for piece in chain.traced]
        jxy = _settle(chains, raw_jxy, pinned)
        fitted = _export(arcs, chains, frame, jxy)
        rounded = bool(opts.get("geo_round_check", False))
        for k, arc in enumerate(arcs):
            if level[k] >= 3:
                fitted[k] = _fall_back(arc, base_fit, jxy)
        bad = crossing_arcs(pm, fitted, None, rounded) | area_violations(pm, labels, fitted, scale, float(opts["geo_area_loss"]), None)
        info["unsafe"] = sum(1 for k in bad if level[k] >= 3)
        bad = {k for k in bad if level[k] < 3 and not frame[k]}
        if not bad or _round == 3:
            break
        redo = []
        for k in sorted(bad):
            level[k] += 1 if _round < 2 else 3
            chain = owner[k]
            if chain not in redo:
                chain.ease *= 0.5
                redo.append(chain)
    info["fallback"] = sum(1 for v in level if v >= 3)
    info["through"] = sum(len(c.nodes) for c in chains)
    return fitted, jxy, info


def _fall_back(arc: dict, base_fit, jxy: np.ndarray) -> dict:
    from stage3.regularize import _snap_ends

    fit = dict(base_fit(arc))
    fit["segs"] = [dict(seg) for seg in fit["segs"]]
    if not arc["closed"]:
        _snap_ends(fit, jxy[arc["start"]], jxy[arc["end"]])
    return fit


def _meet(tip, piece: dict, near: np.ndarray, reach: float):
    """直线端头 tip 延长（或缩短）到这一段上，碰在哪里；离 near 太远不算。"""
    q, d = tip
    pts = _along(piece, np.linspace(-0.15, 1.15, 105) if piece["kind"] == "L" else np.linspace(0.0, 1.0, 81))
    side = (pts[:, 0] - q[0]) * d[1] - (pts[:, 1] - q[1]) * d[0]
    best = None
    for i in np.flatnonzero(side[:-1] * side[1:] <= 0):
        gap = side[i] - side[i + 1]
        x = pts[i] + (side[i] / gap if abs(gap) > 1e-12 else 0.0) * (pts[i + 1] - pts[i])
        far = math.hypot(*(x - near))
        if far <= reach and (best is None or far < best[0]):
            best = (far, x)
    return None if best is None else best[1]


def _settle(chains: list[_Chain], raw: np.ndarray, pinned: np.ndarray) -> np.ndarray:
    """定交汇点的位置，并让每条链经过它：穿过去的链在那里断成两段，停在那里的链端点挪过去。"""
    jxy = raw.copy()
    through: dict[int, list] = {}
    stops: dict[int, list] = {}
    for chain in chains:
        for index, j in chain.nodes.items():
            through.setdefault(j, []).append((chain, index))
        if chain.ends is not None:
            stops.setdefault(chain.ends[0], []).append((chain, True))
            stops.setdefault(chain.ends[1], []).append((chain, False))
    cuts: dict[int, list] = {}
    for j in set(through) | set(stops):
        near = raw[j]
        tips = [(chain, chain.tip(start)) for chain, start in stops.get(j, ()) if chain.pieces]
        tips = [(chain, tip) for chain, tip in tips if tip is not None]
        reach = 2.5 + 2.0 * max([float(c.tol[0 if s else -1] * c.ease) for c, s in stops.get(j, ())] + [float(c.tol[i] * c.ease) for c, i in through.get(j, ())])
        if pinned[j] >= 0:
            if pinned[j] < 2 and tips:
                axis = int(pinned[j])
                q, d = tips[0][1]
                if abs(d[axis]) > 0.2:
                    x = q + d * ((near[axis] - q[axis]) / d[axis])
                    if math.hypot(*(x - near)) <= reach:
                        jxy[j] = x
                        jxy[j][axis] = near[axis]
            continue
        lanes = through.get(j, ())
        if lanes:
            chain, index = max(lanes, key=lambda item: item[0].cum[-1])
            found = chain.on_curve(index, near)
            if found is None:
                continue
            x = found[2]
            for _c, tip in tips:
                hit = _meet(tip, chain.pieces[found[0]], near, reach)
                if hit is not None:
                    found = chain.on_curve(index, hit) or found
                    x = found[2]
                    break
            jxy[j] = x
        elif len(tips) >= 2:
            # 几条直线碰头：最小二乘交点
            mat, rhs = np.zeros((2, 2)), np.zeros(2)
            for _c, (q, d) in tips:
                proj = np.eye(2) - np.outer(d, d)
                mat += proj
                rhs += proj @ q
            if abs(np.linalg.det(mat)) > 0.02:
                x = np.linalg.solve(mat, rhs)
                if math.hypot(*(x - near)) <= reach:
                    jxy[j] = x
    # 画布同一条边上相邻的交汇点不许换位
    for axis in (0, 1):
        for value in (raw[:, axis].min(), raw[:, axis].max()):
            row = np.flatnonzero((pinned == axis) & (np.abs(raw[:, axis] - value) < 1e-6))
            order = row[np.argsort(raw[row, 1 - axis])]
            for a, b in zip(order[:-1], order[1:]):
                if jxy[b, 1 - axis] - jxy[a, 1 - axis] < 0.5:
                    jxy[a], jxy[b] = raw[a], raw[b]
    for chain in chains:
        if not chain.pieces:
            continue
        for index, j in chain.nodes.items():
            cuts.setdefault(id(chain), []).append((index, j))
        if chain.ends is not None:
            chain.move_end(True, jxy[chain.ends[0]])
            chain.move_end(False, jxy[chain.ends[1]])
    for chain in chains:
        _cut(chain, sorted(cuts.get(id(chain), ())), jxy)
    return jxy


def _cut(chain: _Chain, stops: list, jxy: np.ndarray) -> None:
    """把链在内部交汇点处切开：chain.marks = {交汇点下标: 段的序号}，切口正好落在 jxy 上。"""
    chain.marks = {}
    if not stops:
        return
    if chain.closed and any(index == 0 for index, _j in stops):
        # 起笔处就是一个交汇点：首尾两端一起挪过去
        j = next(j for index, j in stops if index == 0)
        chain.move_end(True, jxy[j])
        chain.move_end(False, jxy[j])
    at = 0
    for index, j in stops:
        if index == 0:
            chain.marks[0] = 0
            continue
        best = None
        for k in range(at, len(chain.pieces)):
            piece = chain.pieces[k]
            if piece["b"] < index - 8 or piece["a"] > index + 8:
                continue
            ts = np.linspace(0.0, 1.0, 129)
            d = np.hypot(*(_along(piece, ts) - jxy[j]).T)
            m = int(d.argmin())
            if best is None or d[m] < best[0] - 1e-9:
                best = (float(d[m]), k, float(ts[m]))
        if best is None:
            k = min(range(at, len(chain.pieces)), key=lambda v: abs(chain.pieces[v]["b"] - index)) if at < len(chain.pieces) else len(chain.pieces) - 1
            best = (0.0, k, 1.0)
        _d, k, t = best
        piece = chain.pieces[k]
        span = math.hypot(*(piece["p1"] - piece["p0"]))
        if t * span <= 0.35 and k > at:
            cut = k
        elif (1.0 - t) * span <= 0.35:
            cut = k + 1
        else:
            t = min(max(t, 0.02), 0.98)
            chain.pieces[k : k + 1] = _split(piece, t)
            cut = k + 1
        cut = min(max(cut, at + 1), len(chain.pieces))
        x = jxy[j]
        before = chain.pieces[cut - 1]
        if before["kind"] == "C":
            before["h2"] = before["h2"] + (x - before["p1"])
        before["p1"] = x.copy()
        if cut < len(chain.pieces):
            after = chain.pieces[cut]
            if after["kind"] == "C":
                after["h1"] = after["h1"] + (x - after["p0"])
            after["p0"] = x.copy()
        elif chain.closed:
            chain.pieces.append({"kind": "L", "p0": x.copy(), "p1": chain.pieces[0]["p0"].copy(), "a": index, "b": index})
        else:
            chain.pieces.append({"kind": "L", "p0": x.copy(), "p1": jxy[chain.ends[1]].copy(), "a": index, "b": index})
        chain.marks[index] = cut
        at = cut


def _point(p) -> list[float]:
    return [float(p[0]), float(p[1])]


def _export(arcs: list[dict], chains: list[_Chain], frame: list[bool], jxy: np.ndarray) -> list[dict]:
    fitted: list[dict | None] = [None] * len(arcs)
    for k, arc in enumerate(arcs):
        if frame[k]:
            fitted[k] = {"start": _point(jxy[arc["start"]]) if not arc["closed"] else _point(arc["pts"][0]),
                         "segs": [{"op": "L", "p": _point(jxy[arc["end"]])}], "corners": 0, "kinds": ["line"]}
    for chain in chains:
        total = len(chain.pieces)
        for k, rev, lo, hi in chain.arcs:
            arc = arcs[k]
            if len(chain.arcs) == 1 and not chain.nodes:
                run = chain.pieces
            else:
                if chain.closed:
                    lo, hi = (lo - chain.shift) % chain.count, (hi - chain.shift) % chain.count
                    first = chain.marks[lo]
                    last = chain.marks[hi] or total
                    run = chain.pieces[first:last] if first < last else chain.pieces[first:] + chain.pieces[:last]
                else:
                    first = chain.marks[lo] if lo in chain.marks else 0
                    last = chain.marks[hi] if hi in chain.marks else total
                    run = chain.pieces[first:last]
            segs, kinds = [], []
            for piece in run:
                if piece["kind"] == "L":
                    segs.append({"op": "L", "p": _point(piece["p1"])})
                    kinds.append("line")
                else:
                    segs.append({"op": "C", "p": _point(piece["p1"]), "h1": _point(piece["h1"]), "h2": _point(piece["h2"])})
                    kinds.append(piece["name"])
            start = _point(run[0]["p0"]) if run else _point(jxy[arc["start"]])
            if rev and segs:
                from stage3.arcs import _reverse

                start, segs = _reverse(start, segs)
                kinds = kinds[::-1]
            if not arc["closed"]:
                head, tail = _point(jxy[arc["start"]]), _point(jxy[arc["end"]])
                if not segs:
                    segs, kinds = [{"op": "L", "p": tail}], ["line"]
                start = head
                segs[-1]["p"] = tail
            else:
                segs[-1]["p"] = start
            fitted[k] = {"start": start, "segs": segs, "corners": chain.corners, "kinds": kinds}
    return fitted
