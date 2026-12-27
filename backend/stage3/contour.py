"""轮廓规整（S-1）：像人画插画那样定轮廓——直的画直，尖角留住，弯的一笔带过。

旧的拟合（regularize.py）先找角、再在两个角之间一段段接弧，前后强制切线连续；转折不到 70° 的角被漏掉时，
直线只能甩出一道弧去迁就，窗框被弯、尖角被磨圆。这里倒过来：

0. 先看整圈：像椭圆的（杯口、镜片、车轮）先认出来，那一段直接画成椭圆弧（ovals.py）。
1. 连线：在交汇点上几乎直着穿过去的两段边界连成一条长链一起拟合（桌沿被桌腿隔成三截，仍是一条直线）。
2. 骨架：每条链用最少的直线和抛物线弧覆盖，偏离不超过容差（顶点之间动态规划）。
   切完再自下而上并一遍：相邻几段一笔顺滑的曲线就盖得住的，合成一笔；拐角处多切的一小刀收成尖角或圆角。
   少了这一步，圆的杯口只要有几个像素恰好比较直，就会被切成多边形。
3. 对齐：长直线的方向对齐到水平、竖直和画面里反复出现的方向（窗格、书脊互相平行）。
4. 判角：转折集中在几个像素之内、两侧都够长的才是角，落在两条直线的交点上；转折摊开的是曲线。
   交点离真实边界太远的不是尖角被磨圆，是本来就圆（帽顶、肩膀）：两条直线之间接一段圆角，切线相接。
5. 曲线：两个角或两条直线之间的弯段，能当一段椭圆弧就画椭圆弧，否则一条三次曲线，放不下才在偏得最远处断开（切线连续）。
   先贴紧了画；来回拐的次数比骨架还多，就一档一档放松（最松也偏不出容差的两倍），能少拐一次是一次；大的弯不许丢（_sweep）。
6. 交汇点落在画好的线上：别的边界在这里碰上来时，端点跟着走，不留缝；浅浅地斜着贴上来的，顺着贴过去收尾。

输入输出与 regularize.regularize 相同，arcs.build_shapes 按 geo_fit 选用哪一个。坐标均为显示像素。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_closing

from stage3 import ovals as rounds
from stage3.regularize import _bez, _fit_cubic, _unit, area_violations, bounded_smooth, chain_tangents, crossing_arcs, half_widths, interior_distance

_EASE = 0.8  # 偏离容差 = 它 × 概括尺度（geo_scale）在这一点上允许的偏移
_ARC_COST = 1.55  # 一段弧顶几段直线：弧只在省得下线段时用
_ARC_TOL = 0.8  # 弧的容差是直线的这么多倍：为了简单可以把线画直，但不能为了省一段，把末端有个小缺口的长直边拉成弧
_VERTS = 90  # 一条链最多几个候选顶点
_LINK_DEG = 30.0  # 交汇点上转折不到它的两段边界连成一条
_LINK_REACH = 9.0  # 量交汇点处方向时看多远
_CORNER_NEAR, _CORNER_FAR, _CORNER_SHARE = 7.0, 17.0, 0.6  # 前后看 _CORNER_NEAR 像素的转折，至少是看 _CORNER_FAR 像素时的这么多倍才是角
_CORNER_DEG, _CORNER_SOLID = 22.0, 0.55  # 角：总转折至少这么大，且几个像素内就转过其中的这么多
_ARM, _ARM_SURE, _CORNER_SHORT = 1.6, 4.0, 25.0  # 角的两侧至少 _ARM × 尺度长；不到 _ARM_SURE × 尺度的，转折要再大些（最多加 _CORNER_SHORT 度）
_HANDLE = 0.5  # 曲线手柄的下限：同样切线的圆弧该有的手柄长度的这么多倍
_SEAM = 0.25  # 重点区域的接缝处容差收到 1 像素，每远离 1 像素放宽这么多：全图和局部各画各的，两边的线要对得上
# 弯段先抹平再拟合。每一档：(抹平的尺度, 抹平最多挪多少, 拟合的容差)，都是容差的倍数。从贴得最紧的一档试起，放松能少来回拐几次才放松：
# 差不多贴着边界，一道顺的弧比三道浅浅的波浪干净
_LEVELS = ((1.0, 0.5, 0.4), (1.0, 0.5, 1.0), (2.6, 1.0, 0.8))
_CALM_SOFT = 0.55  # 没有真实边缘的，拟合的容差再放宽这么多
_ROUND_FIT = 0.9  # 两条直线之间的圆角只画一档，拟合的容差换成它
_WAVE_DEG, _BOLD_DEG = 5.0, 90.0  # 不到前者的弯看不出来，不算拐；到了后者的是东西本身的样子（缺口、指缝、嘴角），放松时一个也不能少
_LINE_CURLED = 45.0  # 长过它的弧也看看中间是不是直的
_LINE_MIN, _LINE_FLAT = 18.0, 0.012  # 当作直线的最短长度、最大拱高（占长度）
_SNAP_DEG, _SNAP_AXIS = 3.0, 1.2  # 长直线的方向吸到画面里反复出现的方向、吸到水平竖直的范围（度）
_ELLIPSE_SWEEP = 75.0  # 弯过这么多度的弯段才试椭圆弧
_JOIN, _JOIN_MEAN = 1.0, 0.5  # 几段并成一笔：最大偏离、均方根偏离各不超过容差的这么多倍
_SHIFT_FROM = 0.22  # 两侧的均方根偏离都不到容差的这么多，接口就不用挪
_SURE_DEG = 34.0  # 转折集中、又到这么多度的一定是角，不并过去
_SOFT, _SOFT_DEG = 0.6, 62.0  # 边界上没有真实边缘的比例过了 _SOFT（渐变、柔和的影子）：不画成直线，折到 _SOFT_DEG 度才算角
_KEEP_LINE = 11.0  # 直线长过它 × 容差的不并进曲线：长直边就该是直的
_BLUNT, _BLUNT_FREE, _BLUNT_MOST = 1.1, 1.0, 4.5  # 尖角在标签图里最多被磨成半径 _BLUNT × 容差的圆角：交点超出边界比这还多的
# （或者超过 _BLUNT_MOST 像素），本来就是圆的
_TIP_DEG = 120.0  # 折过这么多度的是尖端（星形的角、草叶）：延长线的交点会戳出去老远，改成留一个小圆头
_FILLET = 12.0  # 两条直线浅浅地折一下（不到 _CORNER_DEG）时，圆角两边最多各占多长
_GRAZE = 32.0  # 交汇点上，两条线的夹角不到这么多度就当作顺着贴上去
_CHIP, _CHIP_SHARP = 3.2, 1.8  # 拐角处多切的一刀：长度不到前者 × 容差；不到后者的收成尖角，长一些的画成圆角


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
_BASIS = np.linspace(0.0, 1.0, 33)[:, None]
_BASIS = np.hstack([(1 - _BASIS) ** 3, 3 * _BASIS * (1 - _BASIS) ** 2, 3 * _BASIS**2 * (1 - _BASIS), _BASIS**3])  # 三次曲线
_INNER = np.linalg.pinv(_BASIS[:, 1:3])  # 两端固定时，中间两个控制点的最小二乘解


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


def _straight(s: np.ndarray, h: np.ndarray, length: float, part: float = 0.8) -> tuple[float, float] | None:
    """这一段画成直线时的 (斜率, 截距)（以弦为横轴）；中间拱起来、该当成弯的返回 None。
    只看中间 part（八成）：两头的角常被磨圆，拿首尾连线量，整条直边都会显得是弯的。"""
    core = np.abs(s - 0.5 * length) <= 0.5 * part * length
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
    # 同一段弧只看中间 part，拱高是全长的 part² 倍（八成就是 0.64）
    return (slope, shift) if abs(arch) <= part * part * max(_LINE_FLAT * length, 0.45) else None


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
        straight = None
        if kind == "L" and length >= _LINE_MIN:
            straight = _straight(q @ u, q @ n, length)
        elif kind == "A" and length >= _LINE_CURLED:  # 两头各带着半个圆角的长直边：只看中间六成，两头交给圆角
            straight = _straight(q @ u, q @ n, length, 0.6)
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
        if want is not None and _angle(np.asarray(want), _norm(have)) > 8.0:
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
    # 和前后的线切线相接，一点棱都不留
    if t0 is not None:
        out[0]["h1"] = out[0]["p0"] + math.hypot(*(out[0]["h1"] - out[0]["p0"])) * np.asarray(t0)
    if t1 is not None:
        out[-1]["h2"] = out[-1]["p1"] - math.hypot(*(out[-1]["p1"] - out[-1]["h2"])) * np.asarray(t1)
    for left, right in zip(out[:-1], out[1:]):
        right["p0"] = left["p1"]
    return out


def _oval_pieces(item: dict, q0, q1) -> list[dict]:
    """椭圆上的一段：从 q0 到 q1（两点都在椭圆上，差一点点的摊到整段里），每段三次曲线不超过 90°。"""
    oval, sweep = item["oval"], item["sweep"]
    v0, v1 = float(oval.param(q0)[0]), float(oval.param(q1)[0])
    if abs(sweep) < 2.0 * math.pi - 1e-6 or math.hypot(*(np.asarray(q1) - q0)) > 1e-6:
        turn = v1 - v0
        sweep = turn + 2.0 * math.pi * round((sweep - turn) / (2.0 * math.pi))
    if abs(sweep) < 1e-6:
        found = _line(q0, q1, item["a"], item["b"])
        return [] if found is None else [found]
    count = max(1, int(math.ceil(abs(sweep) / (0.5 * math.pi) - 1e-6)))
    step = sweep / count
    k = 4.0 / 3.0 * math.tan(step / 4.0)
    d0, d1 = np.asarray(q0, float) - oval.at(v0), np.asarray(q1, float) - oval.at(v0 + sweep)
    out = []
    for i in range(count):
        a, b = v0 + step * i, v0 + step * (i + 1)
        f0, f1 = i / count, (i + 1) / count
        ctrl = [oval.at(a), oval.at(a) + k * oval.slope(a), oval.at(b) - k * oval.slope(b), oval.at(b)]
        mix = [d0 * (1 - f) + d1 * f for f in (f0, (2 * f0 + f1) / 3, (f0 + 2 * f1) / 3, f1)]
        span = item["b"] - item["a"]
        out.append(_cubic(*[c + m for c, m in zip(ctrl, mix)], item["a"] + round(span * f0), item["a"] + round(span * f1), "ellipse"))
    out[0]["p0"], out[-1]["p1"] = np.asarray(q0, float), np.asarray(q1, float)
    for left, right in zip(out[:-1], out[1:]):
        right["p0"] = left["p1"]
    return out


def _cross_point(p: dict, q: dict) -> np.ndarray | None:
    """两条直线的交点；几乎平行时没有。"""
    cross = p["d0"][0] * q["d0"][1] - p["d0"][1] * q["d0"][0]
    if abs(cross) <= 0.12:
        return None
    w = q["mid"] - p["mid"]
    return p["mid"] + p["d0"] * ((w[0] * q["d0"][1] - w[1] * q["d0"][0]) / cross)


def _fair(piece: dict, t0, t1) -> dict:
    """给定切线的那一头，手柄至少有圆弧该有的一半长。最小二乘常把手柄压得极短：名义上相切，看上去还是一个折角。"""
    chord = piece["p1"] - piece["p0"]
    span = math.hypot(chord[0], chord[1])
    for name, end, t, sign in (("h1", "p0", t0, 1.0), ("h2", "p1", t1, -1.0)):
        if t is None or span < 1e-6:
            continue
        half = 0.5 * math.radians(min(_angle(np.asarray(t, float), chord / span), 100.0))
        least = _HANDLE * span / (3.0 * math.cos(half) ** 2)
        if math.hypot(*(piece[name] - piece[end])) < least:
            piece[name] = piece[end] + sign * least * np.asarray(t, float)
    return piece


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
    piece = _fair(_cubic(q0, fit["h1"], fit["h2"], q1, a, b), t0, t1)
    rate = _off(pts, piece) / tol[a : b + 1]
    if depth >= 6 or b - a < 10 or float(rate.max()) <= 1.0:
        out.append(piece)
        return
    m = a + int(np.clip(int(rate.argmax()), 0.25 * (b - a), 0.75 * (b - a)))
    t = middle(m)
    _bend(P, cum, a, m, q0, P[m], t0, t, tol, out, depth + 1)
    _bend(P, cum, m, b, P[m], q1, t, t1, tol, out, depth + 1)


_TICKS = np.linspace(0.0, 1.0, 13)


def _bends(pieces: list[dict]) -> np.ndarray:
    """首尾相接的几段依次怎么弯：同一个方向连着转的算一个弯，返回每个弯转了多少度（有正负）。"""
    if not pieces:
        return np.zeros(0)
    ways = np.vstack([np.diff(_along(piece, _TICKS), axis=0) for piece in pieces])
    ways = ways[np.hypot(*ways.T) > 1e-9]
    turn = np.degrees((np.diff(np.arctan2(ways[:, 1], ways[:, 0])) + np.pi) % (2.0 * np.pi) - np.pi)
    turn = turn[np.abs(turn) > 1e-3]
    if len(turn) < 2:
        return turn
    return np.array([part.sum() for part in np.split(turn, np.flatnonzero(np.diff(turn > 0)) + 1)])


def _waves(bends: np.ndarray) -> int:
    """来回拐了几次：弯的方向变了几次；不到 _WAVE_DEG 度的弯不算。"""
    return int(np.count_nonzero(np.diff(bends[np.abs(bends) >= _WAVE_DEG] > 0)))


# ---------- 一条链 ----------


class _Chain:
    """连起来的一串弧：arcs 每项 (弧号, 是否倒着走, 起点下标, 终点下标)；nodes：内部交汇点 {下标: 交汇点号}；
    ends：两端的交汇点号（闭合的链为 None）。闭合链的 P 首尾是同一点。"""

    def __init__(self, P, tol, arcs, nodes, ends, ease=_EASE, mark=None, ovals=(), soft=None):
        self.P, self.tol, self.arcs, self.nodes, self.ends = P, tol, arcs, nodes, ends
        self.mark = np.full(len(P), -1, np.int32) if mark is None else mark
        self.ovals = ovals
        self.soft = np.zeros(len(P)) if soft is None else soft
        self.closed = ends is None
        self.ease = ease
        self.room = np.ones(len(P))  # 每点再打几折：和别的线打架的那一小段收紧（见 tighten）
        if not self.closed:
            self.P = _unhook(P, tol)
        self.cum = _length(self.P)
        if self.closed:
            self._rotate()
        self.pieces: list[dict] = []

    def _rotate(self) -> None:
        """闭合链从哪里起笔：有真的尖角就从最尖的角；没有就从最平的一段中间，起笔处不落在圆角上。"""
        ring, tol = self.P[:-1], self.tol[:-1]
        count = len(ring)

        def turn(k: int) -> np.ndarray:
            ahead, behind = np.roll(ring, -k, axis=0) - ring, ring - np.roll(ring, k, axis=0)
            return (ahead * behind).sum(axis=1) / np.maximum(np.hypot(*ahead.T) * np.hypot(*behind.T), 1e-9)

        near = turn(max(3, min(count // 6, 7)))
        s = int(near.argmin())
        if near[s] > math.cos(math.radians(50.0)) and count > 60:
            s = int(turn(max(8, count // 14)).argmax())
        ring_mark = self.mark[:-1]
        if (ring_mark >= 0).any() and (ring_mark != ring_mark[0]).any():
            s = int(np.flatnonzero(ring_mark != np.roll(ring_mark, 1))[0])  # 从椭圆和别的边相接的地方起笔
        self.mark = np.append(np.roll(ring_mark, -s), ring_mark[s])
        self.soft = np.append(np.roll(self.soft[:-1], -s), self.soft[s])
        self.P = np.vstack([np.roll(ring, -s, axis=0), ring[s : s + 1]])
        self.tol = np.append(np.roll(tol, -s), tol[s])
        self.cum = _length(self.P)
        self.shift, self.count = s, count
        self.nodes = {(i - s) % count: j for i, j in self.nodes.items()}

    def limit(self) -> np.ndarray:
        return np.maximum(self.tol * self.ease * self.room, 0.6)

    def tighten(self, arc: int, plain: bool) -> None:
        """弧 arc 和别的线打架：只有这条弧和前后一小截收紧一半，plain 时这一截也不再画成椭圆。
        整条链一起收紧的话，长长一条轮廓会因为一处细缝全都贴着像素走。"""
        count = len(self.P)
        for k, _rev, lo, hi in self.arcs:
            if k != arc:
                continue
            if self.closed and len(self.arcs) > 1:
                lo, hi = (lo - self.shift) % self.count, (hi - self.shift) % self.count
            elif self.closed:
                lo, hi = 0, count - 1
            low, high = np.searchsorted(self.cum, [self.cum[lo] - 12.0, self.cum[hi] + 12.0])
            index = np.arange(low, min(high + 1, count)) if low <= high and lo <= hi else np.concatenate([np.arange(low, count), np.arange(0, min(high + 1, count))])
            self.room[index] *= 0.5
            if plain:
                self.mark[index] = -1

    def find_skeleton(self) -> None:
        self.bones = []
        limit = self.limit()
        for a, b, k in self._stretches():
            if k >= 0:
                self.bones.append(self._round(a, b, self.ovals[k]))
                continue
            part = skeleton(self.P[a : b + 1], limit[a : b + 1])
            for item in part:
                item["a"], item["b"] = item["a"] + a, item["b"] + a
                if float(self.soft[item["a"] : item["b"] + 1].mean()) > _SOFT:
                    item["line"] = False
            if len(part) > 1:
                part = self._shift(self._join(self._chips(part)))
            self.bones += self._yield_ends(self._fillets(part))

    def _stretches(self) -> list[tuple[int, int, int]]:
        """按「属于哪个椭圆」把链分成几段 (a, b, 椭圆号或 -1)，相邻两段共用一个点。太短的椭圆段不算。"""
        mark = self.mark
        cut = np.concatenate(([0], np.flatnonzero(np.diff(mark)) + 1, [len(mark)]))
        out: list[list[int]] = []
        for a, b in zip(cut[:-1], cut[1:]):
            a, b, k = int(a), int(b) - 1, int(mark[a])
            if k >= 0 and (b - a < 3 or self.cum[b] - self.cum[a] < 5.0):
                k = -1
            if out and out[-1][2] == k == -1:
                out[-1][1] = b
            else:
                out.append([a, b, k])
        for left, right in zip(out[:-1], out[1:]):  # 中间的一小步归不属于椭圆的那一段
            if right[2] < 0:
                right[0] = left[1]
            else:
                left[1] = right[0]
        return [(a, b, k) for a, b, k in out if b > a]

    def _round(self, a: int, b: int, oval) -> dict:
        t = np.unwrap(oval.param(self.P[a : b + 1]))
        sweep = float(t[-1] - t[0])
        if self.closed and a == 0 and b == len(self.P) - 1:
            sweep = math.copysign(2.0 * math.pi, sweep)
        sense = 1.0 if sweep > 0 else -1.0
        chord = self.P[b] - self.P[a]
        return {"a": a, "b": b, "len": float(self.cum[b] - self.cum[a]), "u": _norm(chord), "line": False, "smooth": True,
                "oval": oval, "sweep": sweep, "d0": _norm(oval.slope(t[0]) * sense), "d1": _norm(oval.slope(t[-1]) * sense)}

    def _shift(self, bones: list[dict]) -> list[dict]:
        """挪接口：骨架只保证偏离在容差之内，接口常停在拐弯的前后几个像素，把整条边拖歪。
        两侧贴得不好的，在附近找一个让两侧都贴得最好的点。"""
        for p, q in zip(bones[:-1], bones[1:]):
            if q.get("sharp") or p["b"] - p["a"] < 6 or q["b"] - q["a"] < 6:
                continue
            i, cum = p["b"], self.cum

            def cost(j: int) -> float:
                return sum(self._one(a, b)[1] ** 2 * (cum[b] - cum[a]) for a, b in ((p["a"], j), (j, q["b"])))

            if max(self._one(p["a"], i)[1], self._one(i, q["b"])[1]) < _SHIFT_FROM:
                continue
            reach = 2.6 * float(self.tol[i])
            low = max(float(cum[p["a"]]) + 5.0, float(cum[i]) - reach)
            high = min(float(cum[q["b"]]) - 5.0, float(cum[i]) + reach)
            if high - low < 3.0:
                continue
            tries = np.unique(np.searchsorted(cum, np.linspace(low, high, 9)))
            tries = tries[(tries > p["a"] + 2) & (tries < q["b"] - 2)]
            if not len(tries):
                continue
            costs = [cost(int(j)) for j in tries]
            k = int(np.argmin(costs))
            if costs[k] > 0.8 * cost(i):
                continue
            j = int(tries[k])
            p["b"], q["a"] = j, j
            for item in (p, q):
                if item["line"]:
                    continue
                _worst, _mean, t0, t1 = self._one(item["a"], item["b"])
                chord = self.P[item["b"]] - self.P[item["a"]]
                item.update(d0=t0, d1=t1, len=math.hypot(chord[0], chord[1]), u=_norm(chord), smooth=True)
        return bones

    def _fillets(self, bones: list[dict]) -> list[dict]:
        """两条直线相接的地方：该是尖角的留给 _joint，本来就圆的、只浅浅折一下的，中间插一段圆角（两头与直线相切）。"""
        out = [bones[0]]
        for q in bones[1:]:
            p = out[-1]
            if not (p["line"] and q["line"]) or q.get("sharp"):
                out.append(q)
                continue
            i, turn = p["b"], abs(self._turn(p, q))
            size = float(self.tol[i])
            if turn < 5.0:
                out.append(q)
                continue
            if turn > _TIP_DEG or self._corner(p, q, i, self.limit()):
                y = _cross_point(p, q)
                near = self.P[max(p["a"], i - 40) : min(q["b"], i + 40) + 1]
                blunt = max(_BLUNT * size, 4.0) * (1.0 / math.cos(math.radians(0.5 * min(turn, 179.0))) - 1.0) + _BLUNT_FREE
                if (y is None and turn <= _TIP_DEG) or (y is not None and float(np.hypot(*(near - y).T).min()) <= min(blunt, _BLUNT_MOST)):
                    q["sharp"] = True
                    out.append(q)
                    continue
                room = max(0.16 * size, 0.7)
                a = self._leaves(p, i, -1, room)
                b = self._leaves(q, i, 1, room)
            else:
                reach = min(_FILLET, 0.3 * p["len"], 0.3 * q["len"])
                a = int(np.searchsorted(self.cum, self.cum[i] - reach))
                b = int(np.searchsorted(self.cum, self.cum[i] + reach))
            a, b = min(max(a, p["a"] + 1), i - 1), max(min(b, q["b"] - 1), i + 1)
            if a <= p["a"] or b >= q["b"]:
                out.append(q)
                continue
            chord = self.P[b] - self.P[a]
            p["b"], q["a"] = a, b
            q["round"] = True
            out += [{"a": a, "b": b, "len": math.hypot(chord[0], chord[1]), "u": _norm(chord), "line": False, "smooth": True, "round": True,
                     "d0": p["d0"], "d1": q["d0"]}, q]
        return out

    def _yield_ends(self, bones: list[dict]) -> list[dict]:
        """直线接弯段、又不是角的地方：接口退到边界刚离开直线的那一点。容差之内直线总想多画一截，圆头就被压扁了。"""
        for p, q in zip(bones[:-1], bones[1:]):
            if p["line"] == q["line"] or q.get("sharp"):
                continue
            i = p["b"]
            line, other = (p, q) if p["line"] else (q, p)
            j = self._leaves(line, i, -1 if line is p else 1, max(0.16 * float(self.tol[i]), 0.7))
            span = abs(float(self.cum[line["b"]] - self.cum[line["a"]]))
            if j == i or abs(float(self.cum[j] - self.cum[i])) > 0.45 * span:
                continue
            p["b"], q["a"] = j, j
            _worst, _mean, t0, t1 = self._one(other["a"], other["b"])
            chord = self.P[other["b"]] - self.P[other["a"]]
            other.update(d0=t0, d1=t1, len=math.hypot(chord[0], chord[1]), u=_norm(chord), smooth=True)
        return bones

    def _leaves(self, line: dict, i: int, side: int, room: float) -> int:
        """从接口 i 沿直线 line 往里走，边界第一次贴住直线（偏离不超过 room）的下标。"""
        n = np.array([-line["d0"][1], line["d0"][0]])
        k = i
        while line["a"] < k < line["b"] or k == i:
            if abs(float((self.P[k] - line["mid"]) @ n)) <= room and k != i:
                break
            k += side
            if k <= line["a"] or k >= line["b"]:
                break
        return k

    def _turn(self, p: dict, q: dict) -> float:
        """接口处的有向转折（度）。"""
        a, b = p["d1"], q["d0"]
        return math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))

    def _chips(self, bones: list[dict]) -> list[dict]:
        """两条边之间短短的一段、两头往同一边折：拐角被斜切了一刀。很短的去掉，两边的延长线交成尖角；长一些的当圆角画。"""
        tol = self.limit()
        out = [bones[0]]
        for k in range(1, len(bones)):
            s, last = bones[k], k == len(bones) - 1
            p, q = out[-1], None if last else bones[k + 1]
            size = float(tol[max(p["a"], s["a"] - 40) : min(q["b"] if q is not None else s["b"], s["b"] + 40) + 1].max())
            if q is None or s["len"] > _CHIP * size or min(p["len"], q["len"]) < 1.5 * s["len"]:
                out.append(s)
                continue
            first, second = self._turn(p, s), self._turn(s, q)
            if first * second <= 0 or min(abs(first), abs(second)) < 10.0 or abs(first + second) < _SURE_DEG:
                out.append(s)
            elif s["len"] <= _CHIP_SHARP * size and p["line"] and q["line"] and abs(first + second) < _TIP_DEG:
                middle = (s["a"] + s["b"]) // 2
                p["b"], q["a"] = middle, middle
                q["sharp"] = True
            else:
                s["line"], s["round"] = False, True
                q["round"] = True
                out.append(s)
        return out

    def _one(self, a: int, b: int) -> tuple[float, float, np.ndarray, np.ndarray]:
        """P[a..b] 画成一条三次曲线（两端不动、参数取弧长）：偏离占容差的 (最大, 均方根) 和两端的走向。"""
        s = np.linspace(self.cum[a], self.cum[b], len(_BASIS))
        along = self.cum[a : b + 1]
        pts = np.stack([np.interp(s, along, self.P[a : b + 1, k]) for k in (0, 1)], axis=1)
        rest = pts - _BASIS[:, :1] * pts[0] - _BASIS[:, 3:] * pts[-1]
        hands = _INNER @ rest
        gap = rest - _BASIS[:, 1:3] @ hands
        rate = np.sqrt((gap * gap).sum(axis=1)) / np.interp(s, along, self.limit()[a : b + 1])
        return float(rate.max()), float(np.sqrt((rate * rate).mean())), _norm(hands[0] - pts[0]), _norm(pts[-1] - hands[1])

    def _join(self, bones: list[dict]) -> list[dict]:
        """自下而上：每次并最合得来的相邻两段，直到没有一对能用一笔顺滑的曲线盖住。"""
        tol = self.limit()

        def keep(item: dict) -> bool:
            return item["line"] and item["len"] >= _KEEP_LINE * float(tol[item["a"] : item["b"] + 1].mean())

        def price(p: dict, q: dict):
            if keep(p) or keep(q) or q.get("sharp") or q["b"] - p["a"] < 4:
                return None
            if self._corner(p, q, p["b"], tol) and abs(self._turn(p, q)) >= _SURE_DEG:
                return None
            worst, mean, t0, t1 = self._one(p["a"], q["b"])
            return None if worst > _JOIN or mean > _JOIN_MEAN else (mean, t0, t1)

        found = [price(p, q) for p, q in zip(bones[:-1], bones[1:])]
        while True:
            live = [k for k, item in enumerate(found) if item is not None]
            if not live:
                break
            k = min(live, key=lambda i: found[i][0])
            _mean, t0, t1 = found[k]
            a, b = bones[k]["a"], bones[k + 1]["b"]
            chord = self.P[b] - self.P[a]
            length = math.hypot(chord[0], chord[1])
            item = {"a": a, "b": b, "len": length, "u": _norm(chord), "line": False, "d0": t0, "d1": t1, "smooth": True}
            if length >= _LINE_MIN and float(self.soft[a : b + 1].mean()) <= _SOFT:  # 两小段其实是一条直线
                u = item["u"]
                n = np.array([-u[1], u[0]])
                rel = self.P[a : b + 1] - self.P[a]
                straight = _straight(rel @ u, rel @ n, length)
                if straight is not None and float((np.abs(rel @ n - straight[0] * (rel @ u) - straight[1]) / tol[a : b + 1]).max()) <= 1.0:
                    d = u * math.cos(math.atan(straight[0])) + n * math.sin(math.atan(straight[0]))
                    item.update(line=True, d0=d, d1=d, mid=self.P[a] + u * (length / 2) + n * (straight[0] * length / 2 + straight[1]))
            for flag in ("round", "sharp"):  # 与前一段的接口是什么样，跟着留下
                if bones[k].get(flag):
                    item[flag] = True
            bones[k : k + 2] = [item]
            found[k : k + 1] = []
            if k > 0:
                found[k - 1] = price(bones[k - 1], bones[k])
            if k < len(found):
                found[k] = price(bones[k], bones[k + 1])
        return bones

    def _corner(self, p: dict, q: dict, i: int, tol: np.ndarray) -> bool:
        if q.get("sharp"):
            return True
        if q.get("round"):
            return False
        big = _angle(p["d1"] if p["line"] or p.get("smooth") else p["u"], q["d0"] if q["line"] or q.get("smooth") else q["u"])
        arm, size = min(p["len"], q["len"]), float(self.tol[i])
        short = min(max((_ARM_SURE * size - arm) / ((_ARM_SURE - _ARM) * size), 0.0), 1.0)
        if arm < _ARM * size or big < _CORNER_DEG + _CORNER_SHORT * short:
            return False
        if float(self.soft[i]) > _SOFT and big < _SOFT_DEG:
            return False
        P, cum = self.P, self.cum
        seam = self.closed and (i == 0 or i == len(P) - 1)

        def bend(reach: float) -> float:
            return _angle(_toward(P, cum, len(P) - 1 if seam else i, reach, -1), _toward(P, cum, 0 if seam else i, reach, 1))

        small = bend(max(2.5, min(_CORNER_NEAR, 0.45 * arm)))
        if small < max(_CORNER_SOLID * big, 18.0):
            return False
        # 真的角在几个像素里就转完了；圆弧是一路匀着转，看得越远转得越多
        return arm < 1.6 * _CORNER_NEAR or small >= _CORNER_SHARE * bend(min(_CORNER_FAR, arm))

    def _joint(self, p: dict, q: dict, tol: np.ndarray):
        """相邻两段接在哪里、是不是角、不是角时的公共切线。"""
        i = p["b"]
        x = self.P[i].copy()
        reach = 1.8 * float(tol[i]) + 1.5

        def foot(item):
            return item["mid"] + item["d0"] * float((x - item["mid"]) @ item["d0"])

        if p.get("oval") is not None or q.get("oval") is not None:
            item = p if p.get("oval") is not None else q
            oval = item["oval"]
            v = float(oval.param(x)[0])
            x = oval.at(v)
            if self._corner(p, q, i, tol):
                return x, True, None
            return x, False, _norm(oval.slope(v) * (1.0 if item["sweep"] > 0 else -1.0))
        if self._corner(p, q, i, tol):
            if p["line"] and q["line"]:
                y = _cross_point(p, q)
                if y is not None and math.hypot(*(y - x)) <= reach:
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
            x, corner, tangent = self._joint(bones[-1], bones[0], tol) if len(bones) > 1 or bones[0].get("oval") is not None else (P[0].copy(), False, None)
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
            if bones[0].get("oval") is not None:
                x0 = bones[0]["oval"].at(float(bones[0]["oval"].param(x0)[0]))
            if bones[-1].get("oval") is not None:
                x1 = bones[-1]["oval"].at(float(bones[-1]["oval"].param(x1)[0]))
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
            if bones[i].get("oval") is not None:
                out += _oval_pieces(bones[i], start, x1 if i == len(bones) - 1 else joints[i][0])
                i += 1
                continue
            j = i
            while j + 1 < len(bones) and not joints[j][1] and not bones[j + 1]["line"] and bones[j + 1].get("oval") is None:
                j += 1
            stop, tb = (x1, t1) if j == len(bones) - 1 else (joints[j][0], joints[j][2])
            a, b = bones[i]["a"], bones[j]["b"]
            arc = _ellipse(P[a : b + 1], start, stop, ta, tb, tol[a : b + 1], a, b)
            if arc is not None:
                out += arc
            else:
                out += self._sweep(bones[i : j + 1], start, stop, ta, tb)
            i = j + 1
        self.corners = sum(1 for item in joints if item[1])
        self.pieces = out

    def _sweep(self, bones: list[dict], start, stop, ta, tb) -> list[dict]:
        """一整段弯的（中间没有直线、没有角）：从 start 到 stop，两头的切线 ta、tb（可空）。
        骨架是容差之内段数最少的画法，它来回拐几次，就是少不了的几次；画出来比它多的，换松一档再试，取拐得最少的。"""
        P, tol, (a, b) = self.P, self.limit(), (bones[0]["a"], bones[-1]["b"])
        # 两条直线之间的圆角、圆头一笔画完：标签图常把它切成方头，贴着走就成了两个小折角
        fillet = len(bones) == 1 and bool(bones[0].get("round"))
        need = _waves(np.array([self._turn({"d1": item["d0"]}, {"d0": item["d1"]}) for item in bones]))
        best: list[dict] = []
        waves = bold = single = None
        for scale, most, fit in _LEVELS[:1] if fillet else _LEVELS:
            if single == scale:
                continue  # 同样抹平过的，一条曲线就放下了：容差再松也还是这一条
            # 先按概括尺度抹平（两端钉住），毛刺不进曲线
            calm = P.copy()
            if b - a >= 8:
                size = scale * float(self.tol[a : b + 1].mean())
                calm[a : b + 1] = bounded_smooth(P[a : b + 1], np.zeros(b + 1 - a, bool), False, max(1.3, size), most * tol[a : b + 1])
            found: list[dict] = []
            _bend(calm, self.cum, a, b, start, stop, ta, tb, np.maximum(((_ROUND_FIT if fillet else fit) + _CALM_SOFT * self.soft) * tol, 0.6), found)
            bends = _bends(found)
            count, big = _waves(bends), int(np.count_nonzero(np.abs(bends) >= _BOLD_DEG))
            if waves is None:
                best, waves, bold = found, count, big
            elif count < waves and big >= bold:
                best, waves = found, count
            if waves <= need:
                break
            single = scale if len(found) == 1 else None
        return best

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


def _chains(pm: dict, pts: list[np.ndarray], tols: list[np.ndarray], frame: list[bool], ease: float, ovals=(), marks=None, softs=None) -> list[_Chain]:
    link = _link(pm, pts, frame)
    arcs = pm["arcs"]
    marks = [np.full(len(p), -1, np.int32) for p in pts] if marks is None else marks
    softs = [np.zeros(len(p)) for p in pts] if softs is None else softs
    done: set[int] = set()
    out = []

    def build(first: tuple[int, int], loop: bool) -> _Chain:
        """从弧端 first 起笔（端 0：正着走这条弧）。"""
        members, nodes, xs, ts, ms, ss = [], {}, [], [], [], []
        cur, at = first, 0
        while True:
            k, end = cur
            done.add(k)
            P, tol, mark, soft = [item[k] if end == 0 else item[k][::-1] for item in (pts, tols, marks, softs)]
            if xs:
                nodes[at] = arcs[k]["start"] if end == 0 else arcs[k]["end"]
                if mark[0] >= 0:  # 交汇点两侧的标记可能不同：属于椭圆的说了算
                    ms[-1] = np.append(ms[-1][:-1], mark[0])
                P, tol, mark, soft = P[1:], tol[1:], mark[1:], soft[1:]
            members.append((k, end == 1, at, at + len(pts[k]) - 1))
            xs.append(P)
            ts.append(tol)
            ms.append(mark)
            ss.append(soft)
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
        return _Chain(np.vstack(xs), np.concatenate(ts), members, nodes, None if loop else (head, tail), ease, np.concatenate(ms), ovals, np.concatenate(ss))

    for arc in arcs:
        k = arc["id"]
        if arc["closed"]:
            done.add(k)
            out.append(_Chain(pts[k], tols[k], [(k, False, 0, len(pts[k]) - 1)], {}, None, ease, marks[k].copy(), ovals, softs[k]))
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


def _tolerances(pm: dict, labels: np.ndarray, scale, display_size, opts: dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """每条弧每个点允许的偏离：概括尺度，细的地方不超过半宽的一个比例，小区域不超过边长的一个比例（同 regularize）；
    没有真实边缘的边（天空的渐变、柔和的影子）放宽到 1 + tidy_boost 倍，大胆概括。
    返回 (容差, 软的程度)：后者 0 = 有清楚的边缘，1 = 完全没有；没有给支持度时都是 0。"""
    sx, sy = scale
    msc = 0.5 * (sx + sy)
    size = float(opts["geo_scale"]) * max(display_size) / 1024.0
    thin = float(opts["geo_thin"])
    dist = interior_distance(labels)
    reach = int(math.ceil(size / msc / max(thin, 1e-3))) + 2
    win = 2 * int(math.ceil(float(opts["geo_thin_len"]) * size / msc)) + 1
    side = np.sqrt(np.bincount(labels.ravel()) * (sx * sy))
    support, boost = opts.get("support"), float(opts.get("tidy_boost", 0.0))
    seam = opts.get("seam")
    out, soft = [], []
    for arc in pm["arcs"]:
        raw = arc["pts"].astype(np.float64)
        ring = raw[:-1] if arc["closed"] else raw
        room, loose = size, np.zeros(len(ring))
        if support is not None and boost > 0:
            sure = np.asarray(support[arc["id"]], np.float64)[: len(ring)]
            if len(sure) == len(ring):
                loose = 1.0 - gaussian_filter1d(sure, 4.0, mode="wrap" if arc["closed"] else "nearest")
                room = size * (1.0 + boost * loose)
        h = half_widths(ring, chain_tangents(ring, bool(arc["closed"]), 3), labels, dist, arc["left"], arc["right"], reach)
        if win > 1 and len(h) > 2:
            finite = np.where(np.isfinite(h), h, 1.0e6)
            h = grey_closing(finite, size=min(win, len(h) if len(h) % 2 else len(h) - 1), mode="wrap" if arc["closed"] else "nearest")
        cap = min(side[k] if 0 <= k < len(side) else np.inf for k in (arc["left"], arc["right"])) * float(opts["geo_small"])
        tol = np.minimum(np.minimum(room, thin * h * msc), max(cap, 0.6))
        if seam is not None:
            x, y = np.minimum(ring.astype(np.int64), np.array(seam.shape[::-1]) - 1).T
            tol = np.minimum(tol, 1.0 + _SEAM * msc * seam[y, x])
        tol = np.maximum(tol, 1.0)
        out.append(np.append(tol, tol[0]) if arc["closed"] else tol)
        soft.append(np.append(loose, loose[0]) if arc["closed"] else loose)
    return out, soft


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
    tols, softs = _tolerances(pm, labels, scale, display_size, opts)
    ovals, marks = rounds.find(pm, pts, tols, frame, opts.get("lumpy") or frozenset())
    chains = _chains(pm, pts, tols, frame, float(opts.get("geo_ease", _EASE)), ovals, marks, softs)
    owner = {k: chain for chain in chains for k, *_rest in chain.arcs}
    raw_jxy = pm["junctions"].astype(np.float64) * factor
    jc = pm["junctions"]
    # 画布边上的交汇点只能沿着边滑：axis = 固定的坐标轴，2 = 两个都固定（画布角）
    on_x, on_y = (jc[:, 0] <= 0) | (jc[:, 0] >= width), (jc[:, 1] <= 0) | (jc[:, 1] >= height)
    pinned = np.where(on_x & on_y, 2, np.where(on_x, 0, np.where(on_y, 1, -1)))
    info = {"circle": 0, "ellipse": len(ovals), "quad": 0, "through": 0, "fallback": 0, "unsafe": 0, "chains": len(chains)}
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
            owner[k].tighten(k, _round > 0)
            if owner[k] not in redo:
                redo.append(owner[k])
    # 交汇点上顺接；接完反而和别的线打架的，那里还原
    before = [[dict(piece) for piece in chain.pieces] for chain in chains]
    skip: set[int] = set()
    known = crossing_arcs(pm, fitted, None, rounded)
    for _round in range(3):
        if not _graze(chains, pinned, skip):
            break
        smooth = _export(arcs, chains, frame, jxy)
        for k in range(len(arcs)):
            if level[k] >= 3:
                smooth[k] = fitted[k]
        worse = crossing_arcs(pm, smooth, None, rounded) - known
        if not worse:
            fitted = smooth
            break
        skip |= {j for k in worse for j in (arcs[k]["start"], arcs[k]["end"])}
        for chain, pieces in zip(chains, before):
            chain.pieces = [dict(piece) for piece in pieces]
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
        reach = 2.5 + 2.0 * max([float(c.limit()[0 if s else -1]) for c, s in stops.get(j, ())] + [float(c.limit()[i]) for c, i in through.get(j, ())])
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


def _heading(piece: dict, start: bool) -> np.ndarray:
    """从这一段的一头往里走的方向。"""
    p, q = (piece["p0"], piece["p1"]) if start else (piece["p1"], piece["p0"])
    if piece["kind"] == "C":
        for near in (piece["h1"], piece["h2"]) if start else (piece["h2"], piece["h1"]):
            if math.hypot(*(near - p)) > 0.05:
                return _norm(near - p)
    return _norm(q - p)


def _graze(chains: list[_Chain], pinned: np.ndarray, skip: set[int]) -> set[int]:
    """交汇点上的顺接：一条线浅浅地斜着碰上穿过去的线，顺着它贴过去收尾；三岔口里两条快连成一线的，接成一条顺的。
    只转线头的切线，端点不动。返回动过的交汇点。"""
    lanes: dict[int, list] = {}
    stops: dict[int, list] = {}
    for chain in chains:
        count = len(chain.pieces)
        if not count:
            continue
        for index, j in chain.nodes.items():
            lanes.setdefault(j, []).append(_heading(chain.pieces[chain.marks.get(index, 0) % count], True))
        if chain.ends is not None:
            stops.setdefault(chain.ends[0], []).append((chain, True))
            stops.setdefault(chain.ends[1], []).append((chain, False))
    moved = set()
    for j, items in stops.items():
        if pinned[j] >= 0 or j in skip:
            continue
        heads = [_heading(chain.pieces[0 if start else -1], start) for chain, start in items]
        if j in lanes:
            for (chain, start), d in zip(items, heads):
                t = max((side for lane in lanes[j] for side in (lane, -lane)), key=lambda side: float(side @ d))
                if 1.0 < _angle(d, t) <= _GRAZE and _bow(chain, start, t, _angle(d, t)):
                    moved.add(j)
        elif len(items) >= 2:
            turn, a, b = min((_angle(heads[a], -heads[b]), a, b) for a in range(len(items)) for b in range(a + 1, len(items)))
            if 1.0 < turn <= _GRAZE:
                axis = _norm(heads[a] - heads[b])
                done = [_bow(*items[a], axis, 0.5 * turn), _bow(*items[b], -axis, 0.5 * turn)]
                if any(done):
                    moved.add(j)
    return moved


def _bow(chain: _Chain, start: bool, d: np.ndarray, turn: float) -> bool:
    """把链的一头转到方向 d（从这一头往里）。长直线不弯；曲线的手柄缩短到偏离不超过容差。"""
    piece = chain.pieces[0 if start else -1]
    near, far = (piece["p0"], piece["p1"]) if start else (piece["p1"], piece["p0"])
    span = math.hypot(*(far - near))
    if span < 1.0:
        return False
    if piece["kind"] == "L":
        if span > 24.0 and turn > 6.0:
            return False
        a, b = near + (far - near) / 3.0, far - (far - near) / 3.0
        piece.update(kind="C", name="curve", **({"h1": a, "h2": b} if start else {"h1": b, "h2": a}))
    name = "h1" if start else "h2"
    size = max(math.hypot(*(piece[name] - near)), 0.15 * span)
    room = float(chain.limit()[0 if start else -1])
    piece[name] = near + d * min(size, max(1.9 * room / math.sin(math.radians(max(turn, 1.0))), 2.0))
    return True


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
