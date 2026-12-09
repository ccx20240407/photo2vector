"""几何规整：把共享边界弧从「描出来的」变成「画出来的」。

按概括尺度 s 逐段用直线和圆弧拟合（G1 相接，真拐角处断开），放不下时才退回三次曲线；
圆弧以每段不超过 90° 的三次曲线输出，命令格式（M/L/C/Z）不变。坐标均为显示像素。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

REG_DEFAULTS = {
    # 概括尺度（长边 1024 时的像素）：0 = 不规整，原样走旧拟合
    "geo_scale": 0.0,
    # 细结构保护：允许偏离不超过两侧局部半宽的这个比例
    "geo_thin": 0.8,
    # 细结构至少要有多长（× s）才受保护
    "geo_thin_len": 1.5,
    # 拐角检测窗口（× s，工作像素步数），不小于 arc_corner_k
    "geo_corner_k": 2.0,
    # 合并：相邻两段都短于这个长度（× 对角线）或有一段是曲线时，试着合成一条三次曲线；0 关掉
    "geo_merge": 0.015,
    # 整形图元：外轮廓整个是圆 / 椭圆 / 四边形的区域（尺寸下限，显示像素）
    "geo_whole": True,
    "geo_whole_min": 6.0,
    # T 形交汇：两条弧离开交汇点的方向夹角在 180° ± 此值内，算一条边界穿过去；0 关掉
    "geo_through_deg": 10.0,
    # 全局对齐：长直线吸附到水平、竖直和全图主方向（± 度）
    "geo_align": True,
    "geo_align_deg": 3.0,
    # 安全检查：弧不交叉、不自交；区域面积变化不超过 max(此比例 × 面积, 0.5 × 周长)
    "geo_safety": True,
    "geo_area_loss": 0.2,
    # 交叉检查用取整到 0.01 后的坐标（与导出的 SVG 一致）；关掉时用未取整的坐标（旧行为）
    "geo_round_check": False,
    # 插画拟合：按两种尺度辨别尖角，并让圆滑闭环在接缝处共用切向。
    "geo_curved": False,
    # 容差下限（显示像素），裂缝链本身有半个像素的台阶
    "geo_tol_min": 1.0,
    # 小区域保护：容差不超过两侧区域面积开方的这个比例
    "geo_small": 0.12,
    # 三次曲线要比直线/圆弧多覆盖这么多倍才用
    "geo_cubic_gain": 2.0,
    # 直线够到圆弧覆盖范围的这个比例就取直线
    "geo_line_pref": 0.8,
    # 一段的均方根偏差不超过容差均值的这个比例
    "geo_rms": 0.5,
    # 段尾切向与点列切向的最大夹角：防止 G1 链把切向误差一段段传下去而来回摆
    "geo_tan_deg": 20.0,
    # 拐角要两侧各 geo_corner_run × s 长都近似直（离弦线不超过 geo_corner_dev × s）才算；0 = 不检查（旧行为）
    "geo_corner_run": 0.0,
    "geo_corner_dev": 0.35,
    # 概括光顺：σ = geo_sigma × s（工作像素步数），每点位移不超过 geo_smooth × 容差
    "geo_sigma": 1.0,
    "geo_smooth": 0.6,
    # 按证据放宽（D-3′）：没有真实边缘支持的角点，概括尺度 × (1 + tidy_boost × (1 - 支持度))；
    # support 是每段弧每个角点的支持度列表（arcs.build_shapes 按 arc_support 算好放进来），没有时不放宽
    "tidy_boost": 0.0,
}

_TWO_PI = 2.0 * math.pi


def _left(t: np.ndarray) -> np.ndarray:
    return np.array([-t[1], t[0]])


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, np.float64)
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else None


# ---------- 图元：距离与端点 ----------


def _seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    den = float(ab @ ab)
    if den < 1e-12:
        return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    t = np.clip(((pts - a) @ ab) / den, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.hypot(pts[:, 0] - proj[:, 0], pts[:, 1] - proj[:, 1])


def _arc_dist(pts: np.ndarray, arc: dict) -> np.ndarray:
    """点到圆弧（带范围）的距离：落在扫角内量到圆，否则量到最近端点。"""
    c, r, rot, a0, sweep = arc["c"], arc["r"], arc["rot"], arc["a0"], arc["sweep"]
    rel = pts - c
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    th = np.mod(rot * (ang - a0), _TWO_PI)
    # 起点稍后面的点（th 接近 2π）按负角处理
    th = np.where(th > 0.5 * (sweep + _TWO_PI), th - _TWO_PI, th)
    radial = np.abs(np.hypot(rel[:, 0], rel[:, 1]) - r)
    inside = (th >= 0.0) & (th <= sweep)
    end_d = np.minimum(
        np.hypot(pts[:, 0] - arc["p0"][0], pts[:, 1] - arc["p0"][1]),
        np.hypot(pts[:, 0] - arc["p1"][0], pts[:, 1] - arc["p1"][1]),
    )
    return np.where(inside, radial, end_d)


def _piece_dist(pts: np.ndarray, piece: dict) -> np.ndarray:
    if piece["kind"] == "L":
        return _seg_dist(pts, piece["p0"], piece["p1"])
    if piece["kind"] == "A":
        return _arc_dist(pts, piece)
    return _cubic_dist(pts, piece)


def _make_arc(q: np.ndarray, c: np.ndarray, rot: float, end_pt: np.ndarray, pts: np.ndarray | None = None) -> dict | None:
    """圆心 c、起点 q、转向 rot，终点取 end_pt 在圆上的径向投影；扫角按点列的推进展开。"""
    r = float(math.hypot(q[0] - c[0], q[1] - c[1]))
    if r < 0.5 or r > 1.0e5:
        return None
    a0 = math.atan2(q[1] - c[1], q[0] - c[0])
    if pts is not None and len(pts) >= 2:
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        rel = np.unwrap(np.concatenate(([a0], ang))) - a0
        prog = rot * rel
        sweep = float(prog[-1])
        # 点列要大体单调推进（允许 0.15 rad 的回退）
        if sweep <= 1e-4 or float((np.maximum.accumulate(prog) - prog).max()) > 0.15:
            return None
    else:
        a1 = math.atan2(end_pt[1] - c[1], end_pt[0] - c[0])
        sweep = float(np.mod(rot * (a1 - a0), _TWO_PI))
    if sweep <= 1e-4 or sweep > 1.75 * math.pi:
        return None
    a1 = a0 + rot * sweep
    p1 = c + r * np.array([math.cos(a1), math.sin(a1)])
    u1 = np.array([math.cos(a1), math.sin(a1)])
    t0 = rot * _left(np.array([math.cos(a0), math.sin(a0)]))
    t1 = rot * _left(u1)
    return {"kind": "A", "p0": np.asarray(q, np.float64), "p1": p1, "c": np.asarray(c, np.float64), "r": r, "rot": float(rot),
            "a0": a0, "sweep": sweep, "t0": t0, "t1": t1}


def _line(q, e) -> dict | None:
    d = _unit(np.asarray(e) - np.asarray(q))
    if d is None:
        return None
    return {"kind": "L", "p0": np.asarray(q, np.float64), "p1": np.asarray(e, np.float64), "t0": d, "t1": d}


# ---------- 三次曲线 ----------


def _bez(t, p0, h1, h2, p1):
    u = 1.0 - t
    return (u * u * u)[:, None] * p0 + (3 * u * u * t)[:, None] * h1 + (3 * u * t * t)[:, None] * h2 + (t * t * t)[:, None] * p1


def _cubic_dist(pts: np.ndarray, piece: dict) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, max(16, int(piece.get("len", 20) * 2.0)))
    poly = _bez(ts, piece["p0"], piece["h1"], piece["h2"], piece["p1"])
    dx = pts[:, 0:1] - poly[None, :, 0]
    dy = pts[:, 1:2] - poly[None, :, 1]
    return np.sqrt((dx * dx + dy * dy).min(axis=1))


def _chord_t(pts: np.ndarray) -> np.ndarray:
    d = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate(([0.0], np.cumsum(d)))
    return cum / cum[-1] if cum[-1] > 1e-9 else np.linspace(0.0, 1.0, len(pts))


def _fit_cubic(pts: np.ndarray, q: np.ndarray, t0, e: np.ndarray, t1=None) -> dict | None:
    """起点 q（切向 t0，可空）到终点 e（终切向 t1，可空，指向前进方向）的最小二乘三次曲线。"""
    m = len(pts)
    if m > 20:
        pick = np.linspace(0, m - 1, 20).round().astype(np.int64)
        work = pts[pick].astype(np.float64)
    else:
        work = np.asarray(pts, np.float64).copy()
    work[0], work[-1] = q, e
    span = float(math.hypot(e[0] - q[0], e[1] - q[1]))
    if span < 1e-6:
        return None
    ts = _chord_t(work)
    k0 = 1 if t0 is not None else 2
    k1 = 1 if t1 is not None else 2
    count = len(work)
    mat = np.zeros((2 * count, k0 + k1))
    h1 = h2 = None
    for it in range(2):
        u = 1.0 - ts
        b1 = 3 * u * u * ts
        b2 = 3 * u * ts * ts
        lo = u * u * (1.0 + 2.0 * ts)
        hi = ts * ts * (3.0 - 2.0 * ts)
        rhs = (work - lo[:, None] * q - hi[:, None] * e).ravel()
        if t0 is not None:
            mat[0::2, 0] = b1 * t0[0]
            mat[1::2, 0] = b1 * t0[1]
        else:
            mat[0::2, 0] = b1
            mat[1::2, 1] = b1
        if t1 is not None:
            mat[0::2, k0] = -b2 * t1[0]
            mat[1::2, k0] = -b2 * t1[1]
        else:
            mat[0::2, k0] = b2
            mat[1::2, k0 + 1] = b2
        ata = mat.T @ mat
        ata[np.diag_indices_from(ata)] += 1e-9
        try:
            sol = np.linalg.solve(ata, mat.T @ rhs)
        except np.linalg.LinAlgError:
            return None
        if t0 is not None:
            h1 = q + min(max(float(sol[0]), 0.05 * span), 1.2 * span) * t0
        else:
            h1 = q + sol[0:2]
        if t1 is not None:
            h2 = e - min(max(float(sol[k0]), 0.05 * span), 1.2 * span) * t1
        else:
            h2 = e + sol[k0 : k0 + 2]
        if it == 1:
            break
        # 一步牛顿重参数化
        p = _bez(ts, q, h1, h2, e)
        d1 = 3 * ((u * u)[:, None] * (h1 - q) + (2 * u * ts)[:, None] * (h2 - h1) + (ts * ts)[:, None] * (e - h2))
        d2 = 6 * (u[:, None] * (h2 - 2 * h1 + q) + ts[:, None] * (e - 2 * h2 + h1))
        diff = p - work
        num = (diff * d1).sum(axis=1)
        den = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        ts = np.clip(ts - num / den, 0.0, 1.0)
        ts[0], ts[-1] = 0.0, 1.0
    tan1 = _unit(e - h2)
    tan0 = _unit(h1 - q)
    if tan1 is None or tan0 is None:
        return None
    return {"kind": "C", "p0": np.asarray(q, np.float64), "p1": np.asarray(e, np.float64), "h1": h1, "h2": h2,
            "t0": tan0, "t1": tan1, "len": span * 1.3}


# ---------- 单个图元的拟合 ----------


def _arc_with_tangent(pts, q, t, e_pt, closure: bool) -> dict | None:
    """过 q、在 q 处切向 t 的圆：曲率最小二乘（closure 时过终点）。"""
    n = _left(t)
    d = pts - q
    dn = d @ n
    dd = (d * d).sum(axis=1)
    if closure:
        de = e_pt - q
        den = float(de @ de)
        if den < 1e-9:
            return None
        kappa = 2.0 * float(de @ n) / den
    else:
        den = float((dd * dd).sum())
        if den < 1e-12:
            return None
        kappa = 2.0 * float((dn * dd).sum()) / den
    if abs(kappa) < 1e-5:
        return None
    rho = 1.0 / kappa
    c = q + rho * n
    return _make_arc(q, c, 1.0 if rho > 0 else -1.0, e_pt, pts)


def _arc_free(pts, q, e_pt, closure: bool) -> dict | None:
    """过 q 的圆（切向自由）：代数最小二乘；closure 时同时过终点。"""
    if len(pts) < 3:
        return None
    if closure:
        m = 0.5 * (q + e_pt)
        nb = _unit(_left(e_pt - q))
        if nb is None:
            return None
        d = pts - q
        a = (pts * pts).sum(axis=1) - float(q @ q) - 2.0 * (d @ m)
        b = 2.0 * (d @ nb)
        den = float(b @ b)
        if den < 1e-9:
            return None
        c = m + (float(a @ b) / den) * nb
    else:
        d = pts - q
        rhs = -((pts * pts).sum(axis=1) - float(q @ q))
        ata = d.T @ d
        det = float(ata[0, 0] * ata[1, 1] - ata[0, 1] * ata[1, 0])
        if abs(det) < 1e-9:
            return None
        atb = d.T @ rhs
        sol = np.array([ata[1, 1] * atb[0] - ata[0, 1] * atb[1], ata[0, 0] * atb[1] - ata[1, 0] * atb[0]]) / det
        c = -0.5 * sol
    mid = pts[len(pts) // 2]
    rot = 1.0 if _cross(q - c, mid - q) > 0 else -1.0
    return _make_arc(q, c, rot, e_pt, pts)


def _dir_free(pts, pivot) -> np.ndarray | None:
    d = pts - pivot
    cov = d.T @ d
    w, v = np.linalg.eigh(cov)
    axis = v[:, 1]
    tail = pts[-1] - pts[0]
    if float(axis @ tail) < 0:
        axis = -axis
    return _unit(axis)


class SpanFitter:
    """一段两端钉住的点列：从起点贪心取最长可行的直线 / 圆弧 / 三次曲线，后一段继承前一段的终切向（G1）。
    直线优先于圆弧，三次曲线只在覆盖范围大得多时才用；直线接在圆弧后面时，回头把圆弧改成与直线相切。"""

    def __init__(self, opts: dict, pref_dirs=()):
        self.line_pref = float(opts["geo_line_pref"])
        self.cubic_gain = float(opts["geo_cubic_gain"])
        self.pref = [np.asarray(d, np.float64) for d in pref_dirs]
        self.snap_deg = float(opts.get("geo_align_deg", 0.0))
        self.tan_cos = math.cos(math.radians(float(opts["geo_tan_deg"])))
        self.tan_k = 3.0
        self.merge_len = 0.0
        self.rms = float(opts["geo_rms"])
        self.probe = 1
        self.max_span = 400
        self.curved = bool(opts.get("geo_curved", False))

    # 直线方向吸附：水平/竖直及全局主方向
    def _snap(self, d: np.ndarray) -> list[np.ndarray]:
        out = []
        if self.snap_deg <= 0:
            return out
        lim = math.cos(math.radians(self.snap_deg))
        for cand in self.pref:
            dot = float(cand @ d)
            if abs(dot) >= lim and abs(dot) < 1.0 - 1e-12:
                out.append(cand if dot > 0 else -cand)
        return out

    def fit(self, P: np.ndarray, tol: np.ndarray, t0=None, t_end=None) -> list[dict]:
        """P 首尾是钉点；t0 / t_end 给定时为起点离开、终点到达的切向。"""
        self.P, self.tol = P, tol
        k = max(2, int(round(self.tan_k)))
        self.tan = chain_tangents(P, False, k)
        self.cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))
        n = len(P)
        pieces: list[dict] = []
        i = 0
        q = P[0].astype(np.float64)
        t = None if t0 is None else np.asarray(t0, np.float64)
        self.t_end = None if t_end is None else np.asarray(t_end, np.float64)
        curve = self._continuous_curve(t) if self.curved else None
        if curve is not None:
            return [curve]
        while i < n - 1:
            prev = pieces[-1] if pieces else None
            best = self._step(i, q, t, prev, pieces, n - 1)
            piece, j, newprev = best
            if newprev is not None:
                newprev["i0"], newprev["i1"] = pieces[-1]["i0"], pieces[-1]["i1"]
                pieces[-1] = newprev
            piece["i0"], piece["i1"] = i, j
            pieces.append(piece)
            i = j
            q = piece["p1"]
            t = piece["t1"]
        if self.merge_len > 0:
            pieces = self._merge(pieces, t0)
        return pieces

    def _continuous_curve(self, start) -> dict | None:
        """Try a compact curved span before splitting it into line and arc fragments."""
        points = self.P
        last = len(points) - 1
        if not 9 <= last <= 130:
            return None
        step = max(2, min(last // 5, int(round(self.tan_k))))
        t0 = _unit(points[step] - points[0]) if start is None else start
        t1 = _unit(points[-1] - points[-1 - step]) if self.t_end is None else self.t_end
        if t0 is None or t1 is None or not -0.35 < float(t0 @ t1) < 0.985:
            return None
        direct = _seg_dist(points, points[0], points[-1])
        if float(direct.max()) <= max(0.75, 0.25 * self.tol.mean()):
            return None
        curve = _fit_cubic(points, points[0], t0, points[-1], t1)
        if curve is None or not self._short(curve, 0, last):
            return None
        curve_d = _cubic_dist(points, curve)
        if not self._within(curve_d, 0.80 * self.tol) or float(curve_d @ curve_d) > 0.45 * float(direct @ direct):
            return None
        curve["i0"], curve["i1"] = 0, last
        return curve

    def _merge(self, pieces: list[dict], t0) -> list[dict]:
        """相邻两段能用一条两端切向不变的三次曲线放下时合并（至少一段是曲线，或两段都短）。"""
        last = len(self.P) - 1
        k = 0
        while k < len(pieces) - 1:
            a, b = pieces[k], pieces[k + 1]
            short = _piece_len(a) < self.merge_len and _piece_len(b) < self.merge_len
            if not (short or a["kind"] == "C" or b["kind"] == "C"):
                k += 1
                continue
            ta = a["t0"] if (k > 0 or t0 is not None) else None
            if b["i1"] == last:
                tb = self.t_end
            else:
                tb = b["t1"]
            i0, i1 = a["i0"], b["i1"]
            cub = _fit_cubic(self.P[i0 : i1 + 1], a["p0"], ta, b["p1"], tb)
            if cub is not None and self._ok_merge(cub, i0, i1):
                if tb is not None:
                    cub["t1"] = tb
                cub["i0"], cub["i1"] = i0, i1
                pieces[k : k + 2] = [cub]
                continue
            k += 1
        return pieces

    def _ok_merge(self, piece, a, b) -> bool:
        if not self._short(piece, a, b):
            return False
        d = _piece_dist(self.P[a : b + 1], piece)
        return self._within(d, self.tol[a : b + 1])

    def _step(self, i, q, t, prev, pieces, last):
        by = {}
        for kind in ("L", "A"):
            found = self._longest(kind, i, q, t, prev, pieces, last)
            if found is not None:
                by[kind] = found
        jp = max([item[0] for item in by.values()], default=i)
        if jp < last:
            # 三次曲线要覆盖到 gain 倍才有用：先在那个终点试，不行就不找了
            need = i + max(1, int(math.ceil(self.cubic_gain * (jp - i))))
            if jp == i or need < last:
                start = min(need, last - 1) if jp > i else i
                found = self._longest("C", i, q, t, prev, pieces, last, start)
                if found is not None:
                    by["C"] = found
            elif need >= last:
                res = self._try("C", i, last, q, t, prev, pieces)
                if res is not None:
                    by["C"] = (last, *res)
        prim = None
        by_c = by.pop("C", None)
        if "L" in by and "A" in by:
            jl, ja = by["L"][0], by["A"][0]
            prim = "L" if (jl - i) >= self.line_pref * (ja - i) else "A"
        elif "L" in by:
            prim = "L"
        elif "A" in by:
            prim = "A"
        choice = prim
        if by_c is not None:
            by["C"] = by_c
            jc = by["C"][0]
            if prim is None or ((jc - i) >= self.cubic_gain * (by[prim][0] - i) and jc > by[prim][0]):
                choice = "C"
        if choice is None:
            # 兜底：不看容差，用切向给定的三次曲线跨过一小段
            j = min(last, i + max(2, int(round(self.tan_k))))
            e = self.P[j].astype(np.float64)
            end = len(self.P) - 1
            te = self.t_end if (j == end and self.t_end is not None) else (None if j == end else self.tan[j])
            piece = _fit_cubic(self.P[i : j + 1], q, t, e, te) or _line(q, e)
            if piece is None:
                d = t if t is not None else np.array([1.0, 0.0])
                piece = {"kind": "L", "p0": q, "p1": e, "t0": d, "t1": d}
            return piece, j, None
        j, piece, newprev = by[choice]
        return piece, j, newprev

    def _longest(self, kind, i, q, t, prev, pieces, last, floor: int | None = None):
        """先试整段，再倍增 + 二分找最远可行终点（给了 floor 时先要求 floor 可行）。
        圆弧和曲线一段最多覆盖 max_span 个点（长笔画上不必每步都试到底）。"""
        if kind != "L" and last - i > self.max_span:
            last = i + self.max_span
            if floor is not None and floor >= last:
                return None
        else:
            res = self._try(kind, i, last, q, t, prev, pieces)
            if res is not None:
                return (last, *res)
        good = None
        step = 1
        bad = last
        first = min(self.probe, last - 1 - i)
        if first > 1 and (floor is None or floor <= i):
            res = self._try(kind, i, i + first, q, t, prev, pieces)
            if res is not None:
                good = (i + first, *res)
                step = 2 * first
            else:
                bad = i + first
        if floor is not None and floor > i:
            res = self._try(kind, i, floor, q, t, prev, pieces)
            if res is None:
                return None
            good = (floor, *res)
            step = 2 * (floor - i)
        while i + step < bad:
            j = i + step
            res = self._try(kind, i, j, q, t, prev, pieces)
            if res is None:
                bad = j
                break
            good = (j, *res)
            step *= 2
        if good is None:
            return None
        lo, hi = good[0], bad
        while hi - lo > 1:
            mid = (lo + hi) // 2
            res = self._try(kind, i, mid, q, t, prev, pieces)
            if res is None:
                hi = mid
            else:
                lo = mid
                good = (mid, *res)
        return good

    def _ok(self, piece, a, b, other=None) -> bool:
        if b < len(self.P) - 1 and float(piece["t1"] @ self.tan[b]) < self.tan_cos:
            return False
        if not self._short(piece, a, b):
            return False
        pts = self.P[a : b + 1]
        d = _piece_dist(pts, piece)
        if other is not None:
            d = np.minimum(d, _piece_dist(pts, other))
        return self._within(d, self.tol[a : b + 1])

    def _within(self, d, tol) -> bool:
        """每点不超过容差，且均方根不超过容差均值的 rms 倍：小凹凸可以抹平，整段却不能一路贴着容差边走。"""
        if not (d <= tol).all():
            return False
        return float(np.sqrt((d * d).mean())) <= self.rms * float(tol.mean())

    def _short(self, piece, a, b) -> bool:
        """反向检查：图元不能比它覆盖的点列长出太多（防止绕圈）；三次曲线两个控制柄都要朝前。"""
        if piece["kind"] == "C":
            chord = piece["p1"] - piece["p0"]
            if float((piece["h1"] - piece["p0"]) @ chord) <= 0 or float((piece["p1"] - piece["h2"]) @ chord) <= 0:
                return False
        data = self.cum[b] - self.cum[a]
        return _piece_len(piece) <= 1.2 * data + 2.0 * float(self.tol[a : b + 1].max())

    def _try(self, kind, i, j, q, t, prev, pieces):
        """返回 (piece, newprev) 或 None。"""
        P = self.P
        last = len(P) - 1
        closure = j == last
        pts = P[i : j + 1]
        e_pt = P[j]
        if closure and self.t_end is not None:
            return self._try_hermite(kind, i, j, q, t)
        if kind == "L":
            return self._try_line(i, j, q, t, prev, pieces, closure)
        if kind == "A":
            if t is None:
                arc = _arc_free(pts, q, e_pt, closure)
            else:
                arc = _arc_with_tangent(pts, q, t, e_pt, closure)
            if arc is None:
                return None
            if closure:
                arc["p1"] = e_pt.astype(np.float64)
            return (arc, None) if self._ok(arc, i, j) else None
        # 三次曲线的终切向取点列切向（闭合段终点除外），免得自由切向来回摆
        cub = _fit_cubic(pts, q, t, e_pt.astype(np.float64), None if closure else self.tan[j])
        if cub is None:
            return None
        return (cub, None) if self._ok(cub, i, j) else None

    def _try_hermite(self, kind, i, j, q, t):
        """闭合段两端切向都给定：只能是三次曲线（或恰好相容的圆弧 / 直线）。"""
        P = self.P
        e_pt = P[j].astype(np.float64)
        te = self.t_end
        pts = P[i : j + 1]
        if kind == "L":
            ln = _line(q, e_pt)
            if ln is None or (t is not None and float(ln["t0"] @ t) < math.cos(math.radians(1.0))) or float(ln["t0"] @ te) < math.cos(math.radians(1.0)):
                return None
            return (ln, None) if self._ok(ln, i, j) else None
        if kind == "A":
            if t is None:
                return None
            arc = _arc_with_tangent(pts, q, t, e_pt, True)
            if arc is None or float(arc["t1"] @ te) < math.cos(math.radians(1.5)):
                return None
            arc["p1"] = e_pt
            arc["t1"] = te
            return (arc, None) if self._ok(arc, i, j) else None
        cub = _fit_cubic(pts, q, t, e_pt, te)
        if cub is None:
            return None
        return (cub, None) if self._ok(cub, i, j) else None

    def _try_line(self, i, j, q, t, prev, pieces, closure):
        P = self.P
        pts = P[i : j + 1]
        e_pt = P[j].astype(np.float64)
        if t is None:
            # 起点钉住、方向自由
            if closure:
                ln = _line(q, e_pt)
                return (ln, None) if ln is not None and self._ok(ln, i, j) else None
            d = _dir_free(pts, q)
            if d is None:
                return None
            for cand in [*self._snap(d), d]:
                e = q + cand * float((e_pt - q) @ cand)
                ln = _line(q, e)
                if ln is not None and self._ok(ln, i, j):
                    return ln, None
            return None
        # 沿继承的切向
        if closure:
            ln = _line(q, e_pt)
            if ln is not None and float(ln["t0"] @ t) >= math.cos(math.radians(1.0)) and self._ok(ln, i, j):
                return ln, None
        else:
            along = float((e_pt - q) @ t)
            if along > 1e-6:
                ln = _line(q, q + t * along)
                if ln is not None and self._ok(ln, i, j):
                    return ln, None
        # 前一段是圆弧：直线自由拟合，再把圆弧改成与它相切
        if prev is None or prev["kind"] != "A":
            return None
        a = prev["i0"]
        if closure:
            d = _dir_free(pts, e_pt)
            base = e_pt
        else:
            base = pts.mean(axis=0)
            d = _dir_free(pts, base)
        if d is None:
            return None
        for cand in [*self._snap(d), d]:
            arc = _tangent_arc(prev["p0"], prev["t0"], base, cand)
            if arc is None:
                continue
            x = arc["p1"]
            e = e_pt if closure else base + cand * float((e_pt - base) @ cand)
            ln = _line(x, e)
            if ln is None or float(ln["t0"] @ cand) < 0.999:
                continue
            ln["t0"] = ln["t1"] = cand
            arc["i0"] = a
            if not (self._short(arc, a, i) and self._short(ln, i, j)):
                continue
            pts_all = P[a : j + 1]
            dd = np.minimum(_arc_dist(pts_all, arc), _seg_dist(pts_all, x, e))
            if self._within(dd, self.tol[a : j + 1]):
                return ln, arc
        return None


def _piece_len(piece: dict) -> float:
    if piece["kind"] == "A":
        return piece["r"] * piece["sweep"]
    if piece["kind"] == "L":
        return float(math.hypot(*(piece["p1"] - piece["p0"])))
    return float(math.hypot(*(piece["h1"] - piece["p0"])) + math.hypot(*(piece["h2"] - piece["h1"])) + math.hypot(*(piece["p1"] - piece["h2"])))


def _tangent_arc(q, t, base, d) -> dict | None:
    """起点 q、切向 t 的圆，与过 base、方向 d 的直线相切，并以 +d 方向到达切点。"""
    n = _left(t)
    m = _left(d)
    den = 1.0 - float(m @ n)
    if abs(den) < 1e-9:
        return None
    rho = float(m @ (q - base)) / den
    if abs(rho) < 0.5 or abs(rho) > 1.0e5:
        return None
    c = q + rho * n
    x = c - rho * m
    arc = _make_arc(q, c, 1.0 if rho > 0 else -1.0, x, None)
    if arc is None:
        return None
    arc["p1"] = x
    arc["t1"] = np.asarray(d, np.float64)
    return arc


# ---------- 输出 ----------


def piece_commands(piece: dict) -> tuple[list[dict], list[str]]:
    kind = piece["kind"]
    if kind == "L":
        return [{"op": "L", "p": _xy(piece["p1"])}], ["line"]
    if kind == "C":
        return [{"op": "C", "p": _xy(piece["p1"]), "h1": _xy(piece["h1"]), "h2": _xy(piece["h2"])}], ["curve"]
    c, r, rot, a0, sweep = piece["c"], piece["r"], piece["rot"], piece["a0"], piece["sweep"]
    # 每段三次曲线不超过 90°（曲率起伏约 3%，径向误差约 0.03% 半径）
    count = max(1, int(math.ceil(sweep / (0.5 * math.pi) - 1e-6)))
    step = sweep / count
    k = 4.0 / 3.0 * math.tan(step / 4.0) * r
    out = []
    for index in range(count):
        b0 = a0 + rot * step * index
        b1 = b0 + rot * step
        u0 = np.array([math.cos(b0), math.sin(b0)])
        u1 = np.array([math.cos(b1), math.sin(b1)])
        p0 = c + r * u0
        p1 = c + r * u1
        h1 = p0 + k * rot * _left(u0)
        h2 = p1 - k * rot * _left(u1)
        out.append({"op": "C", "p": _xy(p1), "h1": _xy(h1), "h2": _xy(h2)})
    out[-1]["p"] = _xy(piece["p1"])
    return out, ["arc"] * count


def _xy(p) -> list[float]:
    return [float(p[0]), float(p[1])]


# ---------- 容差：尺度 + 细结构保护 ----------


def interior_distance(labels: np.ndarray) -> np.ndarray:
    """每个像素到最近的异标签像素的距离（工作像素）。"""
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    edge[:-1, :] |= labels[1:, :] != labels[:-1, :]
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)


def half_widths(raw: np.ndarray, tangents: np.ndarray, labels: np.ndarray, dist: np.ndarray, left: int, right: int, reach: int) -> np.ndarray:
    """裂缝点两侧区域的局部半宽（工作像素）：沿法向探进去，探针还在本区域时取距离图的最大值。"""
    height, width = labels.shape
    nl = np.stack((tangents[:, 1], -tangents[:, 0]), axis=1)
    out = np.full(len(raw), np.inf)
    for sign, label in ((1.0, left), (-1.0, right)):
        if label < 0:
            continue
        alive = np.ones(len(raw), bool)
        best = np.zeros(len(raw))
        for k in range(1, reach + 1):
            probe = raw + sign * (k - 0.5) * nl
            px = np.floor(probe[:, 0]).astype(np.int64)
            py = np.floor(probe[:, 1]).astype(np.int64)
            ok = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            px = np.clip(px, 0, width - 1)
            py = np.clip(py, 0, height - 1)
            same = ok & (labels[py, px] == label)
            alive &= same
            if not alive.any():
                break
            best = np.where(alive, np.maximum(best, dist[py, px]), best)
        out = np.minimum(out, best + 0.5)
    return out


def bounded_smooth(pts: np.ndarray, flags: np.ndarray, closed: bool, sigma: float, clamp: np.ndarray, rounds: int = 3) -> np.ndarray:
    """带逐点限幅的高斯光顺：钉点（拐角、端点）不动，奇反射延拓保持直线。"""
    from scipy.ndimage import gaussian_filter1d

    count = len(pts)
    if count < 3:
        return pts.copy()
    box = np.asarray(clamp, np.float64)[:, None]
    pins = np.flatnonzero(flags).tolist()
    if closed and not pins:
        cur = pts.copy()
        for _ in range(rounds):
            cur = gaussian_filter1d(cur, sigma, axis=0, mode="wrap")
            cur = np.clip(cur, pts - box, pts + box)
        return cur
    if closed:
        shift = pins[0]
        order = np.roll(np.arange(count), -shift)
        ring = np.vstack((pts[order], pts[order[:1]]))
        rbox = np.vstack((box[order], box[order[:1]]))
        local = [p - shift for p in pins] + [count]
        sm = _smooth_open(ring, local, sigma, rbox, rounds)[:-1]
        out = pts.copy()
        out[order] = sm
        return out
    pins = sorted(set([0, count - 1, *pins]))
    return _smooth_open(pts, pins, sigma, box, rounds)


def _smooth_open(pts, pins, sigma, box, rounds):
    from scipy.ndimage import gaussian_filter1d

    out = pts.copy()
    for a, b in zip(pins[:-1], pins[1:]):
        if b - a < 2:
            continue
        piece = pts[a : b + 1]
        lim = box[a : b + 1]
        pad = min(int(math.ceil(3 * sigma)) + 1, len(piece) - 1)
        cur = piece.copy()
        for _ in range(rounds):
            head = 2 * cur[0] - cur[1 : pad + 1][::-1]
            tail = 2 * cur[-1] - cur[-pad - 1 : -1][::-1]
            ext = np.vstack((head, cur, tail))
            sm = gaussian_filter1d(ext, sigma, axis=0, mode="nearest")[len(head) : len(head) + len(cur)]
            cur = np.clip(sm, piece - lim, piece + lim)
            cur[0], cur[-1] = piece[0], piece[-1]
        out[a : b + 1] = cur
    return out


def chain_tangents(pts: np.ndarray, closed: bool, k: int) -> np.ndarray:
    count = len(pts)
    idx = np.arange(count)
    if closed:
        a = pts[(idx + k) % count] - pts[(idx - k) % count]
    else:
        a = pts[np.clip(idx + k, 0, count - 1)] - pts[np.clip(idx - k, 0, count - 1)]
    norm = np.hypot(a[:, 0], a[:, 1])
    norm[norm < 1e-9] = 1.0
    return a / norm[:, None]


# ---------- 整张平面图 ----------


class _Prep:
    __slots__ = ("P", "tol", "flags", "closed", "raw", "length")


def regularize(pm: dict, labels: np.ndarray, scale: tuple[float, float], display_size: tuple[int, int], opts: dict, base_fit=None):
    """规整全部弧。返回 (fitted, jxy, info)：fitted 与 arcs.fit_arc 同格式（另带 kinds / primitive），
    jxy 为交汇点的最终显示坐标（整形图元和水平/竖直对齐会挪动少数交汇点，挪动量不超过容差）。"""
    from stage3.arcs import _corners

    sx, sy = scale
    msc = 0.5 * (sx + sy)
    s_px = float(opts["geo_scale"]) * max(display_size) / 1024.0
    s_max = s_px * (1.0 + float(opts.get("tidy_boost", 0.0))) if opts.get("support") is not None else s_px
    reach = int(math.ceil(s_max / msc / max(float(opts["geo_thin"]), 1e-3))) + 2
    dist = interior_distance(labels)
    corner_k = max(int(opts["arc_corner_k"]), int(round(float(opts["geo_corner_k"]) * s_px / msc)))
    win = 2 * int(math.ceil(float(opts["geo_thin_len"]) * s_px / msc)) + 1
    region_area = np.bincount(labels.ravel()) * (sx * sy)
    side_size = {index: math.sqrt(float(value)) for index, value in enumerate(region_area)}
    prep: list[_Prep] = []
    support = opts.get("support")
    boost = float(opts.get("tidy_boost", 0.0)) if support is not None else 0.0
    for arc in pm["arcs"]:
        raw = arc["pts"]
        closed = bool(arc["closed"])
        if closed:
            raw = raw[:-1]
        # 每个角点的概括尺度：有支持处为 s，无支持处放大到 s × (1 + boost)
        if boost > 0:
            sup = np.asarray(support[arc["id"]], np.float64)[: len(raw)]
            s_pt = s_px * (1.0 + boost * (1.0 - sup))
        else:
            s_pt = np.full(len(raw), s_px)
        s_arc = float(s_pt.mean()) if len(s_pt) else s_px
        arc_corner_k = corner_k if boost <= 0 else max(int(opts["arc_corner_k"]), int(round(float(opts["geo_corner_k"]) * s_arc / msc)))
        # 拐角窗口随尺度放大：比尺度小的台阶两个直角互相抵消，不算拐角
        raw64 = raw.astype(np.float64)
        flags = _corners(raw, closed, arc_corner_k, float(opts["arc_corner_deg"]))
        if opts.get("geo_curved", False) and flags.any():
            flags = _persistent_corners(raw64, flags, closed, arc_corner_k, float(opts["arc_corner_deg"]))
        if float(opts.get("geo_corner_run", 0.0)) > 0 and flags.any():
            # 拐角与锯齿：真拐角是两段长而直的边之间的一次转折；锯齿是一串来回的小转折。两侧不够直的拐角不算
            run = max(arc_corner_k, int(round(float(opts["geo_corner_run"]) * s_arc / msc)))
            flags = _true_corners(raw64, flags, closed, run, float(opts.get("geo_corner_dev", 0.35)) * s_arc / msc)
        tan_w = chain_tangents(raw64, closed, 3)
        h = half_widths(raw64, tan_w, labels, dist, arc["left"], arc["right"], reach)
        # 只保护够长的细结构：沿弧做灰度闭运算，比尺度短的「窄处」（小凹口、小尖）不算
        if win > 1 and len(h) > 2:
            from scipy.ndimage import grey_closing

            finite = np.where(np.isfinite(h), h, 1.0e6)
            size = min(win, len(h) if len(h) % 2 else len(h) - 1)
            h = grey_closing(finite, size=size, mode="wrap" if closed else "nearest")
        # 细结构保护同样按证据放宽：无支持的细条（毛发、岩缝里的窄岬）不必保
        thin_pt = float(opts["geo_thin"]) * (s_pt / s_px if s_px > 0 else 1.0)
        tol = np.maximum(float(opts["geo_tol_min"]), np.minimum(s_pt, thin_pt * h * msc))
        # 小区域：偏离不超过两侧区域等效边长的一个比例（小块不被磨掉）
        cap = min(side_size.get(arc["left"], np.inf), side_size.get(arc["right"], np.inf)) * float(opts["geo_small"])
        tol = np.minimum(tol, max(cap, 0.6))
        # 按尺度概括：在每点 ±clamp 的方框里做大 σ 的高斯光顺，小于尺度的凹凸被抹平
        clamp = np.maximum(float(opts["arc_clamp"]), float(opts["geo_smooth"]) * tol / msc)
        sigma = max(float(opts["arc_sigma"]), float(opts["geo_sigma"]) * s_arc / msc)
        smooth = bounded_smooth(raw64, flags, closed, sigma, clamp)
        item = _Prep()
        item.P = (smooth.astype(np.float32) * np.array([sx, sy], np.float32)).astype(np.float64)
        item.tol, item.flags, item.closed = tol, flags, closed
        item.raw = raw64 * np.array([sx, sy])
        item.length = float(np.hypot(*np.diff(item.P, axis=0).T).sum()) if len(item.P) > 1 else 0.0
        prep.append(item)
    width, height = pm["size"]
    jc = pm["junctions"]
    jxy = (jc.astype(np.float32) * np.array([sx, sy], np.float32)).astype(np.float64)
    # 画布边上的交汇点不许动
    jfixed = (jc[:, 0] <= 0) | (jc[:, 1] <= 0) | (jc[:, 0] >= width) | (jc[:, 1] >= height)
    fitted: list[dict | None] = [None] * len(pm["arcs"])
    info = {"circle": 0, "ellipse": 0, "quad": 0, "through": 0, "fallback": 0, "unsafe": 0}
    align = bool(opts.get("geo_align", False))
    pref = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if align:
        pref += dominant_directions(prep, s_px, float(opts["geo_align_deg"]), display_size)
    fitter = SpanFitter({**opts, "geo_align_deg": float(opts["geo_align_deg"]) if align else 0.0}, pref)
    fitter.tan_k = max(4.0, 1.5 * s_px / msc)
    fitter.probe = max(1, int(round(fitter.tan_k)))
    fitter.merge_len = float(opts["geo_merge"]) * math.hypot(*display_size)
    if opts.get("geo_whole", True):
        whole_shapes(pm, prep, jxy, jfixed, fitted, labels, s_px, opts, info, (sx, sy))
    if align:
        _snap_straight_arcs(pm, prep, jxy, jfixed, fitted, jc, (width, height), float(opts["geo_align_deg"]), 0.02 * math.hypot(*display_size))
    through = {}
    if float(opts.get("geo_through_deg", 0.0)) > 0:
        through = through_tangents(pm, prep, fitted, s_px, float(opts["geo_through_deg"]))
        info["through"] = len(through) // 2
    for index, arc in enumerate(pm["arcs"]):
        if fitted[index] is None:
            t0 = through.get((index, True))
            t1 = through.get((index, False))
            fitted[index] = _fit_one(fitter, prep[index], _ends(arc, jxy), t0, None if t1 is None else -t1)
    for arc in pm["arcs"]:
        if not arc["closed"]:
            _snap_ends(fitted[arc["id"]], jxy[arc["start"]], jxy[arc["end"]])
    if opts.get("geo_safety", True):
        _enforce(pm, labels, prep, fitted, jxy, fitter, (sx, sy), opts, info, base_fit)
    for fit in fitted:
        fit.pop("_flat", None)
        fit.pop("_flat_r", None)
    return fitted, jxy, info


def _enforce(pm, labels, prep, fitted, jxy, fitter, scale, opts, info, base_fit) -> None:
    """违规的弧先用一半容差重拟合，还不行就退回未规整的拟合（端点仍落在交汇点上）。"""
    level = [0] * len(fitted)
    changed = None
    for _round in range(4):
        found = crossing_arcs(pm, fitted, changed, bool(opts.get("geo_round_check", False))) | area_violations(pm, labels, fitted, scale, float(opts["geo_area_loss"]), changed)
        # 退回旧拟合后仍违规的（旧拟合本身就交叉的少数情形）记下来，不再处理
        info["unsafe"] = sum(1 for index in found if level[index] >= 2)
        bad = {index for index in found if level[index] < 2}
        changed = set(bad)
        if not bad:
            break
        for index in sorted(bad):
            arc = pm["arcs"][index]
            level[index] += 1
            if level[index] == 1:
                item = _Prep()
                src = prep[index]
                item.P, item.flags, item.closed, item.raw, item.length = src.P, src.flags, src.closed, src.raw, src.length
                item.tol = np.maximum(0.6, 0.5 * src.tol)
                fitted[index] = _fit_one(fitter, item, _ends(arc, jxy))
            elif base_fit is not None:
                fit = dict(base_fit(arc))
                if not arc["closed"]:
                    _snap_ends(fit, jxy[arc["start"]], jxy[arc["end"]])
                fitted[index] = fit
                info["fallback"] += 1


def _true_corners(pts: np.ndarray, flags: np.ndarray, closed: bool, run: int, dev: float) -> np.ndarray:
    """只留两侧各 run 步都近似直线（离弦线不超过 dev 工作像素）的拐角。开链端点附近不够长的一侧按现有长度量。"""
    count = len(pts)
    out = flags.copy()
    for index in np.flatnonzero(flags).tolist():
        ok = True
        for sign in (-1, 1):
            if closed:
                idx = [(index + sign * k) % count for k in range(run + 1)]
            else:
                end = index + sign * run
                end = min(max(end, 0), count - 1)
                idx = list(range(index, end + sign, sign)) if end != index else [index]
            if len(idx) < 3:
                continue
            seg = pts[idx]
            chord = seg[-1] - seg[0]
            length = math.hypot(chord[0], chord[1])
            if length < 1e-9:
                ok = False
                break
            rel = seg - seg[0]
            off = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]) / length
            if float(off.max()) > dev:
                ok = False
                break
        out[index] = ok
    return out


def _persistent_corners(pts: np.ndarray, flags: np.ndarray, closed: bool, reach: int, angle: float) -> np.ndarray:
    """Reject a broad-scale corner when the same bend is absent at a shorter reach."""
    count = len(pts)
    short = max(3, int(round(0.45 * reach)))
    cos = math.cos(math.radians(0.70 * angle))
    out = flags.copy()
    for index in np.flatnonzero(flags):
        offsets = np.arange(index - 2, index + 3)
        if not closed:
            offsets = offsets[(offsets >= short) & (offsets < count - short)]
        left = pts[offsets % count] - pts[(offsets - short) % count]
        right = pts[(offsets + short) % count] - pts[offsets % count]
        length = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        out[index] = bool(np.any(np.sum(left * right, axis=1) < cos * length))
    return out


def _snap_ends(fit: dict, start, end) -> None:
    """弧的端点与交汇点的最终位置不一致时（旧拟合兜底等），把端点连同相邻控制柄平移过去。"""
    segs = fit["segs"]
    d0 = np.asarray(start) - np.asarray(fit["start"])
    if abs(d0).max() > 0:
        fit["start"] = _xy(start)
        if segs[0]["op"] == "C":
            segs[0]["h1"] = _xy(np.asarray(segs[0]["h1"]) + d0)
    d1 = np.asarray(end) - np.asarray(segs[-1]["p"])
    if abs(d1).max() > 0:
        segs[-1]["p"] = _xy(end)
        if segs[-1]["op"] == "C":
            segs[-1]["h2"] = _xy(np.asarray(segs[-1]["h2"]) + d1)


def _snap_straight_arcs(pm, prep, jxy, jfixed, fitted, jc, size, snap_deg, min_len) -> None:
    """整条弧就是一根近水平 / 近竖直的长直线：挪端点（不超过端点容差）让它正好水平 / 竖直。
    画布左右边上的交汇点只能上下挪，上下边上的只能左右挪。"""
    width, height = size
    lim = math.tan(math.radians(snap_deg))
    for arc in pm["arcs"]:
        index = arc["id"]
        if arc["closed"] or fitted[index] is not None or arc["start"] == arc["end"]:
            continue
        item = prep[index]
        a, b = arc["start"], arc["end"]
        pa, pb = jxy[a].copy(), jxy[b].copy()
        chord = pb - pa
        length = float(math.hypot(*chord))
        if length < min_len:
            continue
        P = item.P
        rel = P - pa
        dev = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]) / length
        if (dev > item.tol).any():
            continue
        for axis in (1, 0):  # axis=1：水平线（对齐 y）；axis=0：竖直线（对齐 x）
            other = 1 - axis
            if abs(chord[axis]) > lim * abs(chord[other]) or abs(chord[axis]) < 1e-6:
                continue

            def free(j):
                if not jfixed[j]:
                    return True
                x, y = jc[j]
                on_lr = x <= 0 or x >= width
                on_tb = y <= 0 or y >= height
                # 水平吸附只改 y：左右边上的点改 y 仍在边上
                return (on_lr and not on_tb) if axis == 1 else (on_tb and not on_lr)

            fa, fb = free(a), free(b)
            if not (fa or fb):
                continue
            target = 0.5 * (pa[axis] + pb[axis]) if (fa and fb) else (pb[axis] if not fb else pa[axis])
            if abs(target - pa[axis]) > item.tol[0] or abs(target - pb[axis]) > item.tol[-1]:
                continue
            jxy[a][axis] = target
            jxy[b][axis] = target
            jfixed[a] = jfixed[b] = True
            fitted[index] = {"start": _xy(jxy[a]), "segs": [{"op": "L", "p": _xy(jxy[b])}], "corners": int(item.flags.sum()), "kinds": ["line"]}
            break


def _ends(arc: dict, jxy: np.ndarray):
    if arc["closed"]:
        return None
    return jxy[arc["start"]], jxy[arc["end"]]


def _fit_one(fitter: SpanFitter, item: _Prep, ends, t_start=None, t_end=None) -> dict:
    """t_start / t_end：起点离开、终点到达时的切向（T 形交汇处两条穿过的弧共用切向）。
    只有终点给了切向时倒过来拟合：从交汇点起笔，切向自然延续，不必在终点硬凑。"""
    if ends is not None and t_end is not None and t_start is None:
        from stage3.arcs import _reverse

        flipped = _Prep()
        flipped.P, flipped.tol, flipped.flags = item.P[::-1], item.tol[::-1], item.flags[::-1]
        flipped.closed, flipped.raw, flipped.length = item.closed, item.raw[::-1], item.length
        fit = _fit_one(fitter, flipped, (ends[1], ends[0]), -t_end, None)
        start, segs = _reverse(fit["start"], fit["segs"])
        segs[-1]["p"] = _xy(ends[1])
        return {"start": _xy(ends[0]), "segs": segs, "corners": fit["corners"], "kinds": fit["kinds"][::-1]}
    P = item.P.copy()
    tol, flags = item.tol, item.flags
    count = len(P)
    corners = int(flags.sum())
    if ends is not None:
        P[0], P[-1] = ends
        start, end = _xy(ends[0]), _xy(ends[1])
        length = float(np.hypot(*np.diff(P, axis=0).T).sum()) if count > 1 else 0.0
        if count <= 3 or length < 3.0:
            return {"start": start, "segs": [{"op": "L", "p": end}], "corners": corners, "kinds": ["line"]}
        cuts = sorted({0, count - 1, *np.flatnonzero(flags).tolist()})
        segs, kinds = _spans(fitter, P, tol, cuts, None, t_start, t_end)
        segs[-1]["p"] = end
        return {"start": start, "segs": segs, "corners": corners, "kinds": kinds}
    if count < 4:
        segs = [{"op": "L", "p": _xy(p)} for p in P[1:]] + [{"op": "L", "p": _xy(P[0])}]
        return {"start": _xy(P[0]), "segs": segs, "corners": corners, "kinds": ["line"] * len(segs)}
    pins = np.flatnonzero(flags)
    shift = int(pins[0]) if len(pins) else 0
    order = np.roll(np.arange(count), -shift)
    ring = np.vstack((P[order], P[order[:1]]))
    tol_r = np.concatenate((tol[order], tol[order[:1]]))
    if len(pins):
        local = sorted({0, len(ring) - 1, *[(int(p) - shift) % count for p in pins]})
        segs, kinds = _spans(fitter, ring, tol_r, local, None)
    else:
        reach = max(3, min(len(ring) // 8, int(round(fitter.tan_k)))) if fitter.curved else 3
        t0 = chain_tangents(ring[:-1], True, reach)[0]
        if fitter.curved:
            # 闭环只有一个 span，公共切向必须分别钉到首末端。
            segs, kinds = _spans(fitter, ring, tol_r, [0, len(ring) - 1], None, t0, t0)
        else:
            segs, kinds = _spans(fitter, ring, tol_r, [0, len(ring) - 1], t0)
    segs[-1]["p"] = _xy(ring[0])
    return {"start": _xy(ring[0]), "segs": segs, "corners": corners, "kinds": kinds}


def _spans(fitter: SpanFitter, P, tol, cuts, loop_tangent, t_first=None, t_last=None) -> tuple[list[dict], list[str]]:
    segs: list[dict] = []
    kinds: list[str] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            segs.append({"op": "L", "p": _xy(P[b])})
            kinds.append("line")
            continue
        t0 = t_first if a == 0 else loop_tangent
        t1 = t_last if b == cuts[-1] else loop_tangent
        pieces = fitter.fit(P[a : b + 1], tol[a : b + 1], t0, t1)
        for piece in pieces:
            cmds, ks = piece_commands(piece)
            segs.extend(cmds)
            kinds.extend(ks)
        segs[-1]["p"] = _xy(P[b])
    return segs, kinds


# ---------- 穿过交汇点的边界（T 形交汇） ----------


def _end_dir(item: _Prep, at_start: bool, reach: float) -> np.ndarray | None:
    """从交汇点沿弧走出 reach 的方向（离开交汇点）。"""
    P = item.P if at_start else item.P[::-1]
    cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))
    k = int(np.searchsorted(cum, reach))
    if k >= len(P):
        return None
    return _unit(P[k] - P[0])


def through_tangents(pm, prep, fitted, s_px: float, max_deg: float) -> dict[tuple[int, bool], np.ndarray]:
    """每个三向及以上的交汇点，最多认一对「笔直穿过」的弧（离开方向夹角在 180° ± max_deg 内），
    给这两条弧在该端定一个共同的切向（两侧方向的平分）。返回 {(弧, 是否起点端): 离开交汇点的切向}。"""
    reach = max(3.0 * s_px, 8.0)
    degree: dict[int, int] = {}
    for arc in pm["arcs"]:
        for key in ("start", "end"):
            if arc[key] >= 0:
                degree[arc[key]] = degree.get(arc[key], 0) + 1
    ends: dict[int, list[tuple[int, bool, np.ndarray]]] = {}
    for arc in pm["arcs"]:
        index = arc["id"]
        if arc["closed"] or fitted[index] is not None or arc["start"] == arc["end"]:
            continue
        if prep[index].length < reach:
            continue
        for at_start, j in ((True, arc["start"]), (False, arc["end"])):
            if degree.get(j, 0) < 3:
                continue
            d = _end_dir(prep[index], at_start, reach)
            if d is not None:
                ends.setdefault(j, []).append((index, at_start, d))
    lim = math.cos(math.radians(max_deg))
    out: dict[tuple[int, bool], np.ndarray] = {}
    for items in ends.values():
        best = None
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                cos = -float(items[a][2] @ items[b][2])
                if cos >= lim and (best is None or cos > best[0]):
                    best = (cos, items[a], items[b])
        if best is None:
            continue
        _c, (ia, sa, da), (ib, sb, db) = best
        common = _unit(db - da)
        if common is None:
            continue
        out[(ib, sb)] = common
        out[(ia, sa)] = -common
    return out


# ---------- 整形图元：圆、椭圆、四边形 ----------


def _cycle_points(pm, cycle, prep) -> np.ndarray:
    pts = []
    for arc_id, rev in cycle:
        raw = prep[arc_id].raw
        if pm["arcs"][arc_id]["closed"]:
            raw = np.vstack((raw, raw[:1]))
        pts.append(raw[::-1] if rev else raw)
    return np.vstack(pts)


def _shoelace(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


class _Circle:
    kind = "circle"

    def __init__(self, c, r):
        self.c, self.r = np.asarray(c, np.float64), float(r)
        self.size = self.r

    def dist(self, pts):
        return np.abs(np.hypot(pts[:, 0] - self.c[0], pts[:, 1] - self.c[1]) - self.r)

    def param(self, p):
        return math.atan2(p[1] - self.c[1], p[0] - self.c[0])

    def point(self, t):
        return self.c + self.r * np.array([math.cos(t), math.sin(t)])

    def path(self, t0, sweep, rot):
        arc = {"kind": "A", "c": self.c, "r": self.r, "rot": rot, "a0": t0, "sweep": sweep, "p1": self.point(t0 + rot * sweep)}
        return piece_commands(arc)

    def polygon(self, n=180):
        return np.array([self.point(t) for t in np.linspace(0, _TWO_PI, n, endpoint=False)])


class _Ellipse(_Circle):
    kind = "ellipse"

    def __init__(self, c, a, b, phi):
        self.c, self.a, self.b, self.phi = np.asarray(c, np.float64), float(a), float(b), float(phi)
        self.size = min(self.a, self.b)
        cp, sp = math.cos(phi), math.sin(phi)
        self.m = np.array([[cp * self.a, -sp * self.b], [sp * self.a, cp * self.b]])
        self.inv = np.linalg.inv(self.m)
        self._poly = self.polygon(360)

    def dist(self, pts):
        dx = pts[:, 0:1] - self._poly[None, :, 0]
        dy = pts[:, 1:2] - self._poly[None, :, 1]
        return np.sqrt((dx * dx + dy * dy).min(axis=1))

    def param(self, p):
        u = self.inv @ (np.asarray(p, np.float64) - self.c)
        return math.atan2(u[1], u[0])

    def point(self, t):
        return self.c + self.m @ np.array([math.cos(t), math.sin(t)])

    def path(self, t0, sweep, rot):
        # 单位圆上的圆弧三次曲线经仿射变换就是椭圆弧
        unit = {"kind": "A", "c": np.zeros(2), "r": 1.0, "rot": rot, "a0": t0, "sweep": sweep,
                "p1": np.array([math.cos(t0 + rot * sweep), math.sin(t0 + rot * sweep)])}
        cmds, _k = piece_commands(unit)
        out = []
        for cmd in cmds:
            out.append({op_key: (_xy(self.c + self.m @ np.asarray(v)) if op_key != "op" else v) for op_key, v in cmd.items()})
        return out, ["ellipse"] * len(out)


class _Quad:
    kind = "quad"

    def __init__(self, verts):
        v = np.asarray(verts, np.float64)
        if _shoelace(v) < 0:
            v = v[::-1]
        self.v = v
        sides = np.hypot(*(np.roll(v, -1, axis=0) - v).T)
        self.size = 0.5 * float(sides.min())

    def dist(self, pts):
        out = np.full(len(pts), np.inf)
        for k in range(4):
            out = np.minimum(out, _seg_dist(pts, self.v[k], self.v[(k + 1) % 4]))
        return out

    def param(self, p):
        p = np.asarray(p, np.float64)
        best, arg = np.inf, 0.0
        for k in range(4):
            a, b = self.v[k], self.v[(k + 1) % 4]
            ab = b - a
            t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
            d = float(np.hypot(*(a + t * ab - p)))
            if d < best:
                best, arg = d, k + t
        return arg

    def point(self, t):
        k = int(math.floor(t)) % 4
        f = t - math.floor(t)
        return self.v[k] + f * (self.v[(k + 1) % 4] - self.v[k])

    def path(self, t0, sweep, rot):
        cmds = []
        cur = t0
        end = t0 + rot * sweep
        while True:
            nxt = (math.floor(cur) + 1) if rot > 0 else (math.ceil(cur) - 1)
            if (rot > 0 and nxt >= end - 1e-9) or (rot < 0 and nxt <= end + 1e-9):
                break
            cmds.append({"op": "L", "p": _xy(self.point(nxt))})
            cur = nxt
        cmds.append({"op": "L", "p": _xy(self.point(end))})
        return cmds, ["line"] * len(cmds)

    def polygon(self, n=0):
        return self.v


def _fit_primitives(pts: np.ndarray, area: float):
    """候选：圆（代数拟合）、椭圆（直接最小二乘）、四边形（凸包化简 / 最小外接矩形）。"""
    out = []
    a = np.column_stack((pts, np.ones(len(pts))))
    rhs = -(pts * pts).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    c = -0.5 * sol[:2]
    r2 = float(c @ c - sol[2])
    if r2 > 0:
        out.append(_Circle(c, math.sqrt(r2)))
    p32 = pts.astype(np.float32)
    if len(pts) >= 6:
        (cx, cy), (w, h), ang = cv2.fitEllipseDirect(p32)
        if w > 1 and h > 1 and np.isfinite([cx, cy, w, h]).all():
            out.append(_Ellipse((cx, cy), 0.5 * w, 0.5 * h, math.radians(ang)))
    hull = cv2.convexHull(p32)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.04, 0.06, 0.09):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            out.append(_Quad(approx.reshape(4, 2)))
            break
    box = cv2.boxPoints(cv2.minAreaRect(p32))
    out.append(_Quad(box))
    return out


def whole_shapes(pm, prep, jxy, jfixed, fitted, labels, s_px, opts, info, pm_scale) -> None:
    """整个外轮廓能被圆 / 椭圆 / 四边形解释的区域：把轮廓上的弧都放到这个图元上，交汇点投影过去。"""
    from stage3.arcs import outline_cycles

    count = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=count)
    by_region: dict[int, list[int]] = {}
    for arc in pm["arcs"]:
        for side in (arc["left"], arc["right"]):
            if side >= 0:
                by_region.setdefault(side, []).append(arc["id"])
    min_px = float(opts["geo_whole_min"])
    cands = []
    for region, arc_ids in by_region.items():
        if any(pm["arcs"][a]["left"] < 0 or pm["arcs"][a]["right"] < 0 for a in arc_ids):
            continue
        if area[region] * float(np.prod(pm_scale)) < min_px * min_px:
            continue
        # 先粗筛：圆、椭圆、四边形都是凸的，区域面积要接近凸包面积
        allpts = np.vstack([prep[a].raw for a in arc_ids]).astype(np.float32)
        hull_area = cv2.contourArea(cv2.convexHull(allpts))
        if hull_area <= 0 or area[region] * float(np.prod(pm_scale)) < 0.85 * hull_area:
            continue
        inside = np.zeros(count, bool)
        inside[region] = True
        cycles = outline_cycles(pm, inside)
        outer = [c for c in cycles if _cycle_area(pm, c) < 0]
        if len(outer) != 1:
            continue
        cycle = outer[0]
        pts = _cycle_points(pm, cycle, prep)
        if len(pts) < 12:
            continue
        poly_area = abs(_shoelace(pts))
        if poly_area < min_px * min_px:
            continue
        best = None
        for prim in _fit_primitives(pts, poly_area):
            if prim.size < 0.5 * min_px:
                continue
            d = prim.dist(pts)
            lim_max = max(1.5, min(s_px, 0.2 * prim.size))
            lim_rms = 0.45 * lim_max + 0.15
            rms = float(np.sqrt((d * d).mean()))
            if d.max() > lim_max or rms > lim_rms:
                continue
            # 面积也要对得上
            prim_area = abs(_shoelace(prim.polygon()))
            if abs(prim_area - poly_area) > 0.08 * poly_area:
                continue
            # 圆优先：只要它的均方根不比别的大太多；否则取均方根最小的
            key = rms * (0.75 if prim.kind == "circle" else 1.0)
            if best is None or key < best[0]:
                best = (key, prim, rms)
        if best is not None:
            cands.append((best[2] / max(best[1].size, 1e-6), region, cycle, best[1], pts))
    cands.sort(key=lambda item: item[0])
    for _score, region, cycle, prim, pts in cands:
        _apply_whole(pm, prep, jxy, jfixed, fitted, cycle, prim, pts, info)


def _cycle_area(pm, cycle) -> float:
    from stage3.arcs import cycle_area

    return cycle_area(pm, cycle)


def _apply_whole(pm, prep, jxy, jfixed, fitted, cycle, prim, pts, info) -> None:
    from stage3.arcs import _reverse

    arcs = pm["arcs"]
    rot = 1.0 if _shoelace(pts) > 0 else -1.0
    # 交汇点：已固定的必须已经在图元上；其余投影过去
    moves = {}
    for arc_id, rev in cycle:
        arc = arcs[arc_id]
        if arc["closed"]:
            continue
        for j in (arc["start"], arc["end"]):
            p = jxy[j]
            if jfixed[j]:
                if float(prim.dist(p[None])[0]) > 0.75:
                    return
                moves[j] = p
            else:
                moves[j] = prim.point(prim.param(p))
    for j, p in moves.items():
        jxy[j] = p
        jfixed[j] = True
    period = 4.0 if prim.kind == "quad" else _TWO_PI
    for arc_id, rev in cycle:
        if fitted[arc_id] is not None:
            continue
        arc = arcs[arc_id]
        if arc["closed"]:
            t0 = prim.param(prep[arc_id].P[0])
            if prim.kind == "quad":
                t0 = float(round(t0)) % 4.0  # 闭合的四边形从角点起笔
            p0 = prim.point(t0)
            cmds, kinds = prim.path(t0, period, rot)
            cmds[-1]["p"] = _xy(p0)
            if rev:
                start, cmds = _reverse(_xy(p0), cmds)
                kinds = kinds[::-1]
            else:
                start = _xy(p0)
            fitted[arc_id] = {"start": start, "segs": cmds, "corners": 0, "kinds": kinds, "primitive": prim.kind}
            continue
        head, tail = (arc["end"], arc["start"]) if rev else (arc["start"], arc["end"])
        t0, t1 = prim.param(jxy[head]), prim.param(jxy[tail])
        sweep = (rot * (t1 - t0)) % period
        if head == tail or sweep < 1e-9:
            sweep = period
        cmds, kinds = prim.path(t0, sweep, rot)
        cmds[-1]["p"] = _xy(jxy[tail])
        if rev:
            start, cmds = _reverse(_xy(jxy[head]), cmds)
            kinds = kinds[::-1]
        else:
            start = _xy(jxy[head])
        fitted[arc_id] = {"start": start, "segs": cmds, "corners": 4 if prim.kind == "quad" else 0, "kinds": kinds, "primitive": prim.kind}
    info[prim.kind] += 1


# ---------- 全局对齐：主方向 ----------


def dominant_directions(prep, s_px, snap_deg, display_size) -> list[np.ndarray]:
    """长直段的方向直方图里，除水平、竖直外够重的峰（长度占比 ≥ 4%）作为吸附方向。"""
    diag = math.hypot(*display_size)
    span = max(0.02 * diag, 4.0 * s_px)
    hist = np.zeros(360)  # 0.5° 一格
    for item in prep:
        P = item.P
        if item.length < span:
            continue
        cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))))
        idx = np.searchsorted(cum, cum + span)
        ok = idx < len(P)
        if not ok.any():
            continue
        a = np.flatnonzero(ok)
        b = idx[ok]
        chord = P[b] - P[a]
        # 中点离弦线不超过 0.4 s 才算直
        mid = P[(a + b) // 2]
        rel = mid - P[a]
        ln = np.hypot(chord[:, 0], chord[:, 1])
        dev = np.abs(rel[:, 0] * chord[:, 1] - rel[:, 1] * chord[:, 0]) / np.maximum(ln, 1e-9)
        good = dev <= max(0.4 * s_px, 0.6)
        ang = np.degrees(np.arctan2(chord[good, 1], chord[good, 0])) % 180.0
        step = np.diff(cum)[a[good]]
        np.add.at(hist, np.floor(ang * 2).astype(int) % 360, step)
    total = hist.sum()
    if total <= 0:
        return []
    out = []
    width = max(1, int(round(snap_deg * 2)))
    for k in range(-width, width + 1):
        hist[k % 360] = 0.0
        hist[(180 + k) % 360] = 0.0
    window = sum(np.roll(hist, k) for k in range(-width, width + 1))
    for _ in range(4):
        c = int(np.argmax(window))
        if window[c] < 0.04 * total:
            break
        sel = [(c + k) % 360 for k in range(-width, width + 1)]
        w = hist[sel]
        ang = (c + (np.arange(-width, width + 1) * w).sum() / max(w.sum(), 1e-9)) / 2.0
        out.append(np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]))
        for k in range(-2 * width, 2 * width + 1):
            window[(c + k) % 360] = 0.0
    return out


# ---------- 安全检查：交叉、自交、面积 ----------


def _flat(fit: dict, step: float = 1.0, rounded: bool = False) -> np.ndarray:
    """弧展平：直线只取端点，三次曲线按长度均匀取参数点。结果按拟合字典缓存。
    rounded：坐标先取到 0.01（与导出的 SVG 相同）再展平，近乎相切的两条弧在取整后才碰上的也查得出来。"""
    key = "_flat_r" if rounded else "_flat"
    found = fit.get(key)
    if found is not None:
        return found

    def pt(value):
        arr = np.asarray(value, np.float64)
        return np.round(arr, 2) if rounded else arr

    out = [pt(fit["start"])[None]]
    cur = out[0][0]
    for seg in fit["segs"]:
        p1 = pt(seg["p"])
        if seg["op"] == "C":
            h1, h2 = pt(seg["h1"]), pt(seg["h2"])
            span = float(np.hypot(*(h1 - cur)) + np.hypot(*(h2 - h1)) + np.hypot(*(p1 - h2)))
            ts = np.linspace(0.0, 1.0, max(2, int(math.ceil(span / step)) + 1))[1:]
            out.append(_bez(ts, cur, h1, h2, p1))
        else:
            out.append(p1[None])
        cur = p1
    found = np.vstack(out)
    fit[key] = found
    return found


def crossing_arcs(pm, fitted, subset=None, rounded: bool = False) -> set[int]:
    """规整后的弧之间不许交叉（共享的交汇点除外），也不许自交。返回违规弧的编号。"""
    from shapely import LineString, STRtree

    flats = [_flat(fit, rounded=rounded) for fit in fitted]
    lines = []
    for pts in flats:
        if len(pts) < 2:
            pts = np.vstack((pts, pts + 1e-6)) if len(pts) else np.zeros((2, 2))
        lines.append(LineString(pts))
    bad: set[int] = set()
    for index, line in enumerate(lines):
        if (subset is None or index in subset) and not line.is_simple:
            bad.add(index)
    tree = STRtree(lines)
    probe = list(range(len(lines))) if subset is None else sorted(subset)
    left, right = tree.query([lines[i] for i in probe], predicate="intersects")
    arcs = pm["arcs"]
    for a, b in zip(left.tolist(), right.tolist()):
        a = probe[a]
        if a == b or (subset is None and a > b):
            continue
        ends = []
        for j in {arcs[a]["start"], arcs[a]["end"]} & {arcs[b]["start"], arcs[b]["end"]}:
            if j >= 0:
                ends.append(np.asarray(fitted[a]["start"]) if arcs[a]["start"] == j else np.asarray(fitted[a]["segs"][-1]["p"]))
        inter = lines[a].intersection(lines[b])
        pts = _coords(inter)
        if pts is None:
            bad.update((a, b))
            continue
        if not len(pts):
            continue
        ok = np.zeros(len(pts), bool)
        for e in ends:
            ok |= np.hypot(pts[:, 0] - e[0], pts[:, 1] - e[1]) < 0.05
        if not ok.all():
            bad.update((a, b))
    return bad


def _coords(geom) -> np.ndarray | None:
    """交点坐标；出现重叠的线段（不止是点）时返回 None。"""
    if geom.is_empty:
        return np.zeros((0, 2))
    kind = geom.geom_type
    if kind == "Point":
        return np.asarray(geom.coords, np.float64)
    if kind == "MultiPoint":
        return np.asarray([g.coords[0] for g in geom.geoms], np.float64)
    if kind == "GeometryCollection":
        out = []
        for g in geom.geoms:
            sub = _coords(g)
            if sub is None:
                return None
            out.append(sub)
        return np.vstack(out) if out else np.zeros((0, 2))
    return None


def area_violations(pm, labels, fitted, scale, max_loss: float, subset=None) -> set[int]:
    """每个区域用规整后的弧围出的面积，与像素面积相比变化不超过 max(max_loss × 面积, 0.5 × 周长)；
    违规区域的弧编号返回。"""
    from stage3.arcs import outline_cycles

    sx, sy = scale
    count = int(labels.max()) + 1
    pix = np.bincount(labels.ravel(), minlength=count) * (sx * sy)
    flats = [_flat(fit) for fit in fitted]
    signed = []
    for pts in flats:
        x, y = pts[:, 0], pts[:, 1]
        signed.append(0.5 * float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum()) if len(pts) > 1 else 0.0)
    arcs = pm["arcs"]
    by_region: dict[int, list[int]] = {}
    for arc in arcs:
        for side in (arc["left"], arc["right"]):
            if side >= 0:
                by_region.setdefault(side, []).append(arc["id"])
    bad: set[int] = set()
    for region, ids in by_region.items():
        if subset is not None and not subset.intersection(ids):
            continue
        inside = np.zeros(count, bool)
        inside[region] = True
        total = 0.0
        perimeter = 0.0
        for cycle in outline_cycles(pm, inside):
            for arc_id, rev in cycle:
                pts = flats[arc_id]
                # 一圈弧首尾相接，各弧折线的鞋带和加起来就是整圈的面积
                total += -signed[arc_id] if rev else signed[arc_id]
                perimeter += float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
        area = -total
        want = float(pix[region])
        if area <= 0 or abs(area - want) > max(max_loss * want, 0.5 * perimeter):
            bad.update(ids)
    return bad
