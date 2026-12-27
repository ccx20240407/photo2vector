"""圆的画圆（S-5）：先看整圈，再看局部。

杯口、镜片、车轮、圆点，局部看总有几小段恰好比较直，逐段拟合就切成了多边形；只有看整圈才知道它是椭圆。
这里对每个区域的每一圈边界（外轮廓和洞）做稳健拟合：

- 允许被挡掉一段：勺子挡住的杯沿、桌边切掉的盘子，剩下的几段仍算同一个椭圆，画出来严丝合缝；
- 允许由好几块颜色拼成：杯口里面是奶色、橙色、褐色，圈是同一个圈；
- 一圈里可以不止一个：太阳镜的框是两个椭圆搭在一起。

只认得很像的：覆盖够大的角度，偏离在轮廓的容差之内，方向也一致。找到之后只记「哪些点属于哪个椭圆」，怎么画、怎么和别的线相接
由 contour.py 决定。坐标均为显示像素。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_COVER, _COVER_RUN = 160.0, 110.0  # 几段合起来至少覆盖这么多度；其中最长的一段至少这么多
# 一圈里合得上的到 _NEARLY 度，剩下的偏离不超过短半轴的 _BUMP，就算整个椭圆；短半轴超过 _BUMP_SMALL 像素的，鼓包、缺口是真的，收紧
_NEARLY, _BUMP, _BUMP_SMALL = 285.0, 0.2, 40.0
_ROUND, _COVER_FLAT = 0.65, 110.0  # 短轴与长轴之比低于 _ROUND 起，要求覆盖的角度逐渐多到再加 _COVER_FLAT 度
_SLACK, _SLACK_SMALL = 0.42, 0.11  # 偏离不超过容差的这么多倍，也不超过短半轴的这么多倍（小方块不至于变成圆）
_RMS = 0.5  # 均方根偏离不超过上面界限的这么多倍
_LEAN = 24.0  # 边界的走向与椭圆的切线最多差这么多度
_FLAT = 0.14  # 短轴与长轴之比不小于它：再扁的就是一条线
_LEAST = 26.0  # 一圈至少这么长才找
_PROMISE = 0.34  # 起点的椭圆至少碰得到这么多点，才值得往下试
LIMB = 200.0  # 衣服、身体上的椭圆弧最多转过这么多度：肩膀、裙摆是弧，整圈都圆就成了一个球
_GAP, _GAP_OFF = 0.04, 1.2  # 中间断开不到周长的 _GAP、那一截偏离又不超过容差的 _GAP_OFF 倍，仍算连着（再深就是真的凹口）


class Oval:
    """中心 c，两条半轴方向 ex、ey（单位向量），半轴长 ra、rb。"""

    def __init__(self, c, ra: float, rb: float, turn: float):
        self.c = np.asarray(c, np.float64)
        self.ra, self.rb = float(ra), float(rb)
        self.ex = np.array([math.cos(turn), math.sin(turn)])
        self.ey = np.array([-math.sin(turn), math.cos(turn)])

    def local(self, pts: np.ndarray) -> np.ndarray:
        rel = np.atleast_2d(pts) - self.c
        return np.stack([rel @ self.ex / self.ra, rel @ self.ey / self.rb], axis=1)

    def param(self, pts: np.ndarray) -> np.ndarray:
        u = self.local(pts)
        return np.arctan2(u[:, 1], u[:, 0])

    def at(self, t: float) -> np.ndarray:
        return self.c + self.ra * math.cos(t) * self.ex + self.rb * math.sin(t) * self.ey

    def slope(self, t: float) -> np.ndarray:
        """参数增加方向的切向量（没有归一）。"""
        return -self.ra * math.sin(t) * self.ex + self.rb * math.cos(t) * self.ey

    def off(self, pts: np.ndarray) -> np.ndarray:
        """点到椭圆的距离（一阶近似，离得近时很准）。"""
        u = self.local(pts)
        grad = np.hypot(u[:, 0] / self.ra, u[:, 1] / self.rb)
        return np.abs((u * u).sum(axis=1) - 1.0) / np.maximum(2.0 * grad, 1e-9)

    def lean(self, pts: np.ndarray, along: np.ndarray) -> np.ndarray:
        """每点的走向（单位向量）与椭圆切线的夹角余弦（不分正反）。"""
        u = self.local(pts)
        t = (-u[:, 1] * self.ra)[:, None] * self.ex + (u[:, 0] * self.rb)[:, None] * self.ey
        return np.abs((t * along).sum(axis=1)) / np.maximum(np.hypot(*t.T), 1e-9)

    def length(self) -> float:
        h = ((self.ra - self.rb) / (self.ra + self.rb)) ** 2
        return math.pi * (self.ra + self.rb) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def fit(pts: np.ndarray) -> Oval | None:
    if len(pts) < 8:
        return None
    try:
        (cx, cy), (w, h), turn = cv2.fitEllipseDirect(pts.astype(np.float32).reshape(-1, 1, 2))
    except cv2.error:
        return None
    if not all(map(math.isfinite, (cx, cy, w, h, turn))) or min(w, h) < 3.0 or min(w, h) < _FLAT * max(w, h):
        return None
    return Oval((cx, cy), 0.5 * w, 0.5 * h, math.radians(turn))


def _limits(oval: Oval, tol: np.ndarray) -> np.ndarray:
    return np.maximum(np.minimum(_SLACK * tol, _SLACK_SMALL * min(oval.ra, oval.rb) + 0.4), 0.8)


def _runs(good: np.ndarray, step: np.ndarray, wrap: bool, gap: float, deep: np.ndarray) -> list[tuple[int, int]]:
    """连续的好点 [a, b]（wrap 时 b 可以绕过末尾）。中间断开不到 gap、又没有 deep（偏得远）的点，算连着。"""
    count = len(good)
    if good.all():
        return [(0, count - 1)]
    if not good.any():
        return []
    edge = np.flatnonzero(np.diff(good.astype(np.int8)))
    marks = np.concatenate(([0], edge + 1, [count]))
    runs = [[int(a), int(b) - 1] for a, b in zip(marks[:-1], marks[1:]) if good[a]]
    cum = np.concatenate(([0.0], np.cumsum(step)))
    out = [runs[0]]
    for a, b in runs[1:]:
        if cum[a] - cum[out[-1][1]] <= gap and not deep[out[-1][1] : a].any():
            out[-1][1] = b
        else:
            out.append([a, b])
    if (wrap and len(out) > 1 and cum[out[0][0]] + cum[-1] - cum[out[-1][1]] <= gap
            and not deep[: out[0][0]].any() and not deep[out[-1][1] :].any()):
        first = out.pop(0)
        out[-1][1] = first[1] + count
    return [(a, b) for a, b in out]


def _judge(oval: Oval, pts, along, tol, step, wrap: bool):
    """(覆盖角度, 段) 或 None。"""
    limit = _limits(oval, tol)
    off = oval.off(pts)
    good = (off <= limit) & (oval.lean(pts, along) >= math.cos(math.radians(_LEAN)))
    runs = _runs(good, step, wrap, _GAP * oval.length(), off > _GAP_OFF * tol)
    kept, covers, square, room = [], [], 0.0, 0.0
    for a, b in runs:
        index = np.arange(a, b + 1) % len(pts)
        t = np.unwrap(oval.param(pts[index]))
        sweep = abs(math.degrees(t[-1] - t[0]))
        if sweep < 16.0 or len(index) < 6:
            continue
        kept.append((a, b))
        covers.append(sweep)
        square += float((np.minimum(off[index], limit[index]) ** 2).sum())
        room += float((limit[index] ** 2).sum())
    small = min(oval.ra, oval.rb)
    bump = _BUMP * small * min(1.0, _BUMP_SMALL / small) ** 2
    if wrap and sum(covers) >= _NEARLY and float((off - np.maximum(_GAP_OFF * tol, bump)).max()) <= 0.0:
        return 360.0, [(0, len(pts) - 1)]  # 就差一小截、鼓包也不大：整个画成椭圆（高光、纽扣）
    # 扁的椭圆一小段弧加一条直边就能凑合，要看到大半圈才算数
    flat = min(max((_ROUND - min(oval.ra, oval.rb) / max(oval.ra, oval.rb)) / 0.3, 0.0), 1.0)
    if not kept or max(covers) < _COVER_RUN or sum(covers) < _COVER + _COVER_FLAT * flat or sum(covers) > 400.0:
        return None
    if math.sqrt(square / room) > _RMS:
        return None
    return sum(covers), kept


def _pick(index: np.ndarray, most: int = 72) -> np.ndarray:
    return index if len(index) <= most else index[np.linspace(0, len(index) - 1, most).round().astype(int)]


def _search(pts, along, tol, step, wrap: bool, free: np.ndarray):
    """一圈（或一段）边界里最像的那个椭圆：整圈试一次，再拿大小不同的窗口当起点，按内点重拟合两遍。
    绝大多数圈根本不是椭圆：起点的椭圆连三成多的点都碰不到，就不往下试。"""
    count = len(pts)
    whole = np.flatnonzero(free)
    if len(whole) < 12:
        return None
    around = float(step.sum())
    seeds = [whole]
    if around > 3.0 * _LEAST:
        for part, stride in ((0.62, 4), (0.4, 6)):
            size = int(part * count)
            for k in range(stride):
                a = k * count // stride
                if not wrap and a + size > count:
                    break
                seeds.append(np.arange(a, a + size) % count)
    reach = math.cos(math.radians(1.5 * _LEAN))

    def inside(oval: Oval) -> np.ndarray:
        near = free & (oval.off(pts) <= 1.6 * _limits(oval, tol))
        near[near] = oval.lean(pts[near], along[near]) >= reach
        return np.flatnonzero(near)

    best = None
    for index in seeds:
        index = index[free[index]]
        oval = fit(pts[_pick(index)]) if len(index) >= 12 else None
        for part in (_PROMISE, 1.2 * _PROMISE):
            if oval is None or max(oval.ra, oval.rb) > 0.75 * around:
                oval = None
                break
            found = inside(oval)
            oval = fit(pts[_pick(found)]) if len(found) >= max(12, part * len(whole)) else None
        judged = None if oval is None else _judge(oval, pts, along, tol, step, wrap)
        if judged is not None and (best is None or judged[0] > best[0] + 1.0):
            best = (judged[0], oval, judged[1])
            if judged[0] > 330.0:
                break
    return best


def find(pm: dict, pts: list[np.ndarray], tols: list[np.ndarray], frame: list[bool], lumpy=frozenset()) -> tuple[list[Oval], list[np.ndarray]]:
    """pts、tols：每条弧抹过台阶的点和容差（闭合弧首尾同一点）；lumpy：哪些区域（衣服、身体）不许整圈画圆。
    返回 (椭圆, 每条弧每个点属于第几个椭圆，-1 = 不属于)。"""
    from stage3.arcs import outline_cycles

    marks = [np.full(len(p), -1, np.int32) for p in pts]
    count = 1 + max((max(arc["left"], arc["right"]) for arc in pm["arcs"]), default=-1)
    seen: set[tuple] = set()
    found = []
    for region in sorted(range(count), key=lambda r: r not in lumpy):  # 同一圈从里外各看到一次，先从里面看
        inside = np.zeros(count, bool)
        inside[region] = True
        for cycle in outline_cycles(pm, inside):
            # 画布边上的那几段不算：从那里断开，剩下的一段一段看
            at = [k for k, (arc, _rev) in enumerate(cycle) if frame[arc]]
            parts = [cycle] if not at else [part for part in _split(cycle, at) if part]
            for part in parts:
                key = tuple(sorted(arc for arc, _rev in part))
                if key in seen:
                    continue
                seen.add(key)
                found += [item for item in _ring(part, pts, tols, not at) if region not in lumpy or item[0] <= LIMB]
    # 覆盖最多、最大的先占；大半已经被占了的不要（同一圈从里外两个区域各看到一次）
    found.sort(key=lambda item: -item[0] * math.sqrt(item[1].length()))
    ovals: list[Oval] = []
    for _score, oval, pieces in found:
        total = sum(len(index) for _arc, index in pieces)
        fresh = sum(int((marks[arc][index] < 0).sum()) for arc, index in pieces)
        if fresh < 0.75 * total:
            continue
        for arc, index in pieces:
            take = index[marks[arc][index] < 0]
            marks[arc][take] = len(ovals)
        ovals.append(oval)
    return ovals, marks


def _split(cycle: list, at: list[int]) -> list[list]:
    """在画布边的弧处断开成几段，首尾相接。"""
    turned = cycle[at[0] + 1 :] + cycle[: at[0] + 1]
    out, part = [], []
    skip = {cycle[k][0] for k in at}
    for item in turned:
        if item[0] in skip:
            out.append(part)
            part = []
        else:
            part.append(item)
    return out + [part]


def _ring(part: list, pts, tols, wrap: bool) -> list:
    """一圈（wrap）或一段边界里的椭圆：[(覆盖角度, 椭圆, [(弧号, 点的下标)…])]。"""
    P, T, who, where = [], [], [], []
    for arc, rev in part:
        index = np.arange(len(pts[arc]))
        index = index[::-1] if rev else index
        P.append(pts[arc][index])
        T.append(tols[arc][index])
        who.append(np.full(len(index), arc))
        where.append(index)
    P, T, who, where = np.vstack(P), np.concatenate(T), np.concatenate(who), np.concatenate(where)
    step = np.hypot(*(np.roll(P, -1, axis=0) - P).T)
    if not wrap:
        step[-1] = 0.0
    if float(step.sum()) < _LEAST:
        return []
    # 走向看远一点：前后各约 4 像素
    reach = max(2, int(round(4.0 / max(float(np.median(step[step > 0])) if (step > 0).any() else 1.0, 0.3))))
    ahead, behind = np.roll(P, -reach, axis=0), np.roll(P, reach, axis=0)
    if not wrap:
        ahead[-reach:], behind[:reach] = P[-1], P[0]
    along = ahead - behind
    along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    free = np.ones(len(P), bool)
    out = []
    for _ in range(3):
        best = _search(P, along, T, step, wrap, free)
        if best is None:
            break
        cover, oval, runs = best
        used = np.zeros(len(P), bool)
        for a, b in runs:
            used[np.arange(a, b + 1) % len(P)] = True
        out.append((cover, oval, [(int(arc), np.unique(where[used & (who == arc)])) for arc in np.unique(who[used])]))
        free &= ~used
        if free.sum() < 0.35 * len(P):
            break
    return out
