"""轮廓重画（S-11，绘制层，研究分支）：知道每样东西是什么之后，外形整条重画成几段长弧和直线，像剪纸。

原来的拟合（contour.py）只看一小段边：偏离不许超过几个像素，照片上的小起伏就全留着；容差放大三倍，画面也几乎不变。人画插画
不是把边磨平，是整条看过之后重新下笔。这里倒过来，先问「这条边最少几笔画得完」：

1. 取舍按面积算，不按最大偏离算（_cover）。每多画一笔有固定的代价，偏离按「偏了多远 × 多长」算账：一个小鼓包不值得多画两笔，
   抹掉；一条长边整个歪了几个像素，账就很大，不许。照片上边缘清楚的地方，偏离的账再加重。
2. 有大半圈在同一个椭圆上的，那一段就是椭圆（杯口、盘子、眼珠，见 ovals.py）。
3. 从最前面的画起（redraw）：前面的定了，后面的才接着画，被挡住的一头伸到前面那样东西底下。让出来的像素归后面离得最近的，
   占进来的归它自己；所以怎么画都不会露缝、不会重叠。
4. 里面的块也这样画（inner）。眼白分成亮暗两块、鼻头分成两档，外面那一圈是同一条线：先当一个整体画，再画里面的分界。

只改标签图：哪个像素归谁。出来的边已经是顺的，之后照常整理、定轮廓。全部是传统的图像处理。坐标都是工作像素。"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter1d
from scipy.spatial import cKDTree

from stage3 import ovals
from stage3.regularize import _bez, _fit_cubic

_SHARE, _MOST, _LEAST = 0.07, 14.0, 1.3  # 力度为 1 时多大的起伏可以抹掉：形状边长的这么多倍，长边 1024 时至多这么多像素；不到 _LEAST 像素的不重画
_VAGUE, _CLEAR = 0.4, 4.0  # 偏离的分量：照片上没有边的地方、边很清楚的地方
_LINE, _CURVE, _SNAKE = 1.0, 1.5, 2.6  # 一条直线、一段往一边弯的弧、一段 S 形各算几笔
_SMOOTH = 18.0  # 前后两段的走向差不到这么多度：顺着接，不算角
_ANGLE, _FALSE = 0.9, 2.4  # 留一个角算几笔；那里本来不是角的，再乘上这么多
_APART = 2.0  # 前后两段错开得和起伏一样大，算几笔
_NEAR, _FAR, _SOLID = 0.7, 1.6, 0.62  # 看近处、看远处各看几倍的起伏；近处转过的占远处转过的这么多，才是真的角（圆弧是一路匀着转）
_CALM = 0.45  # 断点落在抹平过的边上：抹平的尺度是起伏的这么多倍
_VERTS = 90  # 一条边最多几个候选断点
_ROOM = 1.3  # 认椭圆时的容差：起伏的这么多倍
_STRAY = 2.6  # 重画的线离原来的边最多这么多倍的起伏；再远就是画飞了，收紧重来
_TRIES = (1.0, 0.6, 0.36)
_THIN, _LONG = 2.4, 6.0  # 细长的部分（三脚架的腿、栏杆）：比起伏的这么多倍还窄、长过起伏的 _LONG 倍
_LEG, _STIFF = 0.25, 64.0  # 细长的部分只许抹掉自己粗细的 _LEG 倍的起伏：那里偏离的分量照这个加重，至多 _STIFF 倍
_BROKEN = 1.0  # 重画之后多断出来的一截，有起伏的平方的这么多倍大，就是画断了，收紧重来
_TWO, _TWO_NEAR, _TWO_SHARE, _TWO_THIN = 0.87, 0.08, 0.86, 0.02  # 线稿：有这么多像素贴着两种颜色（OKLab 差不到 _TWO_NEAR），两种颜色说得清画面上这么多的变化；
# 少的那种颜色平均不宽于画面长边的 _TWO_THIN 倍
_MEET, _HALF, _SLIVER = 9.0, 0.13, 0.08  # 三块碰头的地方看多远（长边 1024 时的像素）；占的份额离一半不到 _HALF 是直直地穿过去；有一块不到 _SLIVER 的不作数
_CRUMB = 0.03  # 断开的零碎：不到这一片最大一截的这么多
_T = np.linspace(0.0, 1.0, 25)


def rooms(area: np.ndarray, hw: tuple[int, int], amount: float) -> np.ndarray:
    """每个形状多大的起伏可以抹掉（像素）：跟着形状的大小走，0 = 不重画。amount：力度。"""
    found = amount * np.minimum(_SHARE * np.sqrt(area), _MOST * max(hw) / 1024.0)
    return np.where(found < _LEAST, 0.0, found)


def inked(lab: np.ndarray) -> bool:
    """原图本身就是一色墨画在纸上的线稿：形状是画好了的，线又细又要紧，不重画。lab：工作图（OKLab）。
    画面差不多只有两种颜色，少的那一种又是细的；只有两种颜色的大块（蓝天前面一个红球）不算。"""
    image = np.asarray(lab, np.float64)
    color = image.reshape(-1, 3)
    color = color[:: len(color) // 20000 + 1]
    low, high = np.quantile(color[:, 0], (0.05, 0.95))
    center = np.array([color[color[:, 0] <= low].mean(axis=0), color[color[:, 0] >= high].mean(axis=0)])
    for _ in range(12):
        away = np.linalg.norm(color[:, None] - center[None], axis=2)
        which = away.argmin(axis=1)
        if len(np.unique(which)) < 2:
            return False
        center = np.array([color[which == k].mean(axis=0) for k in (0, 1)])
    off = np.linalg.norm(color - center[which], axis=1)
    whole = float(((color - color.mean(axis=0)) ** 2).sum(axis=1).mean())
    if (off < _TWO_NEAR).mean() < _TWO or 1.0 - float((off**2).mean()) / max(whole, 1e-9) < _TWO_SHARE:
        return False
    ink = np.linalg.norm(image - center[0], axis=2) < np.linalg.norm(image - center[1], axis=2)
    ink = ink if ink.mean() <= 0.5 else ~ink
    around = np.count_nonzero(ink[:, 1:] != ink[:, :-1]) + np.count_nonzero(ink[1:] != ink[:-1])
    return bool(2.0 * np.count_nonzero(ink) <= _TWO_THIN * max(ink.shape) * max(around, 1))


# ====================== 整幅图 ======================


def redraw(labels: np.ndarray, rank: np.ndarray, room: np.ndarray, clear: np.ndarray, group: np.ndarray | None = None, lumpy: np.ndarray | None = None) -> np.ndarray:
    """每个形状的外形重画一遍，返回新的标签图。rank：谁在前（大的在前）；room：见 rooms；clear：0..1，照片上这里的边清不清楚。
    group：给了就只许同一组的互相让，别组的当成在最前面；lumpy：哪些形状再圆也不画成正圆（衣服、身体，见 ovals.LIMB）。"""
    height, width = labels.shape
    out = np.full((height + 2, width + 2), -1, np.int64)
    out[1:-1, 1:-1] = labels
    sure = np.pad(clear, 1, mode="edge")
    level = np.append(rank, np.iinfo(np.int64).max)  # 画面外头（-1）谁也不许动
    kin = np.append(np.zeros(len(rank), np.int64) if group is None else group, -1)
    boxes = find_objects(labels.astype(np.int64) + 1, max_label=len(rank))
    for k in np.argsort(-np.asarray(rank), kind="stable").tolist():
        size, most = float(room[k]), 360.0 if lumpy is None or not lumpy[k] else ovals.LIMB
        if size <= 0 or boxes[k] is None:
            continue
        here = out == k
        ys, xs = np.flatnonzero(here.any(axis=1)), np.flatnonzero(here.any(axis=0))
        if not len(ys):
            continue
        pad = int(math.ceil(4 * size)) + 3
        box = np.s_[max(ys[0] - pad, 0) : ys[-1] + pad + 1, max(xs[0] - pad, 0) : xs[-1] + pad + 1]
        view = out[box]
        mask, behind = view == k, (level[view] < rank[k]) & (kin[view] == kin[k])
        for part in _TRIES:
            change = np.zeros(mask.shape, bool)
            for P, weight, closed in _own(mask, behind, sure[box], part * size):
                change ^= _flip(P, weight, closed, part * size, mask.shape, most)
            if not _broken(mask, (mask ^ (change & (mask | behind))), size):
                break
        else:
            continue
        lost, gain = change & mask, change & behind
        if lost.any():
            source = behind & ~gain
            if source.any():
                at = distance_transform_edt(~source, return_distances=False, return_indices=True)
                view[lost] = view[at[0][lost], at[1][lost]]
        view[gain] = k
    return out[1:-1, 1:-1].astype(labels.dtype)


def _broken(old: np.ndarray, new: np.ndarray, size: float) -> bool:
    """重画之后有没有断成更多截（零碎不算）。"""
    def pieces(mask: np.ndarray) -> int:
        _count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        return int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= _BROKEN * size * size))

    return pieces(new) > max(pieces(old), 1)


def _slender(mask: np.ndarray, size: float) -> np.ndarray | None:
    """细长的部分：窄到一画就断、就尖，却不是可以抹掉的毛刺。返回偏离的分量要乘多少（别处是 1），没有细长的部分时是 None。"""
    r = 0.5 * _THIN * size
    inside = np.pad(mask, 1).astype(np.uint8)
    deep = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    core = deep > r
    thin = (inside > 0) & (cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5) > r) if core.any() else inside > 0
    count, parts, stats, _centers = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    long = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= _LONG * size
    long[0] = False
    if not long.any():
        return None
    wide = np.zeros(count)
    np.maximum.at(wide, parts.ravel(), 2.0 * deep.ravel())
    heavy = np.where(long, np.clip((size / np.maximum(_LEG * wide, 0.5)) ** 3, 1.0, _STIFF), 1.0)
    return heavy[parts][1:-1, 1:-1]


def _own(mask: np.ndarray, behind: np.ndarray, sure: np.ndarray, size: float):
    """这个形状自己的边：和后面的东西相接的那几截（和前面的相接的是人家的边）。逐截给出 (折线, 每点的分量, 是不是闭合)。"""
    from skimage.measure import find_contours

    legs = _slender(mask, size)
    for loop in find_contours(np.pad(mask, 1).astype(np.float64), 0.5):
        q = loop[:-1, ::-1] - 1.0
        if len(q) < 8:
            continue
        # 每个点夹在两个相邻的像素中间：一个在里面，一个在外面
        low, high = np.maximum(np.floor(q).astype(np.int64), 0), np.minimum(np.ceil(q).astype(np.int64), [mask.shape[1] - 1, mask.shape[0] - 1])
        other = np.where(mask[low[:, 1], low[:, 0]][:, None], high, low)
        own = behind[other[:, 1], other[:, 0]]
        weight = _VAGUE + (_CLEAR - _VAGUE) * np.maximum(sure[low[:, 1], low[:, 0]], sure[high[:, 1], high[:, 0]])
        if legs is not None:
            weight = weight * np.maximum(legs[low[:, 1], low[:, 0]], legs[high[:, 1], high[:, 0]])
        if own.all():
            yield np.vstack([q, q[:1]]), np.append(weight, weight[0]), True
            continue
        if not own.any():
            continue
        shift = int(np.flatnonzero(~own)[0])
        q, own, weight = np.roll(q, -shift, axis=0), np.roll(own, -shift), np.roll(weight, -shift)
        edge = np.flatnonzero(np.diff(np.concatenate([[0], own.astype(np.int8), [0]])))
        for a, b in zip(edge[::2].tolist(), edge[1::2].tolist()):
            yield q[a:b], weight[a:b], False


def _flip(P: np.ndarray, weight: np.ndarray, closed: bool, size: float, hw: tuple[int, int], most: float = 360.0) -> np.ndarray:
    """一截边重画之后要换边的像素。"""
    nothing = np.zeros(hw, bool)
    if len(P) < 8 or float(np.hypot(*np.diff(P, axis=0).T).sum()) < 3.0 * size:
        return nothing
    tree = cKDTree(P)
    for part in _TRIES:
        Q = stroke(P, closed, part * size, weight, most)
        if Q is None:
            return nothing
        if float(tree.query(Q)[0].max()) <= _STRAY * part * size:
            break
    else:
        return nothing
    if closed:
        return _odd([P[:-1], Q], hw)
    # 两头伸到前面那样东西底下再合拢
    m = min(len(P), 8) - 1
    head, tail = P[0] - P[m], P[-1] - P[-1 - m]
    head, tail = P[0] + size * head / max(math.hypot(*head), 1e-9), P[-1] + size * tail / max(math.hypot(*tail), 1e-9)
    return _odd([np.vstack([head, Q, tail, P[::-1]])], hw)


def _odd(loops: list[np.ndarray], hw: tuple[int, int]) -> np.ndarray:
    """几圈折线围住的像素（奇偶规则）。按像素中心算，没有一像素的毛边；自己绕过自己也不要紧。"""
    height, width = hw
    flips = np.zeros((height, width + 1), np.int64)
    for a in loops:
        b = np.roll(a, -1, axis=0)
        low, high = np.ceil(np.minimum(a[:, 1], b[:, 1])), np.ceil(np.maximum(a[:, 1], b[:, 1]))
        n = (high - low).astype(np.int64)
        k = np.repeat(np.arange(len(a)), n)
        y = low[k] + (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n))
        ok = (y >= 0) & (y < height)
        k, y = k[ok], y[ok]
        x = a[k, 0] + (y - a[k, 1]) / (b[k, 1] - a[k, 1]) * (b[k, 0] - a[k, 0])
        at = y.astype(np.int64) * (width + 1) + np.clip(np.ceil(x), 0, width).astype(np.int64)
        flips += np.bincount(at, minlength=flips.size).reshape(flips.shape)
    return (np.cumsum(flips, axis=1)[:, :width] & 1).astype(bool)


def carried(moved: np.ndarray, owner: np.ndarray, *maps: np.ndarray) -> list[np.ndarray]:
    """外形挪过之后，换了主人的像素照新主人离得最近的地方来：不然挪进来的一条还是原来的颜色和分界，里面会多出一圈碎条。"""
    out = [item.copy() for item in maps]
    for k, box in enumerate(find_objects(owner.astype(np.int64) + 1)):
        if box is None:
            continue
        here = owner[box] == k
        kept, new = here & ~moved[box], here & moved[box]
        if new.any() and kept.any():
            at = distance_transform_edt(~kept, return_distances=False, return_indices=True)
            for item in out:
                item[box][new] = item[box][at[0][new], at[1][new]]
    return out


# ====================== 一样东西里面 ======================


def inner(labels: np.ndarray, whose: np.ndarray, amount: float, clear: np.ndarray, least: float) -> np.ndarray:
    """一样东西里面的块也整条重画：先画整体，再画整体里面的分界；小的画在大的上面。外形不动。whose：每一片属于哪样东西；
    least：重画之后断开的零碎，不到这么多像素的归旁边。"""
    unit = units(labels, whose)
    for name, group in ((unit, whose), (np.arange(len(whose)), unit)):
        now = name[labels]
        area = np.bincount(now.ravel(), minlength=int(name.max()) + 1).astype(np.float64)
        rank, kin = np.empty(len(area), np.int64), np.zeros(len(area), np.int64)
        rank[np.argsort(-area, kind="stable")] = np.arange(len(area))
        kin[name] = group
        new = redraw(now, rank, rooms(area, labels.shape, amount), clear, kin)
        labels = carried(new != now, new, labels)[0] if name is unit else new
    return _crumbs(labels, whose, least)


def units(labels: np.ndarray, whose: np.ndarray) -> np.ndarray:
    """哪几片先当一个整体画。看三块碰头的地方：一条边直直地穿过去（有一块占了半圈），另外两块就在它同一侧，是一个整体。
    只看同一样东西里面的（和别的东西碰头的地方，外形已经定了）。返回每一片属于第几个整体。"""
    height, width = labels.shape
    corner = np.stack([labels[:-1, :-1], labels[:-1, 1:], labels[1:, :-1], labels[1:, 1:]], axis=-1)
    many = 1 + (np.diff(np.sort(corner, axis=-1), axis=-1) != 0).sum(axis=-1)
    reach = max(_MEET * max(height, width) / 1024.0, 2.0)
    r = int(math.ceil(reach))
    yy, xx = np.mgrid[1 - r : r + 1, 1 - r : r + 1] - 0.5
    disc = np.hypot(xx, yy) <= reach
    votes: dict[tuple[int, int], int] = {}
    last: list[tuple[int, int]] = []
    for y, x in np.argwhere(many >= 3).tolist():
        names = np.unique(corner[y, x])
        if len(names) != 3 or len(set(whose[names].tolist())) != 1 or any(abs(y - v) + abs(x - u) < 4 for v, u in last[-6:]):
            continue
        last.append((y, x))
        top, left = max(y - r + 1, 0), max(x - r + 1, 0)
        view = labels[top : y + r + 1, left : x + r + 1]
        seen = view[disc[top - y + r - 1 :, left - x + r - 1 :][: view.shape[0], : view.shape[1]]]
        share = np.array([np.count_nonzero(seen == k) for k in names]) / len(seen)
        odd = int(np.abs(share - 0.5).argmin())
        if abs(share[odd] - 0.5) > _HALF or share.min() < _SLIVER:
            continue
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair = int(names[i]), int(names[j])
            votes[pair] = votes.get(pair, 0) + (1 if odd not in (i, j) else -1)
    root = np.arange(len(whose))
    for (a, b), n in votes.items():
        if n > 0:
            root[root == root[b]] = root[a]
    return np.unique(root, return_inverse=True)[1]


def _crumbs(labels: np.ndarray, whose: np.ndarray, least: float) -> np.ndarray:
    """重画之后断开的零碎：不是这一片最大的一截、又很小的，归同一样东西里挨着的。"""
    from skimage.measure import label as label_parts

    parts = label_parts(labels, connectivity=1, background=-1) - 1
    area = np.bincount(parts.ravel())
    name = np.empty(len(area), np.int64)
    name[parts.ravel()] = labels.ravel()
    biggest = np.zeros(int(labels.max()) + 1, np.int64)
    np.maximum.at(biggest, name, area)
    gone = ((area < biggest[name]) & (area < np.maximum(least, _CRUMB * biggest[name])))[parts]
    return carried(gone, whose[labels], labels)[0] if gone.any() else labels


# ====================== 一条边 ======================


def stroke(P: np.ndarray, closed: bool, size: float, weight: np.ndarray, most: float = 360.0) -> np.ndarray | None:
    """一条边重画之后的折线。P：原来的边，首尾同一点就是闭合的；size：多大的起伏可以抹掉；weight：每点偏离的分量；
    most：转过这么多度的椭圆不认。画不成返回 None。"""
    step = max(0.7, min(0.16 * size, 1.5))
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    s = np.linspace(0.0, cum[-1], max(2, int(round(cum[-1] / step)) + 1))
    P, w = np.stack([np.interp(s, cum, P[:, k]) for k in (0, 1)], axis=1), np.interp(s, cum, weight)
    if len(P) < 8:
        return None
    found = _oval(P, closed, size, step, most)
    return _strokes(P, closed, size, w, step) if found is None else _around(P, closed, size, w, step, *found)


def _calm(P: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    """抹平；开着的两头不缩。sigma 按取样点算。"""
    if sigma <= 0.3 or len(P) < 5:
        return P.copy()
    if closed:
        ring = gaussian_filter1d(P[:-1], sigma, axis=0, mode="wrap")
        return np.vstack([ring, ring[:1]])
    m = min(len(P) - 1, int(4 * sigma) + 1)
    return gaussian_filter1d(np.vstack([2 * P[0] - P[m:0:-1], P, 2 * P[-1] - P[-2 : -m - 2 : -1]]), sigma, axis=0)[m : m + len(P)]


def _turns(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """从走向 u 转到走向 v 的角度（度，有正负）。"""
    return np.degrees(np.arctan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], (u * v).sum(axis=-1)))


def _units(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.hypot(v[..., 0], v[..., 1]), 1e-9)[..., None]


def _oval(P: np.ndarray, closed: bool, size: float, step: float, most: float = 360.0):
    """有没有一大段在同一个椭圆上：(椭圆, [(起, 止)…])，整圈都是的话后一项是 None。先看转得够不够多，不够的不必找。"""
    if len(P) * step < 26.0:
        return None
    way = np.diff(_calm(P, 0.6 * size / step, closed)[:: max(1, int(size / step))], axis=0)
    if len(way) < 3 or np.ptp(np.concatenate([[0.0], np.cumsum(_turns(way[:-1], way[1:]))])) < 105.0:
        return None
    ring = P[:-1] if closed else P
    found = [item for item in ovals._ring([(0, False)], [ring], [np.full(len(ring), _ROOM * size)], closed) if item[0] <= most]
    if not found:
        return None
    _cover_deg, oval, pieces = max(found, key=lambda item: item[0])
    index = pieces[0][1]
    if closed and len(index) >= len(ring) - 2:
        return oval, None
    runs = [(int(part[0]), int(part[-1])) for part in np.split(index, np.flatnonzero(np.diff(index) > 1) + 1) if len(part) >= 6]
    if closed and len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == len(ring) - 1:
        runs = [(runs[-1][0], runs[0][1] + len(ring)), *runs[1:-1]]
    return (oval, runs) if runs else None


def _around(P, closed, size, w, step, oval, runs) -> np.ndarray:
    """在椭圆上的几段照椭圆画，剩下的照常画，首尾接上。"""
    if runs is None:
        return np.array([oval.at(v) for v in np.linspace(0.0, 2.0 * math.pi, max(16, int(8.0 * max(oval.ra, oval.rb))), endpoint=False)])
    count = len(P) - 1 if closed else len(P)

    def arc(a: int, b: int) -> np.ndarray:
        t = np.unwrap(oval.param(P[np.arange(a, b + 1) % count]))
        return np.array([oval.at(v) for v in np.linspace(t[0], t[-1], max(8, int(1.25 * abs(t[-1] - t[0]) * max(oval.ra, oval.rb))))])

    def rest(a: int, b: int, head, tail) -> np.ndarray:
        """从下标 a 到 b 的一截，两头接在 head、tail 上（空的不接）。"""
        index = np.arange(a, b + 1 if b >= a else b + 1 + count) % count
        Q = P[index].copy()
        if head is not None:
            Q[0] = head
        if tail is not None:
            Q[-1] = tail
        if len(Q) < 8 or len(Q) * step < 1.5 * size:
            return Q
        line = _strokes(Q, False, size, w[index], step)
        return np.vstack([Q[:1] if head is not None else line[:1], line[1:-1], Q[-1:] if tail is not None else line[-1:]])

    arcs = [arc(a, b) for a, b in runs]
    out = [] if closed or runs[0][0] == 0 else [rest(0, runs[0][0], None, arcs[0][0])]
    for k, (_a, b) in enumerate(runs):
        out.append(arcs[k])
        if k + 1 < len(runs):
            out.append(rest(b % count, runs[k + 1][0], arcs[k][-1], arcs[k + 1][0]))
        elif closed and (runs[0][0] - b) % count > 1:
            out.append(rest(b % count, runs[0][0], arcs[k][-1], arcs[0][0]))
        elif not closed and b < count - 1:
            out.append(rest(b, count - 1, arcs[k][-1], None))
    return np.vstack(out)


def _strokes(P: np.ndarray, closed: bool, size: float, w: np.ndarray, step: float) -> np.ndarray | None:
    """没有椭圆的：最省的几笔。"""
    if not closed:
        S = _calm(P, _CALM * size / step, False)
        return _draw(P, S, _cover(P, S, w, step, size), size, False, step)
    # 从最像角的地方起笔；画完换到中间的一个接口再起一次：起笔的地方本来不必有接口
    reach = max(2, int(round(1.3 * size / step)))
    ring = P[:-1]
    start = int(np.abs(_turns(ring - np.roll(ring, reach, axis=0), np.roll(ring, -reach, axis=0) - ring)).argmax())
    for again in (True, False):
        P, w = np.vstack([np.roll(P[:-1], -start, axis=0), P[start : start + 1]]), np.append(np.roll(w[:-1], -start), w[start])
        S = _calm(P, _CALM * size / step, True)
        S[[0, -1]] = 0.5 * (S[0] + P[0])
        parts = _cover(P, S, w, step, size)
        if len(parts) < 2:
            return None
        if again:
            start = max(parts[:-1], key=lambda item: min(item["b"], len(P) - item["b"]))["b"]
    return _draw(P, S, parts, size, True, step)


def _picked(S: np.ndarray, eps: float) -> np.ndarray:
    """候选断点（Douglas–Peucker），太多就放宽。"""
    first = [(0, len(S) - 1)]
    if np.hypot(*(S[0] - S[-1])) < 1e-6:
        m = int(np.hypot(*(S - S[0]).T).argmax())
        first = [(0, m), (m, len(S) - 1)]
    while True:
        keep = np.zeros(len(S), bool)
        keep[[i for pair in first for i in pair]] = True
        stack = list(first)
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            d = S[b] - S[a]
            length = math.hypot(*d)
            q = S[a + 1 : b] - S[a]
            far = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / length if length > 1e-9 else np.hypot(*q.T)
            k = a + 1 + int(far.argmax())
            if far[k - a - 1] > eps:
                keep[k] = True
                stack += [(a, k), (k, b)]
        found = np.flatnonzero(keep)
        if len(found) <= _VERTS:
            return found
        eps *= 1.35


def _segments(P: np.ndarray, S: np.ndarray, w: np.ndarray, step: float, v: np.ndarray, price: float):
    """任意两个断点之间，用一条直线、用一段三次曲线各要多少代价。返回 [直线, 曲线]，各是 (代价, 起头的走向, 收尾的走向, 从哪里起, 到哪里止)，
    下标 [起点, 终点]；以及直线过哪一点。一次全部算完。"""
    count = len(v)
    a, b = np.triu_indices(count, 1)
    length = (v[b] - v[a]) * step
    at = v[a][:, None] + _T[None] * (v[b] - v[a])[:, None]
    low = np.minimum(np.floor(at).astype(np.int64), len(P) - 2)
    part = (at - low)[..., None]
    X = P[low] * (1 - part) + P[low + 1] * part
    W = w[low] * (1 - part[..., 0]) + w[low + 1] * part[..., 0]
    E0, E1 = S[v[a]], S[v[b]]
    # 直线：照中间的大势，不必过两头的点
    total = W.sum(axis=1)
    middle = (X * W[..., None]).sum(axis=1) / total[:, None]
    D = X - middle[:, None]
    xx, yy, xy = ((W * D[..., i] * D[..., j]).sum(axis=1) / total for i, j in ((0, 0), (1, 1), (0, 1)))
    turn = 0.5 * np.arctan2(2 * xy, xx - yy)
    d = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    d *= np.where(((E1 - E0) * d).sum(axis=1) < 0, -1.0, 1.0)[:, None]
    off = np.maximum(0.5 * (xx + yy) - np.sqrt((0.5 * (xx - yy)) ** 2 + xy**2), 0.0) * total / len(_T)
    line = np.where(np.hypot(*(E1 - E0).T) < 0.5 * length, np.inf, off * length / price + _LINE)
    # 三次曲线：两头钉在断点上，中间两个控制点最小二乘，参数修两遍
    t = np.broadcast_to(_T, (len(a), len(_T))).copy()
    for left in (2, 1, 0):
        u = 1 - t
        b1, b2 = 3 * u * u * t, 3 * u * t * t
        rest = X - (u**3)[..., None] * E0[:, None] - (t**3)[..., None] * E1[:, None]
        m11, m12, m22 = (W * b1 * b1).sum(axis=1) + 1e-6, (W * b1 * b2).sum(axis=1), (W * b2 * b2).sum(axis=1) + 1e-6
        r1, r2 = ((W * item)[..., None] * rest for item in (b1, b2))
        r1, r2, det = r1.sum(axis=1), r2.sum(axis=1), (m11 * m22 - m12 * m12)[:, None]
        h1, h2 = (m22[:, None] * r1 - m12[:, None] * r2) / det, (m11[:, None] * r2 - m12[:, None] * r1) / det
        gap = rest - b1[..., None] * h1[:, None] - b2[..., None] * h2[:, None]
        if left:
            way = 3 * ((u * u)[..., None] * (h1 - E0)[:, None] + (2 * u * t)[..., None] * (h2 - h1)[:, None] + (t * t)[..., None] * (E1 - h2)[:, None])
            t = np.clip(t + (gap * way).sum(axis=-1) / np.maximum((way * way).sum(axis=-1), 1e-6), 0.0, 1.0)
            t[:, 0], t[:, -1] = 0.0, 1.0
    short = 0.04 * length
    s0 = np.where((np.hypot(*(h1 - E0).T) < short)[:, None], h2 - E0, h1 - E0)
    s2 = np.where((np.hypot(*(E1 - h2).T) < short)[:, None], E1 - h1, E1 - h2)
    first, second = _turns(s0, h2 - h1), _turns(h2 - h1, s2)
    snake = (first * second < 0) & (np.minimum(np.abs(first), np.abs(second)) > 6.0)
    bend = (W * (gap * gap).sum(axis=-1)).mean(axis=1) * length / price + np.where(snake, _SNAKE, _CURVE)
    reach = np.maximum(np.hypot(*(h1 - E0).T), np.hypot(*(E1 - h2).T))
    bend = np.where((np.abs(first) + np.abs(second) > 210.0) | (reach > 1.1 * length), np.inf, bend)  # 打圈的、甩出去的不要

    def table(value: np.ndarray) -> np.ndarray:
        full = np.full((count, count) + value.shape[1:], np.inf)
        full[a, b] = value
        return full

    way = table(d)
    ends = [table(middle + d * ((E - middle) * d).sum(axis=1)[:, None]) for E in (E0, E1)]  # 直线不一定过断点：两头是断点在它上面的垂足
    return [(table(line), way, way, *ends), (table(bend), table(_units(s0)), table(_units(s2)), table(E0), table(E1))], table(middle)


def _cover(P: np.ndarray, S: np.ndarray, w: np.ndarray, step: float, size: float) -> list[dict]:
    """最省的画法（断点之间动态规划，接口处是顺着接还是留角也算进去）。每笔 {"a", "b" 起止下标, "line" 是不是直线, "at" 直线过的一点,
    "d0", "d1" 两头的走向}。"""
    v = _picked(S, 0.16 * size)
    count = len(v)
    kinds, middle = _segments(P, S, w, step, v, size**3)
    soft = _calm(P, 0.15 * size / step, bool(np.hypot(*(P[0] - P[-1])) < 1e-6))

    def bent(far: float) -> np.ndarray:
        reach = max(2, int(round(far * size / step)))
        before, after = np.maximum(v - reach, 0), np.minimum(v + reach, len(P) - 1)
        return np.abs(_turns(soft[v] - soft[before], soft[after] - soft[v]))

    near, far = bent(_NEAR), bent(_FAR)
    real = np.where(near >= _SOLID * far, far, 0.0)  # 每个断点处本来的角有多大
    best = np.full((2, count, count), np.inf)
    back = np.full((2, count, count, 2), -1, np.int64)
    best[:, 0] = [item[0][0] for item in kinds]
    for i in range(1, count - 1):
        have = best[:, :i, i].ravel()
        index = np.flatnonzero(np.isfinite(have))
        if not len(index):
            continue
        came, last = (np.concatenate([item[n][:i, i] for item in kinds])[index] for n in (2, 4))
        goes, first = (np.concatenate([item[n][i, i + 1 :] for item in kinds]) for n in (1, 3))
        turn = np.nan_to_num(np.abs(_turns(came[:, None], goes[None])), nan=180.0)
        apart = np.nan_to_num(np.hypot(*(first[None] - last[:, None]).transpose(2, 0, 1)), nan=0.0, posinf=0.0) / size
        smooth = turn <= _SMOOTH
        # 顺着接的，前后错开多少就要多弯多少；折角的，两边延长就碰上了，错开得多才算
        joint = np.where(smooth, 0.25 * (turn / _SMOOTH) ** 2 + _APART * apart**2,
                         _ANGLE * np.where(real[i] >= 0.5 * turn, 1.0, _FALSE) + np.where(turn > 150.0, 1.0, 0.0) + _APART * np.maximum(apart - 1.0, 0.0) ** 2)
        cost = have[index][:, None] + joint
        pick = cost.argmin(axis=0)
        total, source = cost[pick, np.arange(cost.shape[1])].reshape(2, -1), index[pick].reshape(2, -1)
        for k in (0, 1):
            best[k, i, i + 1 :] = total[k] + kinds[k][0][i, i + 1 :]
            back[k, i, i + 1 :, 0], back[k, i, i + 1 :, 1] = source[k] % i, source[k] // i
    k, i = np.unravel_index(int(best[:, :, count - 1].argmin()), (2, count))
    j, out = count - 1, []
    while True:
        out.append({"a": int(v[i]), "b": int(v[j]), "line": k == 0, "at": middle[i, j], "d0": kinds[k][1][i, j], "d1": kinds[k][2][i, j]})
        if i == 0:
            return out[::-1]
        (h, k), j = back[k, i, j], i
        i = h


def _draw(P: np.ndarray, S: np.ndarray, parts: list[dict], size: float, closed: bool, step: float) -> np.ndarray:
    """定好的几笔画成密的折线。角落在两条直线的交点上；顺着接的地方两边共用一条切线。"""
    soft = _calm(P, 0.6 / step, closed)

    def foot(item: dict, x: np.ndarray) -> np.ndarray:
        return item["at"] + item["d0"] * float((x - item["at"]) @ item["d0"])

    joints = []
    for p, q in [*zip(parts[:-1], parts[1:]), *([(parts[-1], parts[0])] if closed else [])]:
        x, y, tangent = soft[p["b"]], S[p["b"]], None
        if p["line"] and q["line"]:
            cross = float(p["d0"][0] * q["d0"][1] - p["d0"][1] * q["d0"][0])
            y = 0.5 * (foot(p, x) + foot(q, x))
            if abs(cross) > 0.05:
                r = q["at"] - p["at"]
                meet = p["at"] + p["d0"] * float((r[0] * q["d0"][1] - r[1] * q["d0"][0]) / cross)
                y = meet if math.hypot(*(meet - x)) <= 3.0 * size else y
        else:
            smooth = abs(float(_turns(p["d1"], q["d0"]))) <= _SMOOTH
            if p["line"] or q["line"]:
                line = p if p["line"] else q
                y, tangent = foot(line, x), line["d0"] if smooth else None
            elif smooth:
                tangent = _units(p["d1"] + q["d0"])
            else:
                y = x
        joints.append((np.asarray(y, np.float64), tangent))
    out = []
    for k, item in enumerate(parts):
        a, b = item["a"], item["b"]
        (x0, t0), (x1, t1) = ((foot(item, soft[i]) if item["line"] else S[i], None) for i in (a, b))
        if k > 0 or closed:
            x0, t0 = joints[k - 1]
        if k < len(parts) - 1 or closed:
            x1, t1 = joints[k]
        n = int(max(math.hypot(*(x1 - x0)), (b - a) * step) * 1.4) + 3
        t = np.linspace(0.0, 1.0, n)[:-1]
        fit = None if item["line"] else _fit_cubic(soft[a : b + 1], x0, t0, x1, t1)
        out.append(x0 + t[:, None] * (x1 - x0) if fit is None else _bez(t, fit["p0"], fit["h1"], fit["h2"], fit["p1"]))
    return np.concatenate(out if closed else [*out, x1[None]])
