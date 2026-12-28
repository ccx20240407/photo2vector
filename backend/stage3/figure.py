"""主角的剪影（S-18，绘制层，纯算法，不用任何模型）：画画的人先把主角整个圈出来，再决定哪里细画、哪里几笔带过。

照片里哪一片是主角，颜色自己不会说，但有几样老办法加起来多半说得准（outline）：
1. 先并成中等的块：贴着线走的小格子，照 zones.py 的规则并（是不是一样东西、中间有没有真边界）。
2. 每块像不像主角（_nodes），十样量一起看：贴不贴画边、走到画边要跨过几道分界（主角四周有一圈，天空一路通到边上）、细节多不多
  （镜头对着主角对焦）、显不显眼、离画面中心多远。权重离线拟合，都是常数。
3. 切成里外两边（_cut，图割）：像主角的留、像背景的去，切口尽量落在「两边是两样东西」的地方。这样一两块判错了，会跟着邻居改过来。
4. 身子（_body）：人像的身子常常压着画面下边，会被第 2 步当成背景。只碰下边、不碰另外三边，又接在主角下方的，算主角。

不是每张照片都有主角（草地、菜摊、整条街）。切口上「两边是两样东西」的把握平均不到 _TRUST，或者最大的一片太小，就说没有，照老办法画。
拿 44 张照片看：22 张圈得对，15 张圈个大概（多圈了旁边的东西，或者少了一截），7 张说没有。

along 把现成的分块沿剪影切开；limbs 把落在外面的手脚接回来，sides 照颜色分区做同一件事、还把多圈的退回去；ground 把背景收成几大块。
画法见 cutout.py。"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow

from stage3 import zonecut, zones

NAMES = ("贴边", "占几条边", "离边路程", "虚实", "虚实名次", "细节多少", "细节名次", "显著", "离中心", "大小")
WEIGHTS = (-4.421, 0.233, 0.649, 0.116, 0.0715, 1.125, -0.131, 2.975, -1.834, 0.059)
BIAS = 3.949

_TRUST, _LEAST = 0.48, 0.045  # 切口的把握平均不到前者、最大的一片不到画面的后者：当作没有主角
_EDGE, _FAR = 0.01, 5.0  # 占到四边总长这么多的块算「在边上」；离边的路程最多记这么远
_PULL, _CLAMP = 8.0, 3.0  # 切口的分量（越大越少切、越贴着分界切）；一块的倾向最多算这么重
_ALONE, _FOOT, _JOINED = 0.004, 0.005, 0.15  # 身子：另外三边碰到的不超过第一个、下边碰到第二个以上；自己的边有第三个这么多接着主角
_SLIVER, _SPECK, _UNLIKE = 4.0, 0.0007, 0.45  # 沿剪影切下来的一片：最宽处的一半不到第一个（长边 768 时的像素）、面积不到第二个，或者和原来那块一样虚（细节差不到第三个），不切

_FAR_TINT = np.array([0.9, 1.9, 1.9])  # 比背景的颜色：色味的差比明暗更显眼
_LINE = (0.5, 3.0)  # 背景并块的代价乘上：中间一点边都没有的、整条都是真边界的再加多少
_LIMB, _HELD, _STARK, _RIM = (0.0002, 0.02), 0.03, 0.12, 0.06  # 手脚：占画面这么多到这么多；自己的边有这么多接着主角；和背景的颜色至少差这么多；顶着画边的不超过这么多
# sides 用（颜色差都以分区图的比例为 1）
_PART, _TOUCH = (0.00005, 0.03), 0.015  # 只看占画面这么多到这么多的小块；接着主角的边占自己的这么多
_FOREIGN, _HOME, _GROUND = 0.5, 0.45, 0.008  # 漏掉的手脚：和挨着的背景平均差前者以上，和每一片大的背景（占画面第三个数以上）都差第二个数以上
_NEARBY, _KIN, _BODY = 0.03, 0.35, 0.0004  # 没挨着主角的：离主角不到长边的这么多，又和主角身上哪一块（占画面第三个数以上）几乎同色，也算
_ALIKE = 1.0  # 大到 _GROUND 以上的块，连明暗一起，和主角身上最像的一块差不到这么多才认
_OPEN, _SAME, _TWIN = 0.30, 0.35, 0.60  # 多圈进来的：自己的边有这么多挨着背景，颜色和它差（或者交界上跳）不到第二个数，连明暗一起比，差得不到和主角差的第三个数倍
_FAR_ZONE, _FAR_LIGHT, _TURN = 0.06, 0.9, 5.0  # 背景收成大块时，分区图上差 1 抵多少色差；明暗的差照算多少；色相转过去的弦长乘这么多，也算色差


def outline(seen: dict) -> np.ndarray | None:
    """主角的剪影，[高, 宽] 的 True / False；没有像样的主角、场景里没有虚实层时返回 None。seen：zones.maps。"""
    if seen["sharp"] is None:
        return None
    cells = zones.grid(seen["edge"], seen["thin"])
    graph = zones.Graph(cells, seen)
    graph.merge(zones.join(graph))
    name = graph.names()
    labels = name[cells]
    links = [(int(name[i]), int(name[j]), float(item[0]), graph.apart(i, j))
             for i in range(graph.count) if graph.alive[i] for j, item in graph.near[i].items() if i < j]
    if not links:
        return None
    found, area = _nodes(labels, links, seen)
    lean = np.clip(found @ np.array(WEIGHTS) + BIAS, -_CLAMP, _CLAMP)
    mine = _body(labels, links, area, lean, _cut(lean, area, links))
    cut = [(n, p) for i, j, n, p in links if mine[i] != mine[j]]
    if not cut or sum(n * p for n, p in cut) < _TRUST * sum(n for n, _p in cut):
        return None
    mask = mine[labels]
    _count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return mask if stats[1:, cv2.CC_STAT_AREA].max(initial=0) >= _LEAST * mask.size else None


def _nodes(labels: np.ndarray, links: list, seen: dict) -> tuple[np.ndarray, np.ndarray]:
    """每块的十样量（顺序见 NAMES）和面积。links：(甲, 乙, 边长, 是两样东西的把握)。"""
    count, flat, (height, width) = int(labels.max()) + 1, labels.ravel(), labels.shape
    area = np.bincount(flat, minlength=count).astype(float)

    def mean(layer: np.ndarray) -> np.ndarray:
        return np.bincount(flat, layer.ravel(), count) / area

    def place(value: np.ndarray) -> np.ndarray:
        """按面积排的名次（0–1）。"""
        order = np.argsort(value, kind="stable")
        out = np.empty(count)
        out[order] = np.cumsum(area[order]) - area[order] / 2.0
        return out / area.sum()

    lines = (labels[0], labels[-1], labels[:, 0], labels[:, -1])
    touch = np.bincount(np.concatenate(lines), minlength=count) / sum(len(line) for line in lines)
    sides = sum((np.bincount(line, minlength=count) > 0.03 * len(line)).astype(int) for line in lines)
    # 走到画边：每跨一道分界，把握越大越难走（一路并得过去的不算路）
    i, j, _n, apart = (np.array(item) for item in zip(*links))
    toll = np.maximum(-np.log(np.maximum(1.0 - apart, 1e-3)), 1e-6)
    road = coo_matrix((np.r_[toll, toll], (np.r_[i, j], np.r_[j, i])), shape=(count, count)).tocsr()
    start = np.flatnonzero(touch > _EDGE)
    far = dijkstra(road, indices=start).min(axis=0) if len(start) else np.full(count, np.inf)
    crisp, energy = mean(seen["sharp"][..., 0] - seen["sharp"][..., 2]), mean(seen["sharp"].mean(axis=-1))
    yy, xx = np.mgrid[:height, :width]
    return np.column_stack([np.sqrt(touch), sides, np.minimum(far, _FAR), crisp, place(crisp), energy, place(energy), mean(seen["saliency"]),
                            mean(np.hypot(yy / height - 0.5, xx / width - 0.5)), np.log(area / area.sum())]), area


def _cut(lean: np.ndarray, area: np.ndarray, links: list) -> np.ndarray:
    """图割（最小割）：每块的倾向按面积算账，切开两块要花「边长 × 它们有多像一样东西」。返回每块是不是主角。"""
    count, much = len(area), lean * area
    source, sink, every = count, count + 1, np.arange(count)
    i, j, n, apart = (np.array(item) for item in zip(*links))
    price = _PULL * n * np.minimum(-np.log(np.maximum(apart, 1e-4)), 6.0)
    weight = np.round(np.r_[np.abs(much), price, price] * 10.0).clip(0, 2**30).astype(np.int32)
    net = csr_matrix((weight, (np.r_[np.where(much > 0, source, every), i, j], np.r_[np.where(much > 0, every, sink), j, i])), shape=(count + 2, count + 2))
    left = net - maximum_flow(net, source, sink).flow
    left.data = np.maximum(left.data, 0)
    left.eliminate_zeros()
    out = np.zeros(count + 2, bool)
    out[breadth_first_order(left, source, return_predecessors=False)] = True
    return out[:count]


def _body(labels: np.ndarray, links: list, area: np.ndarray, lean: np.ndarray, mine: np.ndarray) -> np.ndarray:
    """从割出来的主角往下长：衣领、胸口、袖子，一圈一圈认。返回每块是不是主角。"""
    count, (height, width) = len(area), labels.shape
    top, foot, left, right = (np.bincount(line, minlength=count) / len(line) for line in (labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    alone = (top + left + right < _ALONE) & (foot > _FOOT)
    yy, xx = np.mgrid[:height, :width]
    x, y = (np.bincount(labels.ravel(), grid.ravel(), count) / area / size for grid, size in ((xx, width), (yy, height)))
    around = np.zeros(count)
    for i, j, n, _p in links:
        around[i] += n
        around[j] += n
    for _again in range(6):
        if not mine.any() or mine.all():
            break
        shared = np.zeros(count)
        for i, j, n, _p in links:
            if mine[i] != mine[j]:
                shared[j if mine[i] else i] += n
        order = np.argsort(x[mine])
        share = np.cumsum(area[mine][order]) / area[mine].sum()
        low, high = (x[mine][order][min(int(np.searchsorted(share, at)), len(order) - 1)] for at in (0.08, 0.92))
        under = y > np.average(y[mine], weights=area[mine])
        more = alone & ~mine & under & (shared > _JOINED * around) & (x > low - 0.05) & (x < high + 0.05)
        if not more.any():
            break
        lean = np.where(more, _CLAMP, lean)  # 认下的一直算数
        grown = _cut(lean, area, links)
        if (grown == mine).all():
            break
        mine = grown
    return mine


def along(labels: np.ndarray, mask: np.ndarray, fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """现成的分块沿剪影切开。分块大半在哪边就算哪边，另一边的一片切下来单算一块；太窄、太小的，和原来那块一样虚的
    （虚实看得宽，剪影在边上会漫出去一点），不切。返回 (标签图, 每块是不是主角)。"""
    from skimage.measure import label as label_parts

    count, flat, unit = int(labels.max()) + 1, labels.ravel(), max(labels.shape) / 768.0
    area = np.bincount(flat, minlength=count)
    major = np.bincount(flat, mask.ravel().astype(float), count) > 0.5 * area
    odd = major[labels] != mask
    if not odd.any():
        return labels, major
    border = np.zeros(labels.shape, np.uint8)
    for at, to in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
        step = labels[at] != labels[to]
        border[at] |= step
        border[to] |= step
    weight = (cv2.distanceTransform(1 - border, cv2.DIST_L2, 3) > 6.0 * unit).ravel() + 1e-3  # 细节在里面量：边上本来就清楚
    parts = label_parts(np.where(odd, labels + 1, 0), connectivity=1)
    many = int(parts.max()) + 1
    whose = np.zeros(many, np.int64)
    whose[parts.ravel()] = flat
    size = np.bincount(parts.ravel(), minlength=many)
    deep = np.zeros(many)
    np.maximum.at(deep, parts.ravel(), cv2.distanceTransform(odd.astype(np.uint8), cv2.DIST_L2, 5).ravel())

    def level(name: np.ndarray, number: int, use: np.ndarray) -> np.ndarray:
        return np.bincount(name[use], (weight * fine.ravel())[use], number) / np.maximum(np.bincount(name[use], weight[use], number), 1e-9)

    off = np.abs(level(parts.ravel(), many, odd.ravel()) - level(flat, count, ~odd.ravel())[whose])
    keep = (deep >= _SLIVER * unit) & (size >= _SPECK * labels.size) & (off > _UNLIKE)
    keep[0] = False
    side = np.where(keep[parts], mask, major[labels])
    out = label_parts(zones.packed(labels.astype(np.int64) * 2 + side) + 1, connectivity=1) - 1  # 切完断成几截的，各算一块
    front = np.zeros(int(out.max()) + 1, bool)
    front[out.ravel()] = side.ravel()
    return out, front


def limbs(labels: np.ndarray, front: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """剪影没圈进来的手脚（三脚架的腿、小猫的后腿、椅子腿、伸出去的胳膊）：小块，接着主角，颜色和背景差得多，又不顶着画边。算主角。
    背景里挨着主角的亮斑、路灯偶尔也会算进来，不要紧：多留一小块，比少一条腿好。返回新的 front。"""
    front = np.asarray(front).copy()
    size, middle = zones.means(labels, lab * _FAR_TINT)
    a, b, length, _on = zones.pairs(labels, np.zeros(labels.shape))
    around = np.bincount(np.r_[a, b], np.r_[length, length], len(front))
    rim = np.bincount(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]), minlength=len(front))
    held, open_, off = np.zeros(len(front)), np.zeros(len(front)), np.zeros(len(front))
    for i, j, n in zip(a.tolist(), b.tolist(), length.tolist()):
        for k, other in ((i, j), (j, i)):
            if front[other]:
                held[k] += n
            else:
                open_[k] += n
                off[k] += n * float(np.linalg.norm(middle[k] - middle[other]))
    small = (size > _LIMB[0] * labels.size) & (size < _LIMB[1] * labels.size)
    found = ~front & small & (held > _HELD * around) & (open_ > 0) & (off > _STARK * open_) & (rim <= _RIM * around)
    return front | found


def sides(labels: np.ndarray, front: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """照颜色分区改正剪影（有分区图时代替 limbs）。zone：定好比例的五层（zonecut.of）。返回新的 front。
    漏掉的手脚：和哪一片大背景都不是一个颜色，交界上颜色又真的跳了一下，还接着主角的小块，算主角；没接上、但离得很近又和主角同色的
    （椅子的后腿）也算。只比颜色不比明暗：影子、墙上的亮斑只是明暗不同，不会跟进来；比起主角更像背景的（夜景里塔尖四周的亮边），也不会。
    多圈的：头顶上的一小截天、慢慢变到粉色的天边，颜色和挨着的背景一样，或者交界上不跳，又和主角不一样，退回背景。"""
    front = np.asarray(front).copy()
    count, total = len(front), labels.size
    size, middle = zones.means(labels, zone)
    color = middle[:, : zonecut.COLORS]
    a, b, length, leap = zones.pairs(labels, zonecut.jump(zone[..., : zonecut.COLORS]))
    i, j, n = np.r_[a, b], np.r_[b, a], np.r_[length, length].astype(float)
    around, leap = np.maximum(np.bincount(i, n, count), 1.0), n * np.r_[leap, leap]
    rim = np.bincount(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]), minlength=count)
    unlike, gap = n * np.linalg.norm(color[i] - color[j], axis=1), n * np.linalg.norm(middle[i] - middle[j], axis=1)
    small = (size > _PART[0] * total) & (size < _PART[1] * total)

    def beside(value: np.ndarray, mine: bool) -> np.ndarray:
        """每块和挨着的主角（mine）、背景之间，value 的合计。"""
        return np.bincount(i, value * (front[j] == mine), count)

    def nearest(value: np.ndarray, others: np.ndarray) -> np.ndarray:
        """每块和 others 里最像的一块（自己不算）差多少。"""
        apart = np.linalg.norm(value[:, None] - value[None, others], axis=2)
        apart[others, np.arange(len(others))] = 99.0
        return apart.min(axis=1, initial=99.0)

    for _again in range(3):
        held, open_ = beside(n, True), beside(n, False)
        out = front & small & (open_ > _OPEN * around) & (np.minimum(beside(unlike, False), beside(leap, False)) < _SAME * open_)
        out &= beside(gap, False) * held < _TWIN * beside(gap, True) * open_
        front &= ~out
        if not out.any():
            break
    for _again in range(3):
        held, open_ = beside(n, True), beside(n, False)
        away = np.full(count, np.inf)
        np.minimum.at(away, labels.ravel(), cv2.distanceTransform((~front[labels]).astype(np.uint8), cv2.DIST_L2, 5).ravel())
        body = np.flatnonzero(front & (size > _BODY * total))
        close = (away < _NEARBY * max(labels.shape)) & (nearest(color, body) < _KIN)
        found = ~front & small & (rim <= _RIM * around) & (open_ > 0) & (np.minimum(beside(unlike, False), beside(leap, False)) > _FOREIGN * open_)
        found &= beside(unlike, False) * held > _TWIN * beside(unlike, True) * open_ - 1e-9
        found &= (nearest(color, np.flatnonzero(~front & (size > _GROUND * total))) > _HOME) & ((held > _TOUCH * around) | close)
        found &= (size < _GROUND * total) | (nearest(middle, body) < _ALIKE)  # 大一点的块，明暗也要和主角身上哪一块差不多
        front |= found
        if not found.any():
            break
    return front


def far_view(lab: np.ndarray, zone: np.ndarray | None = None) -> np.ndarray:
    """收背景时比颜色用的几层。zone 给了就用它比颜色：粉的晚霞和蓝灰的天，照片上只差一点点，分区图上差得很远。"""
    if zone is None:
        return lab * _FAR_TINT
    return np.dstack([_FAR_LIGHT * lab[..., :1], _FAR_ZONE * zone[..., : zonecut.COLORS]]).astype(np.float32)


def _turned(a, b) -> float:
    """两种颜色的色相转了多少（OKLab 里的弦长，浓淡取淡的那个）：同一种蓝由浅到深是 0，蓝灰和粉差得多。"""
    p, q = math.hypot(*a), math.hypot(*b)
    return 0.0 if min(p, q) < 1e-6 else min(p, q) * math.hypot(a[0] / p - b[0] / q, a[1] / p - b[1] / q)


def ground(labels: np.ndarray, front: np.ndarray, view: np.ndarray, stop: float, edge: np.ndarray | None = None, least: int = 3,
           lab: np.ndarray | None = None) -> np.ndarray:
    """背景收成几大块（Ward 1963 的分层聚类）：每次并掉最不值得分开的一对，代价 = 两块面积的调和平均占画面的份 × 颜色差的平方，
    到 stop 或者只剩 least 块为止。人眼不去认背景里都有什么，只看见几片颜色。view：比颜色用的几层（far_view）；
    edge（0–1，照片上哪里有真边界）给了，中间有一条清楚的线的更难并（桌边、地平线），慢慢变的先并；lab 给了，色相转过去了的更难并：
    蓝灰的天和粉的云并在一起，平均出来是灰的，配色一提就成了棕的天。返回新的标签图；主角不动。"""
    count = int(labels.max()) + 1
    size, middle = zones.means(labels, view)
    hue = None if lab is None else zones.means(labels, lab[..., 1:])[1]
    area = size.astype(float)
    near: list[dict] = [{} for _ in range(count)]
    a, b, length, on = zones.pairs(labels, np.zeros(labels.shape) if edge is None else edge)
    for i, j, n, clear in zip(a.tolist(), b.tolist(), length.tolist(), on.tolist()):
        if not front[i] and not front[j]:
            near[i][j] = near[j][i] = (n, n * clear)
    root, version, left = list(range(count)), [0] * count, int(np.count_nonzero(~np.asarray(front)))

    def cost(i: int, j: int) -> float:
        n, clear = near[i][j]
        line = 1.0 if edge is None else _LINE[0] + _LINE[1] * clear / n
        apart = float(((middle[i] - middle[j]) ** 2).sum())
        if hue is not None:
            apart += (_TURN * _turned(hue[i], hue[j])) ** 2
        return line * area[i] * area[j] / (area[i] + area[j]) / labels.size * apart

    heap = [(cost(i, j), i, j, 0, 0) for i in range(count) for j in near[i] if i < j]
    heapq.heapify(heap)
    while heap and left > least:
        value, i, j, vi, vj = heapq.heappop(heap)
        if value > stop:
            break
        if root[i] != i or root[j] != j or version[i] != vi or version[j] != vj:
            continue
        if area[i] < area[j]:
            i, j = j, i
        middle[i] = (middle[i] * area[i] + middle[j] * area[j]) / (area[i] + area[j])
        if hue is not None:
            hue[i] = (hue[i] * area[i] + hue[j] * area[j]) / (area[i] + area[j])
        area[i] += area[j]
        root[j] = i
        left -= 1
        version[i] += 1
        version[j] += 1
        near[i].pop(j, None)
        for k, (n, clear) in near[j].items():
            near[k].pop(j, None)
            if k != i:
                had = near[i].get(k, (0, 0.0))
                near[i][k] = near[k][i] = (n + had[0], clear + had[1])
        near[j] = {}
        for k in near[i]:
            heapq.heappush(heap, (cost(i, k), i, k, version[i], version[k]))

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    return zones.packed(np.array([find(i) for i in range(count)])[labels])
