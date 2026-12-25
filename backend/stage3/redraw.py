"""重绘概括（S-2）：以无线平涂的分区为底稿，再画一遍，画得更概括。底稿不动，只改绘制，随时能退回。

底稿忠于照片，同一件外套有十几块深浅不一的绿；插画师会画成一个底色加一块阴影。这里分三步决定哪些块合成一块：

1. 去夹层：物体边缘的过渡像素常自成一条很细的色带，颜色正好夹在两侧之间；并给颜色更近的一侧。
2. 概括：相邻两块并成一块的代价 = 并完之后颜色走样的总量 ÷ 消掉的边界长度。从最便宜的并起，直到超过「概括程度」
   （gen_level）定的门槛——小而不显眼的先消失，大的、反差强的留下（Mumford–Shah 的多尺度合并）。贵贱按综合线索调：
   有把握是同一样东西的便宜（边界上没有线稿、纹理相近、色相相同），两样东西的贵，颜色再接近也不便宜；主体上的贵。
3. 每样东西少档明暗：把有把握是同一样东西的块归在一起，按明度最多分 gen_tones 档，同一档用同一个颜色（占主导的那种，
   不是平均），挨着的并成一块。明暗的交界重新理顺：压着线稿的（眼眶、眉毛）、边缘清楚的（窗格投下的光斑）是画面里
   真正的形状，不动；其余的过渡位置本来就没有准确答案，按这样东西的大小大胆概括。外轮廓不动。

合并用提取时记下的线索（extraction["cues"]，见 cues.mark），没有记的分区用去纹理图现算。
之后照常配色（palette.design）、定轮廓（contour.outline）。
"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np

from stage3 import cues, objectmap
from stage3.regularize import interior_distance

# gen_level 概括程度（0 关闭，1 最概括）；gen_tones 每样东西最多几档明暗；gen_neat 理边（见 neaten，0 关闭、1 打开，只在不概括时起作用）
GEN_DEFAULTS = {"gen_level": 0.0, "gen_tones": 2, "gen_neat": 0}
GEN_RANGES = {"gen_level": (0.0, 1.0), "gen_tones": (1, 4), "gen_neat": (0, 1)}
GEN_INTS = {"gen_tones", "gen_neat"}

FOCUS = 0.35  # 重点区域是特意留细节的地方：窗口里的概括程度只用这么多倍
_REACH = 0.6  # gen_level = 1 时的代价门槛；门槛按 gen_level 的平方走，低处好微调
_HUE = 1.5  # 色差里 a、b 的权重（同 ts_ab_weight）：换了色相比只差明暗更不能并
_TRUST = 4.0  # 线索的分量：代价 × exp(_TRUST × (把握 − 0.5))，把握从 0 到 1 差约 55 倍
_THINGS, _THINGS_FROM, _THINGS_SURE = 0.14, 0.40, 0.75  # 两样东西颜色再接近也不能便宜：把握从 _THINGS_FROM 到 _THINGS_SURE，色差当作至少有 _THINGS
_SOFT = 0.08  # 交界上完全没有明显的边（天空的渐变、柔和的光影）时，代价只算这么多
_SUBJECT = 2.0  # 主体的分量：代价 × (1 + _SUBJECT × 主体度)
_SLIVER, _SLIVER_MORE = 5.0, 4.0  # 夹层的最大宽度（长边 1024 时的像素），概括程度满时再加这么多
_SLIVER_THIN = 4.0  # 不并块时（neaten）的 _SLIVER：窄一点，车灯的镀铬圈、杯沿的亮边要留住
_SAME, _SAME_HUE = 0.35, 0.05  # 归成同一样东西：把握低于前者，且 a、b 相差不到后者（相邻的两块、两组的平均）
_LEAST = 12  # 概括到只剩这么多块就停：整张都是一种纹理的图（草地、碎石）不至于并成一块空白
_DRAWN = 0.6  # 交界上线稿压住这么多，就是画出来的边（眼眶、眉毛、衣褶）：两侧不算同一样东西的明暗，交界也不挪
_CALM, _CALM_OWN, _CALM_MOST = 0.06, 0.18, 18.0  # 理顺明暗交界的尺度：_CALM × 这样东西的边长（√面积）、_CALM_OWN × 这一块的边长取小，不超过 _CALM_MOST（长边 1024 时的像素）
_CALM_ITERS = 5
_CRISP_THIN = 1.0  # 不并块时（neaten）的 _CRISP：只挪没有真实边缘的交界，反差低但清楚的边也不动
_CALM_ONCE = 2  # 不并块时的轮数
_CALM_FIRM = 1.3  # 不并块时用高阶核（见 tidy._mbo 的 firm）：只磨毛刺，不缩弯处；它磨得轻，尺度放大这么多倍
_CALM_THIN = 0.45  # 也不超过这一块最宽处半宽的这么多倍：细长的条一抹就断
_CRISP = 2.2  # 交界上的边缘证据（反差 ÷ 周边的杂乱程度，见 tidy.arc_evidence）到这么多，就是清楚的明暗边（窗格投下的光斑），也不挪；
# 格子外套、毛毡、柔光过渡只有 0.6–1，插画里的光影边在 6 以上
_TONE_GAP = 0.09  # 两档明暗至少差这么多（OKLab 明度）
_TONE_SHARE = 0.06  # 一档至少占这样东西面积的这个比例
_TONE_MOVE = 0.08  # 归档之后颜色最多挪这么远，再远就不归
_MAIN = 0.07  # 固有色：成员里相差不到这么多的算同一种颜色，取总面积最大的那一种的平均


def key(params: dict) -> tuple:
    return tuple(round(float(params[name]), 4) for name in GEN_DEFAULTS)


def stretch(params: dict) -> float:
    """概括程度对轮廓尺度的放大：越概括，轮廓也越简单。"""
    return 1.0 + 0.6 * float(params.get("gen_level", 0.0))


def _cue_table(partition: dict, base: dict, lab: np.ndarray) -> cues.Table:
    """当前分区（base 的某些区域可能已经并回父区域）上的线索累计量，编号同 partition。末列是贴边色差 × 边界长度。"""
    count = len(partition["area"])
    stored = (base.get("extraction") or {}).get("cues")
    if stored is None or partition["labels"].shape != base["labels"].shape:
        found = cues.table(partition["labels"], cues.fields(lab), None)
        step = cues.steps(found, partition["labels"], lab)
        return cues.Table(_padded(found.node, count), found.pairs, np.column_stack([found.edge, step * found.edge[:, 0]]))
    node, pairs, edge = (np.asarray(stored[name]) for name in ("node", "pairs", "edge"))
    where = np.zeros(len(node), np.int64)
    where[base["labels"].ravel()] = partition["labels"].ravel()
    out = np.zeros((count, node.shape[1]))
    np.add.at(out, where, np.where(node[:, :1] > 0, node, 0.0))
    a, b = where[pairs[:, 0]], where[pairs[:, 1]]
    inside = a == b
    np.add.at(out[:, 7], a[inside], -2.0 * edge[inside, 0])  # 并掉的边界不再是边界
    a, b, edge = a[~inside], b[~inside], edge[~inside]
    uniq, inverse = np.unique(np.minimum(a, b) * count + np.maximum(a, b), return_inverse=True)
    sums = np.zeros((len(uniq), 4))
    np.add.at(sums, inverse, edge)
    return cues.Table(out, np.stack([uniq // count, uniq % count], axis=1), sums)


def _padded(node: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((count, node.shape[1]))
    out[: len(node)] = node
    return out


class _Canvas:
    """区域邻接图：每块的面积、颜色和、主体度和、碰到画布边的长度；每对相邻块 [边界长度, 压线长度, 有明显边的长度, 贴边色差 × 长度]。"""

    def __init__(self, partition: dict, found: cues.Table):
        area = np.asarray(partition["area"], np.float64)
        count = len(area)
        self.area = area.tolist()
        self.color = (np.asarray(partition["fill"], np.float64) * area[:, None]).tolist()
        self.sal = (np.clip(np.asarray(partition["saliency"], np.float64), 0.0, 1.0) * area).tolist()
        labels = partition["labels"]
        rim = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        self.rim = np.bincount(rim, minlength=count).astype(np.float64).tolist()
        self.cues = cues.Tracker(found)
        self.owner = objectmap.of_regions(partition.get("extraction"), count)  # 物体图（可选）；没有时为 None，不起作用
        self.adj: list[dict[int, list[float]]] = [dict() for _ in range(count)]
        for (a, b), item in zip(found.pairs.tolist(), found.edge.tolist()):
            if a != b and area[a] > 0 and area[b] > 0:
                self.adj[a][b] = self.adj[b][a] = item
        self.root = list(range(count))
        self.parts: list[list[tuple[float, tuple]]] = [[(self.area[i], self.mean(i))] if area[i] > 0 else [] for i in range(count)]
        self.version = [0] * count
        self.alive = [i for i in range(count) if area[i] > 0]

    def mean(self, r: int) -> tuple[float, float, float]:
        n = max(self.area[r], 1e-9)
        c = self.color[r]
        return c[0] / n, c[1] / n, c[2] / n

    def apart(self, r: int, s: int) -> float:
        rec = self.adj[r][s]
        p = self.cues.odds(r, s, rec[0], rec[1], rec[2], rec[3] / max(rec[0], 1e-9))
        return p if self.owner is None else objectmap.certainty(self.owner[r], self.owner[s], p)

    def paint(self, r: int) -> np.ndarray:
        """这一块的固有色（_main_color）。"""
        return _main_color(np.array([c for _n, c in self.parts[r]]), np.array([n for n, _c in self.parts[r]]))

    def drawn(self, r: int, s: int) -> bool:
        """交界是不是画出来的边：大部分长度上有线稿。"""
        rec = self.adj[r].get(s)
        return rec is not None and rec[1] >= _DRAWN * rec[0]

    def gap(self, r: int, s: int) -> tuple[float, float]:
        """(明度差, a、b 差)。"""
        p, q = self.mean(r), self.mean(s)
        return p[0] - q[0], math.hypot(p[1] - q[1], p[2] - q[2])

    def perimeter(self, r: int) -> float:
        return sum(rec[0] for rec in self.adj[r].values()) + self.rim[r]

    def unite(self, keep: int, gone: int) -> int:
        """gone 并进 keep（大的一块留下编号）。返回留下的编号。"""
        if self.area[gone] > self.area[keep]:
            keep, gone = gone, keep
        rec = self.adj[keep].pop(gone, None)
        self.cues.unite(keep, gone, rec[0] if rec is not None else 0.0)
        self.area[keep] += self.area[gone]
        self.area[gone] = 0.0
        self.color[keep] = [x + y for x, y in zip(self.color[keep], self.color[gone])]
        self.sal[keep] += self.sal[gone]
        self.parts[keep] += self.parts[gone]
        self.parts[gone] = []
        self.rim[keep] += self.rim[gone]
        self.root[gone] = keep
        for other, item in self.adj[gone].items():
            if other == keep:
                continue
            self.adj[other].pop(gone, None)
            prev = self.adj[keep].get(other)
            merged = item if prev is None else [x + y for x, y in zip(prev, item)]
            self.adj[keep][other] = self.adj[other][keep] = merged
        self.adj[gone] = {}
        self.version[keep] += 1
        self.version[gone] += 1
        return keep

    def find(self, r: int) -> int:
        while self.root[r] != r:
            r = self.root[r]
        return r

    def living(self) -> list[int]:
        return [r for r in self.alive if self.root[r] == r]


def _main_color(color: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """几块颜色里占主导的那一种：相差不到 _MAIN 的算同一种，取总面积最大的那种的平均。
    全部平均会发灰（绿车顶上有火焰贴花、白圈，平均出来是灰蓝）。"""
    near = np.linalg.norm(color[:, None] - color[None], axis=2) <= _MAIN
    best = near[int((near * weight[None]).sum(axis=1).argmax())]
    return np.average(color[best], axis=0, weights=weight[best])


def _drop_slivers(canvas: _Canvas, width: float) -> None:
    """边缘夹层：平均宽度不到 width 像素、颜色落在两侧最长的两个邻居之间的色带，并给颜色更近的一侧。"""
    for r in sorted(canvas.living(), key=lambda k: canvas.area[k]):
        if canvas.root[r] != r or len(canvas.adj[r]) < 2:
            continue
        around = canvas.perimeter(r)
        if 2.0 * canvas.area[r] > width * around:
            continue
        sides = sorted(canvas.adj[r].items(), key=lambda item: -item[1][0])[:2]
        if sides[0][1][0] + sides[1][1][0] < 0.6 * around:
            continue
        p, q, c = np.array(canvas.mean(sides[0][0])), np.array(canvas.mean(sides[1][0])), np.array(canvas.mean(r))
        d = q - p
        size = float(d @ d)
        if size < 0.06**2:
            continue
        t = float((c - p) @ d) / size
        off = float(np.linalg.norm(c - p - t * d))
        if 0.04 < t < 0.96 and off <= max(0.03, 0.3 * math.sqrt(size)):
            canvas.unite(sides[0][0] if t < 0.5 else sides[1][0], r)


def _price(canvas: _Canvas, r: int, s: int) -> float:
    """并掉 r、s 之间边界的代价（见模块说明）。"""
    dl, dc = canvas.gap(r, s)
    a, b = canvas.area[r], canvas.area[s]
    sal = max(canvas.sal[r] / a, canvas.sal[s] / b)
    p = canvas.apart(r, s)
    t = min(max((p - _THINGS_FROM) / (_THINGS_SURE - _THINGS_FROM), 0.0), 1.0)
    # 浅色的手举在浅色的天空前：并掉几乎不改变颜色，却少了一只手
    change = max(dl * dl + _HUE * _HUE * dc * dc, _THINGS * _THINGS * t * t * (3.0 - 2.0 * t))
    rec = canvas.adj[r][s]
    edge = _SOFT + (1.0 - _SOFT) * rec[2] / max(rec[0], 1e-9)
    return a * b / (a + b) * change / rec[0] * edge * math.exp(_TRUST * (p - 0.5)) * (1.0 + _SUBJECT * sal)


def _simplify(canvas: _Canvas, limit: float) -> None:
    heap = [(_price(canvas, r, s), r, s, canvas.version[r], canvas.version[s])
            for r in canvas.living() for s in canvas.adj[r] if r < s]
    heapq.heapify(heap)
    left = len(canvas.living())
    while heap and left > _LEAST:
        price, r, s, vr, vs = heapq.heappop(heap)
        if price > limit:
            break
        if vr != canvas.version[r] or vs != canvas.version[s] or canvas.root[r] != r or canvas.root[s] != s:
            continue
        keep = canvas.unite(r, s)
        left -= 1
        for other in canvas.adj[keep]:
            heapq.heappush(heap, (_price(canvas, keep, other), keep, other, canvas.version[keep], canvas.version[other]))


def _things(canvas: _Canvas) -> list[list[int]]:
    """把有把握是同一样东西的块归在一起（不合并）：把握从低到高连，交界不是画出来的边，相邻的两块、两组各自的平均色味（a、b）都要相近。
    按整组的平均看，组里先进来的一小块偏色的碎片不会把后来的大块挡在外面。"""
    group = {r: r for r in canvas.living()}
    members = {r: [r] for r in group}
    tint = {r: np.array([canvas.area[r], canvas.color[r][1], canvas.color[r][2]]) for r in group}
    pairs = sorted((canvas.apart(r, s), r, s) for r in group for s in canvas.adj[r] if r < s)
    for p, r, s in pairs:
        if p > _SAME:
            break
        a, b = group[r], group[s]
        if a == b or canvas.drawn(r, s) or canvas.gap(r, s)[1] > _SAME_HUE:
            continue
        if math.hypot(*(tint[a][1:] / tint[a][0] - tint[b][1:] / tint[b][0])) > _SAME_HUE:
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            group[x] = a
        members[a] += members.pop(b)
        tint[a] = tint[a] + tint.pop(b)
    return list(members.values())


def _tones(light: np.ndarray, weight: np.ndarray, most: int) -> np.ndarray:
    """一样东西里的各块按明度分档：一维加权聚类，档数不超过 most，相邻两档至少差 _TONE_GAP、每档不太小。返回每块的档号。"""
    order = np.argsort(light)
    l, w = light[order], weight[order]
    best = np.zeros(len(l), np.int64)
    for count in range(2, min(most, len(l)) + 1):
        # 动态规划：前 j 块分 k 档的最小组内平方和
        cw, cl, cq = (np.concatenate(([0.0], np.cumsum(v))) for v in (w, w * l, w * l * l))

        def spread(i, j):
            m = max(cw[j] - cw[i], 1e-12)
            return cq[j] - cq[i] - (cl[j] - cl[i]) ** 2 / m

        n = len(l)
        cost = np.full((count + 1, n + 1), np.inf)
        cut = np.zeros((count + 1, n + 1), np.int64)
        cost[0, 0] = 0.0
        for k in range(1, count + 1):
            for j in range(k, n + 1):
                values = [cost[k - 1, i] + spread(i, j) for i in range(k - 1, j)]
                at = int(np.argmin(values))
                cost[k, j], cut[k, j] = values[at], at + k - 1
        ends, j = [], n
        for k in range(count, 0, -1):
            ends.append((int(cut[k, j]), j))
            j = int(cut[k, j])
        ends = ends[::-1]
        means = [float(np.average(l[i:j], weights=w[i:j])) for i, j in ends]
        shares = [float(w[i:j].sum() / w.sum()) for i, j in ends]
        if min(np.diff(means)) < _TONE_GAP or min(shares) < _TONE_SHARE:
            break
        for k, (i, j) in enumerate(ends):
            best[i:j] = k
    out = np.zeros(len(l), np.int64)
    out[order] = best
    return out


def _crisp_edges(labels: np.ndarray, lab: np.ndarray, least: float) -> np.ndarray:
    """边界上边缘证据够强（least）的像素。"""
    from stage3.arcs import planar_map
    from stage3.tidy import arc_evidence, edge_fields, region_busyness, support_map

    lab = np.asarray(lab, np.float32)
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA)
    pm = planar_map(labels)
    blur, busy, mag = edge_fields(lab)
    found = arc_evidence(pm, blur, busy, region_busyness(labels, mag))
    return support_map(pm, [(item >= least).astype(np.float32) for item in found], labels.shape) >= 0.5


def _calm_tones(labels: np.ndarray, groups: list[list[int]], drawn: set[tuple[int, int]], lab: np.ndarray, thin: bool = False) -> np.ndarray:
    """同一样东西里几档明暗的交界：用曲率流（tidy._mbo，保面积）按这样东西的大小理顺；外轮廓、画出来的边（drawn）、
    清楚的明暗边不动，小块旁边用小块自己的尺度。掉下来的零碎小片并给周围。
    thin：细长的条再按它自己的宽度收小尺度（不并块的底稿里细条多，不收会被抹断）。"""
    from skimage.measure import label as label_parts

    from stage3.tidy import _mbo

    groups = [group for group in groups if len(group) > 1]
    if not groups:
        return labels

    out = labels.copy()
    most = _CALM_MOST * max(labels.shape) / 1024.0
    size = np.bincount(labels.ravel())
    wide = np.full(len(size), np.inf)  # 每块最宽处的半宽
    if thin:
        wide = np.zeros(len(size))
        np.maximum.at(wide, labels.ravel(), interior_distance(labels).ravel())
    pinned = _crisp_edges(labels, lab, _CRISP_THIN if thin else _CRISP)
    if drawn:
        keys = np.array([a * len(size) + b for a, b in drawn])
        for p, q, at in ((labels[:, :-1], labels[:, 1:], np.s_[:, :-1]), (labels[:-1], labels[1:], np.s_[:-1])):
            pinned[at] |= np.isin(np.minimum(p, q).astype(np.int64) * len(size) + np.maximum(p, q), keys)
    pinned = cv2.dilate(pinned.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pinned[[0, 1, -2, -1]] = True  # 画布边：曲率流会把斜着出画的边界掰成垂直（见 tidy_rim）
    pinned[:, [0, 1, -2, -1]] = True
    for group in groups:
        sigma = min(_CALM * math.sqrt(float(size[group].sum())), most) * (_CALM_FIRM if thin and _CALM_FIRM > 0 else 1.0)
        if sigma < 1.5:
            continue
        lut = np.zeros(len(size), np.int32)
        lut[group] = np.arange(1, len(group) + 1)
        local = lut[labels]
        ys, xs = np.flatnonzero(local.any(axis=1)), np.flatnonzero(local.any(axis=0))
        box = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        local = local[box]
        inside = local > 0
        still = np.zeros(len(group) + 1, bool)
        still[0] = True
        own = np.concatenate(([np.inf], np.minimum(_CALM_OWN * np.sqrt(size[group]), _CALM_THIN * wide[group]))).astype(np.float32)[local]
        new = local
        for step in (sigma, 0.5 * sigma):
            if step < 1.2:
                break
            win = 2 * int(math.ceil(2.0 * step)) + 1
            free = inside & ~pinned[box] & (cv2.erode(own, np.ones((win, win), np.uint8)) >= step)
            if not free.any():
                continue
            new = _mbo(new, free, step, _CALM_ONCE if thin and _CALM_FIRM > 0 else _CALM_ITERS, still, None, 0.5, 1.5, thin and _CALM_FIRM > 0)
        parts = label_parts(new, connectivity=1, background=0)
        extent = np.bincount(parts.ravel())
        belongs = np.zeros(len(extent), np.int64)
        belongs[parts.ravel()] = new.ravel()
        largest = np.zeros(len(group) + 1, np.int64)
        np.maximum.at(largest, belongs[1:], extent[1:])
        for part in range(1, len(extent)):
            if extent[part] >= math.pi * sigma * sigma or extent[part] == largest[belongs[part]]:
                continue
            here = parts == part
            ring = cv2.dilate(here.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            around = new[ring & ~here & inside]
            if len(around):
                new[here] = np.bincount(around).argmax()
        view = out[box]
        view[inside] = np.asarray(group)[new[inside] - 1]
    return out


def neaten(designed: dict, partition: dict, base: dict, lab: np.ndarray, params: dict) -> dict:
    """理边（S-5，gen_neat）：不并块、不换颜色，只挪边界。designed：配好色的分区；其余同 generalise。

    1. 去夹层：边缘过渡像素形成的一两个像素宽的碎条，并给颜色更近的一侧——它们会和旁边画得规整的线打架。
    2. 抹顺明暗交界：同一样东西里，没有真实边缘的那种（手指状的高光、锯齿状的影子）理成一道顺的边。
    概括（gen_level > 0）自己就做这两步，这里不重复。"""
    extraction = partition.get("extraction")
    if float(params.get("gen_neat", 0.0)) <= 0 or extraction is None or not any(int(item["b"]) >= 0 for item in extraction["boundaries"]):
        return designed
    from stage3.focus import palette_shares

    labels = np.asarray(partition["labels"])
    canvas = _Canvas(partition, _cue_table(partition, base, lab))
    _drop_slivers(canvas, max(_SLIVER_THIN * max(labels.shape) / 1024.0, 1.2))
    count = len(canvas.area)
    root = np.array([canvas.find(r) for r in range(count)], np.int64)
    drawn = {(r, s) for r in canvas.living() for s in canvas.adj[r] if r < s and canvas.drawn(r, s)}
    smooth = _calm_tones(root[labels], _things(canvas), drawn, lab, True)
    # 配色时同色的相邻块已经并过：原来的编号 → 配色后的编号
    after = np.zeros(count, np.int64)
    seen, first = np.unique(labels, return_index=True)
    after[seen] = np.asarray(designed["labels"]).ravel()[first]
    out = dict(designed)
    out["labels"] = after[smooth].astype(np.asarray(designed["labels"]).dtype)
    out["pieces"] = smooth  # 同样的边界，编号还是配色前的（画脸时认皮肤用，见 faces.calm）
    area = np.bincount(out["labels"].ravel(), minlength=len(designed["area"]))
    out["area"] = area.astype(np.asarray(designed["area"]).dtype)
    if "palette" in designed and "hex" in designed:
        out["palette"] = palette_shares(designed["hex"], area)
    return out


def generalise(partition: dict, base: dict, lab: np.ndarray, params: dict) -> dict:
    """partition：按细节层级取舍过的分区；base：提取出来的原分区（线索按它的编号记）；lab：去纹理的工作图。
    gen_level = 0 时原样返回。"""
    level = float(params.get("gen_level", 0.0))
    extraction = partition.get("extraction")
    if level <= 0.0 or extraction is None or not any(int(item["b"]) >= 0 for item in extraction["boundaries"]):
        return partition
    from stage3.palette import _fused, _pairs

    canvas = _Canvas(partition, _cue_table(partition, base, lab))
    long_side = max(partition["labels"].shape)
    _drop_slivers(canvas, (_SLIVER + _SLIVER_MORE * level) * long_side / 1024.0)
    _simplify(canvas, _REACH * level * level * long_side / 896.0)
    count = len(canvas.area)
    paint: dict[int, np.ndarray] = {}
    whole = {r: r for r in canvas.living()}  # 块 → 这样东西里最大的一档（配色时阴影的颜色由它推出）
    thing: dict[int, int] = {}
    tone: dict[int, tuple] = {}
    most = int(params.get("gen_tones", GEN_DEFAULTS["gen_tones"]))
    for number, group in enumerate(_things(canvas)):
        color = np.array([canvas.paint(r) for r in group])
        weight = np.array([canvas.area[r] for r in group])
        steps = _tones(color[:, 0], weight, most)
        main = int(np.bincount(steps, weights=weight).argmax())
        top = group[int(np.where(steps == main, weight, 0.0).argmax())]
        for k in np.unique(steps):
            pick = steps == k
            shared = _main_color(color[pick], weight[pick])
            for r, own in zip(np.array(group)[pick].tolist(), color[pick]):
                # 离这一档太远的留着自己的颜色；只要一个底色（gen_tones = 1）时不留
                near = most == 1 or float(np.linalg.norm(own - shared)) <= _TONE_MOVE
                paint[r] = shared if near else own
                thing[r], tone[r] = number, (number, int(k)) if near else (number, "own", r)
                whole[r] = top if near and k != main else r
    # 同一档里挨着的并成一块
    for r in list(paint):
        r = canvas.find(r)
        for s in [s for s in canvas.adj[r] if tone[s] == tone[r]]:
            r = canvas.unite(r, canvas.find(s))
    target = np.array([canvas.find(r) for r in range(count)], np.int64)
    out = _fused(partition, target, {r: paint[r] for r in canvas.living()})
    groups: dict[int, list[int]] = {}
    for r in canvas.living():
        groups.setdefault(thing[r], []).append(r)
    drawn = {(r, s) for r in canvas.living() for s in canvas.adj[r] if r < s and canvas.drawn(r, s)}
    out["labels"] = _calm_tones(out["labels"], list(groups.values()), drawn, lab)
    area = np.where(np.bincount(out["labels"].ravel(), minlength=count) > 0, np.asarray(out["area"], np.float64), 0.0)
    regions = []
    for item in out["extraction"]["regions"]:
        i = int(item["id"])
        if area[i] <= 0:
            continue
        lit = canvas.find(whole[i])
        shade = lit != i and area[lit] > 0 and paint[i][0] < paint[lit][0]
        regions.append({**{k: v for k, v in item.items() if k != "tonal_structure"}, "kind": "shade" if shade else "material",
                        "material": lit if shade else i, "layer": "base", "parent": -1, "detail_level": 0})
    kind = {int(item["id"]): int(item["material"]) for item in regions}
    # 边界按理顺之后的邻接关系重记：新挨上的两块沿用它们所属的两样东西之间最长的那段边界的记录
    records: dict[tuple, dict] = {}
    for item in sorted(out["extraction"]["boundaries"], key=lambda item: float(item.get("length", 0.0))):
        a, b = int(item["a"]), int(item["b"])
        records[a, b] = item
        records["things", *sorted((thing[a], thing[b]))] = item
    boundaries = []
    for a, b, _kind, length in _pairs(out["labels"], None):
        item = records.get((a, b)) or records.get(("things", *sorted((thing[a], thing[b])))) or {}
        new = {**item, "a": a, "b": b, "type": "shadow" if kind[a] == kind[b] else "material", "length": length}
        if "apart" in item:
            # 块变大了，是不是两样东西按现在的样子重算，配色时照它分色
            new["apart"] = round(canvas.apart(a, b), 4) if b in canvas.adj[a] else item["apart"]
            new["edge_px"], new["supported_px"], new["apart_px"] = length, length * float(item["support"]), length * new["apart"]
        boundaries.append(new)
    return {**out, "area": area, "region_count": int(np.count_nonzero(area)),
            "extraction": {**out["extraction"], "regions": regions, "boundaries": boundaries, "details": 0,
                           "generalised": {"level": level, "before": int(partition["region_count"]), "after": int(np.count_nonzero(area))}}}
