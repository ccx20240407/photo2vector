"""重绘概括（S-2）：以无线平涂的分区为底稿，再画一遍，画得更概括。底稿不动，只改绘制，随时能退回。

底稿忠于照片，同一件外套有十几块深浅不一的绿；插画师会画成一个底色加一块阴影。这里分三步决定哪些块合成一块：

1. 去夹层：物体边缘的过渡像素常自成一条很细的色带，颜色正好夹在两侧之间；并给颜色更近的一侧。
2. 概括：相邻两块并成一块的代价 = 并完之后颜色走样的总量 ÷ 消掉的边界长度。从最便宜的并起，直到超过「概括程度」
   （gen_level）定的门槛——小而不显眼的先消失，大的、反差强的留下（Mumford–Shah 的多尺度合并）。贵贱按综合线索调：
   有把握是同一样东西的便宜（边界上没有线稿、纹理相近、色相相同），两样东西的贵，颜色再接近也不便宜；主体上的贵。
3. 每样东西少档明暗：把有把握是同一样东西的块归在一起，按明度最多分 gen_tones 档，同一档用同一个颜色（占主导的那种，
   不是平均），挨着的并成一块。明暗的交界重新理顺：压着线稿的（眼眶、眉毛）、边缘清楚的（窗格投下的光斑）是画面里
   真正的形状，不动；其余的过渡位置本来就没有准确答案，按这样东西的大小大胆概括。外轮廓不动。

不概括（gen_level = 0，无线平涂的底稿）时也整理两样：收碎斑（gen_spots，见 _settle）、理边（gen_neat，见 _calm_tones）。

合并用提取时记下的线索（extraction["cues"]，见 cues.mark），没有记的分区用去纹理图现算。
之后照常配色（palette.design）、定轮廓（contour.outline）。
"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np
from scipy.ndimage import find_objects

from stage3 import cues, shading, zonecut
from stage3.regularize import interior_distance

# gen_level 概括程度（0 关闭，1 最概括）；gen_tones 每样东西最多几档明暗；gen_neat 理边（见 neaten，0 关闭、1 打开，只在不概括时起作用）；
# gen_spots 收碎斑（见 _settle，0 关闭，1 收得最狠）
GEN_DEFAULTS = {"gen_level": 0.0, "gen_tones": 2, "gen_neat": 0, "gen_spots": 0.0}
GEN_RANGES = {"gen_level": (0.0, 1.0), "gen_tones": (1, 4), "gen_neat": (0, 1), "gen_spots": (0.0, 1.0)}
GEN_INTS = {"gen_tones", "gen_neat"}

FOCUS, FOCUS_SPOTS = 0.35, 0.6  # 重点区域是特意留细节的地方：窗口里的概括程度、收碎斑的程度只用这么多倍（收足了，闭着的眼睛、嘴角会没）
_REACH = 0.6  # gen_level = 1 时的代价门槛；门槛按 gen_level 的平方走，低处好微调
_HUE = 1.5  # 色差里 a、b 的权重（同 ts_ab_weight）：换了色相比只差明暗更不能并
_TRUST = 4.0  # 线索的分量：代价 × exp(_TRUST × (把握 − 0.5))，把握从 0 到 1 差约 55 倍
_THINGS, _THINGS_FROM, _THINGS_SURE = 0.14, 0.40, 0.75  # 两样东西颜色再接近也不能便宜：把握从 _THINGS_FROM 到 _THINGS_SURE，色差当作至少有 _THINGS
_SOFT = 0.08  # 交界上完全没有明显的边（天空的渐变、柔和的光影）时，代价只算这么多
_SUBJECT = 2.0  # 主体的分量：代价 × (1 + _SUBJECT × 主体度)
_SLIVER, _SLIVER_MORE = 5.0, 4.0  # 夹层的最大宽度（长边 1024 时的像素），概括程度满时再加这么多
_SLIVER_THIN = 4.0  # 不并块时（neaten）的 _SLIVER：窄一点，车灯的镀铬圈、杯沿的亮边要留住
_SAME, _SAME_HUE = 0.35, 0.05  # 归成同一样东西：把握低于前者，且 a、b 相差不到后者（相邻的两块、两组的平均）
_VISIBLE = (0.014, 0.026)  # 两个颜色区的两块当作两样东西，但照片上 a、b 也要差到前者以上（到后者全算）：拉开对比，脸上看不出的花斑也会放大；嘴唇、鼻头差 0.024 以上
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
# 收碎斑（gen_spots，见 _settle）
_SPOTS = 0.225  # gen_spots = 1 时的代价门槛（同 _REACH，按平方走）
_PATCH, _SOLID = 0.004, 2.0  # 碎块最大占画面这么多。两边都有比它大的整块（手和球棒），中间多半是画面的结构，代价翻这么多倍；许多小块收拢成的一团不算整块
_VAGUE, _SHARP = 1.2, 2.4  # 边缘证据（同 _CRISP）不到前者的分界算纹理里的，过了后者是清楚的边（牙、眼镜框、栏杆），中间按比例
_ALIKE, _ALIKE_HUE = 0.5, 0.06  # 只看同一样东西里的明暗分界：是两样东西的把握不过前者，且 a、b 相差不过后者；
_ALIKE_TINT = 0.10  # a、b 除以明度之后也相差不过它。光照强弱只让 L、a、b 同比例变，除过之后不变；暗处的绿叶和灰布 a、b 只差 0.05，除过就分得清
_CROWD, _CROWD_NEAR = 14.0, 2.0  # 看多大一片算「挤」：高斯的 σ（长边 1024 时的像素）；分界两侧各看这么多个 σ 宽的一圈
_CROWD_FROM, _CROWD_FULL = 1.1, 1.9  # 分界的密度（1 = 正好压着一条直的、不清楚的分界）：到前者开始算碎斑，到后者全算
_MOST = 0.75  # 收好的一块里，某种配好的颜色占到这么多，就还用它
_LIT, _LIT_CHROMA = 0.5, 0.8  # 收好的一块用受光面的颜色：亮的那种至少有主导的这么多分量、这么多彩度（淡的是反光、落灰，不算）
_BESIDE, _TELL = 0.04, 0.05  # 不和旁边撞色：挨着的长度占周长这么多才算旁边；原来差得比后者多的，至少留这么多色差
_SMALLER = 0.5  # 同一样东西、又不到它这么大的一小块，撞了也不要紧：正好并进来
_CHIP_SHARE = 0.1  # 重切出来的一片里，占不到这么多的旧颜色不算
_ELSE = 0.1  # 为了不撞色改用别的颜色，最多离它自己的颜色这么远


def key(params: dict) -> tuple:
    return (*(round(float(params[name]), 4) for name in (*GEN_DEFAULTS, *shading.SHADE_DEFAULTS)), str(params.get("ink_ref", "")))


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
    """区域邻接图：每块的面积、颜色和、主体度和、碰到画布边的长度；每对相邻块 [边界长度, 压线长度, 有明显边的长度, 贴边色差 × 长度]。
    zone（zonecut 的五层）给了，分属两个颜色区的两块就当作两样东西。"""

    def __init__(self, partition: dict, found: cues.Table, zone: np.ndarray | None = None):
        area = np.asarray(partition["area"], np.float64)
        count = len(area)
        self.area = area.tolist()
        self.color = (np.asarray(partition["fill"], np.float64) * area[:, None]).tolist()
        self.sal = (np.clip(np.asarray(partition["saliency"], np.float64), 0.0, 1.0) * area).tolist()
        labels = partition["labels"]
        self.zone = None
        if zone is not None:
            self.zone = np.stack([np.bincount(labels.ravel(), zone[..., k].ravel(), count) for k in range(zonecut.COLORS)], axis=1).tolist()
        rim = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        self.rim = np.bincount(rim, minlength=count).astype(np.float64).tolist()
        self.cues = cues.Tracker(found)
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

    def odds(self, r: int, s: int) -> float:
        """综合线索：是两样东西的把握（0–1）。"""
        rec = self.adj[r][s]
        return self.cues.odds(r, s, rec[0], rec[1], rec[2], rec[3] / max(rec[0], 1e-9))

    def apart(self, r: int, s: int) -> float:
        """是两样东西的把握；有分区图时，分属两个颜色区的也算。"""
        odds = self.odds(r, s)
        if self.zone is None:
            return odds
        a, b, m, n = self.zone[r], self.zone[s], max(self.area[r], 1e-9), max(self.area[s], 1e-9)
        gap = math.sqrt(sum((x / m - y / n) ** 2 for x, y in zip(a, b)))
        return max(odds, zonecut.clear(gap) * zonecut.clear(self.gap(r, s)[1], *_VISIBLE))

    def paint(self, r: int, lit: bool = False) -> np.ndarray:
        """这一块的固有色（_main_color）。"""
        return _main_color(np.array([c for _n, c in self.parts[r]]), np.array([n for n, _c in self.parts[r]]), lit)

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
        if self.zone is not None:
            self.zone[keep] = [x + y for x, y in zip(self.zone[keep], self.zone[gone])]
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

    def roots(self) -> np.ndarray:
        """每个原编号现在归哪一块。"""
        return np.array([self.find(r) for r in range(len(self.root))], np.int64)

    def living(self) -> list[int]:
        return [r for r in self.alive if self.root[r] == r]


def _main_color(color: np.ndarray, weight: np.ndarray, lit: bool = False) -> np.ndarray:
    """几块颜色里占主导的那一种：相差不到 _MAIN 的算同一种，取总面积最大的那种的平均。
    全部平均会发灰（绿车顶上有火焰贴花、白圈，平均出来是灰蓝）。
    lit：分量差不多的几种里取最亮的——插画的底色是受光面的颜色，不是半阴影的。"""
    near = np.linalg.norm(color[:, None] - color[None], axis=2) <= _MAIN
    mass = (near * weight[None]).sum(axis=1)
    best = int(mass.argmax())
    if lit:
        mean = (near * weight[None]) @ color / mass[:, None]
        chroma = np.hypot(mean[:, 1], mean[:, 2])
        fit = (mass >= _LIT * mass[best]) & (chroma >= _LIT_CHROMA * chroma[best])
        best = int(np.where(fit, mean[:, 0], -np.inf).argmax())
    return np.average(color[near[best]], axis=0, weights=weight[near[best]])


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


def _edge_map(labels: np.ndarray, lab: np.ndarray, grade) -> np.ndarray:
    """边界上的边缘证据（tidy.arc_evidence）经 grade 换算之后，落到边界两侧的像素上。"""
    from stage3.arcs import planar_map
    from stage3.tidy import arc_evidence, edge_fields, region_busyness, support_map

    lab = np.asarray(lab, np.float32)
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA)
    pm = planar_map(labels)
    blur, busy, mag = edge_fields(lab)
    found = arc_evidence(pm, blur, busy, region_busyness(labels, mag))
    return support_map(pm, [grade(item).astype(np.float32) for item in found], labels.shape)


def _crisp_edges(labels: np.ndarray, lab: np.ndarray, least: float) -> np.ndarray:
    """边界上边缘证据够强（least）的像素。"""
    return _edge_map(labels, lab, lambda item: item >= least) >= 0.5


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


def _beside(labels: np.ndarray, value: np.ndarray, count: int, reach: float) -> np.ndarray:
    """[r, s]：s 里离 r 不超过 reach 像素的那一圈上，value 的平均（不挨着的是 0）。"""
    out = np.zeros((count, count))
    pad = int(math.ceil(reach)) + 1
    for r, box in enumerate(find_objects(labels + 1, max_label=count)):
        if box is None:
            continue
        view = tuple(slice(max(0, side.start - pad), side.stop + pad) for side in box)
        around = labels[view]
        ring = cv2.distanceTransform((around != r).astype(np.uint8), cv2.DIST_L2, 5) <= reach
        ids = around[ring]
        size = np.bincount(ids, minlength=count)
        out[r] = np.bincount(ids, weights=value[view][ring], minlength=count) / np.maximum(size, 1)
    return out


def _settle(canvas: _Canvas, labels: np.ndarray, lab: np.ndarray, amount: float) -> list[int]:
    """收碎斑（S-6，gen_spots = amount）：卷发、格子布、石头、毛毡被纹理切成一片迷彩似的碎块，收成大块；别处一块不动。
    返回收过的那些块（大的在前）。

    碎斑不看块的大小（眼睛、扣子也小），看分界：同一样东西里、只差明暗、又没有清楚边缘的分界，在一片地方挤成一团。
    所以每条分界先按不清楚的程度计权（清楚的边不计），再看它两侧附近的分界有多挤，取不挤的一侧；越挤、边越不清楚的，
    按 _simplify 的代价并起来越便宜。牙齿、眼镜、插画里画出来的明暗边是清楚的，不算挤，也不并；单独一个影子、
    脸上的一只眼睛，外面一侧只有它自己那一圈，不算挤。

    这里只看综合线索，不看颜色分区（canvas.odds）：挤成一团的本来就不会是嘴唇、鼻头，花丛、苔藓、砖墙倒是一格一个颜色。"""
    limit = _SPOTS * amount * amount * max(labels.shape) / 896.0
    count = len(canvas.area)
    whole = list(canvas.area)  # 每块里原来最大的那一块有多大

    def alike(r: int, s: int) -> bool:
        p, q = canvas.mean(r), canvas.mean(s)
        if math.hypot(p[1] - q[1], p[2] - q[2]) > _ALIKE_HUE:
            return False
        m, n = max(p[0], 0.05), max(q[0], 0.05)
        return math.hypot(p[1] / m - q[1] / n, p[2] / m - q[2] / n) <= _ALIKE_TINT and canvas.odds(r, s) <= _ALIKE

    vague = 1.0 - _edge_map(labels, lab, lambda item: np.clip((np.minimum(item, _SHARP) - _VAGUE) / (_SHARP - _VAGUE), 0.0, 1.0))
    inner = np.zeros((count, count), bool)
    for r in canvas.living():
        for s in canvas.adj[r]:
            if r < s:
                inner[r, s] = inner[s, r] = alike(r, s)
    line = np.zeros(labels.shape, np.float32)
    blurred, total = np.zeros(count * count), np.zeros(count * count)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        p, q = labels[a], labels[b]
        here = np.minimum(vague[a], vague[b])
        at = p != q
        pair = (np.minimum(p, q).astype(np.int64) * count + np.maximum(p, q))[at]
        blurred += np.bincount(pair, weights=here[at], minlength=count * count)
        total += np.bincount(pair, minlength=count * count)
        half = 0.5 * here * inner[p, q]
        line[a] += half
        line[b] += half
    # 像素边长 → 线长（斜线的台阶多算四分之一），折成「旁边有几条直线」
    sigma = _CROWD * max(labels.shape) / 1024.0
    dense = cv2.GaussianBlur(line / 1.27, (0, 0), sigma, borderType=cv2.BORDER_REFLECT) * math.sqrt(2.0 * math.pi) * sigma
    near = _beside(labels, dense, count, _CROWD_NEAR * sigma)
    crowd = np.clip((np.minimum(near, near.T) - _CROWD_FROM) / (_CROWD_FULL - _CROWD_FROM), 0.0, 1.0)
    for r in canvas.living():
        for s, rec in canvas.adj[r].items():
            if r < s:  # 边界记录加一列：又挤又不清楚的长度，并块时和别的几列一起累加
                k = r * count + s
                rec.append(rec[0] * float(crowd[r, s] * blurred[k] / max(total[k], 1.0)))

    heap: list = []

    def push(r: int, s: int) -> None:
        rec = canvas.adj[r][s]
        ease = rec[4] / max(rec[0], 1e-9)
        if ease > 0.0 and alike(r, s):
            price = _price(canvas, r, s) / ease * (_SOLID if min(whole[r], whole[s]) > _PATCH * labels.size else 1.0)
            if price <= limit:
                heapq.heappush(heap, (price, r, s, canvas.version[r], canvas.version[s]))

    for r in canvas.living():
        for s in canvas.adj[r]:
            if r < s:
                push(r, s)
    grown = set()
    while heap:
        _cost, r, s, vr, vs = heapq.heappop(heap)
        if vr != canvas.version[r] or vs != canvas.version[s] or canvas.root[r] != r or canvas.root[s] != s:
            continue
        most = max(whole[r], whole[s])
        keep = canvas.unite(r, s)
        whole[keep] = most
        grown.add(keep)
        for other in canvas.adj[keep]:
            push(keep, other)
    return sorted((r for r in grown if canvas.root[r] == r), key=lambda r: (-canvas.area[r], r))


def _repaint(canvas: _Canvas, grown: list[int], after: np.ndarray, root: np.ndarray, fill: np.ndarray, area: np.ndarray) -> None:
    """收过的块（grown）用哪种颜色：从它那几块配好的颜色里挑，结果写进 after（块 → 配色后的编号）；没收过的块颜色一点不变。
    有一种颜色已经占了大头（_MOST，一大片水面吸收了几小块波纹），就还是它。不然先看受光面的那种，再从占主导的那种由近到远；
    和旁边本来分得清的块撞色的不要，都撞就用占主导的。area：原来每块的面积。"""
    parts: dict[int, list[int]] = {r: [] for r in grown}
    for r in canvas.alive:
        if int(root[r]) in parts:
            parts[int(root[r])].append(r)
    own = {r: canvas.paint(r) for r in set(grown) | {s for r in grown for s in canvas.adj[r]}}
    choice = {}
    for r in grown:
        pick, which = np.unique(after[parts[r]], return_inverse=True)
        share = np.bincount(which, weights=area[parts[r]])
        same = np.linalg.norm(fill[pick][:, None] - fill[pick][None], axis=2) < 1e-6  # 不挨着的几块可能同色、编号不同
        most = int((same @ share).argmax())
        if (same @ share)[most] >= _MOST * share.sum():
            after[r] = pick[int(np.where(same[most], share, 0.0).argmax())]
            continue
        far = np.linalg.norm(fill[pick] - own[r], axis=1)
        order = np.argsort(far, kind="stable")
        lit = int(np.linalg.norm(fill[pick] - canvas.paint(r, True), axis=1).argmin())
        choice[r] = pick[[lit] + [k for k in order.tolist() if k == order[0] or far[k] <= _ELSE]].tolist()
        after[r] = pick[order[0]]
    for r in choice:
        beside = [(fill[after[s]], min(_TELL, float(np.linalg.norm(own[r] - own[s])))) for s, rec in canvas.adj[r].items()
                  if rec[0] >= _BESIDE * canvas.perimeter(r)
                  and (canvas.area[s] >= _SMALLER * canvas.area[r] or canvas.apart(r, s) > _ALIKE)]
        for item in choice[r]:
            if all(float(np.linalg.norm(fill[item] - other)) >= need - 1e-9 for other, need in beside):
                after[r] = item
                break


def _repaint_cuts(canvas: _Canvas, cuts: list[list[int]], after: np.ndarray, now: np.ndarray, labels: np.ndarray, fill: np.ndarray) -> None:
    """重切过的几片用哪种颜色，同样从它们盖住的旧块配好的颜色里挑，写进 after。
    整组只剩一片的，用受光面的颜色（同 _repaint）；切成几档的，各用离自己平均最近的，从亮到暗不许颠倒，也不许两档一样。"""
    before = after.copy()
    for pieces in cuts:
        covered = {}
        for r in pieces:
            old, size = np.unique(labels[now == r], return_counts=True)
            pick, which = np.unique(before[old], return_inverse=True)
            share = np.bincount(which.ravel(), weights=size) / max(int(size.sum()), 1)
            covered[r] = (pick, share)
        if len(pieces) == 1:
            r = pieces[0]
            pick, share = covered[r]
            keep = share >= min(_CHIP_SHARE, float(share.max()))
            want = _main_color(fill[pick[keep]], share[keep], True)
            after[r] = pick[int(np.linalg.norm(fill[pick] - want, axis=1).argmin())]
            continue
        pool = np.unique(np.concatenate([pick[share >= _CHIP_SHARE] for pick, share in covered.values()]))
        mean = {r: share @ fill[pick] for r, (pick, share) in covered.items()}
        last = None
        for r in sorted(pieces, key=lambda r: -mean[r][0]):
            far = np.linalg.norm(fill[pool] - mean[r], axis=1)
            if last is not None and mean[last][0] - mean[r][0] > 0.5 * _TELL:
                darker = fill[pool][:, 0] <= fill[after[last]][0] - 0.5 * _TELL
                far = np.where(darker, far, far + 1.0) if darker.any() else far
            after[r] = pool[int(far.argmin())]
            last = r


def neaten(designed: dict, partition: dict, base: dict, lab: np.ndarray, params: dict, zone: np.ndarray | None = None) -> dict:
    """不概括时对底稿的整理。designed：配好色的分区；其余同 generalise。zone：定好比例的颜色分区图（zonecut.of），给了就不跨颜色区收。

    理边（S-5，gen_neat）不并块、不换颜色，只挪边界：
    1. 去夹层：边缘过渡像素形成的一两个像素宽的碎条，并给颜色更近的一侧——它们会和旁边画得规整的线打架。
    2. 抹顺明暗交界：同一样东西里，没有真实边缘的那种（手指状的高光、锯齿状的影子）理成一道顺的边。
    收碎斑（S-6，gen_spots）夹在两步之间：纹理切出来的碎块收成大块（见 _settle），颜色从原来那几块里挑（见 _repaint）。
    重切明暗（S-7，gen_shade）接在收碎斑后面：同一样东西里没有清楚边缘的明暗块全部丢掉，按大的受光面重切一两刀（见 shading.py）。
    概括（gen_level > 0）自己就做这几步，这里不重复。"""
    extraction = partition.get("extraction")
    neat, spots, shade = float(params.get("gen_neat", 0.0)) > 0, float(params.get("gen_spots", 0.0)), shading.active(params)
    if not (neat or spots > 0 or shade) or extraction is None or not any(int(item["b"]) >= 0 for item in extraction["boundaries"]):
        return designed
    from stage3.focus import palette_shares

    labels = np.asarray(partition["labels"])
    canvas = _Canvas(partition, _cue_table(partition, base, lab), zone)
    count = len(canvas.area)
    if neat:
        _drop_slivers(canvas, max(_SLIVER_THIN * max(labels.shape) / 1024.0, 1.2))
    grown = _settle(canvas, canvas.roots()[labels], lab, spots) if spots > 0 else []
    root = canvas.roots()
    smooth = root[labels]
    things = _things(canvas)
    cuts: list[list[int]] = []
    if shade:
        light = np.asarray(lab, np.float32)[..., 0]
        if light.shape != smooth.shape:
            light = cv2.resize(light, smooth.shape[::-1], interpolation=cv2.INTER_AREA)
        smooth, cuts = shading.recut(canvas, smooth, _edge_map(smooth, lab, lambda item: item), light, things, params)
        left = np.bincount(smooth.ravel(), minlength=count) > 0  # 重切后用不着的编号
        things = [[r for r in group if left[r]] for group in things]
    if neat:
        drawn = {(r, s) for r in canvas.living() for s in canvas.adj[r] if r < s and canvas.drawn(r, s)}
        drawn |= {(r, s) for pieces in cuts for r in pieces for s in pieces if r < s}  # 重切出来的分界已经是顺的
        smooth = _calm_tones(smooth, things, drawn, lab, True)
    # 配色时同色的相邻块已经并过：原来的编号 → 配色后的编号
    after = np.zeros(count, np.int64)
    seen, first = np.unique(labels, return_index=True)
    after[seen] = np.asarray(designed["labels"]).ravel()[first]
    fill = np.asarray(designed["fill"], np.float64)
    if grown:
        _repaint(canvas, grown, after, root, fill, np.asarray(partition["area"], np.float64))
    if cuts:
        _repaint_cuts(canvas, cuts, after, smooth, labels, fill)
    out = dict(designed)
    out["labels"] = after[smooth].astype(np.asarray(designed["labels"]).dtype)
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
    spots = float(params.get("gen_spots", 0.0))
    if spots > 0:  # 概括程度很低时，碎斑照样先收
        _settle(canvas, canvas.roots()[np.asarray(partition["labels"])], lab, spots)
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
