"""按颜色分区分块（用户的办法，2026-12-27，原型，纯算法，还没接进流程）。说明和结果见 ../zones.md。

用户在 Photoshop 里的做法：下层中性灰 #808080，上层原图用「颜色」混合模式，得到去掉明暗的颜色分区图；相近又挨着的颜色算一块，
轮廓线帮着判断，再用原图这一块的颜色填回去。这里有两种用法：

refine(labels, scene)：在主线现成的分块上，照这条规则接着并。盲比下来好的多、坏的少，推荐用这个。
blocks(scene)：不用主线的分块，从头分。块数少，但细的东西（三脚架、猫的眼睛）容易丢，盲比不如主线的分块。

从头分的次序，refine 只用其中的第 1、3 步：
1. 三张图（maps）：分区图用「强光」叠自己两次，把颜色拉开；线稿加颜色台阶；一条线，两边的马赛克平均也差得多才算真边界，
   花布的条纹、褶皱两边平均一样，不算。
2. 贴着线走的小格子（grid）：像马赛克，但不跨线；两条线夹着的窄缝（花茎、眼睛）单独下种子。
3. 挨着的并（_join）：两问都过才并——是不是同一样东西（stage3/cues.py 的十条线索，含纹理），颜色和线有没有明显差别；
   中间一点边都没有的（天空的渐变）差多少都不算数。
4. 排座次（_rank）：每块值多少 = 和旁边差多少（和自己的明暗比）× 多大 × 显不显眼 × 边清不清楚，从最不值的并起，收到五十来块。

family 认同一样东西的亮面和暗面；far_to_near 排远近（画的时候远的在下）。scene 是 stage3.load_scene 读出来的场景。"""

from __future__ import annotations

import heapq

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from color_space import oklab_to_srgb, srgb_to_oklab
from stage3 import cues, silhouette

CELL = 8  # 小格子多大（长边 768 时的像素）
SAME, COLOR, LINE = 0.30, 0.14, 1.1  # 并块：「是两样东西」的把握、颜色差、压线比例，各到多少算不许并（压线是乘数）
SHADE, GREY = 0.30, 0.006  # 比颜色时明暗只算三成；平均彩度不到后者算黑白照片
LEVEL = 1.1  # 越大越容易并
REFINE = 1.0  # 接在主线分块上并到什么程度：0.7 更保守；1.4 会把手并进球棒，猫的轮廓也没了
FAINT = (0.10, 0.34)  # 边界上的边平均不到前者，算没有边
SLIM, SMALL = (0.016, 0.45, 1.5, 0.35), 0.10  # 窄的容易并：比长边的第一个倍还窄就打折；小的也是
BACK = (0.75, 1.25)  # 背景容易并，主体不容易
DUST = 0.00018  # 不到画面这么多的并掉
WORTH, TARGET = (0.0024, 0.0068), 58  # 排座次：不到前者的都并；到后者为止，还多于 TARGET 块就接着并


def smooth(x, low, high):
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def packed(labels: np.ndarray) -> np.ndarray:
    return np.unique(labels, return_inverse=True)[1].reshape(labels.shape)


def means(labels: np.ndarray, layers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = int(labels.max()) + 1
    area = np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
    return area, np.stack([np.bincount(labels.ravel(), layers[..., k].ravel(), count) / area for k in range(layers.shape[2])], axis=1)


def pairs(labels: np.ndarray, edge: np.ndarray):
    """相邻两块：(甲, 乙, 共有的边长, 边上 edge 的平均)。"""
    count, keys, values = int(labels.max()) + 1, [], []
    for view, on in ((labels, edge), (labels.T, edge.T)):
        y, x = np.nonzero(view[:-1] != view[1:])
        a, b = view[y, x].astype(np.int64), view[y + 1, x].astype(np.int64)
        keys.append(np.minimum(a, b) * count + np.maximum(a, b))
        values.append(np.maximum(on[y, x], on[y + 1, x]))
    unique, index = np.unique(np.concatenate(keys), return_inverse=True)
    length = np.bincount(index)
    return (unique // count).astype(int), (unique % count).astype(int), length, np.bincount(index, np.concatenate(values)) / length


# ====================== 三张图 ======================


def tint(lab: np.ndarray) -> np.ndarray:
    """颜色分区图：除掉明暗的颜色，淡的放大、浓的压一压；太暗的地方颜色不可信，往灰里收。"""
    light = lab[..., :1]
    flat = lab[..., 1:] / np.maximum(light, 0.18) * smooth(light, 0.06, 0.26)
    return (flat / (np.linalg.norm(flat, axis=-1, keepdims=True) + 0.10)).astype(np.float32)


def zone_map(lab: np.ndarray) -> np.ndarray:
    """用户在 Photoshop 里做的分区图（sRGB）：中性灰上叠原图「颜色」，再用「强光」自己叠自己两次（每次复制一层、合并）。"""
    rgb = np.clip(oklab_to_srgb(lab), 0.0, 1.0).astype(np.float64)
    weight = np.array([0.3, 0.59, 0.11])
    flat = rgb + (0.50196 - (rgb * weight).sum(axis=-1, keepdims=True))  # 「颜色」：色相和饱和照原图，亮度全换成中性灰的
    light = (flat * weight).sum(axis=-1, keepdims=True)
    low, high = flat.min(axis=-1, keepdims=True), flat.max(axis=-1, keepdims=True)
    flat = np.where(low < 0.0, light + (flat - light) * light / np.maximum(light - low, 1e-6), flat)
    flat = np.where(high > 1.0, light + (flat - light) * (1.0 - light) / np.maximum(high - light, 1e-6), flat)
    for _ in range(2):  # 「强光」叠自己：过半的往亮推，不到半的往暗推，颜色拉开
        flat = np.where(flat <= 0.5, 2.0 * flat * flat, 1.0 - 2.0 * (1.0 - flat) ** 2)
    return np.clip(flat, 0.0, 1.0)


def strong(lab: np.ndarray) -> np.ndarray:
    """比颜色用的三样：明暗（打折）、分区图的 a 和 b。黑白照片没有颜色可分，明暗不打折。"""
    zone = srgb_to_oklab(zone_map(lab).astype(np.float32))
    grey = float(np.hypot(lab[..., 1], lab[..., 2]).mean()) < GREY
    return np.dstack([(1.0 if grey else SHADE) * lab[..., 0], zone[..., 1], zone[..., 2]]).astype(np.float32)


def _slope(layers: np.ndarray, sigma: float) -> np.ndarray:
    out = np.zeros(layers.shape[:2], np.float32)
    for k in range(3):
        soft = cv2.GaussianBlur(layers[..., k], (0, 0), sigma)
        out += cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=0.125) ** 2 + cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=0.125) ** 2
    return np.sqrt(out)


def maps(scene: dict) -> dict:
    lab = np.asarray(scene["lab"], np.float32)
    height, width = lab.shape[:2]
    light = lab[..., :1]
    seen = np.concatenate([0.55 * light, lab[..., 1:] / np.maximum(light, 0.18) * np.clip(light / 0.18, 0.0, 1.0)], axis=-1).astype(np.float32)
    ink = np.zeros((height, width), np.float32)
    scale = np.array([width / scene["work_size"]["width"], height / scene["work_size"]["height"]])
    for line in sorted((s for s in scene["measured"] if s.get("poly_work") is not None), key=lambda s: s["score"]):
        points = np.round(np.asarray(line["poly_work"]) * scale * 8.0).astype(np.int32)
        cv2.polylines(ink, [points], bool(line["closed"]), float(np.clip(0.35 + line["score"], 0.0, 1.0)), 2, cv2.LINE_8, 3)
    thin = np.clip(np.maximum(ink * 0.9, _slope(seen, 1.2) / 0.045), 0.0, 1.0)
    sigma = 0.0105 * max(height, width)
    far = cv2.dilate(smooth(_slope(seen, sigma) * np.sqrt(2.0 * np.pi) * sigma, 0.03, 0.09).astype(np.float64), np.ones((3, 3), np.uint8))
    return {"lab": lab, "tint": tint(lab), "strong": strong(lab), "ink": ink, "thin": thin, "edge": thin * (0.10 + 0.90 * far)}


def grid(edge: np.ndarray, thin: np.ndarray) -> np.ndarray:
    height, width = edge.shape
    ridge, reach = cv2.GaussianBlur(edge + 0.15 * thin, (0, 0), 1.0), CELL // 3
    seeds, count = np.zeros((height, width), np.int32), 1
    for y in range(CELL // 2, height, CELL):
        for x in range(CELL // 2, width, CELL):
            top, left = max(y - reach, 0), max(x - reach, 0)
            window = ridge[top : y + reach + 1, left : x + reach + 1]
            a, b = divmod(int(window.argmin()), window.shape[1])
            seeds[top + a, left + b] = count
            count += 1
    room = cv2.distanceTransform((thin < 0.55).astype(np.uint8), cv2.DIST_L2, 5)
    taken = cv2.dilate((seeds > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    room[(room > 0.9 * CELL) | (room < 1.2) | taken] = 0
    for y, x in peak_local_max(room, min_distance=3, threshold_abs=1.2, exclude_border=False):
        seeds[y, x] = count
        count += 1
    return watershed(ridge, seeds, compactness=0.0008) - 1


# ====================== 并块 ======================


class _Graph:
    """并块过程里每块、每对相邻块的累计量。mean 每块：明度、显著、a、b、分区图的三样；near 每对：边长、压线、有边、线索用的三样。"""

    def __init__(self, cells: np.ndarray, scene: dict, seen: dict):
        layers = np.dstack([seen["lab"][..., 0], np.asarray(scene["saliency"], np.float32), seen["lab"][..., 1:], seen["strong"]])
        area, mean = means(cells, layers)
        self.area, self.mean = area.astype(float).tolist(), mean.tolist()
        self.count, self.long = len(self.area), max(cells.shape)
        table = cues.table(cells.astype(np.int64), cues.fields(seen["lab"]), seen["ink"] > 0.35)
        step = cues.steps(table, cells, seen["lab"])
        self.track = cues.Tracker(table)
        self.near: list[dict] = [{} for _ in range(self.count)]
        a, b, length, on = pairs(cells, seen["edge"])
        _a, _b, _length, real = pairs(cells, seen["thin"])
        extra = {pair: (e[1], e[2], s * e[0]) for pair, e, s in zip(map(tuple, table.pairs.tolist()), table.edge.tolist(), step.tolist())}
        for i, j, n, x, y in zip(a.tolist(), b.tolist(), length.tolist(), on.tolist(), real.tolist()):
            self.near[i][j] = self.near[j][i] = (n, n * x, n * y, *extra[(i, j)])
        self.around = [sum(v[0] for v in item.values()) for item in self.near]
        self.alive, self.root = [True] * self.count, list(range(self.count))

    def apart(self, i: int, j: int) -> float:
        """是两样东西的把握（十条线索）。"""
        n, _on, _real, lined, clear, step = self.near[i][j]
        return self.track.odds(i, j, n, lined, clear, step / n)

    def unite(self, keep: int, gone: int) -> None:
        shared = self.near[keep].pop(gone)[0]
        self.near[gone].pop(keep)
        self.around[keep] += self.around[gone] - 2 * shared
        self.track.unite(keep, gone, shared)
        total = self.area[keep] + self.area[gone]
        self.mean[keep] = [(x * self.area[keep] + y * self.area[gone]) / total for x, y in zip(self.mean[keep], self.mean[gone])]
        self.area[keep], self.alive[gone], self.root[gone] = total, False, keep
        for other, item in self.near[gone].items():
            self.near[other].pop(gone)
            had = self.near[keep].get(other)
            self.near[keep][other] = self.near[other][keep] = item if had is None else tuple(x + y for x, y in zip(item, had))
        self.near[gone] = {}

    def merge(self, cost, done) -> None:
        """每次并 cost 最小的一对，直到 done(cost, 还剩几块)。"""
        version, left = [0] * self.count, sum(self.alive)
        heap = [(cost(i, j), i, j, 0, 0) for i in range(self.count) if self.alive[i] for j in self.near[i] if i < j]
        heapq.heapify(heap)
        while heap:
            value, i, j, vi, vj = heapq.heappop(heap)
            if done(value, left):
                return
            if not (self.alive[i] and self.alive[j]) or version[i] != vi or version[j] != vj:
                continue
            if self.area[i] < self.area[j]:
                i, j = j, i
            version[i] += 1
            version[j] += 1
            self.unite(i, j)
            left -= 1
            for k in self.near[i]:
                heapq.heappush(heap, (cost(i, k), i, k, version[i], version[k]))

    def labels(self, cells: np.ndarray) -> np.ndarray:
        def find(i: int) -> int:
            while self.root[i] != i:
                self.root[i] = self.root[self.root[i]]
                i = self.root[i]
            return i

        return packed(np.array([find(i) for i in range(self.count)])[cells])


def _step(x: float, low: float, high: float) -> float:
    t = min(max((x - low) / (high - low), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _join(graph: _Graph):
    def cost(i: int, j: int) -> float:
        n, on, real = graph.near[i][j][:3]
        a, b = graph.mean[i], graph.mean[j]
        on, edge = on / n, _step(real / n, *FAINT)
        color = ((a[4] - b[4]) ** 2 + (a[5] - b[5]) ** 2 + (a[6] - b[6]) ** 2) ** 0.5 / COLOR * (0.30 + 0.70 * edge) + LINE * on
        thing = graph.apart(i, j) / SAME * (0.25 + 0.75 * edge)
        width = 2.0 * min(graph.area[k] / graph.around[k] if graph.around[k] else 9e9 for k in (i, j)) / (SLIM[0] * graph.long)
        size = min(max(width, SLIM[1]), SLIM[2]) ** SLIM[3] * (min(graph.area[i], graph.area[j]) / CELL**2) ** SMALL
        if size < 1.0:  # 边上有清楚的线，就不因为小、窄打折（眼睛）
            size **= 1.0 - min(1.0, on)
        return (color**3 + thing**3) ** (1.0 / 3.0) * size * (BACK[0] + (BACK[1] - BACK[0]) * max(a[1], b[1])) / LEVEL

    return cost


def _rank(graph: _Graph):
    def cost(i: int, j: int) -> float:
        n, on, real = graph.near[i][j][:3]
        a, b, small = graph.mean[i], graph.mean[j], i if graph.area[i] < graph.area[j] else j
        far = ((a[0] - b[0]) ** 2 + 4.0 * ((a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2)) ** 0.5 / (0.28 + 0.39 * (a[0] + b[0]))
        ring = 1.0 + 0.7 * _step(on / n, 0.45, 0.8) if n > 0.8 * graph.around[small] else 1.0  # 一圈清楚的线围着的
        clear = (0.2 + 0.8 * _step(real / n, 0.10, 0.32)) * (0.22 + 0.78 * (0.4 * on / n + 0.6 * min(1.0, graph.apart(i, j) / 0.8)))
        return far * ring * clear * graph.area[small] ** 0.5 / graph.long * (0.45 + 0.9 * max(a[1], b[1]))

    return cost


def blocks(scene: dict) -> tuple[np.ndarray, dict]:
    """照片的场景 → (每个像素属于第几块, maps 的三张图)。"""
    seen = maps(scene)
    if silhouette.inked(np.asarray(scene["lab"])):  # 原图就是线稿：照原来的分区，一笔不并
        return packed(np.asarray(scene["partition"]["labels"])), seen
    cells = grid(seen["edge"], seen["thin"])
    graph = _Graph(cells, scene, seen)
    join = _join(graph)
    graph.merge(join, lambda value, _left: value > 1.0)
    dust = [(graph.area[i], i) for i in range(graph.count) if graph.alive[i] and graph.area[i] < DUST * cells.size]
    heapq.heapify(dust)
    while dust:
        size, i = heapq.heappop(dust)
        if not graph.alive[i] or graph.area[i] != size or not graph.near[i]:
            continue
        j = min(graph.near[i], key=lambda k: join(i, k) - 0.6 * graph.near[i][k][0] / graph.around[i])
        keep, gone = (j, i) if graph.area[j] >= graph.area[i] else (i, j)
        graph.unite(keep, gone)
        if graph.area[keep] < DUST * cells.size:
            heapq.heappush(dust, (graph.area[keep], keep))
    graph.merge(_rank(graph), lambda value, left: value > WORTH[1] or value > WORTH[0] and left <= TARGET)
    return graph.labels(cells), seen


def refine(labels: np.ndarray, scene: dict) -> tuple[np.ndarray, dict]:
    """在现成的分块上照同一条规则接着并 → (并好的标签图, maps 的三张图)。"""
    labels, seen = packed(np.asarray(labels)), maps(scene)
    if silhouette.inked(np.asarray(scene["lab"])):  # 原图就是线稿：一笔不并
        return labels, seen
    graph = _Graph(labels, scene, seen)
    graph.merge(_join(graph), lambda value, _left: value > REFINE)
    return graph.labels(labels), seen


# ====================== 给后面画图用 ======================


def family(labels: np.ndarray, seen: dict) -> np.ndarray:
    """哪些块是同一样东西的亮面、暗面、花纹：小的认一个挨着的大的当家长（色味一样、共有的边长、中间的线弱）。返回每块属于第几样东西。"""
    area, mean = means(labels, np.dstack([seen["lab"][..., 0], seen["tint"]]))
    a, b, length, on = pairs(labels, seen["edge"])
    around = np.bincount(np.concatenate([a, b]), np.concatenate([length, length]), len(area))
    root, best = list(range(len(area))), {}
    for i, j, n, line in zip(a.tolist(), b.tolist(), length.tolist(), on.tolist()):
        for small, big in ((i, j), (j, i)):
            if area[small] > area[big] or (area[small] == area[big] and small < big):
                continue
            alike = np.exp(-((np.hypot(*(mean[small, 1:] - mean[big, 1:])) / 0.13) ** 2) - ((mean[small, 0] - mean[big, 0]) / 0.38) ** 2)
            value = (n / around[small]) ** 0.5 * alike * (1.0 - 0.75 * line)
            if value > 0.34 and area[small] < 0.30 * labels.size and value > best.get(small, (0.0, 0))[0]:
                best[small] = (value, big)
    for small, (_value, big) in best.items():
        root[small] = big

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    return np.unique([find(i) for i in range(len(area))], return_inverse=True)[1]


def far_to_near(labels: np.ndarray, thing: np.ndarray, saliency: np.ndarray) -> np.ndarray:
    """给东西排次序，从远到近：越大、越贴着画边、越不显眼的越远。返回每块属于第几样东西（新的编号）。"""
    owner, count = thing[labels], int(thing.max()) + 1
    area = np.bincount(owner.ravel(), minlength=count).astype(float)
    seen = np.bincount(owner.ravel(), saliency.ravel(), count) / np.maximum(area, 1.0)
    side = sum(np.bincount(line, minlength=count) / len(line) for line in (owner[0], owner[-1], owner[:, 0], owner[:, -1]))
    order = np.argsort(-(np.log(area / labels.size) + 1.2 * np.minimum(side, 1.5) - 1.2 * seen), kind="stable")
    place = np.empty(count, int)
    place[order] = np.arange(count)
    return place[thing]
