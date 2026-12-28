"""分区（S-18，绘制层，纯算法）：哪几块其实是一块。「剪影平涂」用，见 cutout.py。

规则照用户在 Photoshop 里的做法：下层中性灰 #808080，上层原图用「颜色」混合模式，得到去掉明暗的颜色分区图；相近又挨着的颜色算一块，
轮廓线帮着判断。这里在无线平涂现成的分块上照这条规则接着并（refine）：

1. 几张图（maps）：分区图用「强光」叠自己两次，把颜色拉开；线稿加颜色台阶；一条线，两边隔开一点看颜色也差得多才算真边界，
   花布的条纹、褶皱两边平均一样，不算。
2. 虚实层（sharp）：每一处从最细到最粗五层细节各有多强。镜头对焦的地方细节多，虚掉的背景一点细的都没有；毛、布、皮肤各层的比例也不同。
   画家说「边有虚有实」，相机把这件事原样记在照片里（Pentland 1985 用模糊的程度量远近）。颜色分不开的猫和水泥地，靠它分开。
   近二十种老线索里数它最管用：和 cues.py 的十条合起来，判断「是不是同一样东西」的准确度调参集 0.910 → 0.926，留出集 0.890 → 0.910；
   其中约四分之一是「离得远」本身的功劳（拿抹得一样糊的随机噪声顶替它，也涨 0.004、0.006）。
3. 挨着的并（join）：两问都过才并——是不是同一样东西（十五条线索），颜色和线有没有明显差别；中间一点边都没有的（天空的渐变）差多少都不算数。

颜色一律用分区图比。S-19 起剪影平涂换成拉开对比、照每张照片定好比例的那一份（zonecut.py，seen["zone"]）：不同的颜色隔得远了，并块就可以
放手多并；照片上看不出的差别（VISIBLE）放大了也不算数，嘴唇、眼睛这种整个被包住的小块（FEATURE）不跟着放宽。

family 认同一样东西的亮面和暗面；far_to_near 排远近（画的时候远的在下）。grid 切贴着线走的小格子，找剪影用（figure.py）。
权重由 backend/fit_cues.py --sharp 离线拟合，产品里只有这几个常数。"""

from __future__ import annotations

import heapq
import math
from operator import mul

import cv2
import numpy as np

from color_space import oklab_to_srgb, srgb_to_oklab
from stage3 import cues

SAME, COLOR, LINE = 0.30, 0.14, 1.1  # 并块：「是两样东西」的把握、颜色差、压线比例，各到多少算不许并（压线是乘数）
SHADE, SHADE_ZONE, GREY = 0.30, 0.50, 0.006  # 比颜色时明暗只算三成（用拉开对比的分区图比时算五成：那时并得更放心，车轮、衣褶只差明暗，别跟着并掉）；平均彩度不到第三个数算黑白照片
VISIBLE = (0.006, 0.018)  # 照片上 a、b 差不到前者的看不出来，到后者才全算（拉开对比的分区图用）
LEVEL = 1.1  # 越大越容易并
FAINT = (0.10, 0.34)  # 边界上的边平均不到前者，算没有边
SLIM, SMALL = (0.016, 0.45, 1.5, 0.35), 0.10  # 窄的容易并：比长边的第一个倍还窄就打折；小的也是
BACK = (0.75, 1.25)  # 不显眼的容易并，显眼的不容易
FEATURE, WRAPPED, DISTINCT = 3.0, (0.35, 0.65), (0.7, 1.6)  # 五官：难并这么多倍；自己的边有这么多挨着同一块；分区图上差这么多（都是从哪起、到哪满；有拉开对比的分区图才用）
CELL = 8  # 小格子多大（长边 768 时的像素）
NEUTRAL = 0.50196  # 中性灰 #808080

_PHOTO = 1600  # 虚实层在原图长边这么大时量：再缩，细节就没了
_BLUR = (0.7, 1.4, 2.8, 5.6, 11.2)  # 五层细节：相邻两次模糊之差
_WIDE, _FINE = 20.0, 2.5  # 每一处看多大一片：判断东西用宽的；看一小片虚不虚用窄的
_FLOOR = 2e-3  # 一点细节都没有的地方记多少
SHARP = 5
# 十五条线索：cues.NAMES 那十条，加相邻两层细节之比各差多少（四条）、细节的总量差多少
WEIGHTS = (24.48, -1.84, 0.171, -0.491, 0.970, -1.853, 2.052, 2.712, -10.81, 0.386, 2.100, 2.260, 0.645, 1.220, 1.222)
BIAS = -3.444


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


# ====================== 几张图 ======================


def sharp(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """虚实层：原图（uint8 或 [0,1]）每一处各层细节多强（对数），存成工作尺寸的一半大。[h, w, 6]：前五层看得宽，最后一层是前三层看得窄的平均。
    提取时量好放进场景（scene["sharp"]）：工作图去过纹理，量不出来。size：工作尺寸 (宽, 高)。"""
    image = np.asarray(rgb)[..., :3]
    image = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)
    shrink = min(1.0, _PHOTO / max(image.shape[:2]))
    if shrink < 1.0:
        image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    base = cv2.GaussianBlur(grey, (0, 0), 8.0) + 0.04  # 除以附近的明暗：暗处的细节不吃亏
    steps = [grey, *(cv2.GaussianBlur(grey, (0, 0), sigma) for sigma in _BLUR)]
    half = max(1, (size[0] + 1) // 2), max(1, (size[1] + 1) // 2)
    small = max(1, image.shape[1] // 4), max(1, image.shape[0] // 4)
    wide, fine = [], []
    for k, (a, b) in enumerate(zip(steps[:-1], steps[1:])):
        detail = np.abs(a - b) / base
        soft = cv2.GaussianBlur(cv2.resize(detail, small, interpolation=cv2.INTER_AREA), (0, 0), _WIDE / 4.0)
        wide.append(cv2.resize(np.log(soft + _FLOOR), half, interpolation=cv2.INTER_LINEAR))
        if k < 3:
            fine.append(cv2.resize(np.log(cv2.GaussianBlur(detail, (0, 0), _FINE) + _FLOOR), half, interpolation=cv2.INTER_AREA))
    return np.dstack([*wide, sum(fine) / 3.0]).astype(np.float16)


def tint(lab: np.ndarray) -> np.ndarray:
    """颜色分区图：除掉明暗的颜色，淡的放大、浓的压一压；太暗的地方颜色不可信，往灰里收。"""
    light = lab[..., :1]
    flat = lab[..., 1:] / np.maximum(light, 0.18) * smooth(light, 0.06, 0.26)
    return (flat / (np.linalg.norm(flat, axis=-1, keepdims=True) + 0.10)).astype(np.float32)


def on_grey(rgb: np.ndarray) -> np.ndarray:
    """中性灰上叠一层「颜色」（Photoshop 的混合模式，sRGB）：色相和饱和照 rgb，亮度全换成中性灰的。"""
    weight = np.array([0.3, 0.59, 0.11])
    flat = rgb + (NEUTRAL - (rgb * weight).sum(axis=-1, keepdims=True))
    light = (flat * weight).sum(axis=-1, keepdims=True)
    low, high = flat.min(axis=-1, keepdims=True), flat.max(axis=-1, keepdims=True)
    flat = np.where(low < 0.0, light + (flat - light) * light / np.maximum(light - low, 1e-6), flat)
    return np.where(high > 1.0, light + (flat - light) * (1.0 - light) / np.maximum(high - light, 1e-6), flat)


def hard_light(flat: np.ndarray) -> np.ndarray:
    """「强光」自己叠自己：过半的往亮推，不到半的往暗推，颜色拉开。"""
    return np.where(flat <= 0.5, 2.0 * flat * flat, 1.0 - 2.0 * (1.0 - flat) ** 2)


def zone_map(lab: np.ndarray) -> np.ndarray:
    """用户在 Photoshop 里做的分区图（sRGB）：中性灰上叠原图「颜色」，再用「强光」自己叠自己两次（每次复制一层、合并）。"""
    flat = on_grey(np.clip(oklab_to_srgb(lab), 0.0, 1.0).astype(np.float64))
    for _ in range(2):
        flat = hard_light(flat)
    return np.clip(flat, 0.0, 1.0)


def grey(lab: np.ndarray) -> bool:
    """黑白照片。"""
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean()) < GREY


def _strong(lab: np.ndarray) -> np.ndarray:
    """比颜色用的三样：明暗（打折）、分区图的 a 和 b。黑白照片没有颜色可分，明暗不打折。"""
    zone = srgb_to_oklab(zone_map(lab).astype(np.float32))
    return np.dstack([(1.0 if grey(lab) else SHADE) * lab[..., 0], zone[..., 1], zone[..., 2]]).astype(np.float32)


def _slope(layers: np.ndarray, sigma: float) -> np.ndarray:
    out = np.zeros(layers.shape[:2], np.float32)
    for k in range(3):
        soft = cv2.GaussianBlur(layers[..., k], (0, 0), sigma)
        out += cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=0.125) ** 2 + cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=0.125) ** 2
    return np.sqrt(out)


def maps(scene: dict) -> dict:
    """场景 → 判断用的几张图，都是工作尺寸：lab、tint、strong（比颜色用）、ink（线稿）、thin（一条线）、edge（真边界）、
    base（cues 的底图）、saliency、sharp（虚实层五层；场景里没有就是 None）、fine（看得窄的那一层）。"""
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
    deep = scene.get("sharp")
    if deep is not None:
        deep = cv2.resize(np.asarray(deep, np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    return {"lab": lab, "tint": tint(lab), "strong": _strong(lab), "ink": ink, "thin": thin, "edge": thin * (0.10 + 0.90 * far),
            "base": cues.fields(lab), "saliency": np.asarray(scene["saliency"], np.float32),
            "sharp": None if deep is None else deep[..., :SHARP], "fine": None if deep is None else deep[..., SHARP]}


def grid(edge: np.ndarray, thin: np.ndarray, cell: int = CELL) -> np.ndarray:
    """贴着线走的小格子：像马赛克，但不跨线；两条线夹着的窄缝（花茎、眼睛）单独下种子。cell：格子多大。"""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    height, width = edge.shape
    ridge, reach = cv2.GaussianBlur(edge + 0.15 * thin, (0, 0), 1.0), cell // 3
    seeds, count = np.zeros((height, width), np.int32), 1
    for y in range(cell // 2, height, cell):
        for x in range(cell // 2, width, cell):
            top, left = max(y - reach, 0), max(x - reach, 0)
            window = ridge[top : y + reach + 1, left : x + reach + 1]
            a, b = divmod(int(window.argmin()), window.shape[1])
            seeds[top + a, left + b] = count
            count += 1
    room = cv2.distanceTransform((thin < 0.55).astype(np.uint8), cv2.DIST_L2, 5)
    taken = cv2.dilate((seeds > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    room[(room > 0.9 * cell) | (room < 1.2) | taken] = 0
    for y, x in peak_local_max(room, min_distance=3, threshold_abs=1.2, exclude_border=False):
        seeds[y, x] = count
        count += 1
    return watershed(ridge, seeds, compactness=0.0008) - 1


# ====================== 并块 ======================


def contrast(a, b) -> tuple[float, ...]:
    """两块的虚实差在哪：相邻两层细节之比各差多少（四条），细节的总量差多少。a、b：各层的平均。"""
    p, q, r, s, u = a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4]
    return abs(p - q), abs(q - r), abs(r - s), abs(s - u), abs((p + q + r + s + u) / SHARP)


class Graph:
    """并块过程里每块、每对相邻块的累计量。mean 每块：明度、显著、分区图的三样；near 每对：边长、压线、有边、线索用的三样；
    deep 每块：虚实层五层的平均（没有就是 None，那时只用 cues.py 的十条线索）。
    seen 里有 zone（拉开对比的分区图，见 zonecut.py）就用它比颜色：zone 每块在分区图上的四个数，加照片上的 a、b。"""

    def __init__(self, cells: np.ndarray, seen: dict):
        area, mean = means(cells, np.dstack([seen["lab"][..., 0], seen["saliency"], seen["strong"]]))
        self.area, self.mean = area.astype(float).tolist(), mean.tolist()
        self.zone = means(cells, np.dstack([seen["zone"], seen["lab"][..., 1:]]))[1].tolist() if seen.get("zone") is not None else None
        self.deep = None if seen["sharp"] is None else means(cells, seen["sharp"])[1].tolist()
        self.count, self.long = len(self.area), max(cells.shape)
        table = cues.table(cells.astype(np.int64), seen["base"], seen["ink"] > 0.35)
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
        """是两样东西的把握（0–1）。"""
        n, _on, _real, lined, clear, step = self.near[i][j]
        if self.deep is None:
            return self.track.odds(i, j, n, lined, clear, step / n)
        z = BIAS + sum(map(mul, WEIGHTS, (*self.track.clues(i, j, n, lined, clear, step / n), *contrast(self.deep[i], self.deep[j]))))
        return 1.0 / (1.0 + math.exp(-min(max(z, -60.0), 60.0)))

    def gap(self, i: int, j: int) -> float:
        """颜色差多少（和 COLOR 比）。有分区图时照分区图算，差 1 就是 COLOR；照片上看不看得出也要管，脸上的花斑看不出，放大了也不算。"""
        a, b = self.mean[i], self.mean[j]
        if self.zone is None:
            return ((a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2 + (a[4] - b[4]) ** 2) ** 0.5
        p, q = self.zone[i], self.zone[j]
        apart = math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 + (p[3] - q[3]) ** 2)
        return math.hypot(SHADE_ZONE * (a[0] - b[0]), COLOR * apart * _step(math.hypot(p[4] - q[4], p[5] - q[5]), *VISIBLE))

    def unite(self, keep: int, gone: int) -> None:
        shared = self.near[keep].pop(gone)[0]
        self.near[gone].pop(keep)
        self.around[keep] += self.around[gone] - 2 * shared
        self.track.unite(keep, gone, shared)
        a, b = self.area[keep], self.area[gone]
        for item in (item for item in (self.mean, self.deep, self.zone) if item is not None):
            item[keep] = [(x * a + y * b) / (a + b) for x, y in zip(item[keep], item[gone])]
        self.area[keep], self.alive[gone], self.root[gone] = a + b, False, keep
        for other, item in self.near[gone].items():
            self.near[other].pop(gone)
            had = self.near[keep].get(other)
            self.near[keep][other] = self.near[other][keep] = item if had is None else tuple(x + y for x, y in zip(item, had))
        self.near[gone] = {}

    def merge(self, cost) -> None:
        """每次并 cost 最小的一对，直到最小的也超过 1。"""
        version = [0] * self.count
        heap = [(value, i, j, 0, 0) for i in range(self.count) for j in self.near[i] if i < j and (value := cost(i, j)) <= 1.0]
        heapq.heapify(heap)
        while heap:
            _value, i, j, vi, vj = heapq.heappop(heap)
            if not (self.alive[i] and self.alive[j]) or version[i] != vi or version[j] != vj:
                continue
            if self.area[i] < self.area[j]:
                i, j = j, i
            version[i] += 1
            version[j] += 1
            self.unite(i, j)
            for k in self.near[i]:
                value = cost(i, k)
                if value <= 1.0:
                    heapq.heappush(heap, (value, i, k, version[i], version[k]))

    def names(self) -> np.ndarray:
        """每个旧编号现在属于第几块（从 0 连续编）。"""
        def find(i: int) -> int:
            while self.root[i] != i:
                self.root[i] = self.root[self.root[i]]
                i = self.root[i]
            return i

        return np.unique([find(i) for i in range(self.count)], return_inverse=True)[1].ravel()


def _step(x: float, low: float, high: float) -> float:
    t = min(max((x - low) / (high - low), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def join(graph: Graph, most: float = 1.0):
    """两块并成一块要多少代价，过 1 就不许并。单凭颜色和线就已经超过 most 的不再往下算，一律当作并不了。"""
    near, mean, area, around, thin = graph.near, graph.mean, graph.area, graph.around, SLIM[0] * graph.long

    def cost(i: int, j: int) -> float:
        n, on, real, _lined, _clear, _step_sum = near[i][j]
        a, b, big, little = mean[i], mean[j], area[i], area[j]
        on, edge = on / n, _step(real / n, *FAINT)
        width = 2.0 * min(big / around[i] if around[i] else 9e9, little / around[j] if around[j] else 9e9) / thin
        size = min(max(width, SLIM[1]), SLIM[2]) ** SLIM[3] * (min(big, little) / CELL**2) ** SMALL
        if size < 1.0:  # 边上有清楚的线，就不因为小、窄打折（眼睛）
            size **= 1.0 - min(1.0, on)
        scale = size * (BACK[0] + (BACK[1] - BACK[0]) * max(a[1], b[1])) / LEVEL
        gap = graph.gap(i, j) / COLOR
        color = gap * (0.30 + 0.70 * edge) + LINE * on
        if graph.zone is not None:  # 嘴唇、眼睛：小小一块，整个被一大块包着，颜色又分得清
            small = i if big < little else j
            scale *= 1.0 + FEATURE * _step(n / around[small], *WRAPPED) * _step(gap, *DISTINCT)
        if color * scale > most:
            return math.inf
        thing = graph.apart(i, j) / SAME * (0.25 + 0.75 * edge)
        return (color**3 + thing**3) ** (1.0 / 3.0) * scale

    return cost


def refine(labels: np.ndarray, seen: dict, level, side: np.ndarray | None = None) -> np.ndarray:
    """在现成的分块上照规则接着并。level：并到什么程度（1 是标准，越大越容易并），一个数，或者每块一个（两块不一样时听小的）；
    side：每块在哪一边，不同边的不许并。返回新的标签图。"""
    labels = packed(np.asarray(labels))
    graph = Graph(labels, seen)
    much = np.broadcast_to(np.asarray(level, float), graph.count).tolist()
    base = join(graph, max(much))
    side = [0] * graph.count if side is None else np.asarray(side).tolist()
    graph.merge(lambda i, j: base(i, j) / max(min(much[i], much[j]), 1e-6) if side[i] == side[j] else math.inf)
    return graph.names()[labels]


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

    return np.unique([find(i) for i in range(len(area))], return_inverse=True)[1].ravel()


def far_to_near(labels: np.ndarray, thing: np.ndarray, saliency: np.ndarray, front: np.ndarray | None = None) -> np.ndarray:
    """给东西排次序，从远到近：越大、越贴着画边、越不显眼的越远；front（每样东西是不是主角）给了，背景整个排在主角后面。
    返回每块属于第几样东西（新的编号）。"""
    owner, count = thing[labels], int(thing.max()) + 1
    area = np.bincount(owner.ravel(), minlength=count).astype(float)
    seen = np.bincount(owner.ravel(), saliency.ravel(), count) / np.maximum(area, 1.0)
    side = sum(np.bincount(line, minlength=count) / len(line) for line in (owner[0], owner[-1], owner[:, 0], owner[:, -1]))
    order = np.argsort(-(np.log(area / labels.size) + 1.2 * np.minimum(side, 1.5) - 1.2 * seen), kind="stable")
    if front is not None:
        order = order[np.argsort(np.asarray(front)[order], kind="stable")]
    place = np.empty(count, int)
    place[order] = np.arange(count)
    return place[thing]
