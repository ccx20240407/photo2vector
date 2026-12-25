"""物体标签图在分区和描线里的用法（可选，默认关闭；研究报告见 docs/research/objects/README.md）。

输入只是一张标签图：每个像素属于第几个物体，另可附每个物体的上一级（脸、头发、衣服的上一级是人）。它从哪里来都行——
backend/segment_objects.py 的小模型、手画的、别的软件导出的；这里不碰模型，全部是传统图像处理。
没有标签图、或开关没开时，整条管线与没有这个模块时逐字节相同。

- 墙（ob_walls，tonesplit 的合并）：格子先按物体切开，跨物体的两块不并，同一物体里的照常按颜色并（ob_within 可放宽）。
  两边都是背景的（一片天的两半、沙发靠背的两格）不设墙，照旧只看颜色。
  物体边界与颜色边界常差几个像素，直接相交会留下一圈细条；assign 只在两边都够深时才切，浅的一边跟着格子的主体走，
  所以有颜色边的地方仍用颜色边，只有颜色分不开的地方（手臂挨着同色的地面）才用物体边界。
- 轻重（ob_budget）：按主体度给每个物体打分，背景的物体并得更多、碎块门槛更高，主体的物体分得更细（试过，默认不用）。
- 线（ob_lines，outline）：主体物体的边界一定画全；物体内部只留原图上真有一道暗线的地方，毛发、织物里不描。
- 正色（ob_colors，配色之后）：全图二十来种颜色轮不到小块的肤色，脸的暗面会被配成头发的褐色或衣服的橙色；
  主体上色相配错的块换成调色盘里色相对的颜色，没有就另开一种，最多开 ob_colors 种。
- 分色（ob_contrast，配色之后）：相邻两个物体配成了几乎同一种颜色时，把较小的一个调深或调浅一点，无线平涂也看得出是两样东西。
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
from scipy import ndimage

# objects 总开关：1 时下面各项取 stage3 里 _OBJECTS 的推荐值（调用方另外要给标签图）；
# ob_walls 合并时把物体边界当墙；ob_within 同一物体里相邻两块的色差乘它再与门槛比（小于 1 并得更多）；
# ob_budget 背景物体简化的力度（0 不分主次，1 最强）；
# ob_lines 描线按物体取舍；ob_colors 主体上色相配错的块最多另开几种颜色（0 关闭，连换色也不做）；
# ob_contrast 相邻两个物体的填色至少差这么多（OKLab，0 关闭）。
OB_EXTRACT = {"objects": 0, "ob_walls": 0, "ob_within": 1.0, "ob_budget": 0.0}
OB_DRAW = {"ob_lines": 0, "ob_colors": 0, "ob_contrast": 0.0}
# objects_model 哪个小模型给标签图（只有 backend/segment_objects.py 看它，这里不用）
OB_MODELS = ("mobilesam", "fastsam-s", "fastsam-x")
OB_DEFAULTS = {**OB_EXTRACT, **OB_DRAW, "objects_model": OB_MODELS[0]}
OB_RANGES = {
    "objects": (0, 1),
    "ob_walls": (0, 1),
    "ob_within": (0.3, 1.5),
    "ob_budget": (0.0, 1.0),
    "ob_lines": (0, 1),
    "ob_colors": (0, 20),
    "ob_contrast": (0.0, 0.2),
}
OB_INTS = {"objects", "ob_walls", "ob_lines", "ob_colors"}

APART = 0.25  # 跨物体的两块：色差加上这么多（远高于任何合并门槛，只有碎屑和超过块数上限时才会跨过去）
_KIN = 0.7
_FREE = 0.35
_PLAIN = 0.2  # 两侧物体的主体分都低于它：背景对背景，不设墙、不分色
_SURE, _ALIKE = 0.98, 0.30  # certainty：跨物体、同一主体物体里的把握
_ALIEN = 0.20  # 越界的一片与物体自己的平均色差得比这多（OKLab）：不是同色相连，是背景从缝里露出来
_DEPTH = 7.0  # 格子越过物体边界不到这么多工作像素（长边 896）：算边界偏了，不切
_BACK_WITHIN = 0.45  # ob_budget = 1 时，纯背景物体里的色差再乘 1 − 它
_BACK_SPECK = 4.0  # ob_budget = 1 时，纯背景物体里的碎块门槛乘 1 + 它
_FRONT_WITHIN = 0.4  # ob_budget = 1 时，主体物体里的色差再乘 1 + 它（分得更细）
_FRONT_SPECK = 0.5  # ob_budget = 1 时，主体物体里的碎块门槛乘 1 − 它


def digest(objects: dict) -> str:
    """fit 过的标签图的内容标识，给缓存当键。"""
    array = np.ascontiguousarray(objects["labels"])
    return hashlib.sha1(repr((array.shape, objects["parent"])).encode() + array.tobytes()).hexdigest()[:16]


def fit(objects, shape: tuple[int, int]) -> dict:
    """标签图（二维整数数组，或 {"labels", "parent"}）缩放到 shape（高, 宽），编号整理成 0..n-1。
    返回 {"labels": 标签图, "parent": 上一级（-1 无）}。parent 可以比物体多：多出来的是被自己的部分盖满、
    没有露出来的整体（一个人 = 脸 + 头发 + 衣服），编号排在物体之后。"""
    given = objects if isinstance(objects, dict) else {"labels": objects}
    labels = np.asarray(given["labels"]).astype(np.int32)
    if labels.ndim != 2:
        raise ValueError("物体标签图必须是二维整数数组")
    if labels.shape[0] * 1.3 < shape[0]:
        labels = _enlarge(labels, shape)
    elif labels.shape != tuple(shape):
        rows = np.minimum(((np.arange(shape[0]) + 0.5) * labels.shape[0] / shape[0]).astype(np.int64), labels.shape[0] - 1)
        cols = np.minimum(((np.arange(shape[1]) + 0.5) * labels.shape[1] / shape[1]).astype(np.int64), labels.shape[1] - 1)
        labels = labels[rows[:, None], cols[None, :]]
    used, inverse = np.unique(labels, return_inverse=True)
    above = [int(v) for v in given["parent"]] if given.get("parent") is not None else []
    place = {int(old): new for new, old in enumerate(used.tolist())}
    parent = [-1] * len(used)
    queue = [(new, old) for old, new in place.items()]
    while queue:  # 沿上一级往上走，路过的、没露出来的排到后面
        new, old = queue.pop()
        up = above[old] if 0 <= old < len(above) else -1
        if up < 0 or up == old:
            continue
        if up not in place:
            place[up] = len(parent)
            parent.append(-1)
            queue.append((place[up], up))
        parent[new] = place[up]
    return {"labels": inverse.reshape(shape).astype(np.int32), "parent": parent}


def _enlarge(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """放大标签图，边界不带台阶：每个标签的指示图平滑后放大，每个像素取最大的。"""
    size = (shape[1], shape[0])
    best = np.full(shape, -1.0, np.float32)
    out = np.zeros(shape, np.int32)
    for k in np.unique(labels).tolist():
        soft = cv2.resize(cv2.GaussianBlur((labels == k).astype(np.float32), (0, 0), 1.0), size, interpolation=cv2.INTER_LINEAR)
        wins = soft > best
        best = np.where(wins, soft, best)
        out[wins] = k
    return out


def crop(objects, window) -> dict:
    """取出窗口（相对坐标 x0, y0, x1, y1）里的那一块，给重点区域的局部场景用。"""
    given = objects if isinstance(objects, dict) else {"labels": objects}
    whole = np.asarray(given["labels"])
    height, width = whole.shape
    x0, x1 = int(np.floor(window[0] * width)), int(np.ceil(window[2] * width))
    y0, y1 = int(np.floor(window[1] * height)), int(np.ceil(window[3] * height))
    return {"labels": whole[max(y0, 0) : max(y1, y0 + 1), max(x0, 0) : max(x1, x0 + 1)], "parent": given.get("parent")}


def _border_distance(objects: np.ndarray) -> np.ndarray:
    """每个像素离最近的物体边界多远（像素）；只有一个物体时处处无穷远。"""
    edge = np.zeros(objects.shape, bool)
    across, down = objects[:, 1:] != objects[:, :-1], objects[1:] != objects[:-1]
    edge[:, 1:] |= across
    edge[:, :-1] |= across
    edge[1:] |= down
    edge[:-1] |= down
    if not edge.any():
        return np.full(objects.shape, np.inf, np.float32)
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) + 0.5


def assign(cells: np.ndarray, objects: np.ndarray, colors: np.ndarray | None = None, depth: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """把跨在几个物体上的格子按物体切开，不留细条。返回 (每个像素的「格子片」编号, 每片属于哪个物体)。
    格子越过物体边界不到 depth 像素，说明真正的颜色边就在旁边（格子的边），物体边界只是偏了一点：越界的一片仍跟着格子的主体走；
    越过去很深，说明两样东西颜色一样、这里没有颜色边：沿物体边界切开。整个格子都很浅时归它占得最多的物体。
    colors：原图颜色（可选）。越界的一片与那个物体自己的颜色差得远（_ALIEN）时也不切：棕榈叶之间露出来的天空还是天空。"""
    height, width = cells.shape
    limit = (_DEPTH if depth is None else depth) * max(height, width) / 896.0
    count = int(objects.max()) + 1
    keys = cells.astype(np.int64) * count + objects
    used, inverse = np.unique(keys, return_inverse=True)
    parts = inverse.reshape(cells.shape)
    number = len(used)
    area = np.bincount(parts.ravel(), minlength=number)
    cell_of, owner = used // count, used % count
    alone = np.bincount(cell_of)[cell_of] == 1
    deep = np.asarray(ndimage.maximum(_border_distance(objects), parts, np.arange(number))) >= limit
    target = np.arange(number)
    # 每个格子的主体：先看够不够深，再看面积
    order = np.lexsort((area, deep, cell_of))
    main = np.zeros(int(cell_of.max()) + 1, np.int64)
    main[cell_of[order]] = order
    weak = ~alone & ~deep
    if colors is not None:
        flat = parts.ravel()
        tone = np.stack([np.bincount(flat, weights=colors[..., c].ravel().astype(np.float64), minlength=number) for c in range(3)], axis=1)
        home = main[cell_of] == np.arange(number)  # 主体就在这个物体里的格子片：物体自己的颜色
        own = np.zeros((count, 3))
        np.add.at(own, owner[home], tone[home])
        mass = np.maximum(np.bincount(owner[home], weights=area[home], minlength=count), 1.0)
        gap = np.linalg.norm(tone / np.maximum(area, 1)[:, None] - (own / mass[:, None])[owner], axis=1)
        weak |= ~alone & ~home & (gap > _ALIEN) & (area < mass[owner])
    target[weak] = main[cell_of[weak]]
    return target[parts], owner


def standing(objects: np.ndarray, saliency: np.ndarray, parent=()) -> np.ndarray:
    """每个物体有多像主体（0–1）：平均主体度在全图里的相对位置；贴着画布边很长的大块往背景压。
    parent：上一级（见 fit）。同一个整体的几个部分互相带：黑衣服自己不显眼，但与显眼的脸同属一个人，它也算主体（打 _KIN 折）；
    占了大半个画面的整体不算数，免得把背景也带上来。"""
    count = int(objects.max()) + 1
    flat = objects.ravel()
    area = np.bincount(flat, minlength=count).astype(np.float64)
    mean = np.bincount(flat, weights=np.asarray(saliency, np.float64).ravel(), minlength=count) / np.maximum(area, 1.0)
    share = area / max(area.sum(), 1.0)
    height, width = objects.shape
    rim = np.concatenate([objects[0], objects[-1], objects[:, 0], objects[:, -1]])
    touch = np.bincount(rim, minlength=count) / float(2 * (height + width))
    low, high = np.quantile(np.asarray(saliency, np.float64), [0.25, 0.80])
    score = np.clip((mean - low) / max(high - low, 0.05), 0.0, 1.0)
    # 占画布边 12% 以上、又不小的一块：天空、墙、地面
    back = np.clip((touch - 0.12) / 0.18, 0.0, 1.0) * np.clip(share / 0.05, 0.0, 1.0)
    score = score * (1.0 - 0.8 * back)
    # 不挨画布边、又不小的东西至少算半个主体（暗场里的黑衣服自己不显眼，但不是背景）
    score = np.maximum(score, _FREE * np.clip((share - 0.005) / 0.01, 0.0, 1.0) * (touch <= 0.0))
    if len(parent) >= count:
        up = np.asarray(parent, np.int64)
        total = len(up)
        size = np.concatenate([share, np.zeros(total - count)])
        score = np.concatenate([score, np.zeros(total - count)])
        loose = np.concatenate([1.0 - back, np.ones(total - count)])
        order = []  # 从最底层往上
        depth = np.zeros(total, np.int64)
        for k in range(total):
            j, hops = int(up[k]), 0
            while j >= 0 and hops < total:
                depth[k] += 1
                j, hops = int(up[j]), hops + 1
        order = [k for k in np.argsort(-depth, kind="stable").tolist() if up[k] >= 0]
        for k in order:
            size[up[k]] += size[k]
        for k in order:  # 部分 → 整体：不太小的部分才算
            j = up[k]
            score[j] = max(score[j], score[k] * loose[j] * min(size[k] / 0.004, 1.0) * (1.0 if j >= count else _KIN))
        for k in reversed(order):  # 整体 → 部分
            if size[up[k]] < 0.6:
                score[k] = max(score[k], _KIN * score[up[k]])
        score = score[:count]
    return score


def mark(regions: list, boundaries: list, labels: np.ndarray, owner: np.ndarray, subject: np.ndarray) -> None:
    """在提取信息的区域上记它属于哪个物体（占得最多的那个）和这个物体有多像主体，并把跨物体的边界上「是两样东西」的把握
    （apart，见 cues.mark）改成 1：去无边色块、配色、重绘都看这个把握，不必各自再认物体（原地修改）。owner：每个像素的物体编号。"""
    count, number = int(labels.max()) + 1, int(owner.max()) + 1
    table = np.zeros((count, number), np.int64)
    np.add.at(table, (labels.ravel(), owner.ravel()), 1)
    best = table.argmax(axis=1)
    for item in regions:
        k = int(best[int(item["id"])]) if int(item["id"]) < count else 0
        item["object"] = k
        item["subject"] = round(float(subject[k]), 3)
    side = of_regions({"regions": regions}, count)
    for item in boundaries:
        a, b = int(item["a"]), int(item["b"])
        if 0 <= a < count and 0 <= b < count and side[a] != side[b]:
            item["apart"] = 1.0
            item["apart_px"] = float(item.get("edge_px", item.get("length", 0.0)))


def certainty(owner_a: int, owner_b: int, apart: float) -> float:
    """两块是两样东西的把握，按物体图改写：跨物体的几乎肯定；同一个主体物体里的至多算「多半是同一样」；背景里的照线索。"""
    if owner_a != owner_b:
        return max(apart, _SURE)
    return apart if owner_a < 0 else min(apart, _ALIKE)


def of_regions(extraction: dict | None, count: int) -> np.ndarray | None:
    """每个区域的物体编号，全部背景物体合用 -1；没有记（没用物体标签图）时返回 None。"""
    if extraction is None or not any("object" in item for item in extraction["regions"]):
        return None
    out = np.full(count, -1, np.int64)
    for item in extraction["regions"]:
        if 0 <= int(item["id"]) < count and float(item.get("subject", 0.0)) >= _PLAIN:
            out[int(item["id"])] = int(item.get("object", -1))
    return out


def subject_of_regions(extraction: dict, count: int) -> np.ndarray:
    out = np.zeros(count)
    for item in extraction["regions"]:
        if 0 <= int(item["id"]) < count:
            out[int(item["id"])] = float(item.get("subject", 0.0))
    return out


class Walls:
    """合并图（tonesplit._Graph）上每块属于哪个物体，以及由此来的门槛调整。"""

    def __init__(self, owner: np.ndarray, area: np.ndarray, subject: np.ndarray, opts: dict):
        self.owner = owner.copy()
        self.plain = subject < _PLAIN
        level = float(opts["ob_budget"])
        back, front = level * (1.0 - subject), level * subject
        self.within = float(opts["ob_within"]) * (1.0 - _BACK_WITHIN * back) * (1.0 + _FRONT_WITHIN * front)
        self.speck = (1.0 + _BACK_SPECK * back) * (1.0 - _FRONT_SPECK * front)
        self.members = np.bincount(self.owner, minlength=len(subject))

    def same(self, r: int, s: int) -> bool:
        """两块之间没有墙：同一物体，或两边都是背景。"""
        a, b = self.owner[r], self.owner[s]
        return a == b or bool(self.plain[a] and self.plain[b])

    def adjust(self, r: int, s: int, de: float) -> float:
        """两块的色差：同一物体里乘 within，跨物体加 APART。"""
        return de * float(self.within[self.owner[r]]) if self.same(r, s) else de + APART

    def last(self, r: int) -> bool:
        """r 是不是它那个物体剩下的最后一块（瞳孔、纽扣：再小也不并掉）。"""
        return self.members[self.owner[r]] <= 1 and not self.plain[self.owner[r]]

    def unite(self, keep: int, gone: int, keep_area: float, gone_area: float) -> None:
        """gone 并进 keep：新块属于较大的一块的物体。"""
        self.members[self.owner[gone]] -= 1
        if gone_area > keep_area and self.owner[keep] != self.owner[gone]:
            self.members[self.owner[keep]] -= 1
            self.members[self.owner[gone]] += 1
            self.owner[keep] = self.owner[gone]


# ---------- 配色之后：主体的颜色配对、相邻两个物体分得开 ----------

_WRONG = 0.04  # 填色与原图平均色的色度（a、b）差得比这多，算配错了色相
_RIGHT = (0.025, 0.06)  # 换成调色盘里别的颜色：色度、明度最多差这么多
_WRONG_AREA = 0.0006  # 小于它（占画面）的块不管


def key(params: dict) -> tuple:
    """绘制层里改颜色的几项，给几何缓存当键。"""
    return int(params["ob_colors"]), round(float(params["ob_contrast"]), 5)


def touch_up(partition: dict, params: dict) -> dict:
    """配色之后按物体再调一遍颜色：先正色，再分色。没有记物体、或两项都关时原样返回。"""
    if of_regions(partition.get("extraction"), len(partition["area"])) is None:
        return partition
    return contrast(true_colors(partition, int(params["ob_colors"])), float(params["ob_contrast"]))


def _with_colors(partition: dict, fill: np.ndarray, hexes: list) -> dict:
    """换了颜色的分区（形状不变）。"""
    area = np.asarray(partition["area"], np.float64)
    shares: dict[str, float] = {}
    for k in np.flatnonzero(area > 0).tolist():
        shares[hexes[k]] = shares.get(hexes[k], 0.0) + float(area[k])
    total = float(area.sum()) + 1e-6
    out = dict(partition)
    out.update({"fill": fill.astype(np.float32), "hex": hexes,
                "palette": [{"hex": key, "ratio": round(value / total, 4)} for key, value in sorted(shares.items(), key=lambda item: -item[1])]})
    return out


def true_colors(partition: dict, extra: int) -> dict:
    """主体上色相配错的块（脸的暗面配成了头发的颜色）换色，见文件开头。面积 × 偏差大的先来。"""
    if extra <= 0:
        return partition
    from stage3.edge_routing import lab_to_hex
    from stage3.palette import _gamut

    area = np.asarray(partition["area"], np.float64)
    subject = subject_of_regions(partition["extraction"], len(area))
    fill = np.asarray(partition["fill"], np.float64).copy()
    mean = np.asarray(partition["mean"], np.float64)
    hexes = list(partition["hex"])
    off = np.hypot(fill[:, 1] - mean[:, 1], fill[:, 2] - mean[:, 2])
    wrong = np.flatnonzero((subject >= _PLAIN) & (area >= _WRONG_AREA * area.sum()) & (off > _WRONG))
    if len(wrong) == 0:
        return partition
    palette = {value: fill[k].copy() for k, value in enumerate(hexes) if area[k] > 0}
    for r in wrong[np.argsort(-(area * off)[wrong], kind="stable")].tolist():
        near = [(float(np.linalg.norm((lab - mean[r]) * [1.0, 2.0, 2.0])), value) for value, lab in palette.items()
                if float(np.linalg.norm(lab[1:] - mean[r][1:])) <= _RIGHT[0] and abs(lab[0] - mean[r][0]) <= _RIGHT[1]]
        if near:
            hexes[r] = min(near)[1]
        elif extra > 0:
            own = _gamut(mean[r])
            hexes[r] = lab_to_hex(own)
            palette[hexes[r]] = np.asarray(own, np.float64)
            extra -= 1
        fill[r] = palette[hexes[r]]
    return _with_colors(partition, fill, hexes)

_SEE_LEN = 0.012  # 公共边界不短于这么多（占对角线）的一对才管
_SEE_FAR = 0.08  # 换用调色盘里别的颜色时，离原图平均色最多这么远
_SEE_HUE = 0.03  # 其中色度（a、b）最多差这么多：肤色不许换成粉色


def contrast(partition: dict, least: float) -> dict:
    """相邻两个物体的填色相差不到 least 时，挪动较小的一块：先在现有调色盘里找离它原图颜色最近、又与邻居分得开的颜色，
    没有就把自己的明度往原图里它偏向的那一边推到刚好分得开。挪动不许让它与别的邻居比原来更接近（避开这一个又撞上那一个）；
    做不到时，取离最近的邻居最远的那种，至少比原来分得开。只改颜色，不改形状；没有记物体时原样返回。"""
    extraction = partition.get("extraction")
    area = np.asarray(partition["area"], np.float64)
    owner = of_regions(extraction, len(area))
    if owner is None or least <= 0:
        return partition
    from stage3.edge_routing import lab_to_hex
    from stage3.palette import _gamut

    subject = subject_of_regions(extraction, len(area))
    fill = np.asarray(partition["fill"], np.float64).copy()
    mean = np.asarray(partition["mean"], np.float64)
    hexes = list(partition["hex"])
    floor = _SEE_LEN * float(np.hypot(*partition["labels"].shape))
    near: dict[int, dict[int, float]] = {}
    pairs = []
    for item in extraction["boundaries"]:
        a, b, length = int(item["a"]), int(item["b"]), float(item.get("length", 0.0))
        if owner[a] == owner[b] or length < floor or area[a] <= 0 or area[b] <= 0 or max(subject[a], subject[b]) < _PLAIN:
            continue
        near.setdefault(a, {})[b] = near.setdefault(b, {})[a] = length
        pairs.append((length * (0.3 + max(subject[a], subject[b])), a, b))
    gap = lambda p, q: float(np.linalg.norm(p - q))  # noqa: E731
    palette = {value: fill[k].copy() for k, value in enumerate(hexes) if area[k] > 0}
    moved = 0
    for _weight, a, b in sorted(pairs, reverse=True):
        if gap(fill[a], fill[b]) >= least:
            continue
        spare = None  # 退而求其次：(离最近的邻居多远, 哪一块, 颜色)
        for r, s in ((a, b), (b, a)) if area[a] <= area[b] else ((b, a), (a, b)):
            held = {k: min(least, gap(fill[r], fill[k])) for k in near[r]}  # 与每个邻居至少保住这么远
            held[s] = least
            options = [(gap(lab, mean[r]), lab) for lab in palette.values() if gap(lab[1:], mean[r][1:]) <= _SEE_HUE]
            options = [lab for far, lab in sorted(options, key=lambda item: item[0]) if far <= min(_SEE_FAR, gap(fill[r], mean[r]) + least)]
            lean = 1.0 if mean[r][0] >= mean[s][0] else -1.0
            tint = np.array([fill[s][0], fill[r][1], fill[r][2]])
            options += [lab for lab in (_gamut(tint + [sign * least * step, 0.0, 0.0]) for sign in (lean, -lean) for step in (1.05, 1.3, 1.7))
                        if 0.02 < lab[0] < 0.99]
            pick = next((lab for lab in options if all(gap(lab, fill[k]) >= far - 1e-6 for k, far in held.items())), None)
            if pick is not None:
                fill[r], hexes[r] = np.asarray(pick, np.float64), lab_to_hex(pick)
                palette.setdefault(hexes[r], fill[r].copy())
                moved += 1
                break
            now = min(gap(fill[r], fill[k]) for k in near[r])
            for lab in options:
                clear = min(gap(lab, fill[k]) for k in near[r])
                if clear > max(now, 0.0 if spare is None else spare[0]) + 1e-6:
                    spare = (clear, r, lab)
        else:
            if spare is not None:
                _clear, r, lab = spare
                fill[r], hexes[r] = np.asarray(lab, np.float64), lab_to_hex(lab)
                palette.setdefault(hexes[r], fill[r].copy())
                moved += 1
    return _with_colors(partition, fill, hexes) if moved else partition


# ---------- 描线 ----------

_LINE_SUBJECT = 0.30  # 一侧物体的主体分不低于它：物体边界一定画全
_LINE_VALLEY = 0.045  # 物体内部的线：原图上沿线要有这么深的暗线（OKLab 明度）
_LINE_TEXTURE = 0.45  # 物体的纹理强度超过它（毛发、织物、岩石）：内部不描
_LINE_SHORT = 0.02  # 物体内部的特征线至少这么长（占对角线）


class LineRule:
    """描线怎么按物体取舍（outline.build 用）。"""

    def __init__(self, partition: dict):
        extraction = partition["extraction"]
        count = len(partition["area"])
        self.owner = of_regions(extraction, count)
        self.subject = subject_of_regions(extraction, count)
        area = np.maximum(np.asarray(partition["area"], np.float64), 0.0)
        rough = np.zeros(count)
        for item in extraction["regions"]:
            if 0 <= int(item["id"]) < count:
                rough[int(item["id"])] = float(item.get("tex", 0.0))
        number = int(self.owner.max()) + 2
        safe = self.owner + 1  # 0 是全部背景
        weight = np.maximum(np.bincount(safe, weights=area, minlength=number), 1.0)
        self.rough = np.bincount(safe, weights=area * rough, minlength=number)[safe] / weight[safe]  # 所在物体的纹理强度
        self.owner_px = safe[partition["labels"]]
        self.rough_px = self.rough[partition["labels"]]

    def cross(self, arcs: list[dict]) -> np.ndarray:
        """两侧属于不同物体的弧。"""
        return np.array([a["left"] >= 0 and a["right"] >= 0 and self.owner[a["left"]] != self.owner[a["right"]] for a in arcs], bool)

    def outline(self, arcs: list[dict]) -> np.ndarray:
        """主体物体的轮廓：一定画的弧。"""
        return self.cross(arcs) & np.array(
            [a["left"] >= 0 and a["right"] >= 0 and max(self.subject[a["left"]], self.subject[a["right"]]) >= _LINE_SUBJECT for a in arcs], bool)

    def inner(self, arcs: list[dict], valley: np.ndarray) -> np.ndarray:
        """物体内部允许画的弧：原图上真有一道暗线、而且不在毛发织物里。"""
        rough = np.array([max((self.rough[k] for k in (a["left"], a["right"]) if k >= 0), default=1.0) for a in arcs])
        return ~self.cross(arcs) & (valley >= _LINE_VALLEY) & (rough < _LINE_TEXTURE)

    def stroke(self, points: np.ndarray, valley: float, size: tuple[int, int]) -> bool:
        """阶段二的一条内部特征线留不留。"""
        height, width = self.owner_px.shape
        xs = np.clip((points[:, 0] * width / size[0]).astype(np.int64), 0, width - 1)
        ys = np.clip((points[:, 1] * height / size[1]).astype(np.int64), 0, height - 1)
        length = float(np.hypot(*np.diff(points, axis=0).T).sum()) if len(points) > 1 else 0.0
        return (length >= _LINE_SHORT * float(np.hypot(*size)) and valley >= _LINE_VALLEY
                and float(np.mean(self.rough_px[ys, xs])) < _LINE_TEXTURE)
