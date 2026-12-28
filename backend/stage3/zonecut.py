"""沿颜色分区切（S-19，纯算法）：把颜色分区图的对比拉开，第一步就照它切块，后面每一步并块也照它。「剪影平涂」用。

用户的看法：颜色分区说了算的分量应该更重，分区图的对比也应该拉得更开；分区的色块，轮廓其实是准的（泡泡糖那张，嘴唇、泡泡、皮肤分得
清清楚楚）。原来的底稿先按明暗、a、b 分档切格子，下巴就是在那一步并进泡泡的，后面再怎么并也分不回来。这里换成：

1. 两张分区图（layers）。都从用户在 Photoshop 里的做法来（中性灰上叠原图「颜色」），再各用一种办法拉开对比：
   甲：减掉画面自己的主色（「差值」去色偏），自己「强光」叠自己三次——颜色本来就丰富的照片靠它；
   乙：先除掉亮度（「划分」），再把颜色的分布拉圆（去相关拉伸，Gillespie 等 1986）——整张都是相近颜色的照片靠它。
   试了四十来种拉法（饱和、对比、柔光、叠加、差值、划分、均化、亮光、线性光……），判断「挨着的两块是不是两样东西」，
   没有哪一种在所有照片上都最好；想按照片挑一种，也挑不准。两张合着用最稳：调参集 .742 → .773，留出集 .858 → .883。
2. 每张照片自己的比例（cut）：差多少算「两个颜色」，照这张照片上挨着的两块平均差多少来定。颜色淡的照片自动放大，浓的不放大。
   这一步只比所有照片用同一个比例好一点（.771 → .776，.858 → .865），功劳主要在第 1 步。颜色丰富的照片也用不着另外加重。
3. 切（_segment）：在两张分区图加明暗的五层上找陡坡，沿坡顶切成小格，再从坡最缓的地方并起，慢慢变的并掉，陡的留下。

切好之后，「两块在分区图上差多少」（以第 2 步的比例为 1）一路带下去：合并、去色带、重切明暗、并块、改剪影、收背景都看它。只有收碎斑
不看：花丛、苔藓一格一个颜色，看了就收不拢。黑白照片没有颜色可分，照旧。"""

from __future__ import annotations

import heapq
import math

import cv2
import numpy as np

from color_space import oklab_to_srgb, srgb_to_oklab
from stage3 import zones

COLORS = 4  # 前四层是两张分区图的 a、b，第五层是明暗
APART = (0.35, 1.1)  # 分区图上差到前者开始像两个颜色，到后者肯定是

_HARD = 3  # 「强光」叠自己几次
_DARK, _BRIGHT = 0.06, 0.75  # 除亮度：比这还暗的按这么暗除；除完最亮的通道放到这么亮
_ROUND, _NOISE = 0.17, 0.012  # 去相关拉伸：拉到多开；比这还小的起伏是噪声，不放大
_MOST, _FLOOR = np.array([0.116, 0.082, 0.18]), np.array([0.02, 0.02, 0.06])  # 比例的上下限（甲、乙、明暗）：反差再大也不跟着放宽，颜色再淡也不无限放大
_SETTLED = 0.12  # 比例前后两遍差不到这么多，就不再切第二遍
_CELL, _SHARP, _WIDE = 10, 1.0, 3.2  # 小格多大；找坡顶用的模糊；量「跨过去跳多少」用的模糊（长边 1024 时的像素）
_STOP = 0.30  # 跳不到这么多的并掉
_FAR = 0.65  # 跳得陡，但两块整体差得少的（一条细线、一道反光）也打折：代价里整体的差占这么多
_SMALL, _EASY = 0.00015, 0.35  # 不到画面这么多的小块，代价打折，最多打到第二个数
_EDGE = 0.7  # 分区图上两侧差到这么多，算这里真有一条边（mark_support 用）


def layers(lab: np.ndarray) -> np.ndarray:
    """两张拉开对比的分区图的 a、b，和明暗，[高, 宽, 5]，还没有定比例。太暗的地方颜色不可信，往灰里收。"""
    rgb = np.clip(oklab_to_srgb(lab), 0.0, 1.0).astype(np.float64)
    first = zones.on_grey(rgb)
    first = np.clip(first - np.median(first.reshape(-1, 3), axis=0) + zones.NEUTRAL, 0.0, 1.0)
    for _ in range(_HARD):
        first = zones.hard_light(first)
    second = zones.on_grey(rgb / np.maximum(rgb.max(axis=-1, keepdims=True), _DARK) * _BRIGHT)
    fade = zones.smooth(lab[..., :1], 0.06, 0.26)
    color = [srgb_to_oklab(np.clip(item, 0.0, 1.0).astype(np.float32))[..., 1:] * fade for item in (first, _rounded(second))]
    return np.dstack([*color, lab[..., :1]]).astype(np.float32)


def _rounded(rgb: np.ndarray) -> np.ndarray:
    """去相关拉伸：以画面的主色为中心，把颜色的分布拉成圆的——颜色挤成一条的，沿窄的那个方向拉得狠。"""
    flat = rgb.reshape(-1, 3)
    middle = np.median(flat, axis=0)
    off = flat - middle
    size = np.linalg.norm(off, axis=1)
    off = off * np.minimum(1.0, 3.0 * math.sqrt(float((off**2).sum(axis=1).mean())) / np.maximum(size, 1e-6))[:, None]  # 零星几个艳色不算数
    spread, axes = np.linalg.eigh(off.T @ off / len(off))
    pull = axes @ np.diag(_ROUND / np.sqrt(np.maximum(spread, 0.0) + _NOISE**2)) @ axes.T
    return np.clip(0.5 + (flat - middle) @ pull.T, 0.0, 1.0).reshape(rgb.shape)


def field(lab: np.ndarray, scale) -> np.ndarray:
    """定好比例的五层：差 1 = 这张照片上挨着的两块平均差的那么多。scale：cut 给的三个数（甲、乙、明暗）。"""
    return _scaled(layers(lab), scale)


def _scaled(raw: np.ndarray, scale) -> np.ndarray:
    first, second, light = (float(v) for v in scale)
    return (raw / np.array([first, first, second, second, light * math.sqrt(0.5)]) * math.sqrt(0.5)).astype(np.float32)


def of(scene: dict) -> np.ndarray | None:
    """场景 → 定好比例的五层；提取时没有沿分区切的（黑白照片、别的预设的场景）返回 None。"""
    found = (scene["partition"].get("extraction") or {}).get("zone_scale")
    return None if found is None else field(np.asarray(scene["lab"], np.float32), found)


def clear(gap: float, low: float = APART[0], high: float = APART[1]) -> float:
    """分区图上差 gap 的两块，有多大把握是两个颜色（0–1）。"""
    t = min(max((gap - low) / (high - low), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def cut(lab: np.ndarray, weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """沿颜色分区把画面切成格子。weight：颜色分区的分量（1 是标准，越大颜色差一点点就越要分开）。
    返回 (标签图, 定好比例的五层, 比例)。"""
    raw, scale = layers(lab), _MOST.copy()
    parts = [slice(0, 2), slice(2, 4), slice(4, 5)]
    for _again in range(2):
        labels = _segment(_scaled(raw, scale / np.array([weight, weight, 1.0])))
        a, b, length, _on = zones.pairs(labels, np.zeros(labels.shape))
        middle = zones.means(labels, raw)[1]
        found = np.array([float((np.linalg.norm(middle[a][:, part] - middle[b][:, part], axis=1) * length).sum() / max(length.sum(), 1)) for part in parts])
        found = np.clip(found, _FLOOR, _MOST)
        if (np.abs(found - scale) < _SETTLED * scale).all():
            break
        scale = found
    scale = scale / np.array([weight, weight, 1.0])
    return labels, _scaled(raw, scale), [round(float(v), 5) for v in scale]


def _slope(values: np.ndarray, sigma: float) -> np.ndarray:
    out = np.zeros(values.shape[:2], np.float32)
    soft = cv2.GaussianBlur(values, (0, 0), sigma)
    for k in range(values.shape[2]):
        out += cv2.Sobel(soft[..., k], cv2.CV_32F, 1, 0, scale=0.125) ** 2 + cv2.Sobel(soft[..., k], cv2.CV_32F, 0, 1, scale=0.125) ** 2
    return np.sqrt(out)


def jump(values: np.ndarray) -> np.ndarray:
    """每一处跨过去跳多少（几个像素之内）：慢慢变的地方是 0，两个颜色交界的地方是它们差的那么多。"""
    sigma = _WIDE * max(values.shape[:2]) / 1024.0
    return cv2.dilate(_slope(values, sigma) * math.sqrt(2.0 * math.pi) * sigma, np.ones((3, 3), np.uint8))


def _segment(values: np.ndarray) -> np.ndarray:
    """分水岭切小格，再从小到大并：两块之间「跨过去跳多少」取陡坡的高度和两块整体的差里小的那个；小块打折，并进最像的。"""
    from skimage.segmentation import watershed

    (height, width), unit = values.shape[:2], max(values.shape[:2]) / 1024.0
    slope, cell = _slope(values, _SHARP * unit), max(_CELL * unit, 3.0)
    seeds, count, reach = np.zeros((height, width), np.int32), 0, int(cell // 2)
    for row in range(int(height / cell)):
        for column in range(int(width / cell)):
            y, x = int((row + 0.5) * cell), int((column + 0.5) * cell)
            top, left = max(y - reach + 1, 0), max(x - reach + 1, 0)
            window = slope[top : y + reach, left : x + reach]
            down, right = divmod(int(window.argmin()), window.shape[1])
            count += 1
            seeds[top + down, left + right] = count
    if count == 0:
        return np.zeros((height, width), np.int64)
    labels = watershed(slope, seeds) - 1
    size, middle = zones.means(labels, values)
    total, area, middle = float(labels.size), size.astype(float).tolist(), middle.tolist()
    near: list[dict] = [{} for _ in range(len(area))]
    a, b, length, on = zones.pairs(labels, jump(values))
    for i, j, n, high in zip(a.tolist(), b.tolist(), length.tolist(), on.tolist()):
        near[i][j] = near[j][i] = (n, n * high)
    root, version = list(range(len(area))), [0] * len(area)

    def cost(i: int, j: int) -> float:
        n, high = near[i][j]
        high /= n
        p, q = middle[i], middle[j]
        gap = math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 + (p[3] - q[3]) ** 2 + (p[4] - q[4]) ** 2)
        return min(high, (1.0 - _FAR) * high + _FAR * gap) * min(1.0, _EASY + (1.0 - _EASY) * min(area[i], area[j]) / (_SMALL * total))

    heap = [(value, i, j, 0, 0) for i in range(len(area)) for j in near[i] if i < j and (value := cost(i, j)) <= _STOP]
    heapq.heapify(heap)
    while heap:
        _value, i, j, vi, vj = heapq.heappop(heap)
        if root[i] != i or root[j] != j or version[i] != vi or version[j] != vj:
            continue
        if area[i] < area[j]:
            i, j = j, i
        whole = area[i] + area[j]
        middle[i] = [(x * area[i] + y * area[j]) / whole for x, y in zip(middle[i], middle[j])]
        area[i], root[j] = whole, i
        version[i] += 1
        version[j] += 1
        near[i].pop(j)
        near[j].pop(i)
        for k, (n, high) in near[j].items():
            near[k].pop(j)
            had = near[i].get(k, (0, 0.0))
            near[i][k] = near[k][i] = (n + had[0], high + had[1])
        near[j] = {}
        for k in near[i]:
            value = cost(i, k)
            if value <= _STOP:
                heapq.heappush(heap, (value, i, k, version[i], version[k]))
    for i in range(len(root)):  # 编号大的可能并给编号小的，也可能反过来：一路找到头
        top = i
        while root[top] != top:
            top = root[top]
        root[i] = top
    return zones.packed(np.array(root)[labels])


def edges(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """分区图上哪里有边：横、纵每对相邻像素，两侧隔开几个像素的平均差到 _EDGE 就算（形状同 tonesplit._weak_material_edges）。"""
    long_side = max(values.shape[:2])
    out, along = max(2, round(0.003 * long_side)) + 1, max(7, round(0.009 * long_side)) | 1
    hits = []
    for view in (values[..., :COLORS], values[..., :COLORS].transpose(1, 0, 2)):
        width = view.shape[1]
        soft = cv2.blur(np.ascontiguousarray(view), (3, along))
        at = np.arange(width - 1)
        gap = soft[:, np.clip(at - out + 1, 0, width - 1)] - soft[:, np.clip(at + out, 0, width - 1)]
        hits.append(np.sqrt((gap**2).sum(axis=-1)) >= _EDGE)
    return hits[0], hits[1].T
