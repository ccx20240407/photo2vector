"""综合线索：相邻两块颜色是不是同一样东西（C-1）。

只看平均颜色时，浅色的大腿和浅色的地面、深色的头盔和深色的背景会并成一块；同一件衣服的亮面和暗面反而分开。
人看照片时还会看别的：色相和彩度差多少（明暗会随光照变，色相不大会）、纹理像不像（皮肤光滑、石头粗糙）、
两块之间有没有画线稿、边界上处处有边还是只有几处、共同的边界占小的那块周长多少（被包住的多半是同一样东西的一部分）。
这里把这些线索各量一个数，线性加权后换算成「是两样东西」的把握（0–1，逻辑回归，权重是固定的常数）。

- fields：一次算好逐像素的底图（平滑后的原图颜色、三个尺度的纹理、边界两侧的台阶）。
- table：任意标签图上，每块、每对相邻块的累计量（向量化）；features、odds 由它算出线索和把握。
- Tracker：合并过程中增量维护同样的累计量，任何时刻给出的把握与在当前分区上重新算 table 一致。

权重在 WEIGHTS，由 backend/fit_cues.py 离线拟合：样张的调参集上，拿 samples/objects 的物体图当参照（来历见该目录的 README）。
产品里只有下面这几个常数，不含、也不需要任何神经网络。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from stage3.material import _band_sums, _means

# 线索的名字（与 WEIGHTS 的顺序一致）
NAMES = (
    "色相彩度差",
    "明度差",
    "纹理差",
    "两侧纹理强度",
    "压线比例",
    "占周长比例",
    "有明显边的比例",
    "贴边色差",
    "两侧彩度",
    "小块面积",
)
WEIGHTS = (21.56, 0.03, 0.89, -0.82, 0.86, -1.94, 2.57, 2.06, -10.38, 0.46)
BIAS = -4.23

_EDGE_STEP = 0.03  # 边界两侧这么近的地方原图色差超过它，这一点上才算有明显的边
_SCALES = (1.0, 2.0, 4.0)  # 纹理的三个尺度（长边 896 时的像素）
_REF = 896.0  # 上面这些像素数对应的长边
_QUIET = 0.03  # 比照片的噪点还弱的明度起伏当作没有纹理：完全平涂的图（卡通、CG）不会因为「太光滑」而偏离照片的取值范围


@dataclass
class Fields:
    """逐像素的底图。stack 每行一个通道：明度、a、b、三个尺度的纹理；across / down 是左右、上下相邻像素之间有没有明显的边。"""

    stack: np.ndarray
    across: np.ndarray
    down: np.ndarray


def fields(color: np.ndarray) -> Fields:
    """color：轻度平滑后的原图 OKLab（工作尺寸）。"""
    lab = np.ascontiguousarray(color, np.float32)
    height, width = lab.shape[:2]
    scale = max(height, width) / _REF
    layers = [lab[..., 0], lab[..., 1], lab[..., 2]]
    for sigma in _SCALES:
        light = cv2.GaussianBlur(lab[..., 0], (0, 0), max(0.6, sigma * scale))
        gx = cv2.Sobel(light, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(light, cv2.CV_32F, 0, 1)
        layers.append(np.log(np.hypot(gx, gy) + _QUIET))
    reach = max(2, int(round(3 * scale)))
    pad = np.pad(lab, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    rows, cols = slice(reach, reach + height), slice(reach, reach + width)
    # 边界前 reach 个像素与边界后 reach 个像素的色差
    left = pad[rows, 1 : 1 + width - 1]
    right = pad[rows, 2 * reach : 2 * reach + width - 1]
    above = pad[1 : 1 + height - 1, cols]
    below = pad[2 * reach : 2 * reach + height - 1, cols]
    return Fields(
        np.stack([layer.ravel() for layer in layers]).astype(np.float64),
        np.sqrt(((left - right) ** 2).sum(axis=2)) > _EDGE_STEP,
        np.sqrt(((above - below) ** 2).sum(axis=2)) > _EDGE_STEP,
    )


@dataclass
class Table:
    """一张标签图上的累计量。node 每行一块：面积、六个底图通道的和、与别的块相邻的边界长度；
    pairs 每行一对相邻块（小号在前）；edge 每行对应：边界长度、压线长度、有明显边的长度。"""

    node: np.ndarray
    pairs: np.ndarray
    edge: np.ndarray


def table(labels: np.ndarray, base: Fields, ink: np.ndarray | None = None) -> Table:
    count = int(labels.max()) + 1
    flat = labels.ravel()
    area = np.bincount(flat, minlength=count).astype(np.float64)
    sums = [np.bincount(flat, weights=layer, minlength=count) for layer in base.stack]
    keys, lined, clear = [], [], []
    for a, b, hit, na, nb in (
        (labels[:, :-1], labels[:, 1:], base.across, None if ink is None else ink[:, :-1], None if ink is None else ink[:, 1:]),
        (labels[:-1], labels[1:], base.down, None if ink is None else ink[:-1], None if ink is None else ink[1:]),
    ):
        mask = a != b
        lo = np.minimum(a[mask], b[mask]).astype(np.int64)
        keys.append(lo * count + np.maximum(a[mask], b[mask]))
        clear.append(hit[mask].astype(np.float64))
        lined.append(np.zeros(len(lo)) if ink is None else (na[mask] | nb[mask]).astype(np.float64))
    uniq, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    edge = np.stack([np.bincount(inverse, minlength=len(uniq)).astype(np.float64),
                     np.bincount(inverse, weights=np.concatenate(lined), minlength=len(uniq)),
                     np.bincount(inverse, weights=np.concatenate(clear), minlength=len(uniq))], axis=1)
    pairs = np.stack([uniq // count, uniq % count], axis=1)
    border = np.bincount(pairs.ravel(), weights=np.repeat(edge[:, 0], 2), minlength=count)
    return Table(np.column_stack([area, *sums, border]), pairs, edge)


def steps(found: Table, labels: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """每对相邻块贴着边界的色差（paint 上的近边带；样本太少时退回两块的平均色差），与 tonesplit._Graph.step 相同。"""
    lab = np.ascontiguousarray(paint, np.float32)
    bands, mean = _band_sums(labels, lab), _means(lab, labels, len(found.node)).astype(np.float64)
    out = np.zeros(len(found.pairs))
    for k, (a, b) in enumerate(found.pairs.tolist()):
        band = bands.get((a, b))
        diff = (np.asarray(band[1]) - np.asarray(band[2])) / band[0] if band is not None and band[0] >= 4 else mean[a] - mean[b]
        out[k] = math.sqrt(float((diff * diff).sum()))
    return out


def features(found: Table, step: np.ndarray) -> np.ndarray:
    """每对相邻块的线索（列的含义见 NAMES）。step：两块贴着边界的色差（tonesplit 的近边带），长度等于 pairs 的行数。"""
    r, s = found.node[found.pairs[:, 0]], found.node[found.pairs[:, 1]]
    total = max(float(found.node[:, 0].sum()), 1.0)
    mr, ms = r[:, 1:7] / np.maximum(r[:, :1], 1.0), s[:, 1:7] / np.maximum(s[:, :1], 1.0)
    length = np.maximum(found.edge[:, 0], 1.0)
    return np.column_stack([
        np.hypot(mr[:, 1] - ms[:, 1], mr[:, 2] - ms[:, 2]),
        np.abs(mr[:, 0] - ms[:, 0]),
        np.sqrt(((mr[:, 3:6] - ms[:, 3:6]) ** 2).sum(axis=1)),
        mr[:, 3] + ms[:, 3],
        found.edge[:, 1] / length,
        length / np.maximum(np.minimum(r[:, 7], s[:, 7]), 1.0),
        found.edge[:, 2] / length,
        np.asarray(step, np.float64),
        np.hypot(mr[:, 1], mr[:, 2]) + np.hypot(ms[:, 1], ms[:, 2]),
        np.log(np.maximum(np.minimum(r[:, 0], s[:, 0]), 1.0) / total),
    ])


def odds(found: np.ndarray) -> np.ndarray:
    """线索 → 是两样东西的把握（0–1）。"""
    z = np.clip(np.asarray(found, np.float64) @ np.asarray(WEIGHTS) + BIAS, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def mark(boundaries: list, labels: np.ndarray, paint: np.ndarray, base: Fields, ink: np.ndarray | None) -> dict:
    """在提取信息的边界上记「两侧是两样东西」的把握（原地修改）：apart 为把握，apart_px 为它乘边界的像素对数
    （几段边界并成一段时可以直接相加）。绘制层的去无边色块和配色用它（palette 的 pal_apart），提取本身不看。
    返回累计量本身（node、pairs、edge，edge 末列是贴边色差 × 边界长度），重绘概括（redraw.py）接着合并时用。"""
    found = table(labels, base, ink)
    step = steps(found, labels, paint)
    p = odds(features(found, step))
    known = {(int(a), int(b)): (float(v), float(n)) for (a, b), v, n in zip(found.pairs, p, found.edge[:, 0])}
    for item in boundaries:
        value, length = known.get((min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"]))), (0.0, 0.0))
        item["apart"] = round(value, 4)
        item["apart_px"] = value * float(item.get("edge_px", length))
    return {"node": found.node.astype(np.float32), "pairs": found.pairs.astype(np.int32),
            "edge": np.column_stack([found.edge, step * found.edge[:, 0]]).astype(np.float32)}


class Tracker:
    """合并过程中的累计量：每块一个列表（同 Table.node 的列），每对相邻块的边界量由调用方保管、问的时候传进来。
    用普通浮点数而不是 numpy 数组：一次只算一对，逐个元素取 numpy 数组比算本身还慢。"""

    def __init__(self, found: Table):
        self.node = found.node.tolist()
        self.total = max(float(found.node[:, 0].sum()), 1.0)

    def unite(self, keep: int, gone: int, length: float) -> None:
        """gone 并进 keep；length 是两块之间的边界长度（并完就不再是边界）。"""
        a, b = self.node[keep], self.node[gone]
        self.node[keep] = [x + y for x, y in zip(a, b)]
        self.node[keep][7] -= 2.0 * length

    def odds(self, r: int, s: int, length: float, lined: float, clear: float, step: float) -> float:
        """两块是两样东西的把握：length 边界长度，lined 其中压线的长度，clear 其中有明显边的长度，step 贴边色差。"""
        a, b = self.node[r], self.node[s]
        na, nb = max(a[0], 1.0), max(b[0], 1.0)
        a1, a2, b1, b2 = a[2] / na, a[3] / na, b[2] / nb, b[3] / nb
        t1, t2, t3 = a[4] / na - b[4] / nb, a[5] / na - b[5] / nb, a[6] / na - b[6] / nb
        size = max(length, 1.0)
        w = WEIGHTS
        z = (BIAS
             + w[0] * math.hypot(a1 - b1, a2 - b2)
             + w[1] * abs(a[1] / na - b[1] / nb)
             + w[2] * math.sqrt(t1 * t1 + t2 * t2 + t3 * t3)
             + w[3] * (a[4] / na + b[4] / nb)
             + w[4] * lined / size
             + w[5] * size / max(min(a[7], b[7]), 1.0)
             + w[6] * clear / size
             + w[7] * step
             + w[8] * (math.hypot(a1, a2) + math.hypot(b1, b2))
             + w[9] * math.log(min(na, nb) / self.total))
        return 1.0 / (1.0 + math.exp(-min(max(z, -60.0), 60.0)))

    def clues(self, r: int, s: int, length: float, lined: float, clear: float, step: float) -> tuple[float, ...]:
        """odds 用的十条线索本身（顺序同 NAMES）：再加别的线索一起判断时用（zones.py）。"""
        a, b = self.node[r], self.node[s]
        na, nb = max(a[0], 1.0), max(b[0], 1.0)
        a1, a2, b1, b2 = a[2] / na, a[3] / na, b[2] / nb, b[3] / nb
        t1, t2, t3 = a[4] / na - b[4] / nb, a[5] / na - b[5] / nb, a[6] / na - b[6] / nb
        size = max(length, 1.0)
        return (math.hypot(a1 - b1, a2 - b2), abs(a[1] / na - b[1] / nb), math.sqrt(t1 * t1 + t2 * t2 + t3 * t3), a[4] / na + b[4] / nb,
                lined / size, size / max(min(a[7], b[7]), 1.0), clear / size, step, math.hypot(a1, a2) + math.hypot(b1, b2), math.log(min(na, nb) / self.total))
