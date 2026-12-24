"""粘连指标：一块颜色有没有横跨两样东西（大腿和地面、长袍和暗背景），小东西有没有被邻居吞掉。

色差、边界这两类指标看不出「胳膊和墙涂成了一块」：两边颜色本来就接近，并在一起色差几乎不变。这里换一把尺子：
先在只看色块的渲染里找出看上去连成一片的同一种颜色，再对着事先画好的物体图，看每一片跨了几样东西。

物体图（samples/objects/<样张 id>.png）和手标的「这两处不是一样东西」（samples/objects/pairs.json）是离线做好、随样张
入库的静态数据，来历见 samples/objects/README.md。这里只读图，不跑任何模型，也不碰阶段三的内部结构。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from metrics.boundary import FILL_EDGE_DE
from metrics.color import delta_e, to_lab

OBJECTS_DIR = Path(__file__).resolve().parents[2] / "samples" / "objects"

MARGIN = 3  # 物体图上离分界线这么近的像素不算：两边的轮廓都会差一两个像素（物体图长边 512）
MIN_OBJECT = 0.002  # 只统计占画面 0.2% 以上的东西
OWN_HALF = 0.5  # 一样东西至少一半面积落在「以它为主」的色块里，才算画出来了


def blocks(crisp_rgb: np.ndarray, size: tuple[int, int] | None = None, min_de: float = FILL_EDGE_DE) -> np.ndarray:
    """无抗锯齿渲染里看上去连成一片的同一种颜色：相邻像素色差不超过 min_de 就算一片（四连通）。返回 0..n-1 的标签图。"""
    rgb = np.asarray(crisp_rgb)
    if size is not None and (rgb.shape[1], rgb.shape[0]) != tuple(size):
        rgb = cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_NEAREST)
    lab = to_lab(rgb)
    index = np.arange(lab.shape[0] * lab.shape[1]).reshape(lab.shape[:2])
    right = delta_e(lab[:, :-1], lab[:, 1:]) <= min_de
    down = delta_e(lab[:-1], lab[1:]) <= min_de
    a = np.concatenate([index[:, :-1][right], index[:-1][down]])
    b = np.concatenate([index[:, 1:][right], index[1:][down]])
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(index.size, index.size))
    return connected_components(graph, directed=False)[1].reshape(lab.shape[:2])


def interior(reference: np.ndarray, margin: int = MARGIN) -> np.ndarray:
    """物体图里可以拿来量的像素：标了东西（> 0），且离分界线超过 margin。"""
    ref = np.asarray(reference)
    edge = np.zeros(ref.shape, np.uint8)
    across, down = ref[:, 1:] != ref[:, :-1], ref[1:] != ref[:-1]
    edge[:, 1:] |= across
    edge[:, :-1] |= across
    edge[1:] |= down
    edge[:-1] |= down
    return (cv2.dilate(edge, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) == 0) & (ref > 0)


def stick(labels: np.ndarray, reference: np.ndarray) -> dict:
    """色块标签图对物体图：

    stuck 粘连：每片颜色归给它占得最多的那样东西，落在别的东西上的面积占比；
    lost  丢失：一多半面积都被别人的色块盖住、没有自己色块的东西，占东西总数的比例；
    whole 整块：每样东西里最大的一片占它自己面积的比例（按面积加权）。只靠切碎来降低粘连，它会跟着变低。"""
    ref = np.asarray(reference).astype(np.int64)
    ok = interior(ref)
    if labels.shape != ref.shape or not np.any(ok):
        raise ValueError("色块图和物体图大小不同，或物体图是空的")
    _, block = np.unique(labels[ok], return_inverse=True)
    thing = ref[ok]
    count = int(ref.max()) + 1  # 太细的东西可能没有离边界够远的像素，编号仍要占位
    table = np.bincount(block * count + thing, minlength=(int(block.max()) + 1) * count).reshape(-1, count)
    owner = table.argmax(axis=1)
    own = np.zeros(count)
    np.add.at(own, owner, table[np.arange(len(table)), owner])
    area = table.sum(axis=0).astype(np.float64)
    full = np.bincount(ref.ravel(), minlength=count)
    seen = (area > 0) & (full >= MIN_OBJECT * ref.size)
    seen[0] = False
    return {
        "stuck": round(1.0 - float(own.sum() / area.sum()), 5),
        "lost": round(float(np.mean(own[seen] < OWN_HALF * area[seen])) if seen.any() else 0.0, 5),
        "whole": round(float(table.max(axis=0).sum() / area.sum()), 5),
        "things": int(seen.sum()),
    }


def polygon_mask(shape: tuple[int, int], polygons: list) -> np.ndarray:
    """相对坐标的多边形（一个或多个）→ 布尔图。"""
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    for points in polygons:
        scaled = np.asarray(points, np.float64) * [width, height]
        cv2.fillPoly(mask, [np.round(scaled).astype(np.int32)], 1)
    return mask > 0


def shared(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """甲、乙两处同色成片的程度：每片颜色在两处各占多少，取小的相加。0 = 完全分开，1 = 完全涂成了一块。"""
    count = int(labels.max()) + 1
    in_a = np.bincount(labels[a], minlength=count) / max(int(a.sum()), 1)
    in_b = np.bincount(labels[b], minlength=count) / max(int(b.sum()), 1)
    return float(np.minimum(in_a, in_b).sum())


@lru_cache(maxsize=1)
def _pairs() -> dict:
    path = OBJECTS_DIR / "pairs.json"
    out: dict[str, list] = {}
    if path.exists():
        for item in json.loads(path.read_text(encoding="utf-8"))["pairs"]:
            out.setdefault(item["sample"], []).append(item)
    return out


def load(sample_id: str) -> dict | None:
    """样张的参照：{"map": 物体图, "pairs": 手标对}；没有就返回 None。"""
    path = OBJECTS_DIR / f"{sample_id}.png"
    if not path.exists():
        return None
    return {"map": np.asarray(Image.open(path)).astype(np.int32), "pairs": _pairs().get(sample_id, [])}


def score(crisp_shapes: np.ndarray, crisp_full: np.ndarray, reference: dict) -> dict:
    """shapes 只看色块，full 含线条（线把同色的两块隔开也算分开）；pairs 是手标对，只看色块。"""
    ref = reference["map"]
    size = (ref.shape[1], ref.shape[0])
    fills = blocks(crisp_shapes, size)
    out = {"shapes": stick(fills, ref), "full": stick(blocks(crisp_full, size), ref)}
    if reference.get("pairs"):
        each = {p["name"]: round(shared(fills, polygon_mask(ref.shape, [p["a"]]), polygon_mask(ref.shape, p["b"])), 4)
                for p in reference["pairs"]}
        out["pairs"] = each
        out["pairs_mean"] = round(float(np.mean(list(each.values()))), 5)
    return out
