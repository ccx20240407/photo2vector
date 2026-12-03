"""paperstack 几何缺陷回归：洞内孤儿认父（2-A 之一）、轮廓拟合首顶点定位（2-A 之二）。"""

import cv2
import numpy as np

from stage3 import paperstack as ps
from stage3.edge_routing import _flatten

# 标签：0 背景，1 环形区域 A，2/3 是 A 的洞里并排的 B、C
BG, RING, B, C = 0, 1, 2, 3
SIDE = 48


def _ring_label_map() -> np.ndarray:
    labels = np.full((SIDE, SIDE), BG, np.int32)
    labels[8:40, 8:40] = RING
    labels[16:32, 16:24] = B
    labels[16:32, 24:32] = C
    return labels


def _partition(labels: np.ndarray) -> dict:
    colors = ["#202020", "#e0e0e0", "#ff0000", "#00ff00"]
    area = np.bincount(labels.ravel(), minlength=len(colors)).astype(np.float64)
    # 背景与 B、C 为非前景（先画），A 为前景底座（后画）：不修复时 A 的实心剪影会盖住 B、C
    return {
        "labels": labels,
        "area": area,
        "saliency": np.array([0.0, 0.9, 0.0, 0.0]),
        "chroma": np.array([0.0, 0.0, 0.2, 0.2]),
        "hex": colors,
    }


def test_parents_enclosed_orphans_get_encloser():
    labels = _ring_label_map()
    area = np.bincount(labels.ravel()).astype(np.float64)
    parent, *_ = ps._parents(labels, area)
    assert parent[B] == RING
    assert parent[C] == RING


def test_enclosed_regions_survive_later_drawn_encloser():
    labels = _ring_label_map()
    shapes, ground, _stats = ps.build_shapes(_partition(labels), 2.8, (SIDE, SIDE))
    canvas, _cover = ps.rasterize(shapes, [], (SIDE, SIDE), ground, draw_strokes=False)
    assert tuple(canvas[24, 20]) == (255, 0, 0)  # B 中心
    assert tuple(canvas[24, 28]) == (0, 255, 0)  # C 中心
    assert tuple(canvas[12, 12]) == (224, 224, 224)  # 环本身仍在


def _dense_rect(x0, y0, x1, y1, start_x):
    """顺时针稠密闭合轮廓（1 px 间隔），起点在上边中间 (start_x, y0)。"""
    pts = []
    pts += [(x, y0) for x in range(x0, x1)]
    pts += [(x1, y) for y in range(y0, y1)]
    pts += [(x, y1) for x in range(x1, x0, -1)]
    pts += [(x0, y) for y in range(y1, y0, -1)]
    k = pts.index((start_x, y0))
    return np.array(pts[k:] + pts[:k], np.float32)


def test_nearest_forward_first_vertex_found_globally():
    pts = _dense_rect(0, 0, 40, 20, start_x=20)
    # approxPolyDP 式输出：首顶点是远离 pts[0]=(20,0) 的角 (0,20)
    approx = np.array([[0, 20], [0, 0], [40, 0], [40, 20]], np.float32)
    indices = ps._nearest_forward(pts, approx)
    assert len(indices) == 4
    for vertex, index in zip(approx, indices):
        assert np.hypot(*(pts[index] - vertex)) <= 1.5


def test_fit_fast_keeps_corner_when_start_is_mid_edge():
    pts = _dense_rect(0, 0, 40, 20, start_x=20)
    commands, _anchors = ps._fit_fast(pts, 2.8)
    assert commands
    poly = np.round(_flatten(commands, 0.5)).astype(np.int32)
    mask = np.zeros((30, 50), np.uint8)
    cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 1)
    truth = np.zeros((30, 50), np.uint8)
    cv2.rectangle(truth, (0, 0), (40, 20), 1, -1)
    assert int(mask.sum()) >= 0.995 * int(truth.sum())  # 修复前约 0.976
    # 四个真实角都被覆盖
    for x, y in ((0, 0), (40, 0), (0, 20), (40, 20)):
        assert mask[max(y - 1, 0) : y + 1, max(x - 1, 0) : x + 1].any()
