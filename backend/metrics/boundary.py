"""边界覆盖：阶段一线稿骨架 vs 色块边界 / 描边像素，距离变换算召回和精确。"""

from __future__ import annotations

import cv2
import numpy as np

from metrics.color import delta_e, to_lab

# 与阶段二默认 mask_threshold 一致：墨线强度 ≥ 0.32 视为线。
INK_THRESHOLD = 0.32
# 相邻像素 OKLab 色差超过它才算"不同填充"，只用来滤掉渲染取整，不滤真实色块边。
FILL_EDGE_DE = 0.02


def tolerance(size: tuple[int, int]) -> float:
    return max(2.0, 0.003 * float(max(size)))


def tight_tolerance(size: tuple[int, int]) -> float:
    return max(1.5, 0.002 * float(max(size)))


def thin(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.ascontiguousarray(mask.astype(np.uint8) * 255)
    if not np.any(mask_u8):
        return np.zeros(mask.shape, bool)
    return cv2.ximgproc.thinning(mask_u8, cv2.ximgproc.THINNING_ZHANGSUEN) > 0


def ink_skeleton(ink: np.ndarray, size: tuple[int, int], threshold: float = INK_THRESHOLD) -> np.ndarray:
    """阶段一软墨线（任意分辨率）→ 画布尺寸二值 → 单像素骨架。"""
    field = np.nan_to_num(np.asarray(ink, dtype=np.float32), nan=0.0)
    width, height = int(size[0]), int(size[1])
    if field.shape[1] != width or field.shape[0] != height:
        field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
    return thin(field >= float(threshold))


def fill_boundaries(crisp_rgb: np.ndarray, min_de: float = FILL_EDGE_DE) -> np.ndarray:
    """无抗锯齿色块渲染中，与右邻或下邻颜色不同的像素（单像素宽）。"""
    lab = to_lab(crisp_rgb)
    edge = np.zeros(lab.shape[:2], bool)
    right = delta_e(lab[:, :-1], lab[:, 1:]) > min_de
    down = delta_e(lab[:-1], lab[1:]) > min_de
    edge[:, :-1] |= right
    edge[:-1] |= down
    return edge


def stroke_pixels(crisp_full: np.ndarray, crisp_shapes: np.ndarray, min_de: float = FILL_EDGE_DE) -> np.ndarray:
    """完整渲染与去线渲染不同的像素即描边覆盖处，再细化到中心线。"""
    differs = delta_e(to_lab(crisp_full), to_lab(crisp_shapes)) > min_de
    return thin(differs)


def recall_precision(reference: np.ndarray, candidate: np.ndarray, tau: float) -> dict:
    ref_n = int(np.count_nonzero(reference))
    cand_n = int(np.count_nonzero(candidate))
    recall = _hit_ratio(reference, candidate, tau) if ref_n else 0.0
    precision = _hit_ratio(candidate, reference, tau) if cand_n else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
    return {
        "recall": round(float(recall), 5),
        "precision": round(float(precision), 5),
        "f1": round(float(f1), 5),
        "ref_px": ref_n,
        "cand_px": cand_n,
    }


def _hit_ratio(source: np.ndarray, target: np.ndarray, tau: float) -> float:
    """source 像素里，离最近 target 像素不超过 tau 的比例。"""
    if not np.any(target):
        return 0.0
    free = np.where(target, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(np.count_nonzero(dist[source] <= tau)) / float(max(np.count_nonzero(source), 1))
