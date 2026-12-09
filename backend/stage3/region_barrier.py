"""Recover continuous material boundaries before merging tone cells."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import watershed


def _blur(values: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(values, (0, 0), sigma)


def _gradients(lab: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    blurred = _blur(lab, sigma)
    # Scale-normalized derivative: its response at a step is independent of sigma.
    scale = np.sqrt(2.0 * np.pi) * sigma / 2.0
    return (
        cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=1, scale=scale),
        cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=1, scale=scale),
    )


def evidence(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find locally coherent, cross-scale OKLab steps."""
    scale = max(lab.shape[:2]) / 512.0
    weighted = lab * np.float32([0.75, 1.6, 1.6])
    fine_x, fine_y = _gradients(weighted, max(0.75, 1.3 * scale))
    coarse_x, coarse_y = _gradients(weighted, max(2.1, 4.0 * scale))
    xx = _blur((fine_x * fine_x).sum(axis=2), 3.0 * scale)
    xy = _blur((fine_x * fine_y).sum(axis=2), 3.0 * scale)
    yy = _blur((fine_y * fine_y).sum(axis=2), 3.0 * scale)
    coherence = np.hypot(xx - yy, 2.0 * xy) / (xx + yy + 1e-9)
    fine = np.sqrt((fine_x**2 + fine_y**2).sum(axis=2))
    coarse = np.sqrt((coarse_x**2 + coarse_y**2).sum(axis=2))
    alignment = (fine_x * coarse_x + fine_y * coarse_y).sum(axis=2) / (fine * coarse + 1e-8)
    persistence = np.clip((fine / (coarse + 1e-6) - 0.44) / 0.40, 0.0, 1.0)
    step = fine * persistence * np.clip(alignment, 0.0, 1.0) * coherence**0.7
    # For neutral multiplicative shading, both L and chroma scale together.
    # Subtract this component of the chroma derivative before protecting a step.
    base = _blur(weighted, max(0.75, 1.3 * scale))
    chroma_direction = base[..., 1:] / np.maximum(base[..., :1], 0.12)
    material_x = fine_x[..., 1:] - chroma_direction * fine_x[..., :1]
    material_y = fine_y[..., 1:] - chroma_direction * fine_y[..., :1]
    chroma = np.sqrt((material_x**2 + material_y**2).sum(axis=2))
    return step, chroma


def basins(energy: np.ndarray, threshold: float) -> np.ndarray:
    """Flood from connected interiors wide enough to qualify as shape seeds."""
    scale = max(energy.shape) / 512.0
    blocked = (energy > threshold).astype(np.uint8)
    size = 2 * max(1, round(scale * 1.3)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    blocked = cv2.morphologyEx(blocked, cv2.MORPH_CLOSE, kernel)
    interior = cv2.distanceTransform(1 - blocked, cv2.DIST_L2, 5) > 4.0 * scale
    _, markers, stats, _ = cv2.connectedComponentsWithStats(interior.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] > 0.00055 * energy.size
    keep[0] = False
    markers[~keep[markers]] = 0
    return watershed(energy, markers)


def overlay(cells: np.ndarray, lab: np.ndarray, threshold: float) -> tuple[np.ndarray, tuple | None]:
    """Intersect tone cells with significant watershed basins and return supported edges."""
    energy, chroma = evidence(lab)
    labels = basins(energy, threshold)
    count = int(labels.max()) + 1
    if count <= 2:
        return cells, None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    near = cv2.dilate(np.minimum(energy, chroma), kernel)
    samples = []
    for first, second, e1, e2 in (
        (labels[:, :-1], labels[:, 1:], near[:, :-1], near[:, 1:]),
        (labels[:-1, :], labels[1:, :], near[:-1, :], near[1:, :]),
    ):
        edge = first != second
        a, b = first[edge], second[edge]
        key = np.minimum(a, b).astype(np.int64) * count + np.maximum(a, b)
        supported = np.maximum(e1[edge], e2[edge]) >= threshold
        samples.append((edge, key, supported))
    if not any(key.size for _, key, _ in samples):
        return cells, None
    keys, inverse = np.unique(np.concatenate([key for _, key, _ in samples]), return_inverse=True)
    lengths = np.bincount(inverse)
    hits = np.bincount(inverse, weights=np.concatenate([hits for _, _, hits in samples]))
    keep = hits >= np.maximum(12, 0.76 * lengths)
    if not keep.any():
        return cells, None

    active = np.zeros(count, dtype=bool)
    active[keys[keep] // count] = True
    active[keys[keep] % count] = True
    labels[~active[labels]] = 0
    boundary = []
    offset = 0
    for edge, key, _ in samples:
        side = np.zeros(edge.shape, dtype=bool)
        side[edge] = keep[inverse[offset : offset + key.size]]
        offset += key.size
        boundary.append(side)
    return cells.astype(np.int64) * count + labels, tuple(boundary)
