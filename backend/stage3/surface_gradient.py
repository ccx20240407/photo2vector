"""Fit editable illumination ramps to groups of smooth neighbouring surfaces."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import find_objects

from stage3.edge_routing import lab_to_hex


def _samples(region, lab, labels, box, kernel, stride, scale):
    if box is None:
        return None
    mask = (labels[box] == region).astype(np.uint8)
    inner = cv2.erode(mask, kernel).astype(bool)
    y, x = np.nonzero(inner[::stride, ::stride])
    if x.size < 96:
        return None
    y, x = y*stride + box[0].start, x*stride + box[1].start
    return (np.column_stack([x, y]) + 0.5) * scale, lab[y, x].astype(np.float64)


def _fit(xy, src, baseline):
    center = xy.mean(axis=0)
    local = xy - center
    colour = src.mean(axis=0)
    signal = src[:, 0] - colour[0]
    if not 0.020 < np.std(signal) < 0.14:
        return None
    coeff, _, _, _ = np.linalg.lstsq(local, signal, rcond=None)
    projected = local @ coeff
    if np.mean((projected-signal)**2) > 0.50 * np.mean(signal**2):
        return None
    low, high = np.percentile(projected, [2, 98])
    if high - low < 0.045:
        return None
    slopes = ((src-colour) * projected[:, None]).sum(axis=0) / np.sum(projected**2)
    errors = (src - (colour + np.clip(projected, low, high)[:, None] * slopes))**2
    old_error = np.sum((src-baseline)**2, axis=1)
    new_error = errors.sum(axis=1)
    if new_error.mean() > old_error.mean() * 0.80:
        return None
    # Quantized source colours at each endpoint avoid hue extrapolation in deep shadows.
    first = lab_to_hex(colour + slopes*low)
    last = lab_to_hex(colour + slopes*high)
    if first == last:
        return None
    p, q = (center + a*coeff / (coeff @ coeff) for a in (low, high))
    return float(np.sum(old_error-new_error)), (p.tolist(), q.tolist(), first, last)


def add(shapes, partition, lab, size, cap):
    labels = partition["labels"]
    height, width = labels.shape
    long = max(height, width)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    stride = max(1, long // 192)
    areas = np.bincount(labels.ravel(), minlength=len(partition["fill"]))
    boxes = find_objects(labels + 1, max_label=len(areas))
    scale = np.array([size[0] / width, size[1] / height])
    data = {}
    for shape in shapes:
        region = shape["region"]
        if region in data or areas[region] / labels.size < 0.018:
            continue
        sample = _samples(region, lab, labels, boxes[region], kernel, stride, scale)
        if sample is not None:
            data[region] = sample
    linked = {i: set() for i in data}
    boundaries = (partition.get("extraction") or {}).get("boundaries", [])
    for edge in boundaries:
        a, b = int(edge["a"]), int(edge["b"])
        if a not in data or b not in data or a == b:
            continue
        if edge.get("support", 1.0) > 0.35 or edge.get("edge_px", 0) < 0.035*long:
            continue
        linked[a].add(b)
        linked[b].add(a)
    groups = {(a,) for a in data}
    groups |= {tuple(sorted((a,b))) for a, others in linked.items() for b in others}
    groups |= {tuple(sorted((a,b,c))) for a, others in linked.items() for b,c in combinations(others, 2)}
    proposals = []
    for regions in sorted(groups):
        xy = np.concatenate([data[i][0] for i in regions])
        src = np.concatenate([data[i][1] for i in regions])
        base = np.concatenate([np.broadcast_to(partition["fill"][i], data[i][1].shape) for i in regions])
        result = _fit(xy, src, base)
        if result:
            score, ramp = result
            proposals.append((score, regions, ramp))
    chosen = {}
    accepted = 0
    for _, regions, ramp in sorted(proposals, key=lambda item: (-len(item[1]), -item[0])):
        if any(i in chosen for i in regions):
            continue
        for i in regions:
            chosen[i] = (regions[0], ramp)
        accepted += 1
        if accepted >= cap:
            break
    result = []
    for shape in shapes:
        entry = chosen.get(shape["region"])
        result.append(shape if entry is None else dict(shape, gradient_id=entry[0], gradient=entry[1]))
    return result
