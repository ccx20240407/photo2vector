"""Reconstruct a few existing large fills as connected, source-supported tone groups."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.ndimage import find_objects
from skimage.filters import threshold_multiotsu

from stage3.material import lab_to_hex
from stage3.paperstack import _vectorize_contour


@dataclass(frozen=True)
class Proposal:
    parent: int
    box: tuple
    classes: np.ndarray
    colors: np.ndarray
    score: float
    support: float
    gain: float


def _box_support(classes: np.ndarray, own: np.ndarray, edges: tuple) -> float:
    supported = boundary = 0
    for a, b, magnitude, localization in (
        (np.s_[:, :-1], np.s_[:, 1:], *edges[0]),
        (np.s_[:-1, :], np.s_[1:, :], *edges[1]),
    ):
        seam = own[a] & own[b] & (classes[a] != classes[b])
        boundary += np.count_nonzero(seam)
        supported += np.count_nonzero(seam & (magnitude >= 0.021) & (localization >= 0.56))
    return float(supported / max(boundary, 1))


def _step_fields(source: np.ndarray) -> tuple:
    """A smooth ramp doubles in contrast across a doubled baseline; a step doesn't."""
    shape = source.shape[:2]
    out = []
    for axis, trim in ((1, np.s_[:, :-1]), (0, np.s_[:-1, :])):
        n = shape[axis]
        center = np.arange(n)
        short = np.linalg.norm(
            np.take(source, np.maximum(center - 2, 0), axis=axis)
            - np.take(source, np.minimum(center + 3, n - 1), axis=axis), axis=2)
        long = np.linalg.norm(
            np.take(source, np.maximum(center - 5, 0), axis=axis)
            - np.take(source, np.minimum(center + 6, n - 1), axis=axis), axis=2)
        out.append((short[trim], (short / np.maximum(long, 0.015))[trim]))
    return tuple(out)


def _edge_window(edges: tuple, box: tuple) -> tuple:
    y, x = box
    return tuple(tuple(a[sl] for a in field) for field, sl in zip(
        edges, (np.s_[y, x.start:x.stop - 1], np.s_[y.start:y.stop - 1, x])))


def _subregions(field: np.ndarray, own: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    classes = np.searchsorted(cuts, field).astype(np.uint8)
    # Remove little islands in each threshold set before measuring connectedness,
    # with no interpolation across the parent's silhouette.
    for bound in range(1, len(cuts) + 1):
        mask = (classes >= bound).astype(np.uint8)
        mask[~own] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        classes[own & (classes >= bound) & (cleaned == 0)] = bound - 1
    return classes


def _keep_major_pieces(classes: np.ndarray, own: np.ndarray, count: int) -> np.ndarray | None:
    """Assign disconnected threshold fragments to the parent paper."""
    areas = np.bincount(classes[own], minlength=count)
    main = int(areas.argmax())
    coherent = np.full(classes.shape, main, np.uint8)
    for index, area in enumerate(areas):
        if index == main:
            continue
        mask = (own & (classes == index)).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if len(stats) <= 1:
            return None
        component = int(1 + stats[1:, cv2.CC_STAT_AREA].argmax())
        if stats[component, cv2.CC_STAT_AREA] < 0.65 * area:
            return None
        coherent[labels == component] = index
    return coherent


def _coarse_field(field: np.ndarray, own: np.ndarray, sigma: float) -> np.ndarray:
    weight = own.astype(np.float32)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma)
    smooth = cv2.GaussianBlur(field * weight[..., None], (0, 0), sigma)
    return smooth / np.maximum(mass[..., None], 0.001)


def _candidate_thresholds(values: np.ndarray):
    for quantiles in ((28,), (43,), (57,), (71,), (28, 66)):
        yield np.percentile(values, quantiles)
    for groups in (2, 3):
        try:
            seed = threshold_multiotsu(values, classes=groups, nbins=48)
        except ValueError:
            continue
        membership = np.searchsorted(seed, values)
        populations = [values[membership == index] for index in range(groups)]
        if all(part.size for part in populations):
            centers = np.array([np.median(part) for part in populations])
            yield (centers[:-1] + centers[1:]) / 2.0


def _try_partition(parent: int, box: tuple, field: np.ndarray, cuts: np.ndarray, own: np.ndarray,
                   target: np.ndarray, edges: tuple, low_error: float, flat_error: float,
                   area_floor: int, saliency: float) -> Proposal | None:
    classes = _keep_major_pieces(_subregions(field, own, cuts), own, len(cuts) + 1)
    if classes is None:
        return None
    parts = [own & (classes == index) for index in range(len(cuts) + 1)]
    if any(np.count_nonzero(part) < area_floor for part in parts):
        return None
    seam_length = sum(np.count_nonzero(own[a] & own[b] & (classes[a] != classes[b])) for a, b in
                      ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])))
    if seam_length > 8 * sum(math.sqrt(float(part.sum())) for part in parts[1:]):
        return None
    support = _box_support(classes, own, edges)
    if support < 0.28:
        return None
    colors = np.stack([target[part].mean(axis=0) for part in parts])
    if np.linalg.norm(np.diff(colors, axis=0), axis=1).min() < 0.040:
        return None
    fit_error = sum(float(((target[part] - color) ** 2).sum()) for part, color in zip(parts, colors))
    gain = flat_error - fit_error
    if gain < 0.16 * flat_error:
        return None
    score = (gain + 0.20 * max(low_error - fit_error, 0.0)) * (0.45 + 0.55 * support) * (0.15 + 0.85 * saliency)
    # Charge for an additional flat colour rather than preferring k=3 by construction.
    score -= 0.18 * area_floor * (len(cuts) - 1) * 0.040**2
    return Proposal(parent, box, classes, colors, score, support, gain)


def propose(labels: np.ndarray, source: np.ndarray, fills: np.ndarray, saliency: np.ndarray,
            groups: int) -> tuple[np.ndarray, list[Proposal]]:
    height, width = labels.shape
    factor = min(1.0, 384 / max(height, width))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    small_labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST_EXACT)
    raw = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    support_source = cv2.GaussianBlur(raw, (0, 0), 1.25)
    guide = cv2.bilateralFilter(support_source, 13, 0.06, 5)
    edges = _step_fields(support_source)
    areas = np.bincount(small_labels.ravel(), minlength=len(fills))
    min_part = max(64, round(small_labels.size * 0.0013))
    proposals = []
    for parent, box in enumerate(find_objects(small_labels + 1)):
        if box is None or areas[parent] < 3 * min_part or saliency[parent] < 0.12:
            continue
        own = small_labels[box] == parent
        target = support_source[box]
        field = guide[box]
        values = field[own]
        if np.mean(np.linalg.norm(raw[box][own] - target[own], axis=1)) > 0.030:
            continue
        if np.linalg.norm(np.percentile(values, 90, axis=0) - np.percentile(values, 10, axis=0)) < 0.058:
            continue
        target_points = target[own]
        oracle_error = float(((target_points - target_points.mean(axis=0)) ** 2).sum())
        old_error = float(((target_points - fills[parent]) ** 2).sum())
        if oracle_error < 0.0009 * len(values):
            continue
        _, axes = np.linalg.eigh(np.cov(values, rowvar=False))
        coarse = _coarse_field(field, own, np.clip(0.105 * math.sqrt(len(values)), 3.0, 10.0))
        smooth = 0.32 * field + 0.68 * coarse
        planes = (field[..., 0], field @ axes[:, -1], smooth[..., 0], smooth @ axes[:, -1])
        local_edges = _edge_window(edges, box)
        best = None
        for plane in planes:
            for cuts in _candidate_thresholds(plane[own]):
                if np.any(np.diff(cuts) < 0.025):
                    continue
                found = _try_partition(parent, box, plane, cuts, own, target, local_edges, old_error,
                                       oracle_error, max(min_part, int(0.13 * len(values))), float(saliency[parent]))
                if found is not None and (best is None or found.score > best.score):
                    best = found
        if best is not None:
            proposals.append(best)
    proposals.sort(key=lambda item: (-item.score, item.parent))
    return small_labels, proposals[:groups]


def paint_groups(shapes: list[dict], partition: dict, source: np.ndarray, size: tuple[int, int],
                 budget: int) -> tuple[list[dict], list[dict]]:
    """Layer child fills immediately above their existing parent, below coverings."""
    labels = partition["labels"]
    count = len(partition["fill"])
    regions = [shape["region"] for shape in shapes]
    counts = np.bincount(regions, minlength=count)
    subject = np.zeros(count, bool)
    for shape in shapes:
        if shape["group"] != "bg":
            subject[shape["region"]] = True
    saliency = np.where((counts == 1) & subject, partition["saliency"], 0.0)
    coarse, proposals = propose(labels, source, partition["fill"], saliency, budget)
    selected = {proposal.parent: proposal for proposal in proposals}
    result, notes = [], []
    serial = max((shape["id"] for shape in shapes), default=-1) + 1
    scale = (size[0] / coarse.shape[1], size[1] / coarse.shape[0])
    for parent in shapes:
        proposal = selected.get(parent["region"])
        result.append(parent)
        if proposal is None:
            continue
        y, x = proposal.box
        own = coarse[proposal.box] == proposal.parent
        areas = np.bincount(proposal.classes[own], minlength=len(proposal.colors))
        main = int(areas.argmax())
        additions = []
        for index, color in enumerate(proposal.colors):
            if index == main:
                continue
            piece = (proposal.classes == index) & own
            # Extend at existing borders, where the original parent path clips the insert.
            # This preserves the shared silhouette and keeps its fitted curves untouched.
            outside = (cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~own
            mask = (piece | outside).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE,
                                           offset=(x.start, y.start))
            contours = [ring.reshape(-1, 2).astype(np.float32) for ring in contours
                        if abs(cv2.contourArea(ring)) >= 14]
            for tolerance in (3.3, 5.0, 7.0, 9.0):
                commands, anchors = [], []
                for ring in contours:
                    fit, points = _vectorize_contour(ring, tolerance, scale)
                    commands.extend(fit)
                    anchors.extend(points)
                anchor_count = sum(command["op"] in {"L", "C"} for command in commands)
                if anchor_count <= 64:
                    break
            if not commands or anchor_count > 64:
                break
            additions.append({**parent, "id": serial, "commands": commands, "anchors": anchors,
                              "fill": lab_to_hex(color), "clip_id": parent["id"], "clip_commands": parent["commands"]})
            serial += 1
        if len(additions) + 1 != len(proposal.colors):
            continue
        result[-1] = {**parent, "fill": lab_to_hex(proposal.colors[main])}
        result.extend(additions)
        notes.append({"parent": proposal.parent, "pieces": len(proposal.colors),
                      "gain": round(proposal.gain, 4), "support": round(proposal.support, 4)})
    return result, notes
