"""阶段二矢量笔画的连续性：只读 vector_data["paths"] 里的 commands / closed。"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from metrics.boundary import recall_precision, tight_tolerance, tolerance

LONG_FRAC = 0.05


def sample_commands(commands: list[dict], step: float = 1.0) -> list[np.ndarray]:
    """M / L / C / Z 采样成折线，每个子路径一条。"""
    polys: list[list[np.ndarray]] = []
    cur = None
    start = None
    for cmd in commands:
        op = cmd.get("op")
        if op == "M":
            cur = np.asarray(cmd["p"], np.float64)
            start = cur
            polys.append([cur[None, :]])
        elif op == "L" and cur is not None:
            end = np.asarray(cmd["p"], np.float64)
            polys[-1].append(_line(cur, end, step))
            cur = end
        elif op == "C" and cur is not None:
            end = np.asarray(cmd["p"], np.float64)
            h1 = np.asarray(cmd["h1"], np.float64)
            h2 = np.asarray(cmd["h2"], np.float64)
            hull = np.linalg.norm(h1 - cur) + np.linalg.norm(h2 - h1) + np.linalg.norm(end - h2)
            count = max(2, int(np.ceil(hull / step)) + 1)
            t = np.linspace(0.0, 1.0, count)[1:, None]
            mt = 1.0 - t
            pts = mt**3 * cur + 3 * mt * mt * t * h1 + 3 * mt * t * t * h2 + t**3 * end
            polys[-1].append(pts)
            cur = end
        elif op == "Z" and cur is not None and start is not None:
            polys[-1].append(_line(cur, start, step))
            cur = start
    return [np.vstack(parts) for parts in polys if parts]


def _line(a: np.ndarray, b: np.ndarray, step: float) -> np.ndarray:
    count = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
    t = np.linspace(0.0, 1.0, count + 1)[1:, None]
    return a + (b - a) * t


def _length(poly: np.ndarray) -> float:
    if len(poly) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))


def stroke_stats(paths: list[dict], size: tuple[int, int], ink_skel: np.ndarray | None) -> dict:
    width, height = int(size[0]), int(size[1])
    tau = tolerance(size)
    diag = float(np.hypot(width, height))
    sampled = []
    lengths = []
    closed = []
    for path in paths:
        polys = sample_commands(path.get("commands", []))
        sampled.append(polys)
        lengths.append(sum(_length(poly) for poly in polys))
        is_closed = bool(path.get("closed", any(cmd.get("op") == "Z" for cmd in path.get("commands", []))))
        closed.append(is_closed)
    lengths_arr = np.asarray(lengths, np.float64)
    total = float(lengths_arr.sum())
    count = len(paths)
    out = {
        "path_count": count,
        "total_length": round(total, 1),
        "median_length": round(float(np.median(lengths_arr)), 2) if count else 0.0,
        "mean_length": round(float(lengths_arr.mean()), 2) if count else 0.0,
        "closed_count": int(sum(closed)),
        "closed_ratio": round(sum(closed) / count, 5) if count else 0.0,
        "dangling_endpoints": _dangling(sampled, closed, (width, height), tau),
        "long_length_share": round(float(lengths_arr[lengths_arr > LONG_FRAC * diag].sum()) / total, 5) if total > 0 else 0.0,
    }
    if ink_skel is not None:
        mask = np.zeros((height, width), np.uint8)
        for polys in sampled:
            for poly in polys:
                if len(poly) >= 2:
                    cv2.polylines(mask, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1, cv2.LINE_8)
        vs = recall_precision(ink_skel, mask > 0, tight_tolerance(size))
        out["ink_recall"] = vs["recall"]
        out["ink_precision"] = vs["precision"]
    return out


def _dangling(sampled: list[list[np.ndarray]], closed: list[bool], size: tuple[int, int], tau: float) -> int:
    """开放路径的端点，τ 内没有任何其他路径，且不贴画布边缘。"""
    points = []
    owners = []
    for index, polys in enumerate(sampled):
        for poly in polys:
            points.append(poly)
            owners.append(np.full(len(poly), index, np.int32))
    if not points:
        return 0
    tree = cKDTree(np.vstack(points))
    owner = np.concatenate(owners)
    width, height = size
    dangling = 0
    for index, polys in enumerate(sampled):
        if closed[index] or not polys:
            continue
        for end in (polys[0][0], polys[-1][-1]):
            x, y = float(end[0]), float(end[1])
            if x <= tau or y <= tau or x >= width - 1 - tau or y >= height - 1 - tau:
                continue
            near = tree.query_ball_point(end, tau)
            if not np.any(owner[near] != index):
                dangling += 1
    return dangling
