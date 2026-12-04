"""线稿闭合分区（E-7）：被线稿围住（允许有缺口）的区域，即使颜色与邻居相近也成为单独的区域。

- 一：墙。阶段二的堤坝笔画里闭合或够长（lc_len）的才算墙：头发丝、织纹、岩石纹理、网点留下的短线不算。画成墙图（工作尺寸）。
- 二：困球填充。墙外每个像素到最近墙的距离 D；半径 r 的球心能放的地方（D > r）按连通块各成一格，
  球钻不过比 2r 窄的缺口，缺口因此被封住；比 2r 宽的开口（手腕这种没有线的连接）两边连成一格。
  这一格占走球扫过的全部像素；再用半径 r/2 的球在剩下的窄处（手指、手臂、发绺）找格子。
  最后以 −D 为地形做分水岭，把墙、缺口和球进不去的角落分给各格：相邻两格的分界走在墙上，或者穿过缺口最窄处。
- 三：格子的筛选。面积不到 lc_area（占画布）的格子去掉种子重新分水岭（并进邻居）：乱线围出的小格不算数。
  相邻两格「被线隔开」要求共享边界有 lc_walled 以上贴着墙（以缺口为主的是开放的连接，不算）。
- 四：进分区（后切）。第一轮按颜色分好、明暗分好之后，每个区域里分属不同格子的部分，彼此的边界有 lc_walled 以上是隔墙、
  边界两侧贴边的颜色至少差 lc_de（原图上看得出这条边）、至少一侧是主体（lc_sal）、各自面积够大时切开，切出来的部分各自成为一种材质。
  颜色本来就分得开的东西本来就是不同区域，不受影响；按颜色并错的（头发并进皮肤、手并进墙）沿线切开。
  先试过在合并树里直接否决跨隔墙的合并：合并顺序一变，别处的并法和配色跟着乱变，保真度不稳；后切只多出切开的几块。
- 五：线支持。最终每对相邻区域的共享边界贴着墙的比例记在边界信息里（line / lined），
  两侧配成同一种颜色但有线支持的边仍然描线（见 stage3/outline.py）。
lc_ball=0（默认）关闭，输出与之前逐位相同。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.segmentation import watershed

# lc_ball 困球半径（长边 1024 时的像素；0 关闭）；lc_len 不闭合的笔画做墙的最小长度（占对角线）；
# lc_area 格子的最小面积（占画布）；lc_walled 两格的共享边界落在墙上的最低比例（达到才算被线隔开）；
# lc_de 切开时边界两侧贴边（各约 3 像素的近边带）的最小色差：同一片底色里的线切不出看得见的东西，切开只多一条假轮廓；
# lc_line 边界算「有线支持」的最低比例（描线用）；lc_sal 切开的两部分里较显著的一侧的最低平均主体度
# （背景里的线：天空、礁石、路面上切出来的块原图上多半没有边，只添假轮廓）。
LC_DEFAULTS = {
    "lc_ball": 0.0,
    "lc_len": 0.015,
    "lc_area": 0.004,
    "lc_walled": 0.7,
    "lc_de": 0.025,
    "lc_line": 0.6,
    "lc_sal": 0.55,
}
LC_RANGES = {
    "lc_ball": (0.0, 40.0),
    "lc_len": (0.0, 1.0),
    "lc_area": (0.0, 0.2),
    "lc_walled": (0.0, 1.0),
    "lc_de": (0.0, 0.5),
    "lc_line": (0.0, 1.0),
    "lc_sal": (0.0, 1.0),
}

# 判断边界像素「在墙上」的容差（工作像素）
_NEAR = 1


def enabled(opts: dict) -> bool:
    return float(opts.get("lc_ball", 0.0)) > 0


def walls(shape: tuple[int, int], dams: list, opts: dict) -> np.ndarray:
    """够格做墙的笔画画成的墙图（bool，工作尺寸）。dams 是 (折线, 是否闭合) 的列表（工作坐标）。"""
    height, width = shape
    diag = math.hypot(height, width)
    min_len = float(opts["lc_len"]) * diag
    out = np.zeros((height, width), np.uint8)
    for poly, closed in dams:
        pts = np.asarray(poly, np.float32)
        if len(pts) < 2:
            continue
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if not closed and length < min_len:
            continue
        p = np.round(pts).astype(np.int32)
        p[:, 0] = np.clip(p[:, 0], 0, width - 1)
        p[:, 1] = np.clip(p[:, 1], 0, height - 1)
        cv2.polylines(out, [p.reshape(-1, 1, 2)], bool(closed), 255, 2, cv2.LINE_8)
    return out > 0


def cells(wall: np.ndarray, opts: dict) -> np.ndarray:
    """困球填充 + 分水岭：返回格子标签图（0..n-1，每个像素都有归属，包括墙）。没有墙时整幅一格。"""
    height, width = wall.shape
    if not wall.any():
        return np.zeros((height, width), np.int32)
    radius = float(opts["lc_ball"]) * max(height, width) / 1024.0
    dist = cv2.distanceTransform((~wall).astype(np.uint8), cv2.DIST_L2, 5)
    markers = np.zeros((height, width), np.int32)
    taken = np.zeros((height, width), bool)
    for ball in (radius, 0.5 * radius):
        # 困球：球心可放的地方（离墙超过 ball、还没被更大的球占走）按连通块各成一格；
        # 这一格占走球扫过的全部像素（离球心不超过 ball），更小的球只在剩下的窄处、角落里再找格子
        if ball < 1.0:
            break
        count, seeds = cv2.connectedComponents(((dist > ball) & ~taken).astype(np.uint8), connectivity=8)
        if count <= 1:
            continue
        seeds = seeds.astype(np.int32)
        seeds[seeds > 0] += int(markers.max())
        markers = np.where(seeds > 0, seeds, markers)
        reach = cv2.distanceTransform((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5) <= ball
        taken |= reach & ~wall
    if markers.max() < 1:
        return np.zeros((height, width), np.int32)
    min_area = float(opts["lc_area"]) * height * width
    relief = (-dist).astype(np.float32)
    labels = None
    for _ in range(3):
        labels = watershed(relief, markers).astype(np.int32)
        area = np.bincount(labels.ravel(), minlength=int(markers.max()) + 1)
        small = (area < min_area) & (np.arange(len(area)) > 0)
        alive = np.count_nonzero(area[1:] >= min_area)
        if not small.any() or alive == 0:
            break
        markers = np.where(small[markers], 0, markers).astype(np.int32)
    _uniq, inverse = np.unique(labels, return_inverse=True)
    return inverse.reshape(height, width).astype(np.int32)


def border_share(labels: np.ndarray, wall: np.ndarray) -> dict:
    """每对相邻标签的 (共享边界像素数, 其中贴着墙的比例)：{(lo, hi): (长度, 比例)}。"""
    near = cv2.dilate(wall.astype(np.uint8), np.ones((2 * _NEAR + 1, 2 * _NEAR + 1), np.uint8)) > 0
    count = int(labels.max()) + 1
    keys, hits = [], []
    for a, b, na, nb in ((labels[:, :-1], labels[:, 1:], near[:, :-1], near[:, 1:]),
                         (labels[:-1, :], labels[1:, :], near[:-1, :], near[1:, :])):
        mask = a != b
        lo = np.minimum(a[mask], b[mask]).astype(np.int64)
        hi = np.maximum(a[mask], b[mask]).astype(np.int64)
        keys.append(lo * count + hi)
        hits.append((na[mask] | nb[mask]).astype(np.float64))
    if not keys:
        return {}
    key = np.concatenate(keys)
    hit = np.concatenate(hits)
    if not len(key):
        return {}
    uniq, inverse = np.unique(key, return_inverse=True)
    n = np.bincount(inverse).astype(np.float64)
    on = np.bincount(inverse, weights=hit)
    return {(int(k // count), int(k % count)): (float(n[i]), float(on[i] / n[i])) for i, k in enumerate(uniq.tolist())}


def walled_pairs(cell: np.ndarray, wall: np.ndarray, opts: dict) -> set:
    """被线隔开的相邻格子对：共享边界有 lc_walled 以上贴着墙。"""
    need = float(opts["lc_walled"])
    return {pair for pair, (_n, share) in border_share(cell, wall).items() if share >= need}


def basin_cells(basins: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """每个流域多数像素所在的格子。"""
    count = int(basins.max()) + 1
    n_cell = int(cell.max()) + 1
    table = np.bincount(basins.ravel().astype(np.int64) * n_cell + cell.ravel(), minlength=count * n_cell)
    return table.reshape(count, n_cell).argmax(axis=1).astype(np.int32)


def analyse(shape: tuple[int, int], dams: list, opts: dict) -> dict | None:
    """墙图、格子图和被线隔开的格子对；关闭时返回 None。"""
    if not enabled(opts):
        return None
    wall = walls(shape, dams, opts)
    cell = cells(wall, opts)
    return {"walls": wall, "cells": cell, "walled": walled_pairs(cell, wall, opts)}


def preview(info: dict, rgb: np.ndarray) -> np.ndarray:
    """格子涂成各自的平均色，墙画成红色（工作尺寸）。"""
    cell = info["cells"]
    n = int(cell.max()) + 1
    flat = cell.ravel()
    cnt = np.maximum(np.bincount(flat, minlength=n), 1)
    out = np.stack([(np.bincount(flat, weights=rgb[..., c].ravel().astype(np.float64), minlength=n) / cnt)[cell]
                    for c in range(3)], axis=-1)
    out = np.clip(out, 0, 255).astype(np.uint8)
    edge = np.zeros(cell.shape, bool)
    edge[:, 1:] |= cell[:, 1:] != cell[:, :-1]
    edge[1:, :] |= cell[1:, :] != cell[:-1, :]
    out[edge] = (40, 40, 40)
    out[info["walls"]] = (230, 30, 30)
    return out


def mark_boundaries(boundaries: list, labels: np.ndarray, wall: np.ndarray, opts: dict) -> None:
    """在提取信息的边界上记线支持：line 为共享边界贴着墙的比例，lined 为它是否达到 lc_line。原地修改。"""
    share = border_share(labels, wall)
    need = float(opts["lc_line"])
    for item in boundaries:
        found = share.get((min(item["a"], item["b"]), max(item["a"], item["b"])))
        value = 0.0 if found is None else found[1]
        item["line"] = round(float(value), 4)
        item["lined"] = bool(value >= need)


def split(fine: np.ndarray, basin_cell: np.ndarray, walled: set, links: dict, area: np.ndarray, mean: np.ndarray,
          opts: dict, bands: dict | None = None, sal: np.ndarray | None = None) -> np.ndarray:
    """按颜色并好的区域沿线稿切开：区域里分属不同格子的部分，彼此的共享边界有 lc_walled 以上是隔墙、
    边界两侧贴边的颜色至少差 lc_de（原图上看得出这条边；没有近边带样本时用两部分的平均色）、
    至少一侧是主体（平均主体度不低于 lc_sal）、各自面积不小于 lc_area 时分成不同区域；否则仍是一块。
    fine：每个流域的区域号；basin_cell：每个流域的格子；links：流域邻接 {(l, r): (强度, 堤坝, 长度)}；
    area / mean / sal：每个流域的面积、平均色和主体度（不给时不看主体度）；
    bands：流域边界两侧近边带的颜色和（material._band_sums）。
    返回新的流域 → 区域号：每个区域面积最大的一部分保留原来的编号，切出来的部分编号接在原有区域之后
    （没有可切的地方时与 fine 相同）。"""
    n_cell = int(basin_cell.max()) + 1
    key = fine.astype(np.int64) * n_cell + basin_cell
    uniq, part = np.unique(key, return_inverse=True)
    count = len(uniq)
    n_old = int(fine.max()) + 1
    if count == n_old:
        return fine
    region = (uniq // n_cell).astype(np.int64)
    p_area = np.bincount(part, weights=area, minlength=count)
    p_mean = np.stack([np.bincount(part, weights=area * mean[:, c], minlength=count) for c in range(mean.shape[1])], axis=1)
    p_mean /= np.maximum(p_area, 1e-9)[:, None]
    sal = np.ones(len(area)) if sal is None else sal
    p_sal = np.bincount(part, weights=area * sal, minlength=count) / np.maximum(p_area, 1e-9)
    sal_need = float(opts["lc_sal"])
    shared: dict = {}
    bands = bands or {}
    dims = mean.shape[1]
    for (left, right), (_strength, _dam, length) in links.items():
        a, b = int(part[left]), int(part[right])
        if a == b or region[a] != region[b]:
            continue
        ca, cb = int(basin_cell[left]), int(basin_cell[right])
        pair = (min(a, b), max(a, b))
        # [长度, 隔墙长度, 近边带样本数, 较小编号一侧的近边带颜色和, 另一侧的]
        item = shared.setdefault(pair, [0.0, 0.0, 0.0, np.zeros(dims), np.zeros(dims)])
        item[0] += float(length)
        if ca != cb and (min(ca, cb), max(ca, cb)) in walled:
            item[1] += float(length)
        band = bands.get((left, right))
        if band is not None:
            lo_side, hi_side = (band[1], band[2]) if a == pair[0] else (band[2], band[1])
            item[2] += band[0]
            item[3] += np.asarray(lo_side, np.float64)
            item[4] += np.asarray(hi_side, np.float64)
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    need = float(opts["lc_walled"])
    de2 = float(opts["lc_de"]) ** 2
    for (a, b), (length, wall, n_band, side_a, side_b) in shared.items():
        if n_band >= 4:
            far = float((((side_a - side_b) / n_band) ** 2).sum()) >= de2
        else:
            far = float(((p_mean[a] - p_mean[b]) ** 2).sum()) >= de2
        if wall < need * length or not far or max(p_sal[a], p_sal[b]) < sal_need:
            parent[find(a)] = find(b)
    # 太小的部分并给共享边界最长的同区域邻居（一直并到够大或没有邻居）
    min_area = float(opts["lc_area"]) * float(area.sum())
    for _ in range(4):
        g_area: dict = {}
        for i in range(count):
            g_area[find(i)] = g_area.get(find(i), 0.0) + float(p_area[i])
        best: dict = {}
        for (a, b), (length, *_rest) in shared.items():
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            for small, other in ((ra, rb), (rb, ra)):
                if g_area[small] < min_area and length > best.get(small, (0.0, -1))[0]:
                    best[small] = (length, other)
        if not best:
            break
        for small, (_length, other) in best.items():
            if find(small) != find(other):
                parent[find(small)] = find(other)
    roots = np.array([find(i) for i in range(count)], np.int64)
    g_area = np.bincount(roots, weights=p_area, minlength=count)
    ids = np.full(count, -1, np.int64)
    best: dict = {}
    for g in np.unique(roots).tolist():
        r = int(region[g])
        if r not in best or g_area[g] > g_area[best[r]]:
            best[r] = g
    fresh = n_old
    for g in sorted(np.unique(roots).tolist(), key=lambda g: (int(region[g]), -g_area[g])):
        if best[int(region[g])] == g:
            ids[g] = int(region[g])
        else:
            ids[g] = fresh
            fresh += 1
    return ids[roots[part]].astype(np.int32)
