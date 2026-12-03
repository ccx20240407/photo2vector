"""率失真分块：在稠密分水岭流域上做加权 Ward 层次合并，合并到色块预算为止。

- 数据项：像素加权的 OKLab 平方误差，合并代价即 Ward 增量 W_a·W_b/(W_a+W_b)·‖μ_a−μ_b‖²，明度全额计入。
- 边界项：共享边界落在强边或二阶段笔画堤坝上时，合并代价按 1 + k_e·强度 + k_d·堤坝 放大（这类边界保留得便宜）。
- 主体场只作为像素权重 w = w0 + s 分配误差预算，不做前景 / 背景硬开关。
- 贪心合并得到一棵完整的层次树，任意预算都能从同一次运行里切出；切完再做几轮边界流域改投。
"""

from __future__ import annotations

import heapq
from collections import OrderedDict

import cv2
import numpy as np
from skimage.morphology import h_minima
from skimage.segmentation import watershed

from stage3.edge_routing import lab_to_hex, raster_dams
from stage3.leveling import flatten
from stage3.recursive_ucm import _cluster, _compact, _energy_field, _fill_zeros, _oriented_links, _paint

# rd_regions 色块预算；rd_light 合并时明度相对色度的权重；rd_edge / rd_dam 强边、笔画堤坝的保留系数；
# rd_sal_floor 主体权重 w = rd_sal_floor + s 的底；rd_seeds 流域种子目标数；rd_edge_light 流域能量里的明度梯度权重；
# rd_refine 边界改投轮数；rd_stop_rms > 0 时改为误差停止（不低于 rd_min_regions）；rd_palette > 0 时吸附到 k 色调色盘。
RD_DEFAULTS = {
    "rd_regions": 58,
    "rd_light": 1.0,
    "rd_edge": 1.0,
    "rd_dam": 2.0,
    "rd_sal_floor": 1.0,
    "rd_seeds": 1500,
    "rd_edge_light": 1.0,
    "rd_refine": 4,
    "rd_stop_rms": 0.0,
    "rd_min_regions": 30,
    "rd_palette": 0,
}

_OVERSEG: OrderedDict[tuple, dict] = OrderedDict()
_OVERSEG_LIMIT = 3


def build(
    lab: np.ndarray,
    saliency: np.ndarray,
    dams: list,
    params: dict,
    energy_norm: np.ndarray | None = None,
    cache_token: tuple | None = None,
) -> dict:
    opts = {**RD_DEFAULTS, **{key: params[key] for key in RD_DEFAULTS if key in params}}
    lab = np.ascontiguousarray(lab, dtype=np.float32)
    saliency = np.clip(np.asarray(saliency, dtype=np.float32), 0.0, 1.0)
    if saliency.shape[:2] != lab.shape[:2]:
        saliency = cv2.resize(saliency, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)
    token = None if cache_token is None else (*cache_token, int(opts["rd_seeds"]), round(float(opts["rd_edge_light"]), 4))
    heavy = _overseg(lab, saliency, dams, params, energy_norm, int(opts["rd_seeds"]), float(opts["rd_edge_light"]), token)
    basins = heavy["labels"]
    count = int(basins.max()) + 1
    weight = (float(opts["rd_sal_floor"]) + saliency).astype(np.float64)
    tree = _Tree(basins, lab, weight, heavy["links"], opts)
    budget = int(opts["rd_regions"])
    tree.merge_to(budget)
    if float(opts["rd_stop_rms"]) > 0:
        tree.merge_to(min(int(opts["rd_min_regions"]), budget), float(opts["rd_stop_rms"]))
    fine_root = tree.roots()
    if int(opts["rd_refine"]) > 0:
        fine_root = _refine(fine_root, tree, heavy["links"], int(opts["rd_refine"]))
    tree.merge_to(max(2, tree.alive // 4))
    coarse_root = tree.roots()
    final = _relabel(fine_root)[basins]
    l0 = _relabel(coarse_root)[basins]
    region_n = int(final.max()) + 1
    # 代表色取去纹理 OKLab 的区域均值（平方误差意义下最优），不取 P0 平涂图。
    colors = _means(lab, final, region_n)
    l0_colors = _means(lab, l0, int(l0.max()) + 1)
    area = np.bincount(final.ravel(), minlength=region_n).astype(np.float64)
    smean = np.bincount(final.ravel(), weights=saliency.ravel().astype(np.float64), minlength=region_n) / np.maximum(area, 1.0)
    chroma = np.hypot(colors[:, 1], colors[:, 2]).astype(np.float32)
    fill = colors.copy()
    if int(opts["rd_palette"]) > 0:
        fill = _snap(colors, area, smean, chroma, int(opts["rd_palette"]))
    return _pack(final, fill, colors, area, smean, l0, l0_colors, heavy, count)


def _overseg(lab, saliency, dams, params, energy_norm, seeds: int, light: float, token):
    """P0 平涂后在同一能量上放更密的种子做分水岭；流域只是合并的起点，密一些才贴得住色边。"""
    if token is not None:
        found = _OVERSEG.get(token)
        if found is not None:
            _OVERSEG.move_to_end(token)
            return found
    dust_ratio = 0.0009 * float(params.get("dust_scale", 1.0))
    lab_flat, _l_star, p0_rgb = flatten(lab, saliency, dust_ratio)
    barrier = raster_dams(lab.shape[:2], dams)
    energy, tangent_x, tangent_y = _energy_field(lab_flat, barrier, energy_norm, light)
    markers = _dense_markers(energy, barrier, seeds)
    basins = watershed(energy.astype(np.float64), markers, compactness=0.0005)
    basins = _compact(_fill_zeros(basins.astype(np.int32)))
    links, _dam_ratio = _oriented_links(basins, energy, barrier, tangent_x, tangent_y)
    field = {"labels": basins, "links": links, "p0_rgb": p0_rgb}
    if token is not None:
        _OVERSEG[token] = field
        _OVERSEG.move_to_end(token)
        while len(_OVERSEG) > _OVERSEG_LIMIT:
            _OVERSEG.popitem(last=False)
    return field


def _dense_markers(energy: np.ndarray, barrier: np.ndarray, seeds: int) -> np.ndarray:
    scale = float(np.percentile(energy, 99)) + 1e-6
    blur = cv2.GaussianBlur(np.clip(energy / scale, 0.0, 1.5).astype(np.float64), (0, 0), 1.05)
    blocked = barrier.astype(bool)
    best = None
    for depth in (0.0005, 0.0015, 0.003, 0.005, 0.008, 0.012, 0.018, 0.025):
        minima = np.asarray(h_minima(blur, depth), dtype=bool) & ~blocked
        count, markers = cv2.connectedComponents(minima.astype(np.uint8), connectivity=8)
        gap = abs(count - 1 - seeds)
        if best is None or gap < best[0]:
            best = (gap, markers)
        if count - 1 <= seeds:
            break
    return best[1].astype(np.int32)


class _Tree:
    """加权 Ward 合并：mass 为像素权重和，mu 为加权均值；边记录长度、强度×长度、堤坝×长度。"""

    def __init__(self, basins, lab, weight, links, opts):
        count = int(basins.max()) + 1
        flat = basins.ravel()
        self.n = count
        self.mass = np.bincount(flat, weights=weight.ravel(), minlength=count)
        sums = np.stack(
            [np.bincount(flat, weights=(lab[..., c] * weight).ravel(), minlength=count) for c in range(3)],
            axis=1,
        )
        self.mu = sums / np.maximum(self.mass[:, None], 1e-9)
        self.mass0 = self.mass.copy()
        self.total = float(self.mass.sum())
        self.sse = 0.0
        self.mu0 = self.mu.copy()
        self.scale = np.array([float(opts["rd_light"]), 1.0, 1.0], np.float64)
        self.edge_k = float(opts["rd_edge"])
        self.dam_k = float(opts["rd_dam"])
        self.parent = np.arange(count, dtype=np.int32)
        self.alive = count
        self.version = np.zeros(count, np.int64)
        self.adj: list[dict[int, list[float]]] = [dict() for _ in range(count)]
        for (left, right), (strength, dam, length) in links.items():
            item = [float(length), float(strength) * float(length), float(dam) * float(length)]
            self.adj[left][right] = item
            self.adj[right][left] = item
        self.heap: list[tuple[float, int, int, int, int]] = []
        for left in range(count):
            for right in self.adj[left]:
                if left < right:
                    self._push(left, right)

    def price(self, left: int, right: int) -> float:
        length, strength_sum, dam_sum = self.adj[left][right]
        strength = strength_sum / max(length, 1e-6)
        dam = dam_sum / max(length, 1e-6)
        # 强边、笔画堤坝上的边界保留代价低：合并代价按边强度放大。
        keep = 1.0 + self.edge_k * strength + self.dam_k * dam
        return self.ward(left, right) * keep

    def _push(self, left: int, right: int) -> None:
        heapq.heappush(self.heap, (self.price(left, right), left, right, int(self.version[left]), int(self.version[right])))

    def merge_to(self, target: int, stop_rms: float = 0.0) -> None:
        """合并到 target 块；stop_rms > 0 时，加权均方根误差再合并就会超过它便提前停下。"""
        target = max(1, int(target))
        limit = stop_rms * stop_rms * self.total
        while self.alive > target and self.heap:
            item = heapq.heappop(self.heap)
            _price, left, right, v_left, v_right = item
            if v_left != self.version[left] or v_right != self.version[right]:
                continue
            if self.parent[left] != left or self.parent[right] != right:
                continue
            ward = self.ward(left, right)
            if stop_rms > 0 and self.sse + ward > limit:
                heapq.heappush(self.heap, item)
                return
            self.sse += ward
            self._unite(left, right)

    def ward(self, left: int, right: int) -> float:
        diff = (self.mu[left] - self.mu[right]) * self.scale
        return float(self.mass[left] * self.mass[right] / max(self.mass[left] + self.mass[right], 1e-9) * float(diff @ diff))

    def _unite(self, left: int, right: int) -> None:
        if len(self.adj[left]) < len(self.adj[right]):
            left, right = right, left
        total = self.mass[left] + self.mass[right]
        self.mu[left] = (self.mu[left] * self.mass[left] + self.mu[right] * self.mass[right]) / max(total, 1e-9)
        self.mass[left] = total
        self.parent[right] = left
        self.alive -= 1
        self.adj[left].pop(right, None)
        for other, item in self.adj[right].items():
            if other == left:
                continue
            self.adj[other].pop(right, None)
            prev = self.adj[left].get(other)
            if prev is None:
                merged = list(item)
            else:
                merged = [prev[0] + item[0], prev[1] + item[1], prev[2] + item[2]]
            self.adj[left][other] = merged
            self.adj[other][left] = merged
        self.adj[right] = {}
        self.version[left] += 1
        self.version[right] += 1
        for other in self.adj[left]:
            self._push(min(left, other), max(left, other))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = int(self.parent[index])
        return int(index)

    def roots(self) -> np.ndarray:
        return np.array([self.find(index) for index in range(self.n)], dtype=np.int32)


def _refine(root: np.ndarray, tree: "_Tree", links: dict, rounds: int) -> np.ndarray:
    """贪心切出的分块再做几轮边界流域改投：改投到相邻区域能降低加权平方误差、且不拆断原区域时才移动。"""
    root = root.copy()
    scale = tree.scale
    mass0, mu0 = tree.mass0, tree.mu0 * scale
    nbr: list[list[int]] = [[] for _ in range(tree.n)]
    for left, right in links:
        nbr[left].append(right)
        nbr[right].append(left)
    members: dict[int, set[int]] = {}
    for index, item in enumerate(root.tolist()):
        members.setdefault(item, set()).add(index)
    mass = {key: float(mass0[list(val)].sum()) for key, val in members.items()}
    mean = {key: (mu0[list(val)] * mass0[list(val), None]).sum(axis=0) / max(mass[key], 1e-9) for key, val in members.items()}
    for _ in range(rounds):
        moved = 0
        for index in range(tree.n):
            own = int(root[index])
            if len(members[own]) <= 1:
                continue
            m_i = float(mass0[index])
            m_own = mass[own]
            d_own = mu0[index] - mean[own]
            gain_leave = m_i * m_own / max(m_own - m_i, 1e-9) * float(d_own @ d_own)
            best = None
            for other in {int(root[item]) for item in nbr[index]}:
                if other == own:
                    continue
                d_new = mu0[index] - mean[other]
                cost = m_i * mass[other] / (mass[other] + m_i) * float(d_new @ d_new)
                if cost < gain_leave and (best is None or cost < best[0]):
                    best = (cost, other)
            if best is None or not _stays_connected(members[own], index, nbr):
                continue
            other = best[1]
            mean[own] = (mean[own] * m_own - mu0[index] * m_i) / max(m_own - m_i, 1e-9)
            mass[own] = m_own - m_i
            mean[other] = (mean[other] * mass[other] + mu0[index] * m_i) / (mass[other] + m_i)
            mass[other] += m_i
            members[own].discard(index)
            members[other].add(index)
            root[index] = other
            moved += 1
        if not moved:
            break
    return root


def _stays_connected(group: set[int], removed: int, nbr: list[list[int]]) -> bool:
    rest = group - {removed}
    start = next(iter(rest))
    seen = {start}
    stack = [start]
    while stack:
        item = stack.pop()
        for other in nbr[item]:
            if other in rest and other not in seen:
                seen.add(other)
                stack.append(other)
    return len(seen) == len(rest)


def _relabel(root: np.ndarray) -> np.ndarray:
    _uniq, inverse = np.unique(root, return_inverse=True)
    return inverse.astype(np.int32)


def _means(lab: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    flat = labels.ravel()
    area = np.maximum(np.bincount(flat, minlength=count).astype(np.float64), 1.0)
    out = np.stack([np.bincount(flat, weights=lab[..., c].ravel().astype(np.float64), minlength=count) for c in range(3)], axis=1)
    return (out / area[:, None]).astype(np.float32)


def _snap(colors, area, smean, chroma, palette_k: int) -> np.ndarray:
    """可选：把颜色吸附到 k 色调色盘，只吸附离中心足够近的颜色。"""
    alive = area > 0
    weights = np.maximum(area, 1.0) ** 0.55 * (0.15 + np.clip(smean, 0.0, 1.0)) * (1.0 + 2.4 * np.clip(chroma, 0.0, None))
    centers = _cluster(colors[alive], weights[alive], palette_k)
    out = colors.copy()
    for index in np.where(alive)[0]:
        dist = np.linalg.norm(centers - colors[index], axis=1)
        choice = int(np.argmin(dist))
        if float(dist[choice]) <= 0.03:
            out[index] = centers[choice]
    return out


def _pack(final, fill, colors, area, smean, l0, l0_colors, heavy, basin_count) -> dict:
    total = float(area.sum()) + 1e-6
    hexes = []
    buckets: dict[str, float] = {}
    for index, pixels in enumerate(area):
        hexes.append(lab_to_hex(fill[index]) if pixels > 0 else "#000000")
        if pixels > 0:
            buckets[hexes[-1]] = buckets.get(hexes[-1], 0.0) + float(pixels)
    palette = [{"hex": key, "ratio": round(value / total, 4)} for key, value in sorted(buckets.items(), key=lambda item: -item[1])]
    return {
        "labels": final.astype(np.int32),
        "fill": fill.astype(np.float32),
        "mean": colors.astype(np.float32),
        "area": area.astype(np.float64),
        "saliency": smean.astype(np.float32),
        "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32),
        "hex": hexes,
        "palette": palette,
        "previews": {
            "p0": heavy["p0_rgb"],
            "l0": _paint(l0, l0_colors),
            "l1": _paint(final, colors),
        },
        "basins": int(basin_count),
        "region_count": int(np.count_nonzero(area > 0)),
    }
