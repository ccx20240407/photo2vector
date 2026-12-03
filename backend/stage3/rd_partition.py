"""率失真分块：在稠密分水岭流域上做加权 Ward 层次合并，合并到色块预算为止。

- 数据项：像素加权的 OKLab 平方误差，合并代价即 Ward 增量 W_a·W_b/(W_a+W_b)·‖μ_a−μ_b‖²，明度全额计入。
- 边界项：共享边界落在强边或二阶段笔画堤坝上时，合并代价按 1 + k_e·强度 + k_d·堤坝 放大（这类边界保留得便宜）。
- 线稿保护：共享边界大半落在二阶段笔画堤坝上、较小一侧细长且大半被堤坝围住、两侧色差超过噪声底时，
  合并代价再加 k_v 倍（细而高对比的东西面积小，Ward 代价本来很低）。
- 发灰项：两块彩色并成一块灰色时（色相相消），按彩度损失额外计价。
- 主体场只作为像素权重 w = w0 + s 分配误差预算，不做前景 / 背景硬开关。
- 流域里跨着两种颜色的（比种子间距还窄的细框、细杆）先按颜色二分，再进合并。
- 贪心合并得到一棵完整的层次树，任意预算都能从同一次运行里切出；切完再做几轮边界流域改投。
"""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict

import cv2
import numpy as np
from skimage.measure import label as label_components
from skimage.morphology import h_minima
from skimage.segmentation import watershed

from stage3.edge_routing import lab_to_hex, raster_dams
from stage3.leveling import flatten
from stage3.recursive_ucm import _cluster, _compact, _energy_field, _fill_zeros, _oriented_links, _paint

# rd_regions 色块预算；rd_light 合并时明度相对色度的权重；rd_edge / rd_dam 强边、笔画堤坝的保留系数；
# rd_sal_floor 主体权重 w = rd_sal_floor + s 的底；rd_seeds 流域种子目标数；rd_edge_light 流域能量里的明度梯度权重；
# rd_refine 边界改投轮数；rd_stop_rms > 0 时改为误差停止（不低于 rd_min_regions）；rd_palette > 0 时吸附到 k 色调色盘；
# rd_split 流域二分的最小簇心色差（0 关闭）；rd_mud 发灰项系数；rd_veto 线稿保护倍数，rd_veto_dam / rd_veto_de /
# rd_veto_enclose / rd_veto_elong 为其门槛（共享边堤坝覆盖率、色差、较小一侧周长的堤坝覆盖率、细长度）；
# rd_dark > 0 时暗部像素加权（默认关）。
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
    "rd_split": 0.25,
    "rd_mud": 20.0,
    "rd_veto": 20.0,
    "rd_veto_dam": 0.6,
    "rd_veto_de": 0.08,
    "rd_veto_enclose": 0.5,
    "rd_veto_elong": 5.0,
    "rd_dark": 0.0,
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
    split = float(opts["rd_split"])
    token = None
    if cache_token is not None:
        token = (*cache_token, int(opts["rd_seeds"]), round(float(opts["rd_edge_light"]), 4), round(split, 4))
    heavy = _overseg(lab, saliency, dams, params, energy_norm, int(opts["rd_seeds"]), float(opts["rd_edge_light"]), token, split)
    basins = heavy["labels"]
    count = int(basins.max()) + 1
    weight = (float(opts["rd_sal_floor"]) + saliency).astype(np.float64)
    if float(opts["rd_dark"]) > 0:
        # 暗部加权：明度低于 0.5 时误差按 1 + γ·(0.5−L)/0.5 计。
        weight *= 1.0 + float(opts["rd_dark"]) * np.clip((0.5 - lab[..., 0]) / 0.5, 0.0, 1.0)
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


def _overseg(lab, saliency, dams, params, energy_norm, seeds: int, light: float, token, split: float = 0.0):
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
    if split > 0:
        basins = _split_mixed(basins, lab, split)
    links, _dam_ratio = _oriented_links(basins, energy, barrier, tangent_x, tangent_y)
    field = {"labels": basins, "links": links, "p0_rgb": p0_rgb}
    if token is not None:
        _OVERSEG[token] = field
        _OVERSEG.move_to_end(token)
        while len(_OVERSEG) > _OVERSEG_LIMIT:
            _OVERSEG.popitem(last=False)
    return field


def _split_mixed(basins: np.ndarray, lab: np.ndarray, sep: float, min_px: int = 10) -> np.ndarray:
    """跨在两种颜色上的流域按颜色二分（2-means），连通块各成一个流域；两簇中心相距不到 sep 的不动，
    不足 min_px 的碎块并给邻居。细框、细杆比种子间距还窄时，分水岭常把它和两侧并成一个流域。"""
    count = int(basins.max()) + 1
    flat = basins.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(count + 1))
    pixels = lab.reshape(-1, 3)[order].astype(np.float32)
    out = flat.copy()
    fresh = count
    for index in range(count):
        lo, hi = bounds[index], bounds[index + 1]
        if hi - lo < 2 * min_px:
            continue
        group = pixels[lo:hi]
        dist = ((group - group.mean(axis=0)) ** 2).sum(axis=1)
        if float(dist.max()) < (0.5 * sep) ** 2:
            continue
        first = group[int(np.argmax(dist))]
        second = group[int(np.argmax(((group - first) ** 2).sum(axis=1)))]
        side = None
        for _ in range(6):
            side = ((group - second) ** 2).sum(axis=1) < ((group - first) ** 2).sum(axis=1)
            if side.all() or not side.any():
                break
            first, second = group[~side].mean(axis=0), group[side].mean(axis=0)
        if side is None or side.all() or not side.any() or float(((first - second) ** 2).sum()) < sep * sep:
            continue
        out[order[lo:hi][side]] = fresh
        fresh += 1
    if fresh == count:
        return basins
    parts = label_components(out.reshape(basins.shape) + 1, connectivity=1, background=0).astype(np.int32)
    sizes = np.bincount(parts.ravel())
    parts[sizes[parts] < min_px] = 0
    return _compact(_fill_zeros(parts))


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
    """加权 Ward 合并：mass 为像素权重和，mu 为加权均值；边记录长度、强度×长度、堤坝×长度；另记每块的面积、周长和落在堤坝上的周长。"""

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
        self.area = np.bincount(flat, minlength=count).astype(np.float64)
        self.total = float(self.mass.sum())
        self.sse = 0.0
        self.mu0 = self.mu.copy()
        self.scale = np.array([float(opts["rd_light"]), 1.0, 1.0], np.float64)
        self.light = float(opts["rd_light"])
        self._mu = self.mu.tolist()
        self._mass = self.mass.tolist()
        self.edge_k = float(opts["rd_edge"])
        self.dam_k = float(opts["rd_dam"])
        self.mud = float(opts["rd_mud"])
        self.veto = float(opts["rd_veto"])
        self.veto_dam = float(opts["rd_veto_dam"])
        self.veto_de2 = float(opts["rd_veto_de"]) ** 2
        self.veto_enclose = float(opts["rd_veto_enclose"])
        self.veto_elong = float(opts["rd_veto_elong"])
        self.parent = np.arange(count, dtype=np.int32)
        self.alive = count
        self.version = np.zeros(count, np.int64)
        self.adj: list[dict[int, list[float]]] = [dict() for _ in range(count)]
        # perim / dam_len：每块的边界总长和其中落在堤坝上的长度（画布边不计）。
        self.perim = np.zeros(count, np.float64)
        self.dam_len = np.zeros(count, np.float64)
        for (left, right), (strength, dam, length) in links.items():
            item = [float(length), float(strength) * float(length), float(dam) * float(length)]
            self.adj[left][right] = item
            self.adj[right][left] = item
            for side in (left, right):
                self.perim[side] += item[0]
                self.dam_len[side] += item[2]
        self.heap: list[tuple[float, int, int, int, int]] = []
        for left in range(count):
            for right in self.adj[left]:
                if left < right:
                    self._push(left, right)

    def price(self, left: int, right: int) -> float:
        # 热路径，全用 Python 浮点。
        length, strength_sum, dam_sum = self.adj[left][right]
        strength = strength_sum / max(length, 1e-6)
        dam = dam_sum / max(length, 1e-6)
        # 强边、笔画堤坝上的边界保留代价低：合并代价按边强度放大。
        keep = 1.0 + self.edge_k * strength + self.dam_k * dam
        l_l, a_l, b_l = self._mu[left]
        l_r, a_r, b_r = self._mu[right]
        d_l = (l_l - l_r) * self.light
        dist2 = d_l * d_l + (a_l - a_r) ** 2 + (b_l - b_r) ** 2
        if self.veto > 0 and dam >= self.veto_dam and dist2 >= self.veto_de2 and self._outlined(left, right):
            keep += self.veto
        m_l, m_r = self._mass[left], self._mass[right]
        both = max(m_l + m_r, 1e-9)
        cost = m_l * m_r / both * dist2
        if self.mud > 0:
            # 色相相消：两块彩色并成一块灰色（并后彩度低于两块彩度的加权平均）就是「发灰」，按彩度损失计价。
            mixed = math.hypot((a_l * m_l + a_r * m_r) / both, (b_l * m_l + b_r * m_r) / both)
            loss = (math.hypot(a_l, b_l) * m_l + math.hypot(a_r, b_r) * m_r) / both - mixed
            cost += self.mud * both * loss * loss
        return cost * keep

    def _outlined(self, left: int, right: int) -> bool:
        """较小一侧细长（周长²/(4π·面积) ≥ elong，圆为 1、10:1 长条约 3.5），且周长大半落在堤坝上。"""
        small = left if self._mass[left] <= self._mass[right] else right
        perim = max(self.perim[small], 1e-6)
        if perim * perim < self.veto_elong * 4.0 * np.pi * max(self.area[small], 1.0):
            return False
        return self.dam_len[small] >= self.veto_enclose * perim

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
        self._mu[left] = self.mu[left].tolist()
        self._mass[left] = float(total)
        self.area[left] += self.area[right]
        shared = self.adj[left].get(right)
        if shared is not None:
            self.perim[left] += self.perim[right] - 2.0 * shared[0]
            self.dam_len[left] += self.dam_len[right] - 2.0 * shared[2]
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
                merged = [a + b for a, b in zip(prev, item)]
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
