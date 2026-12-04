"""分析用的影调校正（P-2）：只给阶段三「找形状」的那份图用，上色仍取原图。

暗调的图里，真实的结构（头盔与背景、人物与暗场）落在一小段明度里，按绝对色差设定的合并、细节门槛看不见它们。
这里按本图的明度分布给分析用的副本做一条全局、单调的影调曲线，把「有结构的」那段明度拉开；颜色一律回原图取，
输出保留原图的影调氛围（暗调的图画出来仍是暗调）。

- 曲线只拉开、不压缩：斜率 s(L) = 1 + α·max(g(L) − 1, 0) ≥ 1，T(L) = ∫₀ᴸ s，T(0) = 0；拉开的部分让 T(1) 超过 1
  （分析副本的明度可以大于 1，只用于比较色差）。任何两个像素在副本上的明度差都不小于原图，亮部的结构不会因此变便宜
  （先试过把曲线归一到 [0, 1]：亮部被压缩，暗部多拿到的块正好从亮部扣掉，骑士的召回不升）。
- g(L) 是按边缘加权的限幅均衡：每个像素按它的明度梯度（原图，σ = 1.5 像素平滑后）计入明度直方图（256 格，σ = 0.02 平滑），
  归一成平均为 1 的密度，截到不超过 tn_ceil（多出的均匀摊回）。权重用梯度而不是像素数：大片平坦或缓渐变的暗背景
  （暗场鋼琴的虚化背景）像素多、边缘少，不该占走斜率；真正有轮廓的那段明度才拉开。斜率上限 tn_ceil 同时是噪声放大的上限。
- 只改明度，色度不动：暗处的色度不可靠，放大它只会让颜色噪声变成边界（实测按斜率放大色度时霓虹跑车、暗场鋼琴都变差）。
- 强度：α = tn_strength × 暗调度。暗调度 = smoothstep((tn_pivot − 明度中位数) / tn_span)，
  中位数不低于 tn_pivot 时为 0（曲线恰为恒等，整个校正跳过，输出与不开逐位相同），
  不高于 tn_pivot − tn_span 时为 1，中间连续变化，没有硬分类。
- 不做亮调一侧：亮调样张（海滩、潮玩、豹头骨、墨线卡通）的问题不在亮部被压，它们的曲线恒为恒等。

统计量与 backend/imagestats.py 的 l_median 同义（OKLab 明度中位数），在工作尺寸的原图上量。
"""

from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

# tn_strength 影调校正的强度（0 关闭，与校正前逐位相同；1 全强度）；tn_pivot / tn_span 暗调度从 0 到 1 的明度中位数区间
# （中位数 ≥ tn_pivot 恒等，≤ tn_pivot − tn_span 全强度）；tn_ceil 曲线斜率（局部拉开倍数）的上限。
TN_DEFAULTS = {
    "tn_strength": 0.0,
    "tn_pivot": 0.40,
    "tn_span": 0.10,
    "tn_ceil": 3.0,
}
TN_RANGES = {
    "tn_strength": (0.0, 1.0),
    "tn_pivot": (0.0, 1.0),
    "tn_span": (0.01, 1.0),
    "tn_ceil": (1.0, 10.0),
}

_BINS = 256
_SMOOTH = 0.02  # 直方图平滑的 σ（明度单位）：曲线随数据连续变化，不追单个灰阶的尖峰
_FLOOR = 0.4  # 均衡密度的下限：边缘少的明度段也留一点权重（只影响多出的斜率怎么分，曲线本身斜率仍 ≥ 1）
_EDGE_SIGMA = 1.5  # 量梯度前的平滑 σ（工作尺寸像素），压住颗粒
_GRID = np.linspace(-0.1, 1.1, 1201, dtype=np.float64)


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def stats(lab: np.ndarray) -> dict:
    """影调统计：明度中位数、5%、95% 分位（与 imagestats 同义）。"""
    light = np.asarray(lab, np.float32)[..., 0].ravel()
    p05, med, p95 = (float(v) for v in np.percentile(light, [5, 50, 95]))
    return {"l_median": med, "l_p05": p05, "l_p95": p95}


def amount(tone_stats: dict, opts: dict) -> float:
    """α ∈ [0, 1]：tn_strength × 暗调度。"""
    strength = min(max(float(opts.get("tn_strength", 0.0)), 0.0), 1.0)
    if strength <= 0:
        return 0.0
    span = max(float(opts.get("tn_span", TN_DEFAULTS["tn_span"])), 1e-6)
    low = _smoothstep((float(opts.get("tn_pivot", TN_DEFAULTS["tn_pivot"])) - float(tone_stats["l_median"])) / span)
    return strength * low


def edge_weights(light: np.ndarray) -> np.ndarray:
    """每个像素的明度梯度幅值（σ = _EDGE_SIGMA 平滑后），作直方图的权重。"""
    sm = cv2.GaussianBlur(np.asarray(light, np.float32), (0, 0), _EDGE_SIGMA, borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def density(light: np.ndarray, weight: np.ndarray | None, ceil: float) -> np.ndarray:
    """限幅均衡的斜率 g（每格一个值，平均为 1，截在 [_FLOOR, ceil] 之间，多出、欠下的均匀摊回）。"""
    idx = np.clip((np.asarray(light, np.float64).ravel() * _BINS).astype(np.int64), 0, _BINS - 1)
    w = None if weight is None else np.asarray(weight, np.float64).ravel()
    hist = np.bincount(idx, weights=w, minlength=_BINS).astype(np.float64)
    radius = _SMOOTH * _BINS
    taps = np.arange(-int(4 * radius), int(4 * radius) + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (taps / radius) ** 2)
    pad = len(taps) // 2
    # 边界反射，两端不漏质量
    hist = np.convolve(np.pad(hist, pad, mode="reflect"), kernel / kernel.sum(), mode="valid")
    total = hist.sum()
    if total <= 1e-12:
        return np.ones(_BINS)
    g = hist / total * _BINS
    floor = min(_FLOOR, 1.0)
    for _ in range(50):
        g = np.clip(g, floor, ceil)
        excess = 1.0 - g.mean()
        if abs(excess) < 1e-9:
            break
        free = (g < ceil) if excess > 0 else (g > floor)
        if not np.any(free):
            break
        g = g + np.where(free, excess * _BINS / int(free.sum()), 0.0)
    return g / g.mean()


class ToneCurve:
    """明度的单调曲线 T（只拉开、不压缩），查表实现；[0, 1] 之外按斜率 1 延伸。"""

    def __init__(self, alpha: float, slope: np.ndarray, info: dict):
        self.alpha = float(alpha)
        self.info = info
        edges = np.linspace(0.0, 1.0, _BINS + 1)
        s = 1.0 + self.alpha * np.maximum(np.asarray(slope, np.float64) - 1.0, 0.0)
        knots = np.concatenate([[0.0], np.cumsum(s / _BINS)])
        inside = np.interp(np.clip(_GRID, 0.0, 1.0), edges, knots)
        self.grid = _GRID
        self.curve = inside + (_GRID - np.clip(_GRID, 0.0, 1.0))
        self.max_slope = float(s.max())

    def __call__(self, light):
        return np.interp(light, self.grid, self.curve)

    def apply(self, lab: np.ndarray | None) -> np.ndarray | None:
        """只改明度通道，色度不动。"""
        if lab is None:
            return None
        lab = np.asarray(lab, np.float32)
        out = lab.copy()
        out[..., 0] = np.interp(lab[..., 0], self.grid, self.curve).astype(np.float32)
        return out

    def key(self) -> str:
        """缓存键：曲线本身的摘要。"""
        return hashlib.sha1(np.round(self.curve, 7).tobytes()).hexdigest()[:16]

    def summary(self) -> dict:
        probe = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)
        return {
            **{key: round(float(value), 4) for key, value in self.info.items()},
            "alpha": round(self.alpha, 4),
            "max_slope": round(self.max_slope, 3),
            "map": {str(p): round(float(self(p)), 4) for p in probe},
        }


def plan(source_lab: np.ndarray, opts: dict) -> ToneCurve | None:
    """按原图（工作尺寸 OKLab）定曲线。恒等时返回 None（调用方整段跳过，输出与不开逐位相同）。"""
    if float(opts.get("tn_strength", 0.0)) <= 0:
        return None
    info = stats(source_lab)
    alpha = amount(info, opts)
    if alpha <= 0 or not math.isfinite(alpha):
        return None
    ceil = max(float(opts.get("tn_ceil", TN_DEFAULTS["tn_ceil"])), 1.0)
    light = np.asarray(source_lab, np.float32)[..., 0]
    slope = density(np.clip(light, 0.0, 1.0), edge_weights(light), ceil)
    return ToneCurve(alpha, slope, info)
