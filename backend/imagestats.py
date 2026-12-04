"""图像体检表（P-1）：给一张图量一组连续的统计量，只量不改流程。

所有量都在 OKLab 里算（明度 L ∈ [0, 1]，色度 C = sqrt(a² + b²)），图先按面积插值（放大用三次插值）到固定长边
WORK_SIDE，所以不同尺寸的同一张图得到接近的数值。结果是纯 Python 浮点数的字典，确定性（不用随机数）。
像素长度（边缘宽度）一律以 WORK_SIDE 的工作尺寸计。

统计量（单位 / 高低含义）：
  色调
    l_median, l_p05, l_p95   明度的中位数、5%、95% 分位（0 黑 1 白）。中位数低 = 暗调图，高 = 亮调图
    l_range                  p95 − p05，明暗跨度；小 = 灰蒙蒙、低对比
    dark_share, bright_share 明度 < 0.35 / > 0.85 的像素占比（0–1）
  局部对比
    contrast_dark            明度低于中位数的像素里，局部明度标准差（窗口约 7 像素）的中位数（明度单位）。
                             暗图里这个值很小 = 暗部的结构被压在黑里，看不出来
    contrast_bright          同上，明度不低于中位数的那一半
  纹理 / 噪点（离开边缘处）
    texture_level            中尺度（σ = 2 像素）纹理能量的中位数（OKLab 单位）；高 = 布料、毛发、颗粒、笔触
    texture_share            纹理能量超过底噪门槛的面积占比（0–1）
    grain_level              细尺度（σ = 1 像素）纹理能量的中位数；高 = 噪点、颗粒、网点
  边缘锐度
    edge_width               强边缘的典型宽度（像素）= 边缘两侧明度差 / 峰值梯度的中位数；小 = 锐利（渲染、线稿），大 = 柔和（照片、虚化）。
                             图里没有强边缘时为 0
    edge_density             强边缘像素占全图的比例（0–1）
    soft_share               画面有明暗起伏却没有锐利边缘的面积占比（0–1）：景深虚化，也包含渲染里的柔和渐变
  颜色种类
    chromatic_share          色度 > 0.04 的像素占比；0 = 黑白图
    neutral_share            色度 < 0.02 的像素占比（近中性：灰、黑、白）
    hue_groups_90            覆盖 90% 有色面积所需的色相组数（把色相环分成 24 格，按面积从大到小累加）；多 = 色彩丰富
    hue_spread               色相的环形离散度 1 − R（按色度加权，0 = 单一色相，接近 1 = 均匀分布）
  平坦程度
    flat_share               局部平坦（没有梯度、没有纹理）的面积占比（0–1）；高 = 平涂、卡通、线稿
    gradient_share           纹理低但有稳定斜率的面积占比（0–1）；高 = 3D 渲染、柔和的明暗过渡
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from color_space import srgb_to_oklab
from stage3 import texture as _texture

WORK_SIDE = 512  # 统一的长边

STAT_KEYS = (
    "l_median", "l_p05", "l_p95", "l_range", "dark_share", "bright_share",
    "contrast_dark", "contrast_bright",
    "texture_level", "texture_share", "grain_level",
    "edge_width", "edge_density", "soft_share",
    "chromatic_share", "neutral_share", "hue_groups_90", "hue_spread",
    "flat_share", "gradient_share",
)

_DARK_L = 0.35
_BRIGHT_L = 0.85
_CHROMATIC_C = 0.04
_NEUTRAL_C = 0.02
_HUE_BINS = 24
_TEX_FLOOR = 0.01  # 中尺度纹理能量的底噪门槛（OKLab 单位；平涂区在 0.002 以下，布料、毛发、笔触在 0.01 以上）
_FLAT_GRAD = 0.0012  # σ = 2 平滑后的梯度（各通道合计，每像素）低于它算平坦
_STRONG_GRAD = 0.03  # σ = 1 平滑后的梯度高于它算强边缘候选
_EDGE_CONTRAST = 0.15  # 强边缘两侧的明度差下限
_EDGE_REACH = 6.0  # 沿法线量边缘两侧明度差的距离（像素）
_EDGE_CAP = 20000  # 边缘采样点上限（等间隔取，保持确定性）
_SOFT_WINDOW = 15
_SOFT_RANGE = 0.04
_SOFT_WIDTH = 6.0


def _prepare(rgb: np.ndarray) -> np.ndarray:
    """任意 RGB（uint8 或浮点）-> 长边 WORK_SIDE 的 OKLab float32。"""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = arr[..., :3].astype(np.float32)
    if float(arr.max(initial=0.0)) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    height, width = arr.shape[:2]
    scale = WORK_SIDE / float(max(height, width))
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    if size != (width, height):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        arr = np.clip(cv2.resize(arr, size, interpolation=interp), 0.0, 1.0)
    return np.ascontiguousarray(srgb_to_oklab(arr), dtype=np.float32)


def _grad(img: np.ndarray, sigma: float) -> np.ndarray:
    """高斯平滑后各通道梯度合计的幅值。"""
    sm = cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return np.sqrt((gx * gx + gy * gy).sum(axis=2))


def _sample(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(img, [ys, xs], order=1, mode="nearest")


def _edge_stats(light: np.ndarray) -> tuple[float, float]:
    """强边缘的典型宽度和密度。边缘 = 梯度沿法线方向的局部极大值；宽度 = 两侧明度差 / 峰值梯度。"""
    sm = cv2.GaussianBlur(light, (0, 0), 0.7, borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    mag = np.sqrt(gx * gx + gy * gy)
    iy, ix = np.nonzero(mag > 0.01)
    if iy.size == 0:
        return 0.0, 0.0
    mg = mag[iy, ix]
    nx, ny = gx[iy, ix] / mg, gy[iy, ix] / mg
    ys, xs = iy.astype(np.float32), ix.astype(np.float32)
    # 非极大值抑制：沿法线 ±1 像素的梯度都不比自己大
    keep = (mg >= _sample(mag, ys + ny, xs + nx)) & (mg > _sample(mag, ys - ny, xs - nx))
    ys, xs, mg, nx, ny = ys[keep], xs[keep], mg[keep], nx[keep], ny[keep]
    # 两侧明度差用更平滑的明度（压住颗粒），在 ±_EDGE_REACH 处取
    wide = cv2.GaussianBlur(light, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    delta = np.abs(_sample(wide, ys + ny * _EDGE_REACH, xs + nx * _EDGE_REACH) - _sample(wide, ys - ny * _EDGE_REACH, xs - nx * _EDGE_REACH))
    strong = (delta > _EDGE_CONTRAST) & (mg > 0.03)
    density = float(strong.sum()) / light.size
    if not strong.any():
        return 0.0, density
    width = delta[strong] / mg[strong]
    if width.size > _EDGE_CAP:
        width = width[:: int(np.ceil(width.size / _EDGE_CAP))]
    return float(np.median(width)), density


def measure(rgb: np.ndarray) -> dict:
    """量一张图的体检统计量，见模块说明。返回 {名称: float}。"""
    lab = _prepare(rgb)
    light = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    total = float(light.size)
    out: dict[str, float] = {}

    # 色调
    p05, med, p95 = (float(v) for v in np.percentile(light, [5, 50, 95]))
    out.update(l_median=med, l_p05=p05, l_p95=p95, l_range=p95 - p05)
    out["dark_share"] = float((light < _DARK_L).mean())
    out["bright_share"] = float((light > _BRIGHT_L).mean())

    # 局部对比：7x7 窗口内明度标准差，按中位数分暗半和亮半
    mean = cv2.blur(light, (7, 7), borderType=cv2.BORDER_REFLECT)
    var = np.maximum(cv2.blur(light * light, (7, 7), borderType=cv2.BORDER_REFLECT) - mean * mean, 0.0)
    local = np.sqrt(var)
    low = light < med
    out["contrast_dark"] = float(np.median(local[low])) if low.any() else 0.0
    out["contrast_bright"] = float(np.median(local[~low])) if (~low).any() else 0.0

    # 边缘锐度；边缘区（强边缘及其周围）不参与纹理和平坦的统计
    out["edge_width"], out["edge_density"] = _edge_stats(light)
    g1 = _grad(lab, 1.0)
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    away = cv2.dilate((g1 > _STRONG_GRAD).astype(np.uint8), ring) == 0

    # 纹理 / 噪点
    fine = _texture.fields(lab, {"mt_tex_scale": 1.0})[0]
    mid = _texture.fields(lab, {"mt_tex_scale": 2.0})[0]
    out["texture_level"] = float(np.median(mid[away])) if away.any() else 0.0
    out["grain_level"] = float(np.median(fine[away])) if away.any() else 0.0
    textured = mid > _TEX_FLOOR
    out["texture_share"] = float((textured & away).sum()) / total

    # 软焦：窗口内有明暗起伏，但峰值梯度小（起伏分散在很宽的过渡里）
    wide = cv2.GaussianBlur(light, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT)
    box = np.ones((_SOFT_WINDOW, _SOFT_WINDOW), np.uint8)
    rng = cv2.dilate(wide, box) - cv2.erode(wide, box)
    gmax = cv2.dilate(g1, box)
    soft = (rng > _SOFT_RANGE) & (rng / np.maximum(gmax, 1e-6) > _SOFT_WIDTH)
    out["soft_share"] = float(soft.mean())

    # 颜色种类
    out["chromatic_share"] = float((chroma > _CHROMATIC_C).mean())
    out["neutral_share"] = float((chroma < _NEUTRAL_C).mean())
    chrom = chroma > _CHROMATIC_C
    if chrom.any():
        hue = np.arctan2(lab[..., 2][chrom], lab[..., 1][chrom])
        bins = np.minimum(((hue + np.pi) / (2 * np.pi) * _HUE_BINS).astype(int), _HUE_BINS - 1)
        hist = np.bincount(bins, minlength=_HUE_BINS).astype(np.float64)
        cum = np.cumsum(np.sort(hist)[::-1]) / hist.sum()
        out["hue_groups_90"] = float(int(np.searchsorted(cum, 0.9 - 1e-9)) + 1)
        w = chroma[chrom].astype(np.float64)
        resultant = np.hypot((w * np.cos(hue)).sum(), (w * np.sin(hue)).sum()) / w.sum()
        out["hue_spread"] = float(1.0 - resultant)
    else:
        out["hue_groups_90"] = 0.0
        out["hue_spread"] = 0.0

    # 平坦 / 渐变：σ = 2 平滑后的梯度，扣掉纹理和边缘区
    g2 = _grad(lab, 2.0)
    calm = ~textured & away
    flat = calm & (g2 < _FLAT_GRAD)
    out["flat_share"] = float(flat.mean())
    out["gradient_share"] = float((calm & ~flat).mean())

    return {key: float(out[key]) for key in STAT_KEYS}
