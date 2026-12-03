"""纹理线索（E-6）：固有色分区的合并判据里加入「表面纹样」。

去纹理后的图里，条纹抱枕和脸的平均色可以很接近；一片岩石、头发又会因为纹理被切在哪里而碎成均值不同的几块。
两者说的是同一件事：纹样本身是「同一种材质」的一部分。这里从原图（未去纹理）取纹理，按多个尺度描述：

- 每个尺度 s 的带通能量：E_s = sqrt(G_s * |I − G_s * I|²)，I 为 OKLab（三个通道一起），G_s 为高斯。
  线性的明暗渐变、柔和的虚化被 G_s 完整保留，残差为零，所以渐变不会被当成纹理。
- 单条阶跃（物体边缘）在 E_s 里也有一条亮带，会把每块区域的边缘都算成「有纹理」。所以再乘起伏比例
  f_s = 1 − |G_s * ∇I| / (G_s * |∇I|)（相对全变差的思路）：窗口里的梯度同向（阶跃、渐变）时 f ≈ 0，
  来回起伏（条纹、颗粒、毛发）时 f ≈ 1。
- 三个尺度（细、中、粗：σ = mt_tex_scale × 1、2、4 个工作尺寸像素），对应「细层级看细节、中层级看局部、粗层级看大关系」。
- 每个流域记各尺度 log E_s 的直方图（可加，合并 O(1)）；区域的纹理强度取直方图的中位数（对区域边上的
  阶跃、零星的五官等稳健），再减去本尺度的底噪门槛：t_s = max(log 中位数 − log 门槛, 0)。
  低于门槛（平涂、皮肤、虚化的背景）一律为 0：没有纹理的地方线索完全沉默。
- 两块的纹理距离 d = 各尺度 t_s 差的均方根。合并代价（颜色部分 C）改为
    C · (1 − w · (1 − min(1, ΔE² / (mt_tex_share · A_弱)²))) + h · (mt_tex_diff · max(d − mt_tex_margin, 0))²
  w = max(0, 1 − d / mt_tex_margin)，
  h 为 Ward 质量因子 m_a·m_b/(m_a+m_b)，ΔE 为两块均值的色差，A_弱 为两块里较弱一块的纹理幅度（OKLab 单位）。
  后一项把纹理当作一个额外的特征通道（与色差² 同单位）：纹理明显不同就难并，平均色相同也不并；
  它再乘边界的边缘强度（去纹理图上的，封顶 1）：只有沿真实边缘的纹理差才算数，景深、运动模糊造成的纹理强弱渐变不切；
  前一项：两边纹理相近时，比纹理自身起伏还小的均值差（纹样被切在哪里造成的）几乎不算数，平均色略有不同也并。
  两块都没有纹理时 d = 0、A = 0，代价与不加线索时逐位相同。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# 默认关闭（mt_tex=0，分区与没有这条线索时逐位相同）。打开后能把均值色相同、纹样不同的东西分开（沙发女孩的脸与条纹抱枕），
# 但调参集上白罐的背光面并进了背景、条纹被并成一种材质后不再画出，留出集的边界精确和假轮廓也越过了门槛，所以只作为可选项。
# mt_tex 总开关（0 关闭，1 打开）；mt_tex_scale 三个尺度中最细一档的高斯 σ（工作尺寸的像素；纹理是像素尺度的现象，不随画幅折算），
# 中、粗两档依次 ×2；mt_tex_floor 最细一档的底噪门槛（纹理能量，OKLab 单位），中、粗两档依次 ×1.6、×2.4；
# mt_tex_diff 纹理不同的代价系数（一个对数单位的纹理差折合多少 OKLab 色差），mt_tex_margin 视为「相同纹理」的距离（自然对数单位），
# mt_tex_share 纹理相同时，多大的均值色差（以纹理幅度的倍数计）可以算作纹样本身的起伏；
# mt_tex_edge 纹理代价按共享边界的边缘强度 / mt_tex_edge（封顶 1）计入（0 不看边缘）。
TX_DEFAULTS = {
    "mt_tex": 0.0,
    "mt_tex_scale": 2.0,
    "mt_tex_floor": 0.02,
    "mt_tex_diff": 1.0,
    "mt_tex_margin": 0.4,
    "mt_tex_share": 3.0,
    "mt_tex_edge": 0.5,
}
TX_RANGES = {
    "mt_tex": (0.0, 1.0),
    "mt_tex_scale": (0.25, 8.0),
    "mt_tex_floor": (0.001, 1.0),
    "mt_tex_diff": (0.0, 10.0),
    "mt_tex_margin": (0.01, 10.0),
    "mt_tex_share": (0.0, 20.0),
    "mt_tex_edge": (0.0, 10.0),
}

_SCALES = (1.0, 2.0, 4.0)  # 相对 mt_tex_scale 的倍数：细、中、粗
_FLOOR_STEP = (1.0, 1.6, 2.4)  # 门槛随尺度递增（粗尺度的窗口里自然含有更多结构）
_BINS = 32
_LOG_LO = math.log(0.002)
_LOG_HI = math.log(0.6)


def enabled(opts: dict) -> bool:
    return float(opts.get("mt_tex", 0.0)) > 0


def fields(image: np.ndarray, opts: dict) -> list[np.ndarray]:
    """各尺度的纹理能量 E_s · f_s（与 image 同尺寸，float32），见模块说明。"""
    image = np.ascontiguousarray(image, dtype=np.float32)
    base = float(opts["mt_tex_scale"])
    border = cv2.BORDER_REFLECT
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, borderType=border) / 8.0
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, borderType=border) / 8.0
    mag = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    out = []
    for mult in _SCALES:
        sigma = max(base * mult, 0.5)
        resid = image - cv2.GaussianBlur(image, (0, 0), sigma, borderType=border)
        energy = np.sqrt(np.maximum(cv2.GaussianBlur((resid * resid).sum(axis=2), (0, 0), sigma, borderType=border), 0.0))
        # 起伏比例：窗口内梯度幅值之和（全变差）里，方向互相抵消的部分。单条阶跃、渐变的梯度同向，不抵消，为 0；
        # 条纹、颗粒来回起伏，接近 1。
        total = cv2.GaussianBlur(mag, (0, 0), sigma, borderType=border)
        bx = cv2.GaussianBlur(gx, (0, 0), sigma, borderType=border)
        by = cv2.GaussianBlur(gy, (0, 0), sigma, borderType=border)
        net = np.sqrt((bx * bx + by * by).sum(axis=2))
        swing = np.clip(1.0 - net / np.maximum(total, 1e-6), 0.0, 1.0)
        out.append((energy * swing).astype(np.float32))
    return out


def histograms(basins: np.ndarray, maps: list[np.ndarray]) -> np.ndarray:
    """每个流域、每个尺度的 log E 直方图（像素数），形状 (流域数, 尺度数 × _BINS)。"""
    count = int(basins.max()) + 1
    flat = basins.ravel().astype(np.int64)
    blocks = []
    for energy in maps:
        val = np.log(np.maximum(energy.ravel().astype(np.float64), 1e-9))
        idx = np.clip(((val - _LOG_LO) / (_LOG_HI - _LOG_LO) * _BINS).astype(np.int64), 0, _BINS - 1)
        hist = np.bincount(flat * _BINS + idx, minlength=count * _BINS).reshape(count, _BINS)
        blocks.append(hist.astype(np.float64))
    return np.concatenate(blocks, axis=1)


def _floors(opts: dict) -> np.ndarray:
    return np.log(np.asarray(_floor_values(opts), np.float64))


def describe(hist: np.ndarray, opts: dict) -> np.ndarray:
    """区域的纹理强度 t_s（每个尺度一项，≥ 0）：直方图中位数（log E）超出门槛的部分。hist 可以是一行或多行。"""
    hist = np.atleast_2d(np.asarray(hist, np.float64))
    rows = hist.shape[0]
    scales = hist.shape[1] // _BINS
    cube = hist.reshape(rows, scales, _BINS)
    total = cube.sum(axis=2, keepdims=True)
    cum = np.cumsum(cube, axis=2) / np.maximum(total, 1e-12)
    # 中位数：累计分布越过 0.5 的那一格，格内线性插值
    pos = np.argmax(cum >= 0.5, axis=2)
    prev = np.take_along_axis(np.concatenate([np.zeros((rows, scales, 1)), cum[..., :-1]], axis=2), pos[..., None], axis=2)[..., 0]
    here = np.take_along_axis(cube / np.maximum(total, 1e-12), pos[..., None], axis=2)[..., 0]
    frac = np.clip((0.5 - prev) / np.maximum(here, 1e-12), 0.0, 1.0)
    width = (_LOG_HI - _LOG_LO) / _BINS
    median = _LOG_LO + (pos + frac) * width
    out = np.maximum(median - _floors(opts)[None, :scales], 0.0)
    out[total[..., 0] <= 0] = 0.0
    return out


def terms(t_a, t_b, dist2: float, opts: dict) -> tuple[float, float]:
    """(颜色代价的乘数, 纹理代价)。t_a、t_b 为 describe 的一行（长度 = 尺度数），dist2 为两块均值的色差²。

    纹理代价 = (mt_tex_diff · max(d − mt_tex_margin, 0))²，与色差² 同单位（mt_tex_diff 是一个对数单位的纹理差
    折合多少 OKLab 色差），调用方再乘 Ward 质量因子。
    乘数 = 1 − w · (1 − min(1, dist2 / (mt_tex_share · A_弱)²))，w = max(0, 1 − d / mt_tex_margin)：
    A 为纹理幅度（超过门槛的各尺度纹理能量中最大的一个，OKLab 单位），取两块里较弱的一块。
    均值差比纹理自身的起伏还小时，这点色差多半只是纹样被切在哪里，颜色代价按 (ΔE / (mt_tex_share · A))² 打折；
    均值差超过 mt_tex_share 倍纹理幅度时不打折。两块都没有纹理时返回 (1, 0)。"""
    n = len(t_a)
    floors = _floor_values(opts)
    diff2 = 0.0
    amp_a = amp_b = 0.0
    for i in range(n):
        a = float(t_a[i])
        b = float(t_b[i])
        diff2 += (a - b) * (a - b)
        if a > 0.0:
            amp_a = max(amp_a, floors[i] * math.exp(a))
        if b > 0.0:
            amp_b = max(amp_b, floors[i] * math.exp(b))
    if amp_a <= 0.0 and amp_b <= 0.0:
        return 1.0, 0.0
    dist = math.sqrt(diff2 / n)
    margin = float(opts["mt_tex_margin"])
    over = float(opts["mt_tex_diff"]) * max(dist - margin, 0.0)
    near = max(0.0, 1.0 - dist / margin)
    share = 1.0
    reach = float(opts["mt_tex_share"]) * min(amp_a, amp_b)
    if near > 0.0 and reach > 0.0:
        share = 1.0 - near * (1.0 - min(1.0, dist2 / (reach * reach)))
    return share, over * over


def _floor_values(opts: dict) -> list[float]:
    return [float(opts["mt_tex_floor"]) * step for step in _FLOOR_STEP]
