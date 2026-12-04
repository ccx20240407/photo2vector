"""分区方式按图选择（P-3，partition_mode="auto"）：在固有色分区（material）和色调分离分区（tone）之间选一个。

两种分区各有所长（见 docs/ROADMAP.md 第 2f、2g 节）：固有色分区刻意忽略明暗、按颜色归并，画面的信息在「颜色的不同」
上时（平涂、硬边、按色块区分物体的图：潮玩、蓝砖、墨线卡通）做得好；色调分离分区按明暗等值线切块，画面的信息在
「明暗的起伏」上时（靠光影立形的照片和厚涂：海滩、沙发女孩、暗场钢琴、骑士）做得好。所以只量两个连续的量：

  chroma_edge     强边缘上的对比有多大一部分是色度（a、b）而不是明度：强边缘 = 梯度最强的 10% 像素，
                  比值 = Σ|∇ab|² / Σ(|∇L|² + |∇ab|²)。高 = 边缘靠颜色区分。
  contrast_bright 明度不低于中位数的那一半像素里，局部明度标准差（7 × 7 窗口）的中位数（与 imagestats.py 的同名量相同）。
                  高 = 亮部里有明暗结构（受光面上的形体、纹理）。

得分 = ((CHROMA_REF − chroma_edge) / CHROMA_SCALE + (contrast_bright − BRIGHT_REF) / BRIGHT_SCALE) / 2 − THRESHOLD，
大于 0 选 tone，否则选 material；|得分| 就是离门槛的距离（两个量都以调参集的标准差为单位）。
常数在调参集 11 张上定：REF、SCALE 是这 11 张的均值和标准差，THRESHOLD 是两组之间空隙的中点。
**这条规则很脆弱**：11 张里只有 3 张偏向 material，这两个量是在许多候选里挑出来的；嵌套留一（连挑量一起重做）时
留出的 3 张 material 样张全都判错。拿不准的图请在工作台手动选。

两个量都在长边 512 的图上量（原图优先；没有原图时用去纹理图），约几十毫秒。结果记在 partition["extraction"]["auto"]。
"""

from __future__ import annotations

import cv2
import numpy as np

from color_space import srgb_to_oklab

SIDE = 512
CHROMA_REF = 0.0444
CHROMA_SCALE = 0.0190
BRIGHT_REF = 0.0220
BRIGHT_SCALE = 0.0217
THRESHOLD = -0.36


def _grad(channel: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def _prepare_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float32)
    arr = np.clip(arr[..., :3], 0.0, 1.0)
    return srgb_to_oklab(_shrink(arr)).astype(np.float32)


def _shrink(img: np.ndarray) -> np.ndarray:
    height, width = img.shape[:2]
    scale = SIDE / float(max(height, width))
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    if size == (width, height):
        return np.ascontiguousarray(img, np.float32)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(np.ascontiguousarray(img, np.float32), size, interpolation=interp)


def measure(source_rgb: np.ndarray | None = None, lab: np.ndarray | None = None) -> dict:
    """两个统计量。source_rgb 优先（原图，uint8 或 [0,1] 浮点）；否则用 lab（OKLab）。"""
    if source_rgb is not None:
        img = _prepare_rgb(source_rgb)
    else:
        img = _shrink(np.nan_to_num(np.asarray(lab, np.float32)))
    sm = cv2.GaussianBlur(img, (0, 0), 1.0)
    g_l = _grad(np.ascontiguousarray(sm[..., 0]))
    g_ab2 = _grad(np.ascontiguousarray(sm[..., 1])) ** 2 + _grad(np.ascontiguousarray(sm[..., 2])) ** 2
    g2 = g_l ** 2 + g_ab2
    strong = g2 > np.percentile(g2, 90)
    chroma_edge = float(g_ab2[strong].sum() / max(float(g2[strong].sum()), 1e-12))
    light = np.ascontiguousarray(img[..., 0])
    mean = cv2.blur(light, (7, 7), borderType=cv2.BORDER_REFLECT)
    var = np.maximum(cv2.blur(light * light, (7, 7), borderType=cv2.BORDER_REFLECT) - mean * mean, 0.0)
    local = np.sqrt(var)
    upper = light >= float(np.median(light))
    contrast_bright = float(np.median(local[upper])) if upper.any() else 0.0
    return {"chroma_edge": chroma_edge, "contrast_bright": contrast_bright}


def choose(source_rgb: np.ndarray | None = None, lab: np.ndarray | None = None) -> dict:
    """返回 {"chosen": "material" | "tone", "score", "stats", "terms", "reason"}，可直接放进 extraction。"""
    stats = measure(source_rgb, lab)
    colour = (CHROMA_REF - stats["chroma_edge"]) / CHROMA_SCALE
    bright = (stats["contrast_bright"] - BRIGHT_REF) / BRIGHT_SCALE
    score = 0.5 * (colour + bright) - THRESHOLD
    chosen = "tone" if score > 0 else "material"
    if chosen == "tone":
        reason = "边缘多靠明暗、亮部有明暗结构：按明暗切块（色调分离）"
    else:
        reason = "边缘多靠颜色、亮部平整：按固有色分区"
    return {
        "chosen": chosen,
        "score": round(float(score), 3),
        "stats": {key: round(float(value), 4) for key, value in stats.items()},
        # 两项各自的贡献（以调参集标准差为单位，正数偏向 tone）
        "terms": {"colour": round(float(colour), 3), "bright": round(float(bright), 3), "threshold": THRESHOLD},
        "source": "raw" if source_rgb is not None else "lab",
        "reason": reason,
    }
