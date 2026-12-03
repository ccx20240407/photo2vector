"""色彩保真：独立渲染 vs 轻度平滑原图，在 OKLab 下比色差。"""

from __future__ import annotations

import cv2
import numpy as np

from color_space import srgb_to_oklab

BAD_DE = 0.10
CONSIST_DE = 0.05


def blur_sigma(size: tuple[int, int]) -> float:
    return 0.002 * float(max(size))


def blob_radius(size: tuple[int, int]) -> int:
    """开运算半径，与边界容差同量级：沿边一两像素宽的错位不会把散点连成一大片。"""
    return int(round(max(2.0, 0.003 * float(max(size)))))


def reference_rgb(image_rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """原图按面积插值缩到画布尺寸，再做 σ = 0.002 × 长边的高斯平滑。返回 float32 [0, 1]。"""
    width, height = int(size[0]), int(size[1])
    rgb = np.asarray(image_rgb)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / np.float32(255.0)
    sigma = blur_sigma(size)
    if sigma > 0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    return np.clip(arr, 0.0, 1.0)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / np.float32(255.0)
    return srgb_to_oklab(arr.astype(np.float32))


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    diff = lab_a.astype(np.float32) - lab_b.astype(np.float32)
    return np.sqrt(np.sum(diff * diff, axis=2))


def color_stats(de: np.ndarray, size: tuple[int, int]) -> dict:
    bad = de > BAD_DE
    blob, _mask = largest_blob(bad, blob_radius(size))
    return {
        "mean": round(float(de.mean()), 5),
        "p90": round(float(np.percentile(de, 90)), 5),
        "bad_frac": round(float(bad.mean()), 5),
        "largest_blob": round(float(blob), 5),
    }


def largest_blob(bad: np.ndarray, radius: int) -> tuple[float, np.ndarray]:
    """先用圆盘开运算去掉细条，再取最大 8 连通块；返回其占画布比例和掩码。"""
    mask = bad.astype(np.uint8)
    if radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return 0.0, np.zeros(bad.shape, bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    return float(areas[best - 1]) / float(bad.size), labels == best


def consistency(render_rgb: np.ndarray, preview_rgb: np.ndarray) -> dict:
    """独立渲染 vs 内部预览：差异大说明预览和导出的 SVG 不一致。"""
    if render_rgb.shape != preview_rgb.shape:
        preview_rgb = cv2.resize(preview_rgb, (render_rgb.shape[1], render_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    de = delta_e(to_lab(render_rgb), to_lab(preview_rgb))
    return {"mean": round(float(de.mean()), 5), "frac_gt_005": round(float((de > CONSIST_DE).mean()), 5)}


def heatmap(reference: np.ndarray, render_rgb: np.ndarray, de: np.ndarray, blob_mask: np.ndarray, vmax: float = 0.30) -> np.ndarray:
    """三栏：平滑原图 | 独立渲染 | ΔE 热图（白线 = ΔE 0.10 等值线，品红 = 最大坏块）。"""
    ref_u8 = np.clip(np.round(reference * 255.0), 0, 255).astype(np.uint8)
    gray = np.clip(np.round(de / vmax * 255.0), 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    bad = (de > BAD_DE).astype(np.uint8)
    contours, _ = cv2.findContours(bad, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(heat, contours, -1, (255, 255, 255), 1)
    if np.any(blob_mask):
        contours, _ = cv2.findContours(blob_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heat, contours, -1, (255, 0, 255), 3)
    gap = np.full((ref_u8.shape[0], 6, 3), 16, np.uint8)
    return np.hstack([ref_u8, gap, render_rgb, gap, heat])
