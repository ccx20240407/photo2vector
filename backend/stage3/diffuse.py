"""Conservative relative illumination estimate for matte colour segmentation.

Under neutral multiplicative illumination, linear RGB scales by shading and
OKLab scales by its cube root. The absolute albedo and light level are
ambiguous. We estimate only smooth, supported changes in log lightness and
anchor the median illumination to one.
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scipy.fft import dctn, idctn


class Layers(NamedTuple):
    diffuse: np.ndarray
    shading: np.ndarray


def decompose(lab: np.ndarray) -> Layers:
    """Return relative diffuse OKLab and neutral linear-light shading.

    Multiplying diffuse by the cube root of shading reconstructs input OKLab.
    The estimate is relative and can leave small or sharp cast shadows intact.
    """
    lab = np.asarray(lab, dtype=np.float32)
    height, width = lab.shape[:2]
    scale = min(1.0, 256 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if min(size) < 6:
        return Layers(lab.copy(), np.ones((height, width), np.float32))
    low = cv2.resize(lab, size, interpolation=cv2.INTER_AREA) if size != (width, height) else lab
    lightness = np.maximum(low[..., :1], 0.035)
    log_light = np.log(lightness[..., 0])
    relative_chroma = low[..., 1:] / np.maximum(lightness, 0.12)
    grain_free = cv2.GaussianBlur(log_light, (0, 0), 1.0)
    chroma = cv2.GaussianBlur(relative_chroma, (0, 0), 1.0)
    kernel = np.ones((5, 5), np.uint8)
    light_range = cv2.dilate(grain_free, kernel) - cv2.erode(grain_free, kernel)
    chroma_range = cv2.dilate(chroma, kernel) - cv2.erode(chroma, kernel)
    # Across abrupt luma or relative chroma changes, favour continuity of the
    # illumination. The step is then left in the reflectance approximation.
    edge_strength = (light_range / 0.065)**2 + np.sum((chroma_range / 0.032)**2, axis=2)
    weight = np.exp(-edge_strength)
    weight *= np.clip((lightness[..., 0] - 0.035) / 0.10, 0.0, 1.0)
    # Weight the narrow derivative before spatial averaging so a sharp edge
    # cannot leak into the surrounding illumination estimates.
    gx = np.diff(grain_free, axis=1) * np.minimum(weight[:, :-1], weight[:, 1:])
    gy = np.diff(grain_free, axis=0) * np.minimum(weight[:-1], weight[1:])
    log_field = _integrate(gx, gy)
    log_field -= np.median(log_field)
    # Bound the change where the separation is ambiguous, including very dark
    # texture and diffuse gradients that could also be changes in the material.
    log_field = cv2.GaussianBlur(np.clip(log_field, -0.20, 0.20), (0, 0), 2.5)
    if size != (width, height):
        log_field = cv2.resize(log_field, (width, height), interpolation=cv2.INTER_LINEAR)
    shading = np.exp(3.0 * log_field)
    return Layers(lab / np.cbrt(shading)[..., None], shading)


def _integrate(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Least-squares integration with a weak screen and zero normal flux."""
    height, width = gx.shape[0], gy.shape[1]
    div = np.zeros((height, width), np.float32)
    div[:, :-1] -= gx
    div[:, 1:] += gx
    div[:-1] -= gy
    div[1:] += gy
    x = 2.0 - 2.0 * np.cos(np.pi * np.arange(width, dtype=np.float32) / width)
    y = 2.0 - 2.0 * np.cos(np.pi * np.arange(height, dtype=np.float32) / height)
    screen = (np.pi / (0.75 * max(height, width)))**2
    return idctn(dctn(div, norm="ortho") / (x[None, :] + y[:, None] + screen), norm="ortho")
