"""图像体检表（backend/imagestats.py）的合成图检查。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from imagestats import STAT_KEYS, measure  # noqa: E402


def _three_colour(size=(400, 300)):
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 3] = (200, 60, 60)
    img[:, w // 3 : 2 * w // 3] = (60, 180, 80)
    img[:, 2 * w // 3 :] = (70, 90, 210)
    return img


def _step(blur=0.0, size=(400, 300)):
    w, h = size
    img = np.full((h, w, 3), 40, np.uint8)
    img[:, w // 2 :] = 215
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def _grain(img, sigma=12.0, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def test_all_keys_are_plain_floats():
    stats = measure(_three_colour())
    assert set(stats) == set(STAT_KEYS)
    assert all(type(v) is float for v in stats.values())


def test_dark_image():
    rng = np.random.default_rng(1)
    dark = np.clip(rng.normal(25, 4, (300, 400, 3)), 0, 255).astype(np.uint8)
    bright = np.full((300, 400, 3), 220, np.uint8)
    d, b = measure(dark), measure(bright)
    assert d["l_median"] < 0.25 and d["dark_share"] > 0.95
    assert b["l_median"] > 0.85 and b["bright_share"] > 0.95 and b["dark_share"] == 0.0


def test_flat_image_is_flat_and_untextured():
    stats = measure(_three_colour())
    assert stats["flat_share"] > 0.85
    assert stats["texture_level"] < 0.002 and stats["texture_share"] < 0.02


def test_grain_raises_texture_not_edge_width():
    base = _step()
    clean, noisy = measure(base), measure(_grain(base))
    assert noisy["texture_share"] > clean["texture_share"] + 0.3
    assert noisy["grain_level"] > clean["grain_level"] * 3
    assert abs(noisy["edge_width"] - clean["edge_width"]) < 0.5


def test_blurred_edge_is_wider():
    sharp, soft = measure(_step(0.0)), measure(_step(4.0))
    assert sharp["edge_width"] > 0 and soft["edge_width"] > sharp["edge_width"] + 3


def test_ramp_is_gradient_not_texture_not_flat():
    ramp = np.tile(np.linspace(20, 235, 400, dtype=np.float32), (300, 1))
    stats = measure(np.repeat(ramp[..., None], 3, axis=2).astype(np.uint8))
    assert stats["gradient_share"] > 0.8
    assert stats["flat_share"] < 0.1 and stats["texture_share"] < 0.05


def test_grey_image_has_no_chroma():
    rng = np.random.default_rng(2)
    grey = np.repeat(np.clip(rng.normal(120, 30, (300, 400, 1)), 0, 255).astype(np.uint8), 3, axis=2)
    stats = measure(grey)
    assert stats["chromatic_share"] == 0.0 and stats["hue_groups_90"] == 0.0
    assert stats["neutral_share"] > 0.99


def test_hue_groups_counts_distinct_colours():
    assert measure(_three_colour())["hue_groups_90"] >= 3


def test_size_invariance():
    img = cv2.GaussianBlur(_three_colour((600, 450)), (0, 0), 3.0)
    cv2.circle(img, (300, 200), 90, (240, 230, 40), -1, cv2.LINE_AA)
    small = cv2.resize(img, (300, 225), interpolation=cv2.INTER_AREA)
    a, b = measure(img), measure(small)
    for key in ("l_median", "l_range", "dark_share", "chromatic_share", "neutral_share", "flat_share"):
        assert abs(a[key] - b[key]) < 0.1, key


def test_deterministic_and_float_input():
    img = _grain(_step(1.5))
    assert measure(img) == measure(img.copy())
    f = measure(img.astype(np.float32) / 255.0)
    u = measure(img)
    assert abs(f["l_median"] - u["l_median"]) < 1e-4
