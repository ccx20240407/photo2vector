"""暗部结构在去纹理里的保留（E-0）：按相对对比度重标明度后再去纹理。"""

from __future__ import annotations

import numpy as np
import pytest

from color_space import oklab_to_srgb, srgb_to_oklab
from presets import UNIVERSAL
from smoothing import ToneMap, remove_texture

_SIZE = 192


def _u8_from_lab(lab: np.ndarray) -> np.ndarray:
    return np.clip(np.round(oklab_to_srgb(lab) * 255.0), 0, 255).astype(np.uint8)


def _scene(background_l: float, block_l: float, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """左半边亮（L=0.85，给分位数一个亮的枢轴），右半边暗背景里放一块稍亮的暗块。"""
    lab = np.zeros((_SIZE, _SIZE, 3), np.float32)
    lab[..., 0] = background_l
    lab[:, : _SIZE // 2, 0] = 0.85
    lab[60:132, 120:176, 0] = block_l
    if noise > 0:
        rng = np.random.default_rng(seed)
        lab[..., 0] += rng.normal(0.0, noise, lab.shape[:2]).astype(np.float32)
    return _u8_from_lab(lab)


def _block_step(lab: np.ndarray) -> float:
    inner = float(lab[76:116, 132:164, 0].mean())
    outer = float(np.concatenate([lab[76:116, 104:112, 0].ravel(), lab[76:116, 182:190, 0].ravel()]).mean())
    return inner - outer


def _run(rgb: np.ndarray, tone: float) -> np.ndarray:
    """默认的枢轴和噪声底（presets.UNIVERSAL）。"""
    return remove_texture(rgb, "l0", 4.5, tone_adapt=tone, tone_floor=UNIVERSAL["tone_floor"],
                          tone_pivot=UNIVERSAL["tone_pivot"])[1]


def test_tone_map_round_trip_and_identity_above_pivot():
    tone = ToneMap(pivot=0.7, floor=0.05, strength=1.0)
    rng = np.random.default_rng(1)
    lab = np.stack([rng.uniform(0.0, 1.0, 4000), rng.normal(0, 0.05, 4000), rng.normal(0, 0.05, 4000)], axis=1)
    lab = lab.astype(np.float32).reshape(40, 100, 3)
    back = tone.inverse(tone.forward(lab))
    assert np.max(np.abs(back - lab)) < 2e-4
    bright = lab[..., 0] >= 0.7
    fwd = tone.forward(lab)
    assert np.max(np.abs(fwd[bright] - lab[bright])) < 2e-4
    # 枢轴以下：等比例的明度差在重标后近似等距（韦伯）
    pair = np.array([[[0.20, 0, 0], [0.30, 0, 0], [0.40, 0, 0], [0.60, 0, 0]]], np.float32)
    t = tone.forward(pair)[0, :, 0]
    assert (t[1] - t[0]) == pytest.approx(t[3] - t[2], rel=0.15)


def test_dark_block_survives_while_equal_noise_does_not():
    # 暗块比暗背景亮 0.10 明度：亮度比约 2.9 倍（相对大），绝对值却和亮处被抹掉的台阶一样。
    step = 0.10
    rgb = _scene(0.20, 0.20 + step)
    assert _block_step(_run(rgb, 0.0)) < 0.2 * step
    assert _block_step(_run(rgb, 1.0)) > 0.6 * step
    # 同样 0.10 的台阶放在亮处（0.6 → 0.7，相对小）：开不开都照旧抹平，亮部行为不变。
    bright = _scene(0.60, 0.60 + step)
    assert abs(_block_step(_run(bright, 1.0)) - _block_step(_run(bright, 0.0))) < 0.01
    # 同幅度的像素级随机噪声（±1σ 的跨度等于台阶，σ=0.05）在开启后仍被抹平：噪声底封住了增益。
    noisy = _scene(0.20, 0.20, noise=0.5 * step, seed=3)
    raw = srgb_to_oklab(noisy.astype(np.float32) / 255.0)[20:172, 110:186, 0]
    out = _run(noisy, 1.0)[20:172, 110:186, 0]
    assert float(out.std()) < 0.25 * float(raw.std())


def test_bright_image_unchanged():
    rng = np.random.default_rng(7)
    lab = np.zeros((_SIZE, _SIZE, 3), np.float32)
    lab[..., 0] = 0.8
    lab[40:150, 50:140, 0] = 0.9
    lab[..., 0] += rng.normal(0, 0.01, lab.shape[:2]).astype(np.float32)
    rgb = _u8_from_lab(lab)
    off = _run(rgb, 0.0)
    on = _run(rgb, 1.0)
    assert float(np.abs(on - off).max()) < 0.01


def test_off_is_bitwise_identical():
    rgb = _scene(0.2, 0.235, noise=0.01)
    base = remove_texture(rgb, "l0", 4.5)
    off = remove_texture(rgb, "l0", 4.5, tone_adapt=0.0, tone_floor=0.2, tone_pivot=0.5)
    assert np.array_equal(base[1], off[1])
    assert np.array_equal(base[0], off[0])
    lab = srgb_to_oklab(rgb.astype(np.float32) / 255.0)
    assert lab.shape == base[1].shape
