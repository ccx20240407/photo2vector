"""分析用的影调校正（P-2，stage3.tone）：暗图里低对比的形状在校正后找得到、颜色仍是原图的暗色；
正常曝光的图开关前后逐位相同；强度 0 与关闭逐位相同；曲线单调、随统计量连续变化；暗部平坦区的噪点不出区域。"""

import numpy as np

from stage3 import draw, extract, tone

SIDE = 200
DARK = (0.17, 0.01, 0.02)
SHAPE = (0.20, 0.012, 0.022)
LIGHT = (0.8, 0.02, 0.05)


def _noisy(lab, noise, seed=3):
    rng = np.random.default_rng(seed)
    lab = lab.copy()
    lab[..., 0] += rng.normal(0.0, noise, lab.shape[:2]).astype(np.float32)
    return lab


def _dark_picture(noise=0.002):
    """暗背景上一块只亮 0.03 的形状，右边一条亮带（真实的暗调图也有亮部，色彩离散度因此不小）。"""
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = DARK
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    shape = (np.abs(xx - 90) < 30) & (np.abs(yy - 95) < 44)
    lab[shape] = SHAPE
    lab[:, 160:] = LIGHT
    return _noisy(lab, noise), shape


def _extract(lab, **extra):
    return extract(lab, [], {"preset": "illustration", **extra})


def _region_of(scene, mask):
    labels = scene["partition"]["labels"]
    return np.bincount(labels[mask].ravel()).argmax()


def test_dark_low_contrast_shape_found_only_with_normalisation_and_keeps_dark_colour():
    lab, shape = _dark_picture()
    off = _extract(lab, tn_strength=0.0)
    on = _extract(lab, tn_strength=1.0)
    ring = ~shape
    ring[:, 150:] = False
    # 不校正：形状并进背景（同一个区域）
    assert _region_of(off, shape) == _region_of(off, ring)
    # 校正后：形状自成一块，基本贴合
    inside = _region_of(on, shape)
    assert inside != _region_of(on, ring)
    got = on["partition"]["labels"] == inside
    assert (got & shape).sum() >= 0.85 * shape.sum() and (got & ~shape).sum() <= 0.15 * shape.sum()
    # 颜色取原图：明度是原来的暗色，不是拉开后的
    fill = on["partition"]["fill"]
    assert abs(float(fill[inside][0]) - SHAPE[0]) < 0.01
    assert abs(float(fill[_region_of(on, ring)][0]) - DARK[0]) < 0.01
    assert on["partition"]["extraction"]["tone"]["alpha"] > 0.99
    # 画出来的整体明度与不校正时相差不大（影调氛围保留）
    l_on = np.asarray(draw(on)["previews"]["shapes"], np.float32).mean()
    l_off = np.asarray(draw(off)["previews"]["shapes"], np.float32).mean()
    assert abs(l_on - l_off) < 3.0


def test_normally_exposed_picture_is_identical_with_feature_on_and_off():
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = (0.62, 0.02, 0.03)
    lab[40:160, 60:140] = (0.35, 0.08, 0.05)
    lab[80:120, 20:50] = (0.85, -0.03, 0.01)
    lab = _noisy(lab, 0.003)
    off = draw(_extract(lab, tn_strength=0.0))
    on = draw(_extract(lab, tn_strength=1.0))
    assert on["svg_text"] == off["svg_text"]
    assert tone.plan(lab, {"tn_strength": 1.0}) is None


def test_strength_zero_is_todays_behaviour():
    lab, _shape = _dark_picture()
    default = draw(extract(lab, [], {"preset": "illustration", "tn_strength": 0.0}))
    # 不经过任何影调代码路径：faithful（rd 分区）同样不受影响
    assert tone.plan(lab, {"tn_strength": 0.0}) is None
    scene = _extract(lab, tn_strength=0.0)
    assert "tone" not in scene["partition"]["extraction"]
    assert draw(scene)["svg_text"] == default["svg_text"]


def test_curve_monotonic_and_continuous_in_statistics():
    rng = np.random.default_rng(1)
    base = np.clip(rng.normal(0.3, 0.12, (120, 120)), 0.0, 1.0).astype(np.float32)
    base = base.reshape(120, 120)
    probe = np.linspace(-0.05, 1.05, 400)
    prev = None
    prev_alpha = None
    # 整体提亮一点点地扫过 tn_pivot 附近：α 和曲线都连续变化，没有跳变
    for shift in np.linspace(-0.05, 0.2, 101):
        lab = np.zeros((120, 120, 3), np.float32)
        lab[..., 0] = base + shift
        curve = tone.plan(lab, {"tn_strength": 1.0})
        values = probe.copy() if curve is None else curve(probe)
        assert np.all(np.diff(values) >= 0.0)
        alpha = 0.0 if curve is None else curve.alpha
        if prev is not None:
            assert abs(alpha - prev_alpha) < 0.06
            assert float(np.abs(values - prev).max()) < 0.06
        prev, prev_alpha = values, alpha
    assert prev_alpha == 0.0  # 中位数高过 tn_pivot：恒等


def test_strength_scales_curve_continuously():
    lab, _shape = _dark_picture()
    probe = np.linspace(0.0, 1.0, 200)
    curves = [tone.plan(lab, {"tn_strength": s}) for s in (0.25, 0.5, 1.0)]
    alphas = [c.alpha for c in curves]
    assert alphas == sorted(alphas)
    lifts = [float((c(probe) - probe).max()) for c in curves]
    assert lifts == sorted(lifts) and lifts[0] > 0


def test_noise_in_dark_flat_area_creates_no_regions():
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = DARK
    lab[:, 150:] = (0.55, 0.03, 0.04)  # 一块真实的亮区，暗部仍占大半
    lab = _noisy(lab, 0.006, seed=11)
    on = _extract(lab, tn_strength=1.0)
    assert on["partition"]["extraction"]["tone"]["alpha"] > 0.99
    labels = on["partition"]["labels"]
    area = np.bincount(labels.ravel())
    area = area[area > 0]
    # 暗的平坦区里噪点不成区域：只有暗、亮两块
    assert len(area) == 2
