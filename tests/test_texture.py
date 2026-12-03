"""纹理线索（stage3.texture，E-6）的合成图回归：同色的条纹 / 平涂分开、被条纹切开的一块并回、平涂图与渐变不受影响。"""

import numpy as np

from stage3 import texture
from stage3.material import build

SIDE = 160
ON = {"mt_tex": 1.0}


def _image(fill, noise=0.004, seed=7) -> np.ndarray:
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = fill
    rng = np.random.default_rng(seed)
    lab[..., 0] += rng.normal(0.0, noise, (SIDE, SIDE)).astype(np.float32)
    return lab


def _stripes(lab: np.ndarray, region, period: int, delta) -> np.ndarray:
    """在 region 里叠加竖条纹：偶数条 +delta，奇数条 −delta（均值不变）。"""
    out = lab.copy()
    xx = np.arange(SIDE)[None, :]
    sign = np.where((xx // (period // 2)) % 2 == 0, 1.0, -1.0).astype(np.float32)
    sign = np.broadcast_to(sign, lab.shape[:2])
    delta = np.asarray(delta, np.float32)
    out[region] += sign[region][..., None] * delta
    return out


def _run(lab, raw=None, **extra):
    sal = np.full(lab.shape[:2], 0.3, np.float32)
    params = {"mt_min_regions": 1, "shade_levels": 0, "mt_tex": 0.0, **extra}
    return build(lab, sal, [], params, raw_lab=raw)


def _majority(labels, mask):
    return int(np.bincount(labels[mask].ravel()).argmax())


def test_flat_and_gradient_images_have_no_texture():
    flat = _image((0.6, 0.02, 0.03))
    grad = _image((0.4, 0.02, 0.03))
    grad[..., 0] += np.linspace(0.0, 0.3, SIDE, dtype=np.float32)[None, :]
    # 柔和的虚化边（高斯模糊的阶跃）同样不是纹理
    blur = _image((0.4, 0.02, 0.03))
    blur[..., 0] += (0.25 / (1.0 + np.exp(-(np.arange(SIDE) - SIDE / 2) / 6.0))).astype(np.float32)[None, :]
    basins = np.zeros((SIDE, SIDE), np.int32)
    basins[:, SIDE // 2:] = 1
    opts = {**texture.TX_DEFAULTS, **ON}
    for img in (flat, grad, blur):
        t = texture.describe(texture.histograms(basins, texture.fields(img, opts)), opts)
        assert np.all(t == 0.0)
    striped = _stripes(flat, np.s_[:, :], 8, (0.15, 0.0, 0.0))
    t = texture.describe(texture.histograms(basins, texture.fields(striped, opts)), opts)
    assert np.all(t > 0.3)


def test_terms_are_neutral_without_texture():
    opts = {**texture.TX_DEFAULTS, **ON}
    assert texture.terms([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.01, opts) == (1.0, 0.0)
    share, excess = texture.terms([0.0, 0.0, 0.0], [1.5, 1.5, 1.5], 0.01, opts)
    assert share == 1.0 and excess > 0.0
    share, excess = texture.terms([1.2, 1.4, 1.5], [1.2, 1.4, 1.5], 0.01, opts)
    assert share < 1.0 and excess == 0.0


def test_flat_picture_partition_is_identical_with_cue_on_and_off():
    lab = _image((0.35, 0.02, 0.02))
    lab[:, SIDE // 2:] = (0.70, -0.04, 0.05)
    lab[40:100, 20:60] = (0.5, 0.08, 0.02)
    lab[..., 0] += np.linspace(0.0, 0.1, SIDE, dtype=np.float32)[:, None]
    raw = lab + np.random.default_rng(3).normal(0.0, 0.003, lab.shape).astype(np.float32)
    off = _run(lab, raw, mt_max_regions=8)
    on = _run(lab, raw, mt_max_regions=8, **ON)
    assert np.array_equal(off["labels"], on["labels"])
    assert np.array_equal(off["fill"], on["fill"])


def test_smooth_gradient_is_not_split_by_the_cue():
    lab = _image((0.45, 0.03, 0.02))
    lab[..., 0] += np.linspace(0.0, 0.25, SIDE, dtype=np.float32)[None, :]
    out = _run(lab, lab.copy(), mt_max_regions=8, **ON)
    assert out["region_count"] == 1


def test_equal_mean_colour_stripes_and_flat_do_not_merge():
    # 去纹理后两半同色（lab 均匀）；原图右半是红白条纹，左半是平的。颜色统计分不开，纹理分得开。
    base = (0.72, 0.06, 0.03)
    lab = _image(base)
    raw = _stripes(_image(base, seed=11), np.s_[:, SIDE // 2:], 8, (0.14, 0.05, 0.0))
    left, right = np.s_[10:150, 10:70], np.s_[10:150, 90:150]
    off = _run(lab, raw, mt_max_regions=8)["labels"]
    assert _majority(off, left) == _majority(off, right)
    out = _run(lab, raw, mt_max_regions=8, **ON)
    on = out["labels"]
    assert _majority(on, left) != _majority(on, right)
    # 区域信息里带各尺度的纹理强度：条纹一侧有，平的一侧没有
    info = out["extraction"]["regions"]
    assert max(info[_majority(on, right)]["texture"]) > 0.3
    assert max(info[_majority(on, left)]["texture"]) == 0.0


def test_region_cut_by_its_own_stripes_merges_into_one():
    # 宽条纹（去纹理没有抹掉）：两种相近的颜色交替。不看纹理时条纹各自成块；看纹理时整片是一种材质。
    ground = (0.30, -0.02, -0.06)
    lab = _image(ground)
    lab = _stripes(lab, np.s_[20:140, 20:140], 12, (0.045, 0.012, 0.0))
    lab[20:140, 20:140, 0] += 0.35
    lab[20:140, 20:140, 1:] += np.array([0.08, 0.10], np.float32) - np.array(ground[1:], np.float32)
    params = {"mt_max_regions": 12, "mt_rate": 0.0005}
    off = _run(lab, lab.copy(), **params)["labels"]
    on = _run(lab, lab.copy(), **params, **ON)["labels"]
    assert len(np.unique(off[25:135, 25:135])) > 1
    assert len(np.unique(on[25:135, 25:135])) == 1
    assert _majority(on, np.s_[0:15, 0:15]) != _majority(on, np.s_[60:100, 60:100])
