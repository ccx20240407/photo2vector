"""色调分离分区（T-1，stage3/tonesplit.py）的合成图测试。"""

import numpy as np

from color_space import srgb_to_oklab
from stage3 import parse_params
from stage3.material import build as build_material
from stage3.tonesplit import TS_DEFAULTS, build, reference_chain


def _params(**extra):
    params = parse_params({"preset": "illustration", "partition_mode": "tone"})
    # 只测分区本身：不切细节、不按线稿分格
    params.update({"dt_levels": 0, "lc_ball": 0.0})
    params.update(extra)
    return params


def _lab(rgb):
    return srgb_to_oklab(np.clip(np.asarray(rgb, np.float32), 0.0, 1.0)).astype(np.float32)


def _materials(part):
    regions = [r for r in part["extraction"]["regions"] if r["area"] > 0]
    return [r for r in regions if r["kind"] == "material"], [r for r in regions if r["kind"] == "shade"]


def test_smooth_gradient_is_one_region():
    # 天空式的缓渐变（整幅约 0.15 的色差，与假轮廓尺子的标定相同）：等值线把它切成好几条，去色带要并回一块
    h, w = 200, 320
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    rgb = (1 - t) * np.array([0.30, 0.50, 0.85]) + t * np.array([0.55, 0.72, 0.95])
    lab = _lab(np.broadcast_to(rgb, (h, w, 3)))
    part = build(lab, np.zeros((h, w), np.float32), [], _params())
    assert part["region_count"] == 1


def test_long_gradient_is_at_most_two_flat_areas():
    # 从深蓝到近白的长渐变：至多一块受光、一块背光，不是一条条色带
    h, w = 200, 320
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    rgb = (1 - t) * np.array([0.20, 0.35, 0.75]) + t * np.array([0.80, 0.88, 0.98])
    lab = _lab(np.broadcast_to(rgb, (h, w, 3)))
    part = build(lab, np.zeros((h, w), np.float32), [], _params())
    assert part["region_count"] <= 2
    materials, shades = _materials(part)
    assert len(materials) == 1 and len(shades) <= 1


def test_shaded_disc_on_ground_is_disc_plus_at_most_one_shade():
    h, w = 260, 260
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.ones((h, w, 3), np.float32) * np.array([0.85, 0.86, 0.88], np.float32)
    r = 90.0
    dx, dy = (xx - 130) / r, (yy - 130) / r
    inside = dx * dx + dy * dy < 1.0
    nz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.0, 1.0))
    # 朗伯球：光从左上方来；线性光照乘到固有色上
    light = np.clip(-0.5 * dx - 0.5 * dy + 0.7 * nz, 0.0, 1.0) * 0.85 + 0.15
    base_lin = np.array([0.80, 0.25, 0.05], np.float32)
    lin = base_lin[None, None, :] * light[..., None]
    shaded = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    rgb[inside] = shaded[inside]
    lab = _lab(rgb)
    sal = inside.astype(np.float32)
    part = build(lab, sal, [], _params())
    labels = part["labels"]
    materials, shades = _materials(part)
    assert len(shades) <= 1
    # 地面一块，球（受光部）一块
    assert len(materials) == 2
    ground = np.bincount(labels[~inside]).argmax()
    # 球的轮廓上可以有一两个像素的出入
    assert np.mean(labels[inside] == ground) < 0.02
    assert np.mean(labels[~inside] == ground) > 0.98


def test_equal_lightness_different_hue_are_two_regions():
    h, w = 160, 240
    left = np.array([0.80, 0.35, 0.35], np.float32)
    lab_l = _lab(left[None, None, :])[0, 0]
    # 同明度的另一种色相：在 OKLab 里转色相角
    c = float(np.hypot(lab_l[1], lab_l[2]))
    ang = np.arctan2(lab_l[2], lab_l[1]) + np.radians(150)
    lab_r = np.array([lab_l[0], c * np.cos(ang), c * np.sin(ang)], np.float32)
    lab = np.empty((h, w, 3), np.float32)
    lab[:, : w // 2] = lab_l
    lab[:, w // 2 :] = lab_r
    part = build(lab, np.zeros((h, w), np.float32), [], _params())
    assert part["region_count"] == 2
    assert part["labels"][80, 20] != part["labels"][80, 220]


def test_small_feature_on_face_survives_noise_does_not():
    h, w = 448, 448
    rng = np.random.default_rng(3)
    rgb = np.ones((h, w, 3), np.float32) * np.array([0.55, 0.70, 0.60], np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    face = (xx - 110) ** 2 + (yy - 160) ** 2 < 80 ** 2
    rgb[face] = (0.95, 0.80, 0.70)
    dark = np.array([0.15, 0.10, 0.10], np.float32)
    eye = (abs(xx - 110) <= 3) & (abs(yy - 150) <= 3)
    rgb[eye] = dark
    # 背景里同样大小、同样深的斑点（不在主体上）
    for cy, cx in ((60, 300), (330, 330), (160, 380)):
        rgb[(abs(xx - cx) <= 3) & (abs(yy - cy) <= 3)] = dark
    rgb += rng.normal(0.0, 0.01, rgb.shape).astype(np.float32)
    lab = _lab(rgb)
    sal = face.astype(np.float32)
    part = build(lab, sal, [], _params())
    labels = part["labels"]
    assert labels[150, 110] != labels[160, 90]  # 眼睛独立成块
    assert labels[60, 300] == labels[100, 250]  # 背景斑点并进背景
    assert labels[330, 330] == labels[100, 250]
    assert labels[160, 380] == labels[100, 250]


def test_region_colors_come_from_the_image_not_the_classes():
    h, w = 160, 240
    rng = np.random.default_rng(5)
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:, : w // 2] = (0.70, 0.30, 0.25)
    rgb[:, w // 2 :] = (0.25, 0.45, 0.70)
    rgb += rng.normal(0.0, 0.01, rgb.shape).astype(np.float32)
    lab = _lab(rgb)
    part = build(lab, np.zeros((h, w), np.float32), [], _params())
    labels = part["labels"]
    for region in np.unique(labels):
        want = np.median(lab[labels == region], axis=0)
        assert np.allclose(part["fill"][region], want, atol=1e-5)
    # 量化的类别色（预览 l0）是拉伸后的分析图颜色，和输出的颜色不同
    assert not np.array_equal(part["previews"]["l0"], part["previews"]["l1"])


def test_material_mode_ignores_tone_parameters():
    h, w = 120, 160
    rng = np.random.default_rng(9)
    rgb = np.ones((h, w, 3), np.float32) * 0.8
    rgb[30:90, 40:120] = (0.7, 0.3, 0.2)
    rgb += rng.normal(0.0, 0.01, rgb.shape).astype(np.float32)
    lab = _lab(rgb)
    sal = np.zeros((h, w), np.float32)
    base = parse_params({"preset": "illustration"})
    tweaked = dict(base)
    tweaked.update({key: (value * 2 if isinstance(value, float) else value) for key, value in TS_DEFAULTS.items()})
    a = build_material(lab, sal, [], base)
    b = build_material(lab, sal, [], tweaked)
    assert np.array_equal(a["labels"], b["labels"])
    assert np.array_equal(a["fill"], b["fill"])


def test_presets_still_select_material():
    for preset in ("illustration", "flat"):
        assert parse_params({"preset": preset})["partition_mode"] == "material"
    assert parse_params({"preset": "illustration", "partition_mode": "tone"})["partition_mode"] == "tone"


def test_reference_chain_posterises_to_few_colours():
    rng = np.random.default_rng(1)
    img = (rng.random((64, 80, 3)) * 255).astype(np.uint8)
    out = reference_chain(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 8
