"""色调分离分区（T-1、T-2，stage3/tonesplit.py）的合成图测试。"""

import numpy as np

from color_space import srgb_to_oklab
from stage3 import parse_params
from stage3.material import build as build_material
from stage3.palette import fuse
from stage3.tonesplit import TS_DEFAULTS, _weak_material_edges, build, reference_chain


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


def _gradient(left, right, h=200, w=320):
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    rgb = (1 - t) * np.array(left) + t * np.array(right)
    return _lab(np.broadcast_to(rgb, (h, w, 3)))


def test_smooth_gradient_is_at_most_two_bands():
    # 天空式的缓渐变（整幅约 0.17 的色差）：等值线把它切成好几条，去色带并回去，只留跨度不超过 ts_band_span 的宽带
    lab = _gradient([0.30, 0.50, 0.85], [0.55, 0.72, 0.95])
    part = build(lab, np.zeros(lab.shape[:2], np.float32), [], _params())
    assert part["region_count"] <= 2
    # 色带是竖直的条，不是碎块
    labels = part["labels"]
    assert all(len(np.unique(labels[:, x])) == 1 for x in range(0, labels.shape[1], 8))


def test_long_gradient_is_a_few_wide_bands_each_true_to_its_colour():
    # 从深蓝到近白的长渐变（约 0.42）：不是一条条窄色带（草稿每 0.045 一条），也不是一块平均色（整块失真）；
    # 每条带所含格子平均色的跨度不超过 ts_band_span（像素的跨度再多一个格子宽），带数约为 总跨度 / ts_band_span
    lab = _gradient([0.20, 0.35, 0.75], [0.80, 0.88, 0.98])
    part = build(lab, np.zeros(lab.shape[:2], np.float32), [], _params())
    labels = part["labels"]
    span = float(TS_DEFAULTS["ts_band_span"])
    assert 2 <= part["region_count"] <= int(np.ceil(0.43 / span)) + 1
    for region in np.unique(labels):
        cols = lab[labels == region]
        assert np.linalg.norm(cols.max(axis=0) - cols.min(axis=0)) <= 1.5 * span
    # 每条带至多偏离平均色 ts_band_span / 2 左右：整块涂平均色仍不失真
    means = np.stack([lab[labels == r].mean(axis=0) for r in range(labels.max() + 1)])
    assert np.percentile(np.linalg.norm(lab - means[labels], axis=-1), 95) < 0.06


def test_shaded_disc_on_ground_keeps_ball_apart_with_few_tones():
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
    _materials_, shades = _materials(part)
    assert len(shades) <= 1
    # 地面一块；球的明度跨约 0.33，分成至多三个色调，都不和地面并
    ground = np.bincount(labels[~inside]).argmax()
    assert np.mean(labels[~inside] == ground) > 0.98
    # 球的轮廓上可以有一两个像素的出入
    assert np.mean(labels[inside] == ground) < 0.02
    ball = np.unique(labels[inside], return_counts=True)
    assert np.sum(ball[1] > 0.01 * inside.sum()) <= 3


def test_merge_threshold_decides_what_stays_apart():
    # 只差明度的两块平涂：色差不到 ts_merge 并成一块，超过就分开；调高门槛就并
    h, w = 120, 200

    def halves(d):
        lab = np.empty((h, w, 3), np.float32)
        lab[:, : w // 2] = (0.60, 0.02, 0.03)
        lab[:, w // 2 :] = (0.60 + d, 0.02, 0.03)
        return lab

    sal = np.zeros((h, w), np.float32)
    color = {"ts_cue_apart": 0.0}  # 只测颜色门槛本身，不开综合线索
    assert build(halves(0.04), sal, [], _params(**color))["region_count"] == 1
    assert build(halves(0.09), sal, [], _params(**color))["region_count"] == 2
    assert build(halves(0.09), sal, [], _params(**color, ts_merge=0.1))["region_count"] == 1


def test_close_colours_of_different_hue_stay_apart():
    # 偏暖的浅肤色贴着偏冷的浅天空（海灘的手和背景）：OKLab 色差只有 0.058，不到门槛；
    # 但色相不同比只差明暗更像两样东西（色差里 a、b 乘 ts_ab_weight），所以分开。ts_ab_weight=1 时就并了
    h, w = 120, 200
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:, : w // 2] = (0.95, 0.89, 0.82)
    rgb[:, w // 2 :] = (0.84, 0.88, 0.95)
    lab = _lab(rgb)
    sal = np.zeros((h, w), np.float32)
    assert build(lab, sal, [], _params(ts_cue_apart=0.0))["region_count"] == 2
    assert build(lab, sal, [], _params(ts_cue_apart=0.0, ts_ab_weight=1.0))["region_count"] == 1


def test_weak_material_step_survives_band_and_palette_fusion():
    h, w = 112, 160
    lab = np.empty((h, w, 3), np.float32)
    lab[:, : w // 2] = (0.60, 0.012, 0.025)
    lab[:, w // 2 :] = (0.608, 0.034, 0.025)
    sal = np.zeros((h, w), np.float32)
    params = _params()
    old = build(lab, sal, [], {**params, "preset": "faithful"})
    assert old["region_count"] == 1
    for preset in ("illustration", "flat"):
        part = build(lab, sal, [], {**params, "preset": preset})
        part = fuse(part, params["pal_fuse"], params["pal_tex"])
        assert part["labels"][h // 2, w // 4] != part["labels"][h // 2, w * 3 // 4]
        for x in (w // 4, w * 3 // 4):
            assert np.allclose(part["fill"][part["labels"][h // 2, x]], lab[h // 2, x], atol=1e-5)


def test_weak_material_step_rejects_light_changes_and_fine_texture():
    h, w = 112, 160
    yy, xx = np.mgrid[:h, :w]
    illumination = 0.75 + 0.2 * xx / w + 0.18 * (xx >= w // 2)
    material = np.array([0.60, 0.05, 0.03], np.float32)
    lab = (illumination[..., None] * material).astype(np.float32)
    lab[..., 1] += 0.035 * (1 - 2 * ((yy + xx) % 2))
    assert all(not edges.any() for edges in _weak_material_edges(lab))


def test_region_count_follows_the_picture():
    # 块数是颜色门槛的结果：两种颜色的图两块，十二种颜色分明的方块十三块，没有固定的预算
    rng = np.random.default_rng(0)
    h, w = 300, 400
    rgb = np.ones((h, w, 3), np.float32) * 0.85
    rgb[:, w // 2 :] = (0.30, 0.45, 0.70)
    sal = np.zeros((h, w), np.float32)
    assert build(_lab(rgb), sal, [], _params())["region_count"] == 2
    rgb = np.ones((h, w, 3), np.float32) * 0.85
    cols = rng.random((12, 3)) * 0.7 + 0.1
    k = 0
    for i in range(3):
        for j in range(4):
            rgb[30 + i * 90 : 80 + i * 90, 30 + j * 95 : 80 + j * 95] = cols[k]
            k += 1
    assert build(_lab(rgb), sal, [], _params())["region_count"] == 13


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


def test_presets_select_tone_material_still_selectable():
    # T-4：勾线平涂 / 无线平涂改用色调分离分区；固有色分区仍可手动选
    for preset in ("illustration", "flat"):
        assert parse_params({"preset": preset})["partition_mode"] == "tone"
        assert parse_params({"preset": preset, "partition_mode": "material"})["partition_mode"] == "material"


def test_regions_carry_texture_strength():
    # 左半是有起伏的纹理（原图上的颗粒，去纹理图上是平的），右半是平涂：纹理强度记在区域上，左边高、右边为 0
    h, w = 160, 240
    rng = np.random.default_rng(11)
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:, : w // 2] = (0.45, 0.35, 0.25)
    rgb[:, w // 2 :] = (0.25, 0.45, 0.70)
    smooth = _lab(rgb)
    grain = rgb.copy()
    grain[:, : w // 2] += rng.normal(0.0, 0.12, (h, w // 2, 1)).astype(np.float32)
    raw = _lab(grain)
    part = build(smooth, np.zeros((h, w), np.float32), [], _params(), raw_lab=raw)
    labels = part["labels"]
    tex = {item["id"]: item["tex"] for item in part["extraction"]["regions"]}
    assert all(0.0 <= value <= 1.0 for value in tex.values())
    assert tex[int(labels[80, 40])] >= 0.5
    assert tex[int(labels[80, 200])] == 0.0


def test_reference_chain_posterises_to_few_colours():
    rng = np.random.default_rng(1)
    img = (rng.random((64, 80, 3)) * 255).astype(np.uint8)
    out = reference_chain(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 8


def test_watershed_recovers_rotated_material_boundary_without_splitting_noisy_ramp():
    from color_space import oklab_to_srgb
    from metrics.render import render
    from stage3 import draw, extract

    height, width = 384, 512
    yy, xx = np.mgrid[:height, :width]
    x, y = xx - 285, yy - 190
    ellipse = ((0.87 * x + 0.50 * y) / 87) ** 2 + ((-0.50 * x + 0.87 * y) / 59) ** 2 < 1
    ramp = np.zeros((height, width, 3), dtype=np.float32)
    ramp[..., 0] = 0.50 + 0.12 * xx / width
    ramp[..., 1] = 0.02
    ramp += np.random.default_rng(100).normal(0, 0.007, size=ramp.shape).astype(np.float32)
    source = ramp.copy()
    source[ellipse, 1] += 0.032
    source[ellipse, 2] -= 0.018

    def extract_image(lab, overrides=None):
        import cv2

        rgb = np.round(np.clip(oklab_to_srgb(lab), 0, 1) * 255).astype(np.uint8)
        return extract(cv2.GaussianBlur(lab, (0, 0), 2), [],
                       {"preset": "flat", **(overrides or {})}, source_rgb=rgb)

    old = extract_image(source, {"ts_barrier": 0.0})
    restored = extract_image(source)
    control = extract_image(ramp)
    assert old["partition"]["region_count"] == control["partition"]["region_count"] == 1
    assert restored["partition"]["region_count"] == 2
    svg = draw(restored)["svg_text"]
    rgb = render(svg, crisp=True)
    center = (rgb == rgb[190, 285]).all(axis=2)
    assert np.count_nonzero(ellipse & center) / np.count_nonzero(ellipse | center) > 0.98


def test_watershed_leaves_neutral_multiplicative_light_step_to_tone_merge():
    from stage3.region_barrier import overlay

    height, width = 112, 160
    base = np.array([0.60, 0.05, -0.03], dtype=np.float32)
    lab = np.empty((height, width, 3), dtype=np.float32)
    lab[:, : width // 2] = base
    lab[:, width // 2 :] = base * 1.075
    cells = np.zeros((height, width), dtype=np.int32)
    classes, support = overlay(cells, lab, 0.012)
    assert support is None
    assert np.array_equal(classes, cells)


# ---- 综合线索（C-1，stage3/cues.py）


def _wall_and_arm(seed=0, h=160, w=320):
    """左半光滑的浅肤色，右半明度接近、色相略不同而粗糙的墙；中间一条线稿。平均色差约 0.05，低于 ts_merge。"""
    rng = np.random.default_rng(seed)
    lab = np.empty((h, w, 3), np.float32)
    lab[:, : w // 2] = (0.86, 0.022, 0.030)
    lab[:, w // 2 :] = (0.87, 0.004, 0.008)
    grain = rng.normal(0, 0.03, (h // 8, w // 16)).repeat(8, axis=0).repeat(8, axis=1).astype(np.float32)
    lab[:, w // 2 :, 0] += grain
    line = np.stack([np.full(60, w / 2), np.linspace(0, h - 1, 60)], axis=1)
    return lab, [(line, False)]


def test_cues_keep_two_things_of_close_colour_apart():
    lab, dams = _wall_and_arm()
    zero = np.zeros(lab.shape[:2], np.float32)
    common = {"ts_barrier": 0.0, "ts_ab_weight": 1.0}  # 关掉别的保护，只看综合线索
    plain = build(lab, zero, dams, _params(**common, ts_cue_apart=0.0))
    clued = build(lab, zero, dams, _params(**common, ts_cue_apart=0.08))

    def owner(part, xs):
        return int(np.bincount(part["labels"][:, xs].ravel()).argmax())

    left, right = slice(20, 140), slice(180, 300)
    assert owner(plain, left) == owner(plain, right)
    assert owner(clued, left) != owner(clued, right)
    assert clued["region_count"] <= plain["region_count"] + 6  # 分开的是两样东西，不是把墙的颗粒切碎


def test_boundaries_carry_the_confidence_only_with_cues():
    lab, dams = _wall_and_arm(1)
    zero = np.zeros(lab.shape[:2], np.float32)
    assert all("apart" not in item for item in build(lab, zero, dams, _params(ts_cue_apart=0.0))["extraction"]["boundaries"])
    marked = build(lab, zero, dams, _params(ts_cue_apart=0.08))["extraction"]["boundaries"]
    assert marked and all(0.0 <= item["apart"] <= 1.0 for item in marked)
    longest = max(marked, key=lambda item: item["edge_px"])
    assert longest["apart"] > 0.6
    assert abs(longest["apart_px"] - longest["apart"] * longest["edge_px"]) < 0.01 * longest["edge_px"]
