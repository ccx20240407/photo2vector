"""固有色分区（stage3.material）的合成图回归：渐变不切、阶跃要切、受光背光同材质、暗对暗不并、细条存活、纯平涂。"""

import numpy as np

from color_space import M1, M2
from stage3 import illustrate
from stage3.material import build

SIDE = 160


def _image(fill=(0.6, 0.0, 0.0), noise=0.004) -> np.ndarray:
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = fill
    rng = np.random.default_rng(7)
    lab[..., 0] += rng.normal(0.0, noise, (SIDE, SIDE)).astype(np.float32)
    return lab


def _run(lab, dams=(), **extra):
    sal = np.full(lab.shape[:2], 0.3, np.float32)
    params = {"mt_min_regions": 1, **extra}
    return build(lab, sal, list(dams), params)


def _majority(labels, mask):
    return int(np.bincount(labels[mask].ravel()).argmax())


def _darken(lab: np.ndarray, factor: float) -> np.ndarray:
    """线性 RGB 整体乘 factor（纯光照强度变化）在 OKLab 里等于三个分量都乘 factor^(1/3)。"""
    return lab * np.float32(factor ** (1.0 / 3.0))


def _rgb_to_lab(rgb) -> np.ndarray:
    lms = np.cbrt(np.asarray(rgb, np.float64) @ M1.T.astype(np.float64))
    return (lms @ M2.T.astype(np.float64)).astype(np.float32)


def test_oklab_scaling_identity():
    # 设计依据：线性 RGB 乘 k，OKLab 三个分量都乘 k^(1/3)。
    rgb = np.array([0.5, 0.2, 0.1])
    assert np.allclose(_rgb_to_lab(rgb * 0.3), _rgb_to_lab(rgb) * 0.3 ** (1 / 3), atol=1e-5)


def test_smooth_gradient_stays_one_region():
    # 明度从左到右缓慢上升 0.25（约每对角线 0.18）：仿射模型应当整块保留，不切成色带。
    lab = _image((0.45, 0.03, 0.02))
    lab[..., 0] += np.linspace(0.0, 0.25, SIDE, dtype=np.float32)[None, :]
    out = _run(lab, shade_levels=0, mt_max_regions=8)
    assert out["region_count"] == 1


def test_step_edge_splits():
    lab = _image((0.35, 0.02, 0.02))
    lab[:, SIDE // 2 :] = (0.70, -0.04, 0.05)
    out = _run(lab, shade_levels=0, mt_max_regions=8)
    labels = out["labels"]
    assert _majority(labels, np.s_[:, : SIDE // 2 - 4]) != _majority(labels, np.s_[:, SIDE // 2 + 4 :])


def test_coloured_object_half_in_shadow_is_one_material_with_one_shade_part():
    lab = _image((0.62, 0.0, 0.0))
    red = _rgb_to_lab([0.55, 0.12, 0.08])
    lab[40:120, 30:130] = red
    lab[40:120, 80:130] = _darken(red, 0.3)  # 同一种红，右半在阴影里
    out = _run(lab, shade_levels=1, mt_max_regions=8)
    labels = out["labels"]
    info = out["extraction"]["regions"]
    lit = _majority(labels, np.s_[45:115, 35:75])
    shade = _majority(labels, np.s_[45:115, 85:125])
    ground = _majority(labels, np.s_[0:20, 0:20])
    assert lit != shade and lit != ground and shade != ground
    assert info[lit]["kind"] == "material"
    assert info[shade]["kind"] == "shade" and info[shade]["material"] == info[lit]["material"]
    kinds = [item for item in info if item["material"] == info[lit]["material"]]
    assert sum(1 for item in kinds if item["kind"] == "shade") == 1
    types = {(item["a"], item["b"]): item["type"] for item in out["extraction"]["boundaries"]}
    assert types[(min(lit, shade), max(lit, shade))] == "shadow"
    assert types[(min(lit, ground), max(lit, ground))] == "material"


def test_black_next_to_dark_grey_stays_two_materials():
    # 近中性的两块只差明度：色度不带信息，不能当成同一材质的受光 / 背光。
    lab = _image((0.75, 0.0, 0.0))
    lab[30:130, 20:80] = (0.18, 0.0, 0.0)
    lab[30:130, 80:140] = _darken(np.array([0.18, 0.0, 0.0], np.float32), 4.0)
    out = _run(lab, shade_levels=1, mt_max_regions=8)
    labels = out["labels"]
    info = out["extraction"]["regions"]
    left = _majority(labels, np.s_[35:125, 25:75])
    right = _majority(labels, np.s_[35:125, 85:135])
    assert left != right
    assert info[left]["material"] != info[right]["material"]


def test_thin_bright_bar_bounded_by_dam_survives():
    lab = _image((0.50, 0.0, 0.0))
    lab[10:70, 10:150, 0] = 0.56
    lab[90:150, 40:48, 0] = 0.62
    ring = np.array([[39.5, 89.5], [47.5, 89.5], [47.5, 149.5], [39.5, 149.5]], np.float32)
    params = {"shade_levels": 0, "mt_max_regions": 2, "rd_edge": 0.0, "rd_veto_elong": 3.0, "mt_seed_regions": 2}
    bar = np.s_[95:145, 42:46]
    ground = np.s_[150:160, 0:20]
    kept = _run(lab, [(ring, True)], **params)["labels"]
    assert _majority(kept, bar) != _majority(kept, ground)


def test_shade_levels_zero_has_no_shade_parts():
    lab = _image((0.62, 0.0, 0.0))
    red = _rgb_to_lab([0.55, 0.12, 0.08])
    lab[40:120, 30:130] = red
    lab[40:120, 80:130] = _darken(red, 0.3)
    out = _run(lab, shade_levels=0, mt_max_regions=8)
    assert out["extraction"]["shade_parts"] == 0
    assert all(item["kind"] == "material" for item in out["extraction"]["regions"])
    # 纯固有色：受光和背光同一块
    labels = out["labels"]
    assert _majority(labels, np.s_[45:115, 35:75]) == _majority(labels, np.s_[45:115, 85:125])


def _disc(radius: float, soft: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    dist = np.hypot(xx - SIDE / 2, yy - SIDE / 2) - radius
    if soft <= 0:
        return (dist <= 0).astype(np.float32)
    return np.clip(0.5 - dist / soft, 0.0, 1.0).astype(np.float32)


def _ring(radius: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.stack([SIDE / 2 + radius * np.cos(t), SIDE / 2 + radius * np.sin(t)], axis=1)
    return np.concatenate([pts, pts[:1]]).astype(np.float32)


def _teal_blob(soft: float) -> np.ndarray:
    teal = _rgb_to_lab([0.10, 0.45, 0.42])
    dark = _darken(teal, 0.35)
    lab = _image(tuple(float(v) for v in teal))
    mask = _disc(38.0, soft)[..., None]
    return (lab * (1.0 - mask) + dark * mask).astype(np.float32)


def test_same_hue_darker_blob_inside_closed_line_is_a_material():
    # 同色相、更暗的一块，被闭合的线稿圈住：是物体（贝雷帽），不是背景的阴影。
    out = _run(_teal_blob(0.0), [(_ring(38.0), True)], shade_levels=1, mt_max_regions=8)
    info = out["extraction"]["regions"]
    blob = _majority(out["labels"], np.s_[70:90, 70:90])
    ground = _majority(out["labels"], np.s_[0:20, 0:20])
    assert blob != ground
    assert info[blob]["material"] != info[ground]["material"]


def test_same_hue_darker_blob_with_soft_edge_and_no_line_is_a_shade_part():
    out = _run(_teal_blob(14.0), shade_levels=1, mt_max_regions=8)
    info = out["extraction"]["regions"]
    blob = _majority(out["labels"], np.s_[70:90, 70:90])
    ground = _majority(out["labels"], np.s_[0:20, 0:20])
    assert blob != ground
    assert info[blob]["kind"] == "shade" and info[blob]["material"] == info[ground]["material"]


def test_grey_cast_shadow_across_two_neutral_surfaces_is_a_shadow():
    # 一片灰色投影同时落在两种近中性的表面（浅灰墙、米灰地）上，两边的光照比相同：边界是阴影边。
    wall = _rgb_to_lab([0.62, 0.62, 0.60])
    floor = _rgb_to_lab([0.45, 0.43, 0.40])
    lab = _image(tuple(float(v) for v in wall))
    lab[SIDE // 2 :] = floor
    rows = np.arange(SIDE)[:, None]
    shadow = np.zeros((SIDE, SIDE), bool)
    shadow[40:120, 50:110] = True
    lab[shadow & (rows < SIDE // 2)] = _darken(wall, 0.3)
    lab[shadow & (rows >= SIDE // 2)] = _darken(floor, 0.3)
    out = _run(lab, shade_levels=1, mt_max_regions=8)
    labels = out["labels"]
    types = {(item["a"], item["b"]): item["type"] for item in out["extraction"]["boundaries"]}
    lit = _majority(labels, np.s_[5:30, 5:40])
    dark = _majority(labels, np.s_[50:70, 60:100])
    assert lit != dark
    assert types[(min(lit, dark), max(lit, dark))] == "shadow"


def _dark_scene() -> np.ndarray:
    lab = _image((0.30, 0.005, 0.02))
    lab[20:140, 15:70] = (0.24, 0.005, 0.02)  # 暗背景上的暗盔甲：色差 0.06
    lab[:, 80:] = (0.62, 0.005, 0.02)  # 亮墙
    lab[20:140, 95:150] = (0.68, 0.005, 0.02)  # 亮墙上同样色差 0.06 的一块
    return lab


def test_relative_contrast_keeps_dark_armour_and_one_dark_gradient():
    # 只够分三块时：按绝对色差并掉的是暗部那一对；按所在亮度带的相对对比度，暗部那一对更「显眼」，并掉亮部那一对。
    dark = np.s_[30:130, 20:60]
    dark_ground = np.s_[0:15, 0:75]
    plain = _run(_dark_scene(), shade_levels=0, mt_max_regions=3, mt_rel_ref=0.0)["labels"]
    assert _majority(plain, dark) == _majority(plain, dark_ground)
    rel = _run(_dark_scene(), shade_levels=0, mt_max_regions=3, mt_rel_ref=0.6, mt_rel_c=0.05)["labels"]
    assert _majority(rel, dark) != _majority(rel, dark_ground)
    # 平滑的暗部渐变仍是一块。
    grad = _image((0.18, 0.005, 0.02))
    grad[..., 0] += np.linspace(0.0, 0.14, SIDE, dtype=np.float32)[None, :]
    assert _run(grad, shade_levels=0, mt_max_regions=8, mt_rel_ref=0.6, mt_rel_c=0.05)["region_count"] == 1


def test_raw_source_restores_dark_structure_lost_by_detexturing():
    # 去纹理后暗部的一块被抹平（lab 均匀），原图里还在：暗部亮度带改用原图统计后分得开。
    lab = _image((0.28, 0.005, 0.02))
    raw = lab.copy()
    raw[30:130, 30:90] = (0.20, 0.005, 0.02)
    sal = np.full(lab.shape[:2], 0.3, np.float32)
    params = {"mt_min_regions": 1, "shade_levels": 0, "mt_max_regions": 4, "mt_raw": 1.0}
    inner, outer = np.s_[50:110, 45:75], np.s_[0:15, 0:160]
    flat = build(lab, sal, [], params)["labels"]
    assert _majority(flat, inner) == _majority(flat, outer)
    kept = build(lab, sal, [], params, raw_lab=raw)["labels"]
    assert _majority(kept, inner) != _majority(kept, outer)


def test_illustrate_material_mode_contract():
    lab = _image((0.85, 0.0, 0.01))
    lab[30:130, 50:110] = (0.35, 0.08, 0.05)
    out = illustrate(lab, [], {"partition_mode": "material"})
    assert 'id="bg-shapes"' in out["svg_text"]
    ex = out["extraction"]
    assert ex["materials"] >= 2
    assert {"regions", "boundaries", "materials", "shade_parts"} <= set(ex)
    for name in ("level_5", "level_20", "level_fine", "materials", "boundaries"):
        assert out["previews"][name].shape[:2] == (SIDE, SIDE)


# ---------------------------------------------------------------------------
# 自适应块数（E-5）：同一组参数，块数跟着画面里不同东西的个数走。

_PALETTE12 = [
    (0.85, 0.00, 0.00), (0.30, 0.00, 0.00), (0.60, 0.15, 0.08), (0.60, -0.12, 0.10),
    (0.55, -0.02, -0.15), (0.80, 0.02, 0.14), (0.45, 0.12, -0.10), (0.70, -0.10, -0.04),
    (0.40, 0.05, 0.08), (0.90, -0.05, 0.08), (0.50, 0.00, 0.00), (0.68, 0.12, -0.02),
]


def _adaptive(lab, sal=None, **extra):
    sal = np.full(lab.shape[:2], 0.3, np.float32) if sal is None else sal
    return build(lab, sal, [], {"shade_levels": 0, "mt_min_regions": 1, **extra})


def _patches(colors, rows, cols) -> np.ndarray:
    lab = _image()
    hs, ws = SIDE // rows, SIDE // cols
    for index, color in enumerate(colors):
        r, c = divmod(index, cols)
        lab[r * hs : (r + 1) * hs if r < rows - 1 else SIDE, c * ws : (c + 1) * ws if c < cols - 1 else SIDE] = color
    return lab


def test_region_count_follows_number_of_distinct_things():
    three = _adaptive(_patches(_PALETTE12[:3], 1, 3))["region_count"]
    twelve = _adaptive(_patches(_PALETTE12, 3, 4))["region_count"]
    assert three == 3
    assert 11 <= twelve <= 13


def test_smooth_gradient_stays_one_region_without_count_clamp():
    lab = _image((0.45, 0.03, 0.02))
    lab[..., 0] += np.linspace(0.0, 0.25, SIDE, dtype=np.float32)[None, :]
    assert _adaptive(lab)["region_count"] == 1


def test_scatter_of_specks_does_not_change_large_regions():
    clean = _patches(_PALETTE12[:4], 2, 2)
    noisy = clean.copy()
    rng = np.random.default_rng(3)
    for y, x in rng.integers(4, SIDE - 6, (60, 2)):
        noisy[y : y + 2, x : x + 2] = (0.05, 0.0, 0.0) if rng.random() < 0.5 else (0.98, 0.0, 0.0)
    base = _adaptive(clean)["region_count"]
    out = _adaptive(noisy)
    assert base == 4
    # 斑点并进所在的大块，大块之间的边界不受影响
    big = np.bincount(out["labels"].ravel(), minlength=out["region_count"])
    assert int(np.count_nonzero(big >= 0.05 * SIDE * SIDE)) == 4
    assert out["region_count"] <= base + 2


def test_small_region_survives_where_salient_and_is_absorbed_elsewhere():
    lab = _image((0.70, 0.0, 0.0))
    spot = np.s_[76:84, 76:84]  # 64 px，比斑点门槛大；只差 0.06 明度，单位面积的失真增量正好在门槛附近
    lab[spot] = (0.64, 0.01, 0.01)
    low = np.zeros((SIDE, SIDE), np.float32)
    high = low.copy()
    high[50:110, 50:110] = 1.0
    plain = _adaptive(lab, low)["labels"]
    salient = _adaptive(lab, high)["labels"]
    assert _majority(plain, spot) == _majority(plain, np.s_[0:20, 0:20])
    assert _majority(salient, spot) != _majority(salient, np.s_[0:20, 0:20])
