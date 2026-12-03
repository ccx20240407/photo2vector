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
