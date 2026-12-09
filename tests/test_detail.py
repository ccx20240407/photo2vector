"""细节层（F-1，stage3.detail）的合成图回归：成片的差异成为细节、去掉细节露出父区域、噪点 / 纹理 / 渐变不出细节、
预算和最小面积、细节里的细节、平涂图开关前后相同。"""

import numpy as np

from stage3 import detail, extract, draw
from stage3.material import build

SIDE = 200
BASE = (0.6, 0.02, 0.03)
SPOT = (0.3, 0.08, 0.06)


def _opts(**extra):
    return {**detail.DT_DEFAULTS, "dt_levels": 2, **extra}


def _flat(noise=0.003, seed=7):
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = BASE
    rng = np.random.default_rng(seed)
    lab[..., 0] += rng.normal(0.0, noise, (SIDE, SIDE)).astype(np.float32)
    return lab


def _disk(lab, cx, cy, r, color):
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    lab[mask] = color
    return mask


def _carve(lab, **extra):
    labels = np.zeros((SIDE, SIDE), np.int32)
    colors = np.array([BASE], np.float32)
    sal = np.full((SIDE, SIDE), 0.3, np.float32)
    return detail.carve(labels, colors, lab, None, sal, ["material"], [0], [0], _opts(**extra))


def test_spot_on_block_becomes_one_detail_of_the_block():
    lab = _flat()
    spot = _disk(lab, 100, 90, 12, SPOT)
    labels, colors, kinds, materials, _levels, layers = _carve(lab)
    assert len(colors) == 2
    assert layers[0] == {"layer": "base", "parent": -1, "detail_level": 0}
    assert layers[1]["layer"] == "detail" and layers[1]["parent"] == 0 and layers[1]["detail_level"] == 1
    assert kinds[1] == "detail"
    got = labels == 1
    # 掩膜与圆斑基本重合，颜色是圆斑的颜色
    assert (got & spot).sum() >= 0.85 * spot.sum() and (got & ~spot).sum() <= 0.15 * spot.sum()
    assert np.linalg.norm(colors[1] - np.array(SPOT)) < 0.03
    assert np.linalg.norm(colors[0] - np.array(BASE)) < 0.02


def test_detail_inside_detail_is_second_level():
    lab = _flat()
    _disk(lab, 100, 100, 22, SPOT)
    _disk(lab, 100, 100, 8, (0.9, 0.0, 0.0))
    labels, colors, _kinds, _materials, _levels, layers = _carve(lab)
    level = {i: item["detail_level"] for i, item in enumerate(layers)}
    second = [i for i in level if level[i] == 2]
    assert len(second) == 1
    assert level[layers[second[0]]["parent"]] == 1
    assert labels[100, 100] == second[0]


def test_fine_noise_and_texture_give_no_details():
    noisy = _flat(noise=0.06, seed=3)
    assert len(_carve(noisy)[1]) == 1
    checker = _flat()
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    cells = ((xx // 2 + yy // 2) % 2).astype(bool)
    checker[cells, 0] += 0.2
    assert len(_carve(checker)[1]) == 1


def test_smooth_gradient_gives_no_details():
    lab = _flat()
    ramp = np.linspace(-0.1, 0.1, SIDE, dtype=np.float32)
    lab[..., 0] += ramp[None, :]
    assert len(_carve(lab)[1]) == 1


def _recover_tonal(lab, **extra):
    labels, colors, kinds, materials, levels, layers = _carve(lab)
    sal = np.full(labels.shape, 0.3, np.float32)
    recovered, fill = detail.recover_tonal(labels, colors, lab, sal, kinds, materials, levels, layers, _opts(**extra))
    return recovered, fill, layers


def test_tonal_recovery_recovers_small_light_and_dark_surfaces():
    lab = _flat(noise=0)
    _disk(lab, 94, 95, 3, (0.44, *BASE[1:]))
    _disk(lab, 104, 97, 3, (0.76, *BASE[1:]))
    assert len(_carve(lab)[1]) == 1
    labels, fill, layers = _recover_tonal(lab)
    assert len(fill) == 3
    dark, light = labels[95, 94], labels[97, 104]
    assert dark != light and min(dark, light) > 0
    assert fill[dark, 0] < BASE[0] < fill[light, 0]
    assert all(item["parent"] == 0 and item["tonal_structure"] for item in layers[1:])
    assert len(_recover_tonal(lab, dt_budget=1)[1]) == 2
    assert len(_recover_tonal(lab, dt_contrast=0.4)[1]) == 1


def test_tonal_recovery_is_available_for_both_flat_styles():
    lab = _flat(noise=0)
    _disk(lab, 94, 95, 3, (0.44, *BASE[1:]))
    _disk(lab, 104, 97, 3, (0.76, *BASE[1:]))
    for preset in ("illustration", "flat", "faithful"):
        scene = extract(lab, [], {"preset": preset, "partition_mode": "tone"})
        partition = scene["partition"]
        island = partition["labels"][95, 94]
        region = partition["extraction"]["regions"][island]
        assert region.get("tonal_structure", False) == (preset != "faithful")


def test_tonal_recovery_ignores_gradients_texture_and_open_edges():
    lab = _flat(noise=0)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    lab[..., 0] += 0.04 * np.sin(xx / 40) + 0.035 * (1 - 2 * ((xx + yy) % 2))
    lab[:, SIDE // 2 :, 0] += 0.12
    labels = np.zeros(lab.shape[:2], np.int32)
    _, fill = detail.recover_tonal(labels, np.array([BASE], np.float32), lab, np.ones(labels.shape, np.float32),
                                   ["material"], [0], [0], [{"layer": "base", "detail_level": 0}], _opts())
    assert len(fill) == 1


def test_tonal_recovery_does_not_select_a_few_copies_of_a_repeated_pattern():
    lab = _flat(noise=0)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    dots = (xx % 9 - 4)**2 + (yy % 9 - 4)**2 <= 3**2
    lab[dots, 0] = 0.44
    labels = np.zeros(lab.shape[:2], np.int32)
    _, fill = detail.recover_tonal(labels, np.array([BASE], np.float32), lab, np.ones(labels.shape, np.float32),
                                   ["material"], [0], [0], [{"layer": "base", "detail_level": 0}], _opts())
    assert len(fill) == 1


def test_budget_and_minimum_size():
    lab = _flat()
    for i in range(4):
        for j in range(4):
            _disk(lab, 25 + 50 * i, 25 + 50 * j, 9, SPOT)
    assert len(_carve(lab, dt_budget=5, dt_per_parent=100)[1]) == 1 + 5
    assert len(_carve(lab, dt_budget=100, dt_per_parent=3)[1]) == 1 + 3
    # 比最小面积小的斑点不收（放宽之后仍低于下限）
    tiny = _flat()
    _disk(tiny, 100, 100, 2, SPOT)
    assert len(_carve(tiny)[1]) == 1


def _build(lab, levels):
    sal = np.full(lab.shape[:2], 0.3, np.float32)
    return build(lab, sal, [], {"mt_min_regions": 1, "dt_levels": levels})


def test_flat_picture_unchanged_with_detail_layer_on():
    lab = _flat()
    lab[40:160, 60:140] = (0.35, 0.08, 0.05)
    off, on = _build(lab, 0), _build(lab, 2)
    assert np.array_equal(off["labels"], on["labels"])
    assert np.array_equal(off["fill"], on["fill"])
    assert on["extraction"]["details"] == 0
    assert all(item["layer"] == "base" and item["detail_level"] == 0 for item in on["extraction"]["regions"])


def test_dropping_details_reveals_parent_colour():
    lab = _flat()
    lab[:, 150:] = (0.85, 0.0, 0.0)
    _disk(lab, 70, 100, 14, SPOT)
    # 第一轮只许两块：圆斑只能由第二轮补上
    # （固有色分区的两轮提取；T-4 起预设默认是色调分离分区，这里显式选固有色）
    params = {"preset": "illustration", "partition_mode": "material", "palette_mode": "off", "line_mode": "strokes",
              "mt_max_regions": 2, "mt_max_shapes": 2}
    scene = extract(lab, [], params)
    regions = scene["partition"]["extraction"]["regions"]
    details = [item for item in regions if item["layer"] == "detail"]
    assert len(details) == 1
    parent = details[0]["parent"]
    low = detail.at_level(scene["partition"], 0)
    assert int(low["labels"][100, 70]) == parent
    assert low["area"][details[0]["id"]] == 0
    assert detail.at_level(scene["partition"], 2) is scene["partition"]
    full = draw(scene)["previews"]["shapes"][100, 70].astype(int)
    base = draw(scene, {"detail_level": 0})["previews"]["shapes"][100, 70].astype(int)
    parent_rgb = draw(scene, {"detail_level": 0})["previews"]["shapes"][20, 20].astype(int)
    assert np.abs(base - parent_rgb).max() <= 2
    assert np.abs(full - parent_rgb).max() > 40
