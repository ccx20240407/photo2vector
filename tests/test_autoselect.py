"""P-3：分区方式按图选择（stage3/autoselect.py）与色调分离分区的块数预算（stage3/tonesplit.py）的合成图测试。"""

import numpy as np

from color_space import srgb_to_oklab
from stage3 import autoselect, extract, parse_params
from stage3.tonesplit import build, snap


def _params(**extra):
    params = parse_params({"preset": "illustration", "partition_mode": "tone"})
    # 只测分区本身：不切细节、不按线稿分格
    params.update({"dt_levels": 0, "lc_ball": 0.0})
    params.update(extra)
    return params


def _lab(rgb):
    return srgb_to_oklab(np.clip(np.asarray(rgb, np.float32), 0.0, 1.0)).astype(np.float32)


def _hue_blocks(h=240, w=320):
    # 两种色相、明度相近、平涂：边缘全靠颜色
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[:, : w // 2] = (0.80, 0.35, 0.35)
    rgb[:, w // 2 :] = (0.30, 0.55, 0.75)
    return rgb


def _grey_shading(h=240, w=320, seed=0):
    # 灰色的柔和明暗加一点颗粒（各通道同一份噪声，不带颜色）：边缘全靠明暗，亮部有明暗结构
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 0.25 + 0.6 * np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 70.0 ** 2))
    g = g + np.random.default_rng(seed).normal(0.0, 0.03, (h, w)).astype(np.float32)
    return np.clip(np.repeat(g[..., None], 3, axis=2), 0.0, 1.0)


def test_auto_picks_material_for_flat_colour_blocks_and_tone_for_grey_shading():
    flat = autoselect.choose(source_rgb=_hue_blocks())
    shaded = autoselect.choose(source_rgb=_grey_shading())
    assert flat["chosen"] == "material" and flat["score"] < 0
    assert shaded["chosen"] == "tone" and shaded["score"] > 0
    assert flat["stats"]["chroma_edge"] > 0.9 and shaded["stats"]["chroma_edge"] < 0.05
    # 依据都记下了：两个统计量、两项的贡献和门槛、说明
    for item in (flat, shaded):
        assert set(item["stats"]) == {"chroma_edge", "contrast_bright"}
        assert set(item["terms"]) == {"colour", "bright", "threshold"}
        assert item["reason"]


def test_auto_is_deterministic_and_size_independent():
    rgb = _grey_shading(seed=4)
    a = autoselect.choose(source_rgb=rgb)
    b = autoselect.choose(source_rgb=rgb)
    assert a == b
    # 统计量在长边 512 上量：同一张图换尺寸，得分接近
    big = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
    assert abs(autoselect.choose(source_rgb=big)["score"] - a["score"]) < 0.5


def test_auto_mode_records_decision_and_matches_explicit_mode():
    rgb = _hue_blocks(160, 200)
    rgb[40:120, 60:140] = (0.95, 0.85, 0.30)
    lab = _lab(rgb)
    base = {"preset": "illustration", "dt_levels": 0, "lc_ball": 0.0}
    auto = extract(lab, [], {**base, "partition_mode": "auto"}, source_rgb=rgb)
    info = auto["partition"]["extraction"]["auto"]
    assert info["chosen"] in ("material", "tone")
    explicit = extract(lab, [], {**base, "partition_mode": info["chosen"]}, source_rgb=rgb)
    assert np.array_equal(auto["partition"]["labels"], explicit["partition"]["labels"])
    assert "auto" not in explicit["partition"]["extraction"]
    assert auto["params"]["partition_mode"] == "auto"


def test_presets_and_explicit_modes_unchanged():
    for preset in ("illustration", "flat"):
        assert parse_params({"preset": preset})["partition_mode"] == "material"
    for mode in ("material", "tone", "auto"):
        assert parse_params({"preset": "illustration", "partition_mode": mode})["partition_mode"] == mode


def _squares(n_side=(3, 4), h=300, w=400, seed=0):
    rgb = np.ones((h, w, 3), np.float32) * 0.85
    cols = np.random.default_rng(seed).random((n_side[0] * n_side[1], 3)) * 0.7 + 0.1
    k = 0
    for i in range(n_side[0]):
        for j in range(n_side[1]):
            rgb[30 + i * 90 : 80 + i * 90, 30 + j * 95 : 80 + j * 95] = cols[k]
            k += 1
    return rgb


def test_budget_keeps_distinct_things_and_bound_is_a_hard_cap():
    lab = _lab(_squares())
    sal = np.zeros(lab.shape[:2], np.float32)
    # 12 块颜色分明的方块 + 背景：预算不会为凑数去并它们（上限 160 远没到）
    part = build(lab, sal, [], _params())
    assert part["region_count"] == 13
    assert part["extraction"]["tonesplit"]["budget"]["regions"] == 13
    # 上限永远做到（比 ts_min_regions 优先）
    capped = build(lab, sal, [], _params(ts_max_regions=5))
    assert capped["region_count"] == 5
    # ts_budget=0 是旧做法：正好并到上限，不记预算
    old = build(lab, sal, [], _params(ts_budget=0.0, ts_max_regions=5))
    assert old["region_count"] == 5 and old["extraction"]["tonesplit"]["budget"] is None


def _faint_pairs(amp=0.1, h=300, w=400, seed=2):
    # 灰底上四块小色斑，左半边是主体（显著度 1），右半边是背景
    rgb = np.ones((h, w, 3), np.float32) * np.array([0.6, 0.6, 0.62], np.float32)
    spots = ((60, 50), (180, 50), (60, 250), (180, 250))
    for y, x in spots:
        rgb[y : y + 16, x : x + 16] += np.array([amp, -amp * 0.3, -amp], np.float32)
    rgb += np.random.default_rng(seed).normal(0.0, 0.004, rgb.shape).astype(np.float32)
    sal = np.zeros((h, w), np.float32)
    sal[:, : w // 2] = 1.0
    return _lab(rgb), sal, spots


def _kept(labels, spots):
    return [bool(labels[y + 8, x + 8] != labels[y - 10, x - 10]) for y, x in spots]


def test_budget_is_spent_on_the_subject():
    lab, sal, spots = _faint_pairs()
    part = build(lab, sal, [], _params(ts_min_regions=2))
    kept = _kept(part["labels"], spots)
    # 同样的色斑：主体上的留下，背景上的并掉
    assert kept[:2] == [True, True]
    assert kept[2:] == [False, False]
    # 合并代价不按主体加权时，主体上的色斑也会被并掉
    flat = _kept(build(lab, sal, [], _params(ts_min_regions=2, ts_cap_sal=0.0))["labels"], spots)
    assert sum(flat[:2]) < 2


def test_snap_moves_cell_boundary_onto_the_real_edge():
    h, w = 60, 120
    rgb = np.ones((h, w, 3), np.float32) * 0.4
    rgb[:, 64:] = 0.55
    lab = _lab(rgb)
    # 格子边界偏了 4 个像素（大半径表面模糊后，弱边上的等值线会这样偏开）
    cells = np.zeros((h, w), np.int32)
    cells[:, 60:] = 1
    out = snap(cells, lab, 6, 0.006)
    cols = [int(np.argmax(out[row] != out[row, 0])) for row in range(h)]
    assert all(63 <= c <= 65 for c in cols)
    # 平坦处不动、边界保持一条直线
    assert len(set(cols)) == 1
    assert np.array_equal(snap(cells, lab, 0, 0.006), cells)


def test_workbench_offers_auto_and_dependent_controls_follow_it():
    import server

    params = {item["key"]: item for item in server.stage3_meta_api()["params"]}
    choices = {c["value"]: c["label"] for c in params["partition_mode"]["choices"]}
    assert choices["auto"] == "自动（按图选择）"
    # auto 会落到 material 或 tone：只对其中一种起作用的控件，在 auto 下也要能调
    for item in params.values():
        modes = item["requires"].get("partition_mode")
        if modes and ({"material", "tone"} & set(modes)):
            assert "auto" in modes, item["key"]
