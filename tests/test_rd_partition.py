"""率失真分块（stage3.rd_partition）的合成图回归：明度差不被并掉、高对比小块存活、预算、输出契约。"""

import numpy as np

from stage3 import illustrate
from stage3.paperstack import build_shapes
from stage3.rd_partition import RD_DEFAULTS, _split_mixed, _Tree, build

SIDE = 160


def _image(fill=(0.5, 0.0, 0.0)) -> np.ndarray:
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = fill
    rng = np.random.default_rng(7)
    lab[..., 0] += rng.normal(0.0, 0.004, (SIDE, SIDE)).astype(np.float32)
    return lab


def _run(lab, regions, saliency=None, **extra):
    sal = np.full(lab.shape[:2], 0.3, np.float32) if saliency is None else saliency
    return build(lab, sal, [], {"rd_regions": regions, **extra})


def _majority(labels, mask):
    return int(np.bincount(labels[mask].ravel()).argmax())


def test_lightness_only_split_survives():
    # 左右两块只有明度不同（色度相同）：旧准则几乎忽略明度，新准则必须把它们分开。
    lab = _image((0.30, 0.02, 0.03))
    lab[:, SIDE // 2 :, 0] += 0.30
    out = _run(lab, 2)
    labels = out["labels"]
    left = _majority(labels, np.s_[:, : SIDE // 2 - 4])
    right = _majority(labels, np.s_[:, SIDE // 2 + 4 :])
    assert left != right
    assert np.mean(labels[:, : SIDE // 2 - 4] == left) > 0.97
    assert np.mean(labels[:, SIDE // 2 + 4 :] == right) > 0.97


def test_small_high_contrast_survives_low_contrast_merges():
    lab = _image((0.50, 0.0, 0.0))
    strong = np.zeros((SIDE, SIDE), bool)
    weak = np.zeros((SIDE, SIDE), bool)
    strong[40:54, 40:54] = True
    weak[100:114, 100:114] = True
    lab[strong, 0] = 0.92
    lab[weak, 0] = 0.53
    sal = np.full((SIDE, SIDE), 0.1, np.float32)
    sal[30:124, 30:124] = 0.9  # 两块都在主体区里
    out = _run(lab, 2, saliency=sal)
    labels = out["labels"]
    ground = _majority(labels, np.s_[0:20, 0:20])
    assert _majority(labels, strong) != ground
    assert _majority(labels, weak) == ground


def test_region_count_respects_budget():
    lab = _image()
    rng = np.random.default_rng(3)
    for _ in range(14):
        y, x = rng.integers(0, SIDE - 30, 2)
        lab[y : y + 30, x : x + 30] = (rng.uniform(0.2, 0.9), rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1))
    for budget in (3, 6, 10):
        out = _run(lab, budget)
        assert out["region_count"] <= budget
        assert int(out["labels"].max()) + 1 == out["region_count"]
    # 同一张图预算越大，块数不减
    assert _run(lab, 10)["region_count"] >= _run(lab, 3)["region_count"]


def test_output_contract_for_build_shapes_and_illustrate():
    lab = _image((0.85, 0.0, 0.01))
    lab[30:130, 50:110] = (0.35, 0.08, 0.05)
    lab[50:70, 60:100] = (0.95, -0.02, 0.06)
    out = _run(lab, 6)
    for key in ("labels", "area", "saliency", "chroma", "hex", "palette", "previews", "basins", "region_count"):
        assert key in out
    count = int(out["labels"].max()) + 1
    assert len(out["area"]) == len(out["saliency"]) == len(out["chroma"]) == len(out["hex"]) == count
    assert out["saliency"].max() < 0.82  # 主体度是区域真实均值，不再一律抬到 0.82
    for name in ("p0", "l0", "l1"):
        assert out["previews"][name].shape == (SIDE, SIDE, 3)
    shapes, ground, stats = build_shapes(out, 2.8, (SIDE, SIDE))
    assert shapes and ground.startswith("#")
    assert {shape["group"] for shape in shapes} <= {"bg", "base", "detail"}
    svg = illustrate(lab, [], {"rd_regions": 6})["svg_text"]
    for layer in ("bg-shapes", "fg-base-silhouettes", "fg-detail-shapes", "strokes-secondary", "strokes-primary"):
        assert f'id="{layer}"' in svg


def test_split_mixed_separates_straddling_basin():
    # 一个流域跨着暗底和一根 3 像素宽的亮条：按颜色二分后亮条自成流域。
    lab = _image((0.30, 0.0, 0.0))
    lab[40:120, 78:81, 0] = 0.85
    basins = np.zeros((SIDE, SIDE), np.int32)
    out = _split_mixed(basins, lab, 0.25)
    bar = _majority(out, np.s_[40:120, 78:81])
    assert bar != _majority(out, np.s_[0:20, 0:20])
    assert np.mean(out[40:120, 78:81] == bar) > 0.95
    # 色差不到门槛的流域不动
    assert int(_split_mixed(basins, _image((0.30, 0.0, 0.0)), 0.25).max()) == 0


def _bar_scene():
    lab = _image((0.50, 0.0, 0.0))
    lab[10:70, 10:150, 0] = 0.56  # 大块、低对比
    lab[90:150, 40:48, 0] = 0.62  # 细长、较高对比（8×60）
    return lab


def test_thin_bar_outlined_by_dam_survives():
    # 无堤坝：细条面积小，先被并掉；有闭合堤坝围住：线稿保护让它留下，改并大块低对比区域。
    lab = _bar_scene()
    sal = np.full((SIDE, SIDE), 0.3, np.float32)
    ring = np.array([[39.5, 89.5], [47.5, 89.5], [47.5, 149.5], [39.5, 149.5]], np.float32)
    params = {"rd_regions": 2, "rd_edge": 0.0, "rd_veto_elong": 3.0}
    bar = np.s_[95:145, 42:46]
    ground = np.s_[150:160, 0:20]
    plain = build(lab, sal, [], params)["labels"]
    assert _majority(plain, bar) == _majority(plain, ground)
    kept = build(lab, sal, [(ring, True)], params)["labels"]
    assert _majority(kept, bar) != _majority(kept, ground)
    off = build(lab, sal, [(ring, True)], {**params, "rd_veto": 0.0})["labels"]
    assert _majority(off, bar) == _majority(off, ground)


def test_mud_term_prices_hue_cancellation():
    # 两对色差相同的块：互补色相（并后发灰）比同色相（并后只是深浅不同）多付发灰项。
    basins = np.zeros((20, 40), np.int32)
    basins[:, 20:] = 1
    links = {(0, 1): (0.0, 0.0, 20.0)}
    weight = np.ones((20, 40))

    def price(left_color, right_color, mud):
        lab = np.zeros((20, 40, 3), np.float32)
        lab[:, :20] = left_color
        lab[:, 20:] = right_color
        return _Tree(basins, lab, weight, links, {**RD_DEFAULTS, "rd_mud": mud}).price(0, 1)

    teal, red = (0.6, -0.06, 0.0), (0.6, 0.06, 0.0)
    pale, deep = (0.6, 0.0, 0.0), (0.6, 0.12, 0.0)
    assert abs(price(teal, red, 0.0) - price(pale, deep, 0.0)) < 1e-6
    assert price(teal, red, 20.0) > 1.5 * price(teal, red, 0.0)
    assert price(pale, deep, 20.0) < price(teal, red, 20.0)
