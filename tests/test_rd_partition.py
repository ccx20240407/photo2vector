"""率失真分块（stage3.rd_partition）的合成图回归：明度差不被并掉、高对比小块存活、预算、输出契约。"""

import numpy as np

from stage3 import illustrate
from stage3.paperstack import build_shapes
from stage3.rd_partition import build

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
