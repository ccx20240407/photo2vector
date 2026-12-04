"""线稿闭合分区（E-7，stage3.linecells）：被线围住的同色区域不并；小缺口封住、大缺口放行；乱线不成格；
两侧同色但有线支持的边描线；没有线的画面开关前后不变。"""

import numpy as np

from stage3 import linecells
from stage3.material import build
from test_outline import SIZE, _lab_from, _partition, _run as _outline, _stroke

SIDE = 160
ON = {"lc_ball": 30.0, "lc_len": 0.03, "lc_area": 0.004, "lc_walled": 0.6, "lc_de": 0.008, "lc_line": 0.6, "lc_sal": 0.0}


def _image(noise=0.004) -> np.ndarray:
    lab = np.empty((SIDE, SIDE, 3), np.float32)
    lab[:] = (0.70, 0.03, 0.04)
    rng = np.random.default_rng(3)
    lab[..., 0] += rng.normal(0.0, noise, (SIDE, SIDE)).astype(np.float32)
    return lab


def _run(lab, dams=(), **extra):
    sal = np.full(lab.shape[:2], 0.3, np.float32)
    params = {"mt_min_regions": 1, "shade_levels": 0, "mt_max_regions": 8, **extra}
    return build(lab, sal, list(dams), params)


def _majority(labels, sl):
    return int(np.bincount(labels[sl].ravel()).argmax())


def _box(x0, y0, x1, y1, gap=0.0):
    """矩形线框；gap > 0 时右边中间断开 gap 像素（两段折线）。"""
    if gap <= 0:
        return [(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), True)]
    mid = 0.5 * (y0 + y1)
    first = np.array([[x1, mid - gap / 2], [x1, y0], [x0, y0], [x0, y1], [x1, y1], [x1, mid + gap / 2]], np.float32)
    return [(first, False)]


INSIDE = np.s_[60:100, 60:100]
OUTSIDE = np.s_[5:25, 5:25]


def test_closed_line_keeps_same_coloured_areas_apart():
    lab = _image()
    lab[40:120, 40:120, 0] += 0.012  # 里外只差一点点明度，按颜色会并掉
    dams = _box(40, 40, 120, 120)
    off = _run(lab, dams)["labels"]
    assert _majority(off, INSIDE) == _majority(off, OUTSIDE)
    out = _run(lab, dams, **ON)
    assert _majority(out["labels"], INSIDE) != _majority(out["labels"], OUTSIDE)
    assert out["extraction"]["line_cells"] >= 2
    a, b = _majority(out["labels"], INSIDE), _majority(out["labels"], OUTSIDE)
    pair = [item for item in out["extraction"]["boundaries"] if {item["a"], item["b"]} == {a, b}]
    assert pair and pair[0]["lined"]


def test_small_gap_is_closed_wide_gap_is_open():
    lab = _image()
    lab[40:120, 40:120, 0] += 0.012
    narrow = _run(lab, _box(40, 40, 120, 120, gap=6.0), **ON)["labels"]
    assert _majority(narrow, INSIDE) != _majority(narrow, OUTSIDE)
    wide = _run(lab, _box(40, 40, 120, 120, gap=50.0), **ON)["labels"]
    assert _majority(wide, INSIDE) == _majority(wide, OUTSIDE)


def test_field_of_short_scribbles_makes_no_cells():
    lab = _image()
    rng = np.random.default_rng(5)
    dams = []
    for _ in range(120):
        x, y = rng.uniform(10, 150, 2)
        t = rng.uniform(0, np.pi)
        d = 2.5 * np.array([np.cos(t), np.sin(t)])
        dams.append((np.array([[x, y] - d, [x, y] + d], np.float32), False))
    info = linecells.analyse((SIDE, SIDE), dams, ON)
    assert int(info["cells"].max()) + 1 == 1
    assert _run(lab, dams, **ON)["region_count"] == _run(lab, dams)["region_count"]


def test_picture_without_lines_is_unchanged():
    lab = _image()
    lab[30:90, 20:100] = (0.45, 0.10, 0.05)
    off = _run(lab)
    on = _run(lab, **ON)
    assert np.array_equal(off["labels"], on["labels"])
    assert np.array_equal(off["fill"], on["fill"])


def test_same_fill_boundary_is_outlined_only_with_line_support():
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    lab = _lab_from(labels, [0.5, 0.52])
    crease = _stroke([(30.5, 1.0), (30.5, 39.0)])
    plain = _partition(labels, ["material", "material"], [0, 1], {(0, 1): "material"}, colors=["#336633", "#336633"])
    strokes, _stats = _outline(plain, lab, [crease])
    assert not [s for s in strokes if s["paint_tier"] == "primary"]
    lined = _partition(labels, ["material", "material"], [0, 1], {(0, 1): "material"}, colors=["#336633", "#336633"])
    lined["extraction"]["boundaries"][0]["lined"] = True
    strokes, _stats = _outline(lined, lab, [crease])
    assert len([s for s in strokes if s["paint_tier"] == "primary"]) == 1


def test_line_through_flat_colour_does_not_cut():
    # 里外颜色完全相同：线稿围出的格子在原图上看不出来，按 lc_de（贴边色差下限）不切，免得多一条假轮廓
    lab = _image()
    out = _run(lab, _box(40, 40, 120, 120), **{**ON, "lc_de": 0.025})
    assert _majority(out["labels"], INSIDE) == _majority(out["labels"], OUTSIDE)


def test_background_lines_do_not_cut():
    # 两侧主体度都低（背景里的线）时不切：lc_sal
    lab = _image()
    lab[40:120, 40:120, 0] += 0.012
    out = _run(lab, _box(40, 40, 120, 120), **{**ON, "lc_sal": 0.55})
    assert _majority(out["labels"], INSIDE) == _majority(out["labels"], OUTSIDE)


def test_illustration_preset_turns_line_cells_on_and_flat_shares_it():
    from stage3 import parse_params

    assert parse_params({"preset": "illustration"})["lc_ball"] > 0
    assert parse_params({"preset": "flat"})["lc_ball"] == parse_params({"preset": "illustration"})["lc_ball"]
    assert parse_params({"preset": "faithful"})["lc_ball"] == 0
