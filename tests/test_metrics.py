"""保真度指标的单元测试：小合成输入，几秒内跑完。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import metrics  # noqa: E402
from metrics import boundary, color, render, strokes, svgstats  # noqa: E402

TWO_RECTS = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80" width="120" height="80">
<g id="bg-shapes" display="inline">
<rect id="canvas-ground" x="0" y="0" width="120" height="80" fill="#ffffff"/>
<path d="M 0 0 L 60 0 L 60 80 L 0 80 Z" fill="#ff0000"/>
</g>
<g id="fg-detail-shapes" display="inline">
<rect x="60" y="0" width="60" height="80" fill="#0000ff"/>
</g>
<g id="strokes-primary" display="inline">
<path d="M 10 40 L 110 40" fill="none" stroke="#000000" stroke-width="4"/>
</g>
<g id="hidden" display="none"><rect x="0" y="0" width="10" height="10" fill="#00ff00"/></g>
</svg>"""


def _two_rect_image() -> np.ndarray:
    img = np.zeros((80, 120, 3), np.uint8)
    img[:, :60] = (255, 0, 0)
    img[:, 60:] = (0, 0, 255)
    return img


def test_identical_image_zero_delta_e():
    rgb = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    lab = color.to_lab(rgb)
    de = color.delta_e(lab, lab)
    stats = color.color_stats(de, (50, 40))
    assert stats["mean"] == 0.0 and stats["bad_frac"] == 0.0 and stats["largest_blob"] == 0.0


def test_largest_blob_separates_solid_from_scattered():
    solid = np.zeros((100, 100), bool)
    solid[20:60, 20:60] = True
    scattered = np.zeros((100, 100), bool)
    scattered[::4, :] = True  # 细条：总面积更大，但开运算后不成块
    assert abs(color.largest_blob(solid, 2)[0] - 0.16) < 0.002  # 开运算只削掉方块的四个角
    assert color.largest_blob(scattered, 2)[0] == 0.0


def test_render_and_shapes_only():
    full = render.render(TWO_RECTS)
    assert full.shape == (80, 120, 3)
    assert tuple(full[10, 10]) == (255, 0, 0)  # 隐藏的绿块不出现
    assert tuple(full[10, 100]) == (0, 0, 255)
    assert full[40, 30].max() < 30  # 黑色描边
    shapes = render.render(render.shapes_only(TWO_RECTS))
    assert tuple(shapes[40, 30]) == (255, 0, 0)
    scaled = render.render(TWO_RECTS, (240, 160))
    assert scaled.shape == (160, 240, 3)


def test_complexity_counts():
    c = svgstats.complexity(TWO_RECTS)
    assert c["shape_count"] == 2
    assert c["shape_count_bg"] == 1 and c["shape_count_fg"] == 1
    assert c["ground_rects"] == 1
    assert c["shape_anchors"] == 4 + 4
    assert c["stroke_paths"] == 1 and c["stroke_anchors"] == 2
    assert c["svg_bytes"] == len(TWO_RECTS.encode())


def test_path_anchors_relative_and_closing():
    assert svgstats.path_anchors("M0 0 L10 0 L10 10 Z") == 3  # Z 补直线：起点算一个锚点
    assert svgstats.path_anchors("M0 0 L10 0 L10 10 L0 0 Z") == 3
    assert svgstats.path_anchors("m0 0 l10 0 0 10 -10 0 z") == 4
    assert svgstats.path_anchors("M0 0 C1 1 2 2 3 3") == 2
    assert svgstats.path_anchors("M0 0 h5 v5 M20 20 L30 30") == 5


def test_boundary_shift_drops_recall():
    size = (100, 100)
    ref = np.zeros((100, 100), bool)
    ref[:, 50] = True
    near = np.zeros_like(ref)
    near[:, 52] = True
    far = np.zeros_like(ref)
    far[:, 60] = True
    tau = boundary.tolerance(size)
    assert tau == 2.0
    assert boundary.recall_precision(ref, near, tau)["recall"] == 1.0
    res = boundary.recall_precision(ref, far, tau)
    assert res["recall"] == 0.0 and res["precision"] == 0.0


def test_fill_boundaries_on_two_rects():
    crisp = render.render(render.shapes_only(TWO_RECTS), crisp=True)
    edges = boundary.fill_boundaries(crisp)
    cols = np.unique(np.nonzero(edges)[1])
    assert set(cols.tolist()) <= {59, 60}


def test_stroke_stats():
    paths = [
        {"closed": False, "commands": [{"op": "M", "p": [10, 10]}, {"op": "L", "p": [90, 10]}]},
        {"closed": False, "commands": [{"op": "M", "p": [90, 11]}, {"op": "L", "p": [90, 50]}]},
        {"closed": True, "commands": [{"op": "M", "p": [20, 30]}, {"op": "L", "p": [40, 30]}, {"op": "L", "p": [40, 50]}, {"op": "Z"}]},
    ]
    out = strokes.stroke_stats(paths, (100, 100), None)
    assert out["path_count"] == 3
    assert abs(out["closed_ratio"] - 1 / 3) < 1e-4
    # (10,10) 与 (90,50) 悬空；(90,10)/(90,11) 互相接上
    assert out["dangling_endpoints"] == 2
    assert abs(out["total_length"] - (80 + 39 + 20 + 20 + 800**0.5)) < 0.5


def test_score_end_to_end_on_synthetic():
    img = _two_rect_image()
    ink = np.zeros((80, 120), np.float32)
    ink[:, 59:61] = 1.0
    record, art = metrics.score(img, TWO_RECTS, ink=ink, previews={"final": render.render(TWO_RECTS)})
    assert record["canvas"] == [120, 80]
    assert record["color"]["shapes"]["mean"] < 0.02
    assert record["color"]["full"]["mean"] > record["color"]["shapes"]["mean"]  # 黑线不在原图里
    assert record["boundary"]["shapes"]["recall"] > 0.95
    assert record["consistency"]["final"]["mean"] == 0.0
    assert art["heatmap"].shape[0] == 80
