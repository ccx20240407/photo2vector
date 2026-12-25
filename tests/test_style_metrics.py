"""风格指标的单元测试：小合成输入，几秒内跑完。"""

from __future__ import annotations

import math

import numpy as np

import metrics
from metrics import color, render, style, svggeom

W, H = 200, 120


def _svg(body: str, w: int = W, h: int = H) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{body}</svg>'


def _bands_svg(colors: list[tuple[int, int, int]]) -> str:
    step = W / len(colors)
    rects = "".join(
        f'<rect x="{i * step:.2f}" y="0" width="{step:.2f}" height="{H}" fill="#{r:02x}{g:02x}{b:02x}"/>'
        for i, (r, g, b) in enumerate(colors)
    )
    return _svg(rects)


def _score(svg: str, image: np.ndarray, ink=None) -> dict:
    record, _art = metrics.score(image, svg, ink=ink)
    return record["style"]


def _gradient(lo, hi) -> np.ndarray:
    t = np.linspace(0.0, 1.0, W)[None, :, None]
    img = np.asarray(lo, float) * (1 - t) + np.asarray(hi, float) * t
    return np.repeat(np.round(img), H, axis=0).astype(np.uint8)


def _band_colors(lo, hi, n: int) -> list[tuple[int, int, int]]:
    out = []
    for i in range(n):
        t = (i + 0.5) / n
        out.append(tuple(int(round(a * (1 - t) + b * t)) for a, b in zip(lo, hi)))
    return out


# ---------- 配色 ----------


def test_two_flat_rects_two_colours_no_false_contour():
    svg = _bands_svg([(220, 40, 40), (40, 60, 200)])
    img = np.zeros((H, W, 3), np.uint8)
    img[:, : W // 2] = (220, 40, 40)
    img[:, W // 2 :] = (40, 60, 200)
    st = _score(svg, img)
    assert st["palette"]["fills"] == 2 and st["palette"]["colors"] == 2
    assert st["palette"]["families"] == 2
    assert st["false_contour"]["unsupported_share"] < 0.02
    assert st["flat"]["gradients"] == 0 and st["flat"]["fill_opacity_lt1"] == 0


def test_near_identical_fills_merge_and_lightness_steps():
    # 同一色相的 6 种填色：两两相差很小的并成一种；明度相差 0.1 左右的算不同档
    blues = [(40, 80, 200), (42, 81, 201), (80, 120, 230), (82, 121, 231), (130, 170, 250), (20, 40, 120)]
    st = _score(_bands_svg(blues), _gradient((0, 0, 0), (255, 255, 255)))
    pal = st["palette"]
    assert pal["fills"] == 6
    assert pal["colors"] == 4
    assert pal["families"] == 1
    assert pal["steps_max"] >= 3


def test_hue_family_not_split_at_zero_degrees():
    # OKLab 色相落在 0° 两侧的两种红，仍是同一色系
    lab = np.array([[0.6, 0.15, 0.01], [0.6, 0.15, -0.01], [0.6, -0.1, 0.05]])
    fam = style.hue_families(lab, np.array([0.4, 0.4, 0.2]))
    assert fam["summary"]["families"] == 2


def test_cover_counts():
    pal = style.palette_structure(np.array([[0.2, 0, 0], [0.5, 0, 0], [0.8, 0, 0]]), np.array([0.85, 0.1, 0.05]))
    assert pal["colors_90"] == 2 and pal["colors_95"] == 2 and pal["colors"] == 3


# ---------- 假轮廓 ----------


def test_banded_gradient_is_unsupported():
    lo, hi = (60, 110, 190), (150, 190, 235)  # 天空式缓渐变：200 px 内 ΔE 约 0.15
    svg = _bands_svg(_band_colors(lo, hi, 5))
    st = _score(svg, _gradient(lo, hi))
    fc = st["false_contour"]
    assert fc["unsupported_share"] > 0.95
    assert fc["unsupported_per_diag"] > 0


def test_step_edges_are_supported():
    colors = _band_colors((60, 110, 190), (150, 190, 235), 5)
    svg = _bands_svg(colors)
    img = np.zeros((H, W, 3), np.uint8)
    for i, c in enumerate(colors):
        img[:, i * 40 : (i + 1) * 40] = c
    st = _score(svg, img)
    assert st["false_contour"]["unsupported_share"] < 0.05


def test_ink_supports_boundary():
    lo, hi = (60, 110, 190), (150, 190, 235)
    svg = _bands_svg(_band_colors(lo, hi, 2))
    ink = np.zeros((H, W), np.float32)
    ink[:, 99:101] = 1.0
    st = _score(svg, _gradient(lo, hi), ink=ink)
    fc = st["false_contour"]
    assert fc["unsupported_share_image_only"] > 0.95
    assert fc["unsupported_share"] < 0.05 and fc["ink_used"]


# ---------- 碎斑 ----------


def test_patches_count_crowded_tones_of_one_hue_only():
    """深浅不一的绿挤成一片算碎斑；同样挤、颜色不同的方格不算；一大块影子、几乎看不出的色差也不算。"""
    def grid(step, one, two):
        labels = (np.add.outer(np.arange(300) // step, np.arange(400) // step) % 2).astype(np.int64)
        return style.patches(labels, np.array([one, two], float))

    green, dark, pink, same = (0.70, -0.08, 0.10), (0.55, -0.07, 0.08), (0.65, 0.16, 0.0), (0.705, -0.08, 0.10)
    camouflage = grid(8, green, dark)
    assert camouflage["area"] > 0.95 and camouflage["dense_area"] > 0.85
    assert grid(8, green, pink) == {"area": 0.0, "dense_area": 0.0}
    assert grid(8, green, same)["area"] == 0.0
    assert grid(100, green, dark)["area"] < 0.1  # 只在十字交叉处略挤
    shadow = np.zeros((300, 400), np.int64)
    shadow[:, 200:] = 1
    assert style.patches(shadow, np.array([green, dark], float))["area"] == 0.0


# ---------- 几何 ----------


def _geo(d: str, size=(W, H)) -> dict:
    subs = svggeom.parse_path(d)
    return style.geometry(subs, math.hypot(*size), size)


def test_straight_polygon():
    g = _geo("M 20 20 L 150 30 L 120 100 L 30 90 Z")
    assert g["straight_share"] == 1.0 and g["arc_share"] == 0.0
    assert g["inflections_per_100px"] == 0.0
    assert g["excess_turn_deg_per_100px"] < 1e-6


def test_circle_from_four_cubics_is_arc():
    k = 0.5522847498 * 40
    cx, cy = 100, 60
    d = (f"M {cx + 40} {cy} C {cx + 40} {cy + k} {cx + k} {cy + 40} {cx} {cy + 40} "
         f"C {cx - k} {cy + 40} {cx - 40} {cy + k} {cx - 40} {cy} "
         f"C {cx - 40} {cy - k} {cx - k} {cy - 40} {cx} {cy - 40} "
         f"C {cx + k} {cy - 40} {cx + 40} {cy - k} {cx + 40} {cy} Z")
    g = _geo(d)
    assert g["arc_share"] > 0.99 and g["primitive_share"] > 0.99
    assert g["inflections_per_100px"] == 0.0


def test_wiggly_path_low_primitive_high_wiggle():
    pts = []
    for i in range(41):
        x = 10 + i * 4.5
        y = 60 + (6 if i % 2 else -6) + 3 * math.sin(i * 1.7)
        pts.append((x, y))
    d = f"M {pts[0][0]} {pts[0][1]} " + " ".join(
        f"C {a[0] + 1.5} {a[1] + 4} {b[0] - 2} {b[1] - 3} {b[0]} {b[1]}" for a, b in zip(pts, pts[1:])
    )
    g = _geo(d)
    assert g["primitive_share"] < 0.1
    assert g["inflections_per_100px"] > 5.0


def test_short_straight_pieces_do_not_count_as_primitive():
    # 2 px 一段、方向来回变的折线：每段都是"精确直线"，但合不成长直线
    pts = [(20 + 2 * i, 60 + (1 if i % 2 else 0)) for i in range(60)]
    d = f"M {pts[0][0]} {pts[0][1]} " + " ".join(f"L {x} {y}" for x, y in pts[1:])
    g = _geo(d)
    assert g["straight_share_raw"] == 1.0
    assert g["straight_share"] < 0.05


def test_svg_circle_and_rect_primitives():
    svg = _svg('<circle cx="60" cy="60" r="30" fill="#c03030"/><rect x="120" y="20" width="50" height="60" fill="#3030c0"/>')
    img = np.full((H, W, 3), 255, np.uint8)
    st = _score(svg, img)
    geo = st["geometry"]
    assert geo["primitives"]["circle"] == 1 and geo["primitives"]["rect"] == 1
    assert abs(geo["primitives"]["area_share"] - (math.pi * 900 + 3000) / (W * H)) < 1e-3
    assert geo["shapes"]["primitive_share"] > 0.99
    assert geo["shapes"]["hv_share"] == 1.0


def test_border_segments_ignored():
    g = _geo(f"M 0 0 L {W} 0 L {W} {H} L 0 {H} Z")
    assert g["contour_length"] == 0.0


# ---------- 线条 ----------


def _stroke_svg(widths: list[float]) -> str:
    lines = "".join(
        f'<path d="M 10 {15 + 20 * i} L 190 {15 + 20 * i}" fill="none" stroke="#000000" stroke-width="{w}"/>'
        for i, w in enumerate(widths)
    )
    return _svg(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/><g id="strokes-primary">{lines}</g>')


def test_uniform_vs_mixed_stroke_widths():
    img = np.full((H, W, 3), 255, np.uint8)
    uni = _score(_stroke_svg([3, 3, 3, 3]), img)["lines"]
    mix = _score(_stroke_svg([1, 2.5, 4, 6]), img)["lines"]
    assert uni["count"] == 4 and uni["widths_distinct"] == 1 and uni["width_modal_share"] == 1.0 and uni["width_cv"] < 1e-6
    assert mix["widths_distinct"] == 4 and mix["width_modal_share"] <= 0.25 and mix["width_cv"] > 0.4
    assert uni["colors"] == 1


def test_stroke_on_boundary():
    shapes = '<rect x="0" y="0" width="100" height="120" fill="#c03030"/><rect x="100" y="0" width="100" height="120" fill="#3030c0"/>'
    on = _svg(shapes + '<g id="strokes-primary"><path d="M 100 0 L 100 120" fill="none" stroke="#000" stroke-width="3"/></g>')
    off = _svg(shapes + '<g id="strokes-primary"><path d="M 40 10 L 40 110" fill="none" stroke="#000" stroke-width="3"/></g>')
    img = np.full((H, W, 3), 128, np.uint8)
    a = _score(on, img)["lines"]
    b = _score(off, img)["lines"]
    assert a["boundary_stroked_share"] > 0.95 and a["stroke_on_boundary_share"] > 0.95
    assert b["boundary_stroked_share"] < 0.05 and b["stroke_on_boundary_share"] < 0.05


def test_flatness_counts_gradients_and_opacity():
    svg = _svg('<defs><linearGradient id="g"><stop offset="0" stop-color="#000"/></linearGradient></defs>'
               '<rect x="0" y="0" width="50" height="50" fill="url(#g)"/>'
               '<rect x="60" y="0" width="50" height="50" fill="#123456" fill-opacity="0.5"/>')
    st = _score(svg, np.full((H, W, 3), 255, np.uint8))
    assert st["flat"]["gradients"] == 1 and st["flat"]["fill_opacity_lt1"] == 1 and st["flat"]["paint_server_fills"] == 1


# ---------- 位图模式 ----------


def test_raster_mode_flat_vs_gradient():
    flat = render.render(_bands_svg([(220, 40, 40), (40, 60, 200), (240, 200, 60)]))
    r = style.raster_style(flat)
    assert r["flat_share"] > 0.9
    assert r["palette"]["colors_95"] == 3
    rng = np.random.default_rng(0)
    noisy = np.clip(rng.normal(128, 30, (H, W, 3)), 0, 255).astype(np.uint8)
    assert style.raster_style(noisy)["flat_share"] < 0.1


def test_raster_mode_detects_thin_dark_lines():
    img = np.full((H * 4, W * 4, 3), 230, np.uint8)
    img[100:104, 50:750] = 0
    img[300:304, 50:750] = 0
    r = style.raster_style(img)["lines"]
    assert r["thin_dark_share"] > 0.005 and 2.0 <= r["thin_dark_width_px"] <= 5.0


def test_style_block_deterministic():
    svg = _bands_svg(_band_colors((60, 110, 190), (150, 190, 235), 4))
    img = _gradient((60, 110, 190), (150, 190, 235))
    assert _score(svg, img) == _score(svg, img)


def test_reference_unchanged_by_style():
    # 风格块不改动已有指标：同一输入的 color 块与单独计算一致
    svg = _bands_svg([(220, 40, 40), (40, 60, 200)])
    img = _gradient((220, 40, 40), (40, 60, 200))
    record, _ = metrics.score(img, svg)
    ref = color.reference_rgb(img, (W, H))
    de = color.delta_e(color.to_lab(render.render(svg, (W, H))), color.to_lab(ref))
    assert record["color"]["full"] == color.color_stats(de, (W, H))
