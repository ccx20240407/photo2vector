import numpy as np

from color_space import oklab_to_srgb
from metrics.boundary import fill_boundaries
from metrics.color import delta_e, reference_rgb, to_lab
from metrics.render import render, shapes_only
from metrics.style import _palette_image, declared_fills, palette_structure, render_palette, style_metrics
from metrics.svggeom import elements
from stage3 import draw, extract, load_scene, save_scene


def _ramp_scene():
    height, width = 288, 432
    y, x = np.mgrid[:height, :width]
    lab = np.empty((height, width, 3), np.float32)
    lab[..., 0] = 0.40 + 0.35 * (x + 0.4 * y) / (width + 0.4 * height)
    lab[..., 1:] = (-0.02, -0.045)
    source = np.round(np.clip(oklab_to_srgb(lab), 0, 1) * 255).astype(np.uint8)
    # 这里量的是渐变像不像原图，不调色
    scene = extract(lab, [], {"preset": "illustration", "grade_vivid": 0}, source_rgb=source,
                    source_key="test_gradient_source", paths_key="none")
    return scene, source


def test_gradient_export_redraw_and_palette_measurement(tmp_path):
    scene, source = _ramp_scene()
    baseline = draw(scene)
    enabled = draw(scene, {"gradients": 2})
    assert enabled["cache"]["geometry"]
    svg = enabled["svg_text"]
    assert 1 <= svg.count("<linearGradient ") <= 2
    assert "gradientUnits=\"userSpaceOnUse\"" in svg
    assert "data-palette-fill=" in svg
    assert "<linearGradient " not in baseline["svg_text"]
    assert draw(scene, {"gradients": 0})["svg_text"] == baseline["svg_text"]
    assert enabled["illustration_stats"]["shape_anchors"] == baseline["illustration_stats"]["shape_anchors"]

    path = tmp_path / "ramp.npz"
    save_scene(scene, path)
    restored = load_scene(path)
    assert draw(restored, {"gradients": 2})["svg_text"] == svg
    flat = {"line_mode": "strokes", "line_color_mode": "none"}
    assert draw(scene, {**flat, "gradients": 2})["svg_text"] == draw(scene, flat)["svg_text"]

    size = source.shape[1], source.shape[0]
    fills = render(shapes_only(svg), size, crisp=True)
    palette = _palette_image(svg, size)
    baseline_fills = render(shapes_only(baseline["svg_text"]), size, crisp=True)
    assert np.array_equal(palette, baseline_fills)
    _, rendered_lab, rendered_counts = render_palette(fills)
    _, designed_lab, designed_counts = render_palette(baseline_fills)
    assert len(rendered_counts) > len(designed_counts)
    declared = declared_fills(elements(svg, size)[0])[0]
    assert declared < declared_fills(elements(baseline["svg_text"], size)[0])[0]
    reference = reference_rgb(source, size)
    measured, _ = style_metrics(svg, size, reference, fills, render(svg, crisp=True), render(svg))
    assert measured["palette"] == {
        "fills": len(rendered_counts),
        "fills_declared": declared,
        **palette_structure(rendered_lab, rendered_counts),
    }
    assert measured["designed_palette"] == {
        "fills": len(designed_counts),
        **palette_structure(designed_lab, designed_counts),
    }
    solid_svg = baseline["svg_text"]
    solid, _ = style_metrics(
        solid_svg, size, reference, baseline_fills, render(solid_svg, crisp=True), render(solid_svg)
    )
    assert "designed_palette" not in solid
    assert solid["palette"]["fills"] == measured["designed_palette"]["fills"]
    assert fill_boundaries(fills).sum() < fill_boundaries(baseline_fills).sum()
    scaled = render(shapes_only(svg), (size[0] // 2, size[1] // 2), crisp=True)
    assert fill_boundaries(scaled).sum() < max(scaled.shape[:2])
    assert delta_e(to_lab(source), to_lab(fills)).mean() < 0.4 * delta_e(to_lab(source), to_lab(baseline_fills)).mean()
    preview = enabled["previews"]["shapes"]
    assert delta_e(to_lab(fills), to_lab(preview)).mean() < 0.01


def test_sharp_step_and_faithful_remain_solid():
    lab = np.empty((144, 216, 3), np.float32)
    lab[:, :108] = (0.48, -0.02, -0.045)
    lab[:, 108:] = (0.66, -0.02, -0.045)
    scene = extract(lab, [], {"preset": "illustration"})
    assert draw(scene, {"gradients": 2})["svg_text"] == draw(scene)["svg_text"]
    faithful = extract(lab, [], {"preset": "faithful"})
    assert draw(faithful, {"gradients": 2})["svg_text"] == draw(faithful)["svg_text"]
