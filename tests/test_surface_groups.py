"""Regression coverage for bounded, editable surface colour groups."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import stage3
from metrics import render
from stage3.paperstack import assemble, rasterize
from stage3.surface_groups import paint_groups, propose

SIDE = 256
SIZE = (SIDE, SIDE)


def _source(pattern):
    y, x = np.mgrid[:SIDE, :SIDE] / (SIDE - 1)
    lab = np.zeros((SIDE, SIDE, 3), np.float32)
    if pattern == "step":
        lab[..., 0] = 0.35 + 0.15 * (x > 0.32) + 0.13 * (x > 0.66 + 0.03 * np.sin(10 * y))
    elif pattern == "ramp":
        lab[..., 0] = 0.25 + 0.50 * x
    else:
        lab[..., 0] = 0.50 + 0.10 * np.random.default_rng(42).standard_normal(x.shape)
    return lab


def _partition(source):
    return {
        "labels": np.zeros(source.shape[:2], np.int32),
        "fill": source.mean(axis=(0, 1))[None, :],
        "saliency": np.array([0.85], np.float32),
    }


def _rectangle(x0, y0, x1, y1):
    return [
        {"op": "M", "p": [x0, y0]},
        {"op": "L", "p": [x1, y0]},
        {"op": "L", "p": [x1, y1]},
        {"op": "L", "p": [x0, y1]},
        {"op": "L", "p": [x0, y0]},
        {"op": "Z"},
    ]


@pytest.mark.parametrize("pattern, expected", [("step", 1), ("ramp", 0), ("noise", 0)])
def test_only_coherent_supported_colour_transitions_create_groups(pattern, expected):
    source = _source(pattern)
    parts = _partition(source)
    _, groups = propose(parts["labels"], source, parts["fill"], parts["saliency"], 1)
    assert len(groups) == expected
    if groups:
        (group,) = groups
        assert len(group.colors) == 3
        assert group.gain > 0
        assert group.support > 0.75


def test_editable_children_cannot_paint_outside_svg_parent():
    source = _source("step")
    parent = {
        "id": 0,
        "region": 0,
        "group": "base",
        "fill": "#777777",
        # Intentionally smaller than the extraction mask: the trial colours
        # extend beyond this fitted rectangle, so the clip must take effect.
        "commands": _rectangle(24, 40, SIDE - 24, SIDE - 40),
    }
    shapes, groups = paint_groups([parent], _partition(source), source, SIZE, 1)
    assert len(groups) == 1 and len(shapes) == 3
    svg = assemble(shapes, [], {"show_strokes": False}, SIZE, "#ffffff")
    root = ET.fromstring(svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall(".//s:clipPath", ns)) == 1
    assert len(root.findall(".//s:path[@clip-path]", ns)) == 2
    assert not root.findall(".//s:image", ns)
    internal, _ = rasterize(shapes, [], SIZE, "#ffffff", draw_strokes=False)
    for image in (render.render(svg, SIZE), internal):
        assert image[128, 54, 0] < image[128, 128, 0] < image[128, 202, 0]
        np.testing.assert_array_equal(image[18, [54, 202]], 255)
        np.testing.assert_array_equal(image[128, [6, SIDE - 6]], 255)


def test_surface_source_survives_scene_reload_and_reuses_geometry(tmp_path):
    lab = _source("step")[::3, ::3].copy()
    rgb = np.full(lab.shape, 128, np.uint8)
    scene = stage3.extract(
        lab,
        [],
        {"preset": "illustration", "surface_groups": 1},
        source_rgb=rgb,
        source_key="surface-groups-test-scene",
        paths_key="no-strokes",
    )
    assert scene["extract_params"]["surface_groups"] == 1
    assert not np.array_equal(scene["surface_source"], scene["lab"])
    flat = {"line_mode": "strokes", "line_color_mode": "none"}
    first = stage3.draw(scene, flat)
    warm = stage3.draw(scene, flat)
    assert warm["cache"]["geometry"]
    path = tmp_path / "scene.npz"
    stage3.save_scene(scene, path)
    restored = stage3.load_scene(path)
    np.testing.assert_array_equal(restored["surface_source"], scene["surface_source"])
    assert first["svg_text"] == warm["svg_text"] == stage3.draw(restored, flat)["svg_text"]
    with pytest.raises(ValueError, match="提取层"):
        stage3.draw(scene, {"surface_groups": 2})
