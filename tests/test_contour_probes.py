"""用小型合成 SVG 验证人工轮廓覆盖率。"""

import sys
from pathlib import Path

import numpy as np

BACKEND = str(Path(__file__).resolve().parents[1] / "backend")
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from run_contour_probes import Probe, sample_curve, score_svg  # noqa: E402


def test_samples_use_pixel_arc_length_and_ignore_duplicate_vertices():
    points = np.array([[0, 0], [0, 0], [0.25, 0], [0.25, 0.5]])
    samples, length = sample_curve(points, (8, 4))
    assert length == 4
    np.testing.assert_allclose(samples, [[0, -0.5], [1, -0.5], [1.5, 0], [1.5, 1]])
    assert len(sample_curve(np.array([[0, 0], [0.01, 0]]), (8, 4))[0]) == 1


def test_full_finds_visible_stroke_and_shapes_only_finds_fill():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
    <path d="M0 0H40V100H0Z" fill="black"/>
    <path d="M70 10V90" stroke="black" stroke-width="8" fill="none"/>
    </svg>"""
    probes = [
        Probe("sample", name, np.array([[x, 0.25], [x, 0.75]]), None)
        for name, x in [("fill", 0.4), ("stroke", 0.7), ("blank", 0.9)]
    ]
    fill, stroke, blank = score_svg(svg, probes)
    assert fill["shapes_only"]["coverage"] == 1.0
    assert fill["full"]["coverage"] == 1.0
    assert stroke["shapes_only"]["coverage"] == 0.0
    assert stroke["full"]["coverage"] == 1.0
    assert blank["full"]["coverage"] == 0.0
    assert stroke["samples"] == 50


def test_blank_svg_and_zero_length_probe_have_distinct_results():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"/>'
    probes = [
        Probe("sample", "line", np.array([[0, 0], [0, 1]]), None),
        Probe("sample", "dot", np.array([[0, 0], [0, 0]]), None),
    ]
    line, dot = score_svg(svg, probes)
    assert line["full"]["coverage"] == 0.0
    assert dot["status"] == "zero_length"
    assert dot["full"]["coverage"] is None
    assert dot["samples"] == 0
