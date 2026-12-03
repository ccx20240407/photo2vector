"""冒煙测试：三阶段各跑一张缩小后的样张，只检查结构，不断言耗时。"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from color_space import oklab_to_srgb, srgb_to_oklab

SVG_NS = "http://www.w3.org/2000/svg"
SIDE = 384
STAGE3_LAYERS = (
    "bg-shapes",
    "fg-base-silhouettes",
    "fg-detail-shapes",
    "strokes-secondary",
    "strokes-primary",
)


def test_oklab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.random((32, 32, 3)).astype(np.float32)
    back = oklab_to_srgb(srgb_to_oklab(rgb))
    assert np.max(np.abs(back - rgb)) < 2e-3
    lab = srgb_to_oklab(np.array([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]], dtype=np.float32))
    assert lab[0, 0, 0] == pytest.approx(1.0, abs=1e-3)
    assert lab[0, 1, 0] == pytest.approx(0.0, abs=1e-3)


@pytest.fixture(scope="module")
def phase1():
    from pipeline import get_diagnosis, load_rgb, resize_max, run_phase1
    from presets import ROOT, SAMPLES

    sample = SAMPLES[0]
    rgb = resize_max(load_rgb(ROOT / sample["filename"]), SIDE)
    token = "test:" + sample["id"]
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    return sample, rgb, diag, result


def test_stage1_ink(phase1):
    _, rgb, _, result = phase1
    assert result.ink is not None and result.oklab is not None
    assert result.ink.shape[:2] == rgb.shape[:2]
    fraction = float(np.count_nonzero(result.ink > 0.5)) / result.ink.size
    assert 0.005 < fraction < 0.5


@pytest.fixture(scope="module")
def stage2(phase1):
    from stage2 import vectorize

    sample, _, _, result = phase1
    h, w = result.ink.shape[:2]
    return vectorize(result.ink, result.oklab, source_key="test:" + sample["id"], display_size=(w, h))


def _group_ids(svg_text):
    root = ET.fromstring(svg_text)
    assert root.tag == f"{{{SVG_NS}}}svg"
    return root, {n.attrib.get("id") for n in root.iter(f"{{{SVG_NS}}}g")}


def test_stage2_svg(stage2):
    _, ids = _group_ids(stage2["svg_text"])
    for required in ("strokes-primary", "strokes-secondary", "tapered-envelopes"):
        assert required in ids
    assert stage2["vector_stats"]["total_paths"] >= 1


def test_stage3_svg(phase1, stage2):
    from stage3 import illustrate

    sample, _, diag, result = phase1
    h, w = result.ink.shape[:2]
    out = illustrate(
        result.oklab,
        stage2["vector_data"]["paths"],
        display_size=(w, h),
        source_key="test:" + sample["id"],
        paths_key="default",
        w_tex=diag.get("w_tex_256"),
        energy_norm=result.energy_norm,
    )
    root, ids = _group_ids(out["svg_text"])
    for required in STAGE3_LAYERS:
        assert required in ids
    rects = {n.attrib.get("id") for n in root.iter(f"{{{SVG_NS}}}rect")}
    assert "canvas-ground" in rects
