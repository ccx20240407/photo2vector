import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

import stage3


def _case():
    height, width = 80, 120
    rgb = np.full((height, width, 3), (225, 197, 150), np.uint8)
    rgb[:, width // 2:] = (45, 65, 82)
    lab = np.full((height, width, 3), (0.6, 0.0, 0.0), np.float32)
    path = {"commands": [{"op": "M", "p": [60, 7]}, {"op": "L", "p": [60, 73]}], "tier": "primary"}
    params = {"rd_regions": 14, "rd_seeds": 130, "solid_line_gate": 0.12, "geo_scale": 0.0, "tidy_scale": 0.0}
    return lab, [path], rgb, params


def _stroke_count(svg):
    root = ET.fromstring(svg)
    return sum(len(group) for group in root if group.get("id", "").startswith("strokes-"))


def test_photo_detail_is_an_optional_profile_with_explicit_overrides():
    basic = stage3.parse_params({"preset": "illustration", "photo_detail": 1})
    assert basic["partition_mode"] == "rd" and basic["rd_regions"] == 420 and basic["rd_palette"] == 40
    assert basic["palette_mode"] == "off" and basic["line_mode"] == "strokes"
    assert basic["solid_line_gate"] == 0.45
    assert stage3.parse_params(basic) == basic
    custom = stage3.parse_params({"preset": "illustration", "photo_detail": 1, "rd_regions": 250,
                                  "partition_mode": "tone", "line_mode": "outline", "geo_curved": True})
    assert custom["rd_regions"] == 250 and custom["partition_mode"] == "tone" and custom["line_mode"] == "outline"
    assert basic["geo_curved"] is False and custom["geo_curved"] is True
    assert stage3.parse_params({"preset": "faithful", "photo_detail": 1}) == stage3.parse_params({"preset": "faithful"})


def test_photo_detail_uses_original_pixels_and_shares_only_matching_extraction(tmp_path):
    lab, paths, rgb, params = _case()
    detailed = stage3.parse_params({**params, "preset": "illustration", "photo_detail": 1})
    keys = {"source_key": "photo-detail-cache-check", "paths_key": "edge", "source_rgb": rgb}
    # Same RD settings and cache token, with only the source-preparation switch changed.
    ordinary = stage3.extract(lab, paths, {**detailed, "photo_detail": 0}, **keys)
    line = stage3.extract(lab, paths, detailed, **keys)
    flat = stage3.extract(lab, paths, {**params, "preset": "flat", "photo_detail": 1}, **keys)
    assert not any(line["cache"].values())
    assert all(flat["cache"].values())
    assert line["partition"] is flat["partition"]
    assert ordinary["partition"] is not line["partition"]
    assert np.array_equal(ordinary["lab"], lab)
    expected = cv2.bilateralFilter(stage3._source_lab(rgb, lab.shape[1::-1]), 5, 0.033, 1.7)
    assert np.array_equal(line["lab"], expected)
    assert line["partition"]["region_count"] <= params["rd_regions"]
    drawn = stage3.draw(line)
    assert _stroke_count(drawn["svg_text"]) > 0
    assert _stroke_count(stage3.draw(flat)["svg_text"]) == 0
    path = tmp_path / "photo.npz"
    stage3.save_scene(line, path)
    loaded = stage3.load_scene(path)
    assert stage3.draw(loaded)["svg_text"] == drawn["svg_text"]
    assert stage3.draw(loaded, {"line_color_mode": "none"})["svg_text"] == stage3.draw(flat)["svg_text"]
    with pytest.raises(ValueError, match="photo_detail"):
        stage3.draw(loaded, {"photo_detail": 0})


def test_saved_ordinary_scene_without_new_flag_draws_unchanged():
    lab, paths, rgb, params = _case()
    ordinary = stage3.extract(lab, paths, {**params, "preset": "faithful"}, source_rgb=rgb)
    legacy = {**ordinary, "params": {key: val for key, val in ordinary["params"].items() if key != "photo_detail"}}
    assert stage3.draw(legacy)["svg_text"] == stage3.draw(ordinary)["svg_text"]
