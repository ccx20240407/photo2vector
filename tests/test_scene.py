"""提取 / 绘制拆分：illustrate == draw(extract)、场景存取、分类、重画不重算提取。"""

import json

import numpy as np
import pytest

import stage3

SIDE = 384
PRESETS = ("faithful", "illustration")


@pytest.fixture(scope="module")
def inputs():
    from pipeline import get_diagnosis, load_rgb, resize_max, run_phase1
    from presets import ROOT, SAMPLES
    from stage2 import vectorize

    sample = SAMPLES[0]
    rgb = resize_max(load_rgb(ROOT / sample["filename"]), SIDE)
    token = "test-scene:" + sample["id"]
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    h, w = result.ink.shape[:2]
    vector = vectorize(result.ink, result.oklab, source_key=token, display_size=(w, h))
    return {
        "oklab": result.oklab,
        "paths": vector["vector_data"]["paths"],
        "kwargs": {
            "display_size": (w, h),
            "source_key": token,
            "paths_key": "default",
            "w_tex": diag.get("w_tex_256"),
            "energy_norm": result.energy_norm,
            "source_rgb": rgb,
        },
    }


def _extract(inputs, preset):
    return stage3.extract(inputs["oklab"], inputs["paths"], {"preset": preset}, **inputs["kwargs"])


@pytest.fixture(scope="module")
def scenes(inputs):
    return {preset: _extract(inputs, preset) for preset in PRESETS}


def test_key_classification_covers_defaults():
    keys = set(stage3.DEFAULTS) - {"preset"}
    assert stage3.EXTRACT_KEYS | stage3.DRAW_KEYS == keys
    assert not (stage3.EXTRACT_KEYS & stage3.DRAW_KEYS)
    assert {"partition_mode", "shade_levels", "rd_regions", "mt_distinct"} <= stage3.EXTRACT_KEYS
    assert {"palette_mode", "geo_scale", "line_mode", "show_strokes", "shape_fit_tol"} <= stage3.DRAW_KEYS


@pytest.mark.parametrize("preset", PRESETS)
def test_illustrate_equals_draw_of_extract(inputs, scenes, preset):
    whole = stage3.illustrate(inputs["oklab"], inputs["paths"], {"preset": preset}, **inputs["kwargs"])
    split = stage3.draw(scenes[preset])
    assert whole["svg_text"] == split["svg_text"]
    assert whole["illustration_stats"]["palette_hex"] == split["illustration_stats"]["palette_hex"]
    assert whole["params"] == split["params"]
    assert whole["params"]["preset"] == preset
    assert set(whole["previews"]) == set(split["previews"])
    assert np.array_equal(whole["previews"]["final"], split["previews"]["final"])


def test_explicit_parameters_override_preset(inputs):
    scene = stage3.extract(
        inputs["oklab"], inputs["paths"], {"preset": "illustration", "palette_mode": "off", "shade_levels": 0},
        **inputs["kwargs"],
    )
    assert scene["params"]["partition_mode"] == "material"
    assert scene["extract_params"]["shade_levels"] == 0
    assert stage3.draw(scene)["params"]["palette_mode"] == "off"


@pytest.mark.parametrize("preset", PRESETS)
def test_save_load_round_trip(scenes, tmp_path, preset):
    scene = scenes[preset]
    path = tmp_path / "scene.npz"
    stage3.save_scene(scene, path)
    loaded = stage3.load_scene(path)
    assert loaded["scene_version"] == stage3.SCENE_VERSION
    assert loaded["source_key"] == "" and loaded["paths_key"] == ""
    assert loaded["partition"]["labels"].dtype == scene["partition"]["labels"].dtype
    assert np.array_equal(loaded["lab"], scene["lab"])
    for params in (None, {"geo_scale": 0}, {"line_mode": "strokes", "palette_mode": "off"}, {"show_bg_shapes": False}):
        assert stage3.draw(loaded, params)["svg_text"] == stage3.draw(scene, params)["svg_text"]


def test_redraw_with_other_drawing_parameters_does_not_re_extract(scenes, monkeypatch):
    scene = scenes["illustration"]
    calls = []
    for name in ("_regions", "_saliency", "_routing", "build_material", "build_rd", "build_legacy", "compute_saliency", "measure"):
        original = getattr(stage3, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(stage3, name, counted)
    base = stage3.draw(scene)["svg_text"]
    variants = [{"geo_scale": 0}, {"line_mode": "strokes"}, {"palette_mode": "off"}]
    svgs = [stage3.draw(scene, params)["svg_text"] for params in variants]
    assert calls == []
    assert len({base, *svgs}) == len(variants) + 1
    # 同一个场景再画一次，结果不变（绘制不改场景）
    assert stage3.draw(scene)["svg_text"] == base


def test_draw_rejects_extraction_parameters(scenes):
    scene = scenes["faithful"]
    for params in ({"partition_mode": "legacy"}, {"mt_distinct": 0.1}, {"preset": "illustration"}, {"geo_scale": 0, "rd_regions": 30}):
        with pytest.raises(ValueError, match="提取层"):
            stage3.draw(scene, params)


def test_wrong_scene_version_fails_clearly(scenes, tmp_path):
    scene = scenes["faithful"]
    with pytest.raises(ValueError, match="scene_version"):
        stage3.draw({**scene, "scene_version": 99})
    path = tmp_path / "scene.npz"
    stage3.save_scene(scene, path)
    with np.load(path, allow_pickle=False) as data:
        payload = {name: data[name] for name in data.files}
    doc = json.loads(payload["doc"].tobytes().decode("utf-8"))
    doc["scene_version"] = 99
    payload["doc"] = np.frombuffer(json.dumps(doc).encode("utf-8"), dtype=np.uint8)
    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, **payload)
    with pytest.raises(ValueError, match="scene_version"):
        stage3.load_scene(bad)
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a scene")
    with pytest.raises(ValueError):
        stage3.load_scene(junk)
