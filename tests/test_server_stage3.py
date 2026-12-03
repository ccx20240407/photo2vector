"""阶段三的服务端接口：参数说明、预设，以及提取层场景的复用。

环境里没有 httpx，用不了 TestClient，所以直接调接口函数（和路由里调用的是同一个函数）。"""

import pytest

import server
import stage3

TOY = "397974f785f4416252dfa74b507c6a4f.jpg"  # 内置样张「潮玩」


def _illustrate(stage3_params: dict) -> dict:
    return server.illustrate_api(server.IllustrateBody(image_id=TOY, stage3=stage3_params))


def test_meta_lists_presets_and_parameters():
    meta = server.stage3_meta_api()
    assert {item["id"] for item in meta["presets"]} == set(stage3.PRESETS)
    assert {"faithful", "illustration"} <= {item["id"] for item in meta["presets"]}
    assert all(item["name"] for item in meta["presets"])
    assert meta["default_preset"] == stage3.DEFAULTS["preset"]
    keys = [item["key"] for item in meta["params"]]
    assert len(keys) == len(set(keys))
    for item in meta["params"]:
        key = item["key"]
        assert key in stage3.DEFAULTS
        assert item["layer"] == ("extract" if key in stage3.EXTRACT_KEYS else "draw")
        assert item["label"] and item["hint"]
        assert set(item["defaults"]) == set(stage3.PRESETS)
        for preset_id, value in item["defaults"].items():
            assert value == stage3.parse_params({"preset": preset_id})[key]
            if item["kind"] == "range":
                assert item["min"] <= value <= item["max"], (key, preset_id)
            else:
                assert value in {choice["value"] for choice in item["choices"]}, (key, preset_id)
        if item["kind"] == "range":
            assert item["min"] < item["max"] and item["step"] > 0
        else:
            assert item["kind"] == "choice" and len(item["choices"]) >= 2
        for dep, values in item["requires"].items():
            assert dep in stage3.DEFAULTS and values
    layers = {item["layer"] for item in meta["params"] if not item["advanced"]}
    assert layers == {"extract", "draw"}


def test_meta_range_values_survive_parse_params():
    # 范围端点经 parse_params 不被钳掉，说明界面给的范围和后端的范围一致
    for item in server.stage3_meta_api()["params"]:
        if item["kind"] != "range":
            continue
        parsed = stage3.parse_params({item["key"]: item["max"]})[item["key"]]
        assert parsed == pytest.approx(item["max"])
        parsed = stage3.parse_params({item["key"]: item["min"]})[item["key"]]
        assert parsed == pytest.approx(item["min"])


@pytest.fixture(scope="module")
def runs():
    first = _illustrate({"preset": "illustration"})
    second = _illustrate({"preset": "illustration", "geo_scale": 10.0})
    third = _illustrate({"preset": "illustration", "mt_rate": 0.01})
    return first, second, third


def test_illustration_preset_reports_material_partition(runs):
    first = runs[0]
    assert first["svg_text"].lstrip().startswith("<svg")
    stats = first["illustration_stats"]
    assert stats["materials"] > 0
    assert first["params"]["preset"] == "illustration"
    assert first["params"]["partition_mode"] == "material"
    assert first["layers"]["extract"]["ran"] is True
    assert first["layers"]["draw"]["ran"] is True
    assert first["timings_ms"]["extract"] > 0
    assert first["svg_url"].startswith("/api/cache/")
    for name in ("p0_flat", "l2_final"):
        assert first["images"][name].startswith("/api/cache/")


def test_draw_layer_change_reuses_scene(runs):
    first, second, _ = runs
    assert second["layers"]["extract"] == {"ran": False, "ms": 0.0}
    assert second["layers"]["draw"]["ran"] is True
    assert second["cache"]["scene"] is True
    assert second["timings_ms"]["extract"] == 0.0
    assert second["params"]["geo_scale"] == 10.0
    assert second["svg_text"] != first["svg_text"]


def test_extract_layer_change_reextracts(runs):
    _, _, third = runs
    assert third["layers"]["extract"]["ran"] is True
    assert third["layers"]["extract"]["ms"] > 0
    assert third["cache"]["scene"] is False
    assert third["illustration_stats"]["materials"] < runs[0]["illustration_stats"]["materials"]


def test_draw_after_reuse_matches_fresh_draw(runs):
    # 复用场景重画的结果与一次完整提取加绘制相同
    again = _illustrate({"preset": "illustration", "mt_rate": 0.01})
    assert again["layers"]["extract"]["ran"] is False
    assert again["svg_text"] == runs[2]["svg_text"]


def test_preset_switch_changes_partition(runs):
    faithful = _illustrate({"preset": "faithful"})
    assert faithful["params"]["partition_mode"] == "rd"
    assert faithful["layers"]["extract"]["ran"] is True
    assert faithful["svg_text"] != runs[0]["svg_text"]


def test_flat_preset_redraws_from_the_illustration_scene(runs):
    # 无线平涂与勾线平涂的提取层参数相同：切过去只重画，不重新提取，画出来没有线
    _illustrate({"preset": "illustration"})
    flat = _illustrate({"preset": "flat"})
    assert flat["params"]["preset"] == "flat"
    assert flat["layers"]["extract"]["ran"] is False
    assert flat["illustration_stats"]["stroke_paths"] == 0
    assert flat["svg_text"] != runs[0]["svg_text"]
