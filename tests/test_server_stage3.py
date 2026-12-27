"""阶段三的服务端接口：参数说明、预设，以及提取层场景的复用。

环境里没有 httpx，用不了 TestClient，所以直接调接口函数（和路由里调用的是同一个函数）。"""

import pytest

import server
import stage3

TOY = "397974f785f4416252dfa74b507c6a4f.jpg"  # 内置样张「潮玩」


def _illustrate(stage3_params: dict) -> dict:
    return server.illustrate_api(server.IllustrateBody(image_id=TOY, stage3=stage3_params))


def test_focus_boxes_are_extracted_once_and_reported():
    # 块数上限与别的测试不同：不占用它们要检查「第一次提取」的那份场景缓存
    chosen = {"preset": "flat", "ts_max_regions": 120}
    body = {"image_id": TOY, "stage3": chosen, "focus": [[0.42, 0.12, 0.8, 0.4]]}
    first = server.illustrate_api(server.IllustrateBody(**body))
    assert first["focus"][0]["status"] == "used" and first["layers"]["focus"]["windows"] == 1
    assert 'id="fg-focus-1-shapes"' in first["svg_text"]
    again = server.illustrate_api(server.IllustrateBody(**{**body, "stage3": {**chosen, "geo_scale": 5.0}}))
    assert again["layers"]["extract"]["ran"] is False
    assert again["timings_ms"]["focus"] < 0.2 * first["timings_ms"]["focus"]  # 换绘制参数：窗口不重新提取
    plain = server.illustrate_api(server.IllustrateBody(**{**body, "focus": []}))
    assert plain["focus"] == [] and "fg-focus" not in plain["svg_text"]
    listed = {item["id"]: item for item in server.SAMPLES}
    assert listed[TOY]["focus"] == body["focus"]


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
            elif item["kind"] == "choice":
                assert value in {choice["value"] for choice in item["choices"]}
            elif item["kind"] in {"palette", "style"}:
                assert value == ""  # 参考图：预设里都不带
            else:
                assert item["kind"] == "toggle" and value in (0, 1), (key, preset_id)
        if item["kind"] == "range":
            assert item["min"] < item["max"] and item["step"] > 0
        elif item["kind"] == "choice":
            assert len(item["choices"]) >= 2
        else:
            assert item["kind"] in {"toggle", "palette", "style"}
        for dep, values in item["requires"].items():
            assert dep in stage3.DEFAULTS and values
    layers = {item["layer"] for item in meta["params"] if not item["advanced"]}
    assert layers == {"extract", "draw"}


def test_meta_photo_detail_defaults_match_resolved_controls():
    controls = {item["key"]: item for item in server.stage3_meta_api()["params"]}
    toggle = controls["photo_detail"]
    assert toggle["kind"] == "toggle"
    assert toggle["layer"] == "extract" and not toggle["advanced"]
    assert toggle["requires"] == {"preset": ["illustration", "flat"]}
    assert "photo_detail_defaults" not in toggle
    assert controls["rd_regions"]["max"] >= 420
    assert controls["rd_regions"]["requires"] == {"partition_mode": ["rd"]}
    assert controls["line_width"]["requires"] == {"line_mode": ["outline"]}
    assert controls["line_color_mode"]["requires"] == {"line_mode": ["strokes"]}

    for preset in stage3.PRESETS:
        resolved = stage3.parse_params({"preset": preset, "photo_detail": 1})
        for key, control in controls.items():
            detail_defaults = control.get("photo_detail_defaults", {})
            assert "faithful" not in detail_defaults
            if key == "photo_detail":
                continue
            value = detail_defaults.get(preset, control["defaults"][preset])
            assert value == resolved[key], (preset, key)
            if control["kind"] == "range":
                assert control["min"] <= value <= control["max"], (preset, key)
                if preset in detail_defaults:
                    steps = (value - control["min"]) / control["step"]
                    assert steps == pytest.approx(round(steps)), (preset, key)
            elif control["kind"] == "choice":
                assert value in {choice["value"] for choice in control["choices"]}

    assert controls["partition_mode"]["photo_detail_defaults"]["illustration"] == "rd"
    assert controls["rd_regions"]["photo_detail_defaults"]["flat"] == 420
    assert controls["line_mode"]["photo_detail_defaults"]["illustration"] == "strokes"
    assert controls["line_color_mode"]["defaults"]["flat"] == "none"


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
    third = _illustrate({"preset": "illustration", "ts_merge": 0.12})
    return first, second, third


def test_illustration_preset_reports_tone_partition(runs):
    first = runs[0]
    assert first["svg_text"].lstrip().startswith("<svg")
    stats = first["illustration_stats"]
    assert stats["materials"] > 0
    assert first["params"]["preset"] == "illustration"
    assert first["params"]["partition_mode"] == "tone"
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
    again = _illustrate({"preset": "illustration", "ts_merge": 0.12})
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


def test_sketch_switch_is_reported_and_falls_back(monkeypatch):
    import auto_focus
    import find_things
    import local_sketch

    plain = _illustrate({"preset": "flat"})
    assert plain["sketch"] == {"status": "off", "said": ""}

    def absent(_rgb):
        raise find_things.Unavailable("没有模型文件")

    monkeypatch.setattr(local_sketch, "write", absent)
    missing = _illustrate({"preset": "flat", "sketch": 1})
    assert missing["sketch"]["status"] == "unavailable" and "没有模型文件" in missing["sketch"]["said"]
    assert missing["svg_text"] == plain["svg_text"]  # 用不了就照常画

    plan = {"w": 100, "h": 100, "things": [
        {"name": "底", "color": "#40d0c8", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [100, 0], [100, 100], [0, 100]]]},
        {"name": "球", "color": "#cc3333", "fill": "flat", "kind": "ellipse", "polys": [[[50, 30], [70, 50], [50, 70], [30, 50]]]}]}
    monkeypatch.setattr(local_sketch, "write", lambda _rgb: (plan, {"things": 2, "found": 1, "faces": None, "ms": 5}))
    monkeypatch.setattr(auto_focus, "status", lambda: {"ready": True, "reason": "找字：没有模型文件"})
    monkeypatch.setattr(auto_focus, "find", lambda _rgb, _size: ([], {"faces": 0, "texts": [], "ms": 1, "missing": ""}))
    drawn = _illustrate({"preset": "flat", "sketch": 1})
    assert missing["zoom"] == {"status": "off", "said": ""} and drawn["zoom"]["status"] == "used" and "没有找到脸和字" in drawn["zoom"]["said"]
    assert drawn["sketch"]["status"] == "used" and "2 样东西" in drawn["sketch"]["said"]
    assert '<g id="底">' in drawn["svg_text"] and '<g id="球">' in drawn["svg_text"]
    controls = {item["key"]: item for item in server.stage3_meta()["params"]}
    assert controls["sketch"]["kind"] == "toggle" and controls["gen_shade"]["requires"]["sketch"] == [0]
    assert controls["sk_zoom"]["requires"]["sketch"] == [1] and controls["sk_zoom"]["defaults"]["flat"] == 1 and "缺一样模型" in controls["sk_zoom"]["missing"]
    tones = controls["sk_tones"]
    assert tones["kind"] == "range" and tones["requires"]["sketch"] == [1] and tones["defaults"]["flat"] == 2 and (tones["min"], tones["max"], tones["step"]) == (0, 3, 1)
    flat = controls["sk_flat"]
    assert flat["kind"] == "range" and flat["requires"]["sketch"] == [1] and flat["defaults"]["flat"] == 0.4 and (flat["min"], flat["max"]) == (0.0, 2.0)
    broad, color = controls["sk_broad"], controls["sk_color"]
    assert broad["kind"] == color["kind"] == "range" and broad["requires"]["sketch"] == color["requires"]["sketch"] == [1]
    assert broad["defaults"]["flat"] == color["defaults"]["flat"] == 1.0 and (broad["max"], color["max"]) == (2.0, 1.0)
    assert color["requires"]["ink_ref"] == [""] and color["requires"]["grade_ref"] == [""]  # 照参考图来时颜色听参考图的
    bold = controls["sk_bold"]
    assert bold["kind"] == "range" and bold["requires"]["sketch"] == [1] and bold["defaults"]["flat"] == 1.0 and (bold["min"], bold["max"]) == (0.0, 2.0)
