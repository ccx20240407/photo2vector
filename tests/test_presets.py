"""预设：成套参数的展开，显式参数优先。"""

from stage3 import DEFAULTS, EXTRACT_KEYS, PRESETS, parse_params


def test_default_preset_is_faithful_and_changes_nothing():
    params = parse_params(None)
    assert params["preset"] == "faithful"
    for key, value in DEFAULTS.items():
        assert params[key] == value


def test_illustration_preset_expands():
    params = parse_params({"preset": "illustration"})
    assert params["preset"] == "illustration"
    for key, value in PRESETS["illustration"].items():
        assert params[key] == value
    # T-4 起勾线平涂 / 无线平涂用色调分离分区（固有色分区仍可手动选）
    assert params["partition_mode"] == "tone"
    assert params["palette_mode"] == "design"


def test_explicit_parameter_overrides_preset():
    params = parse_params({"preset": "illustration", "palette_mode": "off", "shade_levels": 0})
    assert params["partition_mode"] == "tone"
    assert params["palette_mode"] == "off"
    assert params["shade_levels"] == 0


def test_unknown_preset_falls_back():
    params = parse_params({"preset": "no-such-preset"})
    assert params["preset"] == "faithful"
    assert params["partition_mode"] == DEFAULTS["partition_mode"]


def test_flat_preset_shares_extraction_with_illustration_and_draws_no_lines():
    flat = parse_params({"preset": "flat"})
    illustration = parse_params({"preset": "illustration"})
    assert flat["preset"] == "flat"
    # 提取层参数完全相同：同一份场景可以在两个预设之间直接重画
    for key in EXTRACT_KEYS:
        assert flat[key] == illustration[key], key
    assert flat["palette_mode"] == "design"
    assert flat["line_mode"] == "strokes"
    assert flat["line_color_mode"] == "none"


def test_material_partition_still_selectable_under_presets():
    # 预设换成色调分离后，固有色分区和按图自动选择仍可手动选，显式参数优先于预设
    for preset in ("illustration", "flat"):
        for mode in ("material", "auto"):
            params = parse_params({"preset": preset, "partition_mode": mode})
            assert params["partition_mode"] == mode
            assert params["palette_mode"] == "design"


def test_poster_redraws_the_flat_scene_and_nothing_else_changes():
    """概括平涂：提取与无线平涂完全相同（同一份场景直接重画），只在绘制层多了合并、规整轮廓。"""
    flat, poster = parse_params({"preset": "flat"}), parse_params({"preset": "poster"})
    for key in EXTRACT_KEYS:
        assert poster[key] == flat[key], key
    changed = {key for key in poster if poster[key] != flat[key]}
    assert changed == {"preset", "gen_level", "geo_ease", "pal_tint", "pal_chroma_floor", "tidy_rim"}
    assert flat["gen_level"] == 0 and flat["geo_fit"] == 1 and flat["gen_neat"] == 1  # 底稿也整理形状，但不并块
    # 照片细节档照旧贴着照片画
    detail = parse_params({"preset": "flat", "photo_detail": 1})
    assert detail["geo_fit"] == 0 and detail["gen_neat"] == 0
    # 照片细节档要更多的色面，与概括相反：不同时开
    assert parse_params({"preset": "poster", "photo_detail": 1})["photo_detail"] == 0


def test_illustration_presets_stay_below_24_colours():
    for preset in ("illustration", "flat", "poster", "cutout"):
        params = parse_params({"preset": preset})
        assert params["pal_colors"] + params["pal_detail_colors"] < 24
