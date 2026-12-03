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
    assert params["partition_mode"] == "material"
    assert params["palette_mode"] == "design"


def test_explicit_parameter_overrides_preset():
    params = parse_params({"preset": "illustration", "palette_mode": "off", "shade_levels": 0})
    assert params["partition_mode"] == "material"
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
