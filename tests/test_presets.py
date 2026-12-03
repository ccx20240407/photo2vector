"""预设：成套参数的展开，显式参数优先。"""

from stage3 import DEFAULTS, PRESETS, parse_params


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
