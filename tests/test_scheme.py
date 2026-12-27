"""重新配色（S-15，stage3/scheme.py）：拉开明暗、定色系、背景让开、挑档位、收墨，换色和并块。"""

import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import parse_params, scheme
from stage3 import sketch as K
from stage3.grade import _hex, _lab, _polar, _shown


def _photo(board, colors):
    """按区域涂成平涂图（OKLab）。"""
    return _lab(colors)[board].astype(np.float32)


def _scene(size=120, back="#8a8d8c", thing="#a05a3c", shade="#6b3a26"):
    """灰背景上一样东西，左亮右暗。"""
    board = np.zeros((size, size), np.int64)
    board[30:90, 30:60], board[30:90, 60:90] = 1, 2
    fills = [back, thing, shade]
    eye = np.where(board > 0, 0.9, 0.05).astype(np.float32)
    return board, np.array([0, 1, 1]), ["背景", "壶"], fills, _photo(board, fills), eye


def _design(*given, most=23, amount=1.0):
    return scheme.design(*given, most, amount)


def _light(color):
    return np.asarray(color)[:, 0]


def _chroma(color):
    return np.hypot(np.asarray(color)[:, 1], np.asarray(color)[:, 2])


# ---------- 墨 ----------


def test_an_ink_is_strongest_at_its_own_light_and_turns_grey_at_both_ends():
    hue, plain = np.array([27.0]), np.array([False])
    middle, pale, deep = (float(_chroma(scheme._ink(light, hue, np.ones(1), plain))[0]) for light in (0.61, 0.95, 0.2))
    assert middle > 0.2 and pale < 0.05 and pale < deep < middle
    grey = scheme._ink(0.6, hue, np.zeros(1), plain)
    assert _chroma(grey)[0] < 1e-6
    skin = scheme._ink(0.72, np.array([55.0]), np.ones(1), np.array([True]))
    assert _chroma(skin)[0] <= scheme._FLESH + 1e-6 < _chroma(scheme._ink(0.72, np.array([55.0]), np.ones(1), plain))[0]


def test_dark_inks_turn_cool_and_light_ones_warm():
    green = np.array([145.0])
    turn = lambda light: float(_polar(scheme._ink(light, green, np.ones(1), np.array([False])))[2][0])
    assert turn(0.25) > 145.0 + 3.0 and turn(0.9) < 145.0 - 3.0  # 深绿偏蓝，浅绿偏黄


def test_tone_opens_up_the_range_and_keeps_the_order():
    light, area = np.array([0.45, 0.52, 0.60, 0.70]), np.ones(4)
    out = scheme._tone(light, area)
    assert np.all(np.diff(out) > 0) and np.ptp(out) > 1.5 * np.ptp(light)
    flat = np.array([0.60, 0.61, 0.62])  # 一片雾：没有明暗可拉
    assert np.allclose(scheme._tone(flat, np.ones(3)), flat)


# ---------- 认料 ----------


def _stuffs(fills, area, own, meet=None, back=None, skin=None, alone=None):
    count = len(fills)
    none = np.zeros(count, bool)
    return scheme._stuffs(_lab(fills), np.array(area, float), np.array(own), none if back is None else np.array(back), none if skin is None else np.array(skin),
                          none if alone is None else np.array(alone), np.zeros((count, count)) if meet is None else np.array(meet, float))


def test_a_shadow_belongs_to_the_lit_side():
    base, dark = _stuffs(["#a05a3c", "#6b3a26"], [100, 80], [0, 0])
    assert base.tolist() == [0, 0] and dark.tolist() == [False, True]


def test_a_white_eye_is_not_the_lit_side_of_grey_fur():
    base, dark = _stuffs(["#7a6a62", "#f2ede6"], [300, 60], [0, 0])
    assert base.tolist() == [0, 1] and not dark.any()


def test_a_glint_goes_into_the_base_colour():
    base, dark = _stuffs(["#7f3f2a", "#99543c"], [300, 20], [0, 0])
    assert base.tolist() == [0, 0] and not dark.any()


def test_two_things_side_by_side_stay_two_even_when_alike():
    meet = [[0, 40], [40, 0]]
    apart, _dark = _stuffs(["#7a5b3a", "#7c5f40"], [300, 200], [0, 1])
    together, _dark = _stuffs(["#7a5b3a", "#7c5f40"], [300, 200], [0, 1], meet)
    assert apart.tolist() == [0, 0] and together.tolist() == [0, 1]


def test_skin_everywhere_is_one_set():
    fills = ["#d9a07e", "#d49a78", "#a9704f"]
    base, dark = _stuffs(fills, [200, 100, 60], [0, 1, 2], skin=[True] * 3)
    assert base.tolist() == [0, 0, 0] and dark.tolist() == [False, False, True]
    kept, _dark = _stuffs(fills, [200, 100, 60], [0, 1, 2], skin=[True] * 3, alone=[False, False, True])  # 嘴唇不归皮肤
    assert kept[2] == 2


# ---------- 整张 ----------


def test_the_picture_gets_brighter_stronger_and_the_shadow_stays_darker():
    given = _scene()
    before, after = _lab(given[3]), _design(*given)
    assert np.ptp(_light(after)) > np.ptp(_light(before)) and _chroma(after)[1] > 1.3 * _chroma(before)[1]
    assert _light(after)[2] < _light(after)[1] - 0.08
    turned = abs(float(_polar(after)[2][1] - _polar(before)[2][1]))
    assert min(turned, 360.0 - turned) < 25.0  # 还是那个色系


def test_a_grey_backdrop_moves_away_from_the_outline_of_the_subject():
    dark = _design(*_scene(back="#6a6a6a", thing="#4a3a34", shade="#3a2d28"))
    assert _light(dark)[0] > max(_light(dark)[1:]) + 0.2  # 主体深，背景让亮
    before = _lab(["#6a6a6a", "#4a3a34"])
    assert _light(dark)[0] - _light(dark)[1] > before[0, 0] - before[1, 0]


def test_a_vivid_backdrop_is_left_alone():
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#2fd3c8", "#8a8a20", "#5c5c14"]
    after, before = _design(board, who, names, fills, _photo(board, fills), eye), _lab(fills)
    assert abs(_light(after)[0] - _light(before)[0]) < 0.08 and _chroma(after)[0] > 0.9 * _chroma(before)[0]


def test_dark_skin_is_not_painted_lighter():
    board, who, _names, _fills, _lab_, eye = _scene()
    fills = ["#101634", "#6b4632", "#4a2f22"]
    after = _design(board, who, ["背景", "person-脸"], fills, _photo(board, fills), eye)
    before = _lab(fills)
    assert abs(_light(after)[1] - _light(before)[1]) < 0.12 and _chroma(after)[1] < 0.12


def test_a_hand_without_a_name_shares_the_face_colour():
    board = np.zeros((120, 120), np.int64)
    board[10:50, 30:80], board[80:110, 30:80] = 1, 2
    fills = ["#3c5a8c", "#d9a07e", "#d9a07e"]
    eye = np.where(board > 0, 0.9, 0.05)
    after = _design(board, np.arange(3), ["背景", "脸", "hand"], fills, _photo(board, fills), eye)
    assert np.allclose(after[1], after[2])


def test_grey_photographs_stay_grey():
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#909090", "#404040", "#202020"]
    assert np.all(_chroma(_design(board, who, names, fills, _photo(board, fills), eye)) < 0.03)


def test_grey_fur_is_not_turned_orange():
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#d8504e", "#8a7a70", "#6a5c54"]
    after, before = _design(board, who, names, fills, _photo(board, fills), eye), _lab(fills)
    assert _chroma(after)[1] < 1.9 * _chroma(before)[1] + 0.03


def test_the_number_of_colours_is_kept_under_the_limit():
    dice = np.random.default_rng(3)
    board = np.repeat(np.repeat(np.arange(64).reshape(8, 8), 16, axis=0), 16, axis=1)
    fills = ["#%02x%02x%02x" % tuple(int(v) for v in row) for row in dice.integers(20, 240, (64, 3))]
    eye = np.full(board.shape, 0.5)
    for most in (5, 12, 23):
        after = _design(board, np.arange(64), [f"物{k}" for k in range(64)], fills, _photo(board, fills), eye, most=most)
        assert len(set(_hex(_shown(after)))) <= most


def test_amount_mixes_and_the_result_is_repeatable():
    given = _scene()
    before, half, full = _lab(given[3]), _design(*given, amount=0.5), _design(*given)
    assert np.allclose(half, 0.5 * (before + full), atol=1e-6)
    assert np.array_equal(full, _design(*given))


def test_one_flat_colour_and_unseen_regions_do_not_break_it():
    board = np.zeros((40, 40), np.int64)
    alone = _design(board, np.array([0]), ["背景"], ["#7f8f9f"], _photo(board, ["#7f8f9f"]), np.full(board.shape, 0.1))
    assert alone.shape == (1, 3) and np.all(np.isfinite(alone)) and _light(alone)[0] > 0.3
    big = np.zeros((1300, 1300), np.int64)
    big[7, 7] = 1  # 缩小之后一个像素都不剩
    fills = ["#7f8f9f", "#7f8f90"]
    out = _design(big, np.array([0, 0]), ["背景"], fills, _photo(big, fills), np.full(big.shape, 0.1))
    assert np.allclose(out[0], out[1])


# ---------- 换色、并块 ----------


def _partition():
    labels = np.zeros((12, 12), np.int32)
    labels[:, 4:8], labels[:, 8:] = 1, 2
    fills = ["#ff0000", "#00ff00", "#0000ff"]
    lab = _lab(fills).astype(np.float32)
    area = np.bincount(labels.ravel()).astype(np.float64)
    return {"labels": labels, "hex": fills, "fill": lab, "mean": lab, "area": area, "saliency": np.array([0.1, 0.2, 0.6], np.float32), "chroma": _chroma(lab).astype(np.float32),
            "palette": [], "region_count": 3, "thing": np.array([0, 0, 1]), "book": {"dear": ["#00ff00"]},
            "extraction": {"regions": [{"id": k, "kind": "material", "material": k, "layer": "base", "parent": -1, "hex": fills[k]} for k in range(3)],
                           "boundaries": [{"a": 0, "b": 1, "type": "shadow", "length": 12.0, "apart": 0.05, "support": 1.0}, {"a": 1, "b": 2, "type": "material", "length": 12.0, "apart": 0.95, "support": 1.0}]}}


def test_same_coloured_neighbours_of_one_thing_become_one_piece():
    before = _partition()
    held = before["labels"].copy()
    one = _lab(["#8899aa", "#8899aa", "#8899aa"])
    after = scheme.repaint(before, one)
    assert after["region_count"] == 2 and after["hex"] == ["#8899aa"] * 2 and after["area"].tolist() == [96.0, 48.0]
    assert after["thing"].tolist() == [0, 1]  # 两样东西同色也还是两块
    assert after["book"]["dear"] == ["#8899aa"] and before["book"]["dear"] == ["#00ff00"]
    assert [round(item["length"]) for item in after["extraction"]["boundaries"]] == [12] and after["extraction"]["boundaries"][0]["apart"] == pytest.approx(0.95)
    assert after["saliency"][0] == pytest.approx(0.15) and after["palette"] == [{"hex": "#8899aa", "ratio": 1.0}]
    assert np.array_equal(before["labels"], held) and before["hex"][0] == "#ff0000"  # 传进来的不改


# ---------- 接进绘制层 ----------


def test_scheme_is_off_by_default_and_listens_to_a_reference_picture_first():
    plain = parse_params({"preset": "flat"})
    assert plain["scheme"] == 0.0 and not scheme.active(plain) and "scheme" in stage3.DRAW_KEYS
    assert plain["sk_color"] == 1.0 and "sk_color" in stage3.DRAW_KEYS and parse_params({"sk_color": 9})["sk_color"] == K.SKETCH_RANGES["sk_color"][1]
    assert scheme.active({"scheme": 1.0}) and not scheme.active({"scheme": 1.0, "ink_ref": "x"}) and not scheme.active({"scheme": 1.0, "grade_ref": "#ff0000"})


def _picture():
    """一张小画：灰墙前一个红罐子，左亮右暗。"""
    image = np.full((200, 240, 3), (150, 152, 150), np.uint8)
    image[60:170, 70:120], image[60:170, 120:160] = (150, 70, 56), (96, 44, 36)
    image[170:] = (120, 110, 96)
    return image


@pytest.fixture(scope="module")
def drawn():
    from pipeline import get_diagnosis, run_phase1

    rgb = _picture()
    diagnosis = get_diagnosis(rgb, "scheme-test")
    first = run_phase1(rgb, diagnosis["recommended_params"], token="scheme-test", diagnosis=diagnosis)
    scene = stage3.extract(first.oklab, [], {"preset": "flat"}, display_size=(first.stats["width"], first.stats["height"]), source_key="scheme-test", paths_key="none")
    plan = K.check({"w": 240, "h": 200, "things": [
        {"name": "墙", "color": "#969896", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [240, 0], [240, 200], [0, 200]]]},
        {"name": "罐子", "color": "#964638", "fill": "auto", "kind": "straight", "polys": [[[70, 60], [160, 60], [160, 170], [70, 170]]]}]})
    return {**scene, "sketch": plan}


def test_drawing_uses_the_new_colours_and_can_be_switched_off(drawn, monkeypatch):
    fresh, plain = (stage3.draw(drawn, {"sketch": 1, "sk_color": amount}) for amount in (1.0, 0.0))
    assert fresh["svg_text"] != plain["svg_text"]
    colors = [item["hex"] for item in fresh["palette"]]
    assert np.ptp(_lab(colors)[:, 0]) > np.ptp(_lab([item["hex"] for item in plain["palette"]])[:, 0])
    assert '<g id="罐子">' in fresh["svg_text"] and abs(sum(item["ratio"] for item in fresh["palette"]) - 1.0) < 0.01
    monkeypatch.setattr(scheme, "design", lambda *_: pytest.fail("sk_color=0 不该配色"))
    assert stage3.draw(drawn, {"sketch": 1, "sk_color": 0.0})["svg_text"] == plain["svg_text"]


def test_scheme_also_works_without_a_draft(drawn):
    bare = {key: value for key, value in drawn.items() if key != "sketch"}
    plain, fresh = stage3.draw(bare), stage3.draw(bare, {"scheme": 1.0})
    assert fresh["svg_text"] != plain["svg_text"] and len(fresh["palette"]) <= 23
