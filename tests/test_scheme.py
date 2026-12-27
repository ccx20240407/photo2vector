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
    assert 0.08 < _chroma(skin)[0] < 0.11 < _chroma(scheme._ink(0.72, np.array([55.0]), np.ones(1), plain))[0]  # 肤色不会像颜料那么浓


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
    base, dark = _stuffs(["#7f3f2a", "#99543c"], [300, 10], [0, 0])
    assert base.tolist() == [0, 0] and not dark.any()
    base, dark = _stuffs(["#7f3f2a", "#99543c"], [300, 100], [0, 0])  # 亮的一片占到画面的四分之一：是底色，不是高光
    assert base.tolist() == [1, 1] and dark.tolist() == [True, False]


def test_dark_flecks_count_together():
    """虎斑、碎石缝：一块块很小，加起来看得见就留着；真的就那么一点的并掉。差得看不出来的不算影子。"""
    assert _stuffs(["#d2946a", "#a56f4c"], [9900, 100], [0, 0])[1].tolist() == [False, True]
    assert _stuffs(["#d2946a", "#a56f4c"], [9990, 10], [0, 0])[1].tolist() == [False, False]
    base, dark = _stuffs(["#d2946a", "#cd9067"], [500, 500], [0, 0])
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


def test_a_light_in_the_night_keeps_its_night():
    """漆黑的树林里一朵亮蘑菇：背景不跟着整张图提亮。"""
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#141c18", "#d9a06a", "#a86c3c"]
    after, before = _design(board, who, names, fills, _photo(board, fills), eye), _lab(fills)
    assert _light(after)[0] < _light(before)[0] + 0.1 and _light(after)[1] > _light(after)[0] + 0.35


def test_olive_trees_turn_green_and_autumn_ones_do_not():
    """照片里的树常是发黄发褐的：知道它是树就往绿里转；同样的颜色不是树、灰的、红叶的都不转。"""
    board, who, names, _fills, _lab_, eye = _scene()
    def hue(name, fill, shade):
        fills = ["#9ba2c1", fill, shade]
        out = _design(board, who, ["背景", name], fills, _photo(board, fills), eye)
        return float(_polar(out)[2][1]), float(_chroma(out)[1])
    assert 100.0 < hue("oak tree", "#716042", "#37371c")[0] < 150.0
    assert hue("chair", "#716042", "#37371c")[0] < 95.0
    assert hue("oak tree", "#c8641e", "#7a3a12")[0] < 80.0
    assert hue("oak tree", "#777674", "#3c3b3a")[1] < 0.05


def test_a_grey_wall_is_blue_grey_or_beige_never_pink():
    """照着灰墙偏的那点红去画，墙会成脏粉：偏暖的一律用米色，偏冷的用灰蓝。"""
    board, who, names, _fills, _lab_, eye = _scene()
    for wall, low, high in (("#b5aeae", 50.0, 110.0), ("#a9adb5", 160.0, 280.0)):
        fills = [wall, "#a02020", "#701616"]
        hue = float(_polar(_design(board, who, names, fills, _photo(board, fills), eye))[2][0])
        assert low < hue < high


def test_a_brick_wall_is_not_bleached():
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#7b6a62", "#3a1414", "#240c0c"]
    assert _light(_design(board, who, names, fills, _photo(board, fills), eye))[0] < _light(_lab(fills))[0] + 0.36


def test_a_grey_cat_on_a_pink_sofa_stays_grey_unless_the_photo_is_dark():
    """拍得够亮的照片里，画面最亮的东西是灰猫，也不提成白的；整张拍暗了的才跟着提亮。"""
    board, who, names, _fills, _lab_, eye = _scene()
    fills = ["#d6429a", "#a18f90", "#6c5f60"]
    seen = _photo(board, fills)
    dim = _light(_design(board, who, names, fills, seen, eye))[1]
    seen[:12, :12] = (0.98, 0.0, 0.0)  # 照片里有白的高光：不是拍暗了
    lit = _light(_design(board, who, names, fills, seen, eye))[1]
    assert lit < _light(_lab(fills))[1] + 0.2 and lit <= dim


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


def _people(fills, names, extra=None):
    """一张脸（可带五官）、旁边一块别的，后面是背景。返回 design 要的东西和各区域的新颜色。"""
    board = np.zeros((160, 160), np.int64)
    board[20:100, 30:90] = 1
    board[110:150, 30:90] = 2
    if extra is not None:
        board[40:46, 40:60] = 3
    eye = np.where(board > 0, 0.9, 0.05).astype(np.float32)
    return board, np.arange(len(fills)), names, fills, _photo(board, fills), eye


def test_grey_dark_skin_becomes_brown_and_lips_show():
    """冷光把深色皮肤照灰了：画成棕的，一样深；照片上看不出的嘴唇，画深一点、红一点。"""
    fills = ["#d78658", "#544d46", "#d78658", "#544d46"]
    after = _design(*_people(fills, ["布", "脸", "布", "脸-嘴唇"], 1))
    before = _lab(fills)
    assert abs(_light(after)[1] - _light(before)[1]) < 0.08 and _chroma(before)[1] < 0.02 and 0.04 < _chroma(after)[1] < 0.09
    assert 30.0 < _polar(after)[2][1] < 75.0
    assert _light(after)[3] < _light(after)[1] - 0.05 and _polar(after)[2][3] < _polar(after)[2][1] - 10.0


def test_skin_is_never_as_strong_as_paint():
    fills = ["#30506a", "#ba987e", "#ba987e"]
    after = _design(*_people(fills, ["背景", "person-脸", "limb"]))
    assert 0.06 < _chroma(after)[1] < 0.11 and np.allclose(after[1], after[2])


def test_face_and_hand_share_a_tone_unless_one_is_in_shadow():
    """脸和手差一点点，还是一个肤色，大的那块说了算；暗得多的胳膊才是影子。"""
    names = ["背景", "person-脸", "左手"]
    for face, hand in (("#d09b7c", "#e8b395"), ("#e8b395", "#d09b7c")):
        fills = ["#3cd9d6", face, hand]
        after = _design(*_people(fills, names))
        assert 0.06 < abs(_lab(fills)[2, 0] - _lab(fills)[1, 0]) < 0.13 and np.allclose(after[1], after[2])
    after = _design(*_people(["#3cd9d6", "#e8b395", "#b98a6c"], names))
    assert _light(after)[2] < _light(after)[1] - 0.05


def test_a_covered_face_filed_as_an_accessory_is_still_skin():
    """戴着墨镜的脸算成了配饰：颜色和手几乎一样，也按皮肤画，不提成橙的。"""
    fills = ["#3cd9d6", "#dfa884", "#e8b395"]
    after = _design(*_people(fills, ["背景", "baby-配饰", "baby-皮肤"]))
    assert _chroma(after)[1] < 0.11 and abs(_light(after)[1] - _light(after)[2]) < 0.1


def test_a_grey_ear_on_a_cat_is_not_skin():
    fills = ["#d85250", "#7b7470", "#8a8480"]
    after = _design(*_people(fills, ["背景", "ear", "cat"]))
    assert _chroma(after)[1] < 0.03
    assert not scheme._flesh(["ear", "cat"], np.array([0, 1]), fills[1:], _lab(fills[1:]), np.ones(2), np.zeros(2, bool), np.zeros(2, bool)).any()


def test_white_spectacles_do_not_turn_shoes_into_skin():
    """「脸」这样东西里占得最多的是白镜框：它不是皮肤，和它一样白的鞋更不是，还是白的。"""
    board = np.zeros((160, 160), np.int64)
    board[20:80, 30:90], board[30:55, 32:88], board[110:150, 30:90] = 1, 2, 3
    fills, who = ["#3cd9d6", "#e8b395", "#bfc5cc", "#bfc5cc"], np.array([0, 1, 1, 2])
    after = _design(board, who, ["背景", "脸", "shoe"], fills, _photo(board, fills), np.where(board > 0, 0.9, 0.05))
    assert _light(after)[3] > 0.88 and _chroma(after)[3] < 0.03 and _chroma(after)[1] > 0.06


def test_eyebrows_stay_darker_than_a_face_in_the_dark():
    """暗处的脸：整张图拉开明暗，眉毛要跟着脸，不能自己亮上去。眼白画成白的。"""
    board = np.zeros((160, 160), np.int64)
    board[20:140, 30:130], board[40:46, 40:60], board[60:72, 40:70] = 1, 2, 3
    fills = ["#05060a", "#5a3d2e", "#2a1a12", "#5c5650"]
    after = _design(board, np.arange(4), ["背景", "person-脸", "person-脸-眉毛", "person-脸-眼睛"], fills, _photo(board, fills), np.where(board > 0, 0.9, 0.05))
    assert _light(after)[2] < _light(after)[1] - 0.12 and _light(after)[3] > 0.9


def test_black_hair_stays_black_and_white_paper_stays_paper():
    board, who, names, _fills, _lab_, eye = _scene()
    hair = ["#a6d4da", "#080c06", "#0a100c"]
    after = _design(board, np.arange(3), ["背景", "头发", "外套"], hair, _photo(board, hair), eye)
    assert max(_chroma(after)[1:]) < 0.03 and max(_light(after)[1:]) < 0.32  # 头发上那点绿是环境光
    paper = ["#f8f1da", "#10308c", "#10308c"]
    after, before = _design(board, who, names, paper, _photo(board, paper), eye), _lab(paper)
    assert abs(_light(after)[0] - _light(before)[0]) < 0.06 and _chroma(after)[0] > 0.7 * _chroma(before)[0]


def test_brown_is_not_turned_into_orange():
    board, _who, _names, _fills, _lab_, eye = _scene()
    fills = ["#1f241e", "#714937", "#4a2f22"]
    after, before = _design(board, np.array([0, 1, 1]), ["背景", "柜子"], fills, _photo(board, fills), eye), _lab(fills)
    assert _chroma(after)[1] < 1.4 * _chroma(before)[1] + 0.03


def test_touching_things_keep_their_own_ink_but_strangers_share():
    lab, area = np.array([[0.60, 0.05, 0.05], [0.63, 0.06, 0.06], [0.61, 0.05, 0.06]]), np.array([50.0, 40.0, 10.0])
    free, none = np.zeros((3, 3), bool), np.zeros(3, bool)
    assert len(set(scheme._inks(lab, area, 23, none, free, none).tolist())) == 1
    split = free.copy()
    split[0, 1] = split[1, 0] = True  # 猫和地上的影子
    use = scheme._inks(lab, area, 23, none, split, none)
    assert use[0] != use[1]
    use = scheme._inks(lab, area, 23, np.array([False, True, False]), free, none)  # 脸和裙子
    assert use[0] == use[2] != use[1]
    assert len(set(scheme._inks(lab, area, 1, none, split, none).tolist())) == 1  # 墨实在太多才破例


def test_the_least_visible_pair_is_merged_first():
    """只多一种时，并掉的是最小、最像的那块，不是别的大块。"""
    lab = np.array([[0.3, 0.0, 0.0], [0.5, 0.1, 0.0], [0.9, 0.0, 0.0], [0.42, 0.1, 0.02]])
    use = scheme._inks(lab, np.array([50.0, 30.0, 19.0, 1.0]), 3, np.zeros(4, bool), np.zeros((4, 4), bool), np.zeros(4, bool))
    assert use.tolist() == [0, 1, 2, 1]


def test_a_window_joins_the_wall_around_it():
    board = np.zeros((60, 60), np.int64)
    board[20:40, 20:40], board[25:30, 25:35] = 1, 2
    inside = np.zeros(board.shape, bool)
    inside[20:40, 20:40] = True
    fills = ["#2e2e3b", "#656569", "#eef2fa"]
    assert scheme.joined(board, inside, [0, 0, 1], fills) == ["#2e2e3b", "#2e2e3b", "#eef2fa"]
    assert scheme.joined(board, inside, [0, 1, 2], fills) == fills  # 两样东西的不并
    assert scheme.joined(board, inside, [0, 0, 1], ["#2e2e3b", "#d02020", "#eef2fa"])[1] == "#d02020"  # 颜色差得多的也不并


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
