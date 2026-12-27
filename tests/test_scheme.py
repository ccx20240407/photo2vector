"""重新配色（S-18，stage3/scheme.py）：拉开明暗、定色系、背景让开、挑档位、收墨，换色和并块。"""

import numpy as np
import pytest

from stage3 import scheme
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
    return board, np.array([0, 1, 1]), fills, _photo(board, fills), eye


def _design(*given, most=23, amount=1.0, behind=None):
    return scheme.design(*given, most, amount, behind)


def _light(color):
    return np.asarray(color)[:, 0]


def _chroma(color):
    return np.hypot(np.asarray(color)[:, 1], np.asarray(color)[:, 2])


# ---------- 墨 ----------


def test_an_ink_is_strongest_at_its_own_light_and_turns_grey_at_both_ends():
    hue = np.array([27.0])
    middle, pale, deep = (float(_chroma(scheme._ink(light, hue, np.ones(1)))[0]) for light in (0.61, 0.95, 0.2))
    assert middle > 0.2 and pale < 0.05 and pale < deep < middle
    grey = scheme._ink(0.6, hue, np.zeros(1))
    assert _chroma(grey)[0] < 1e-6


def test_dark_inks_turn_cool_and_light_ones_warm():
    green = np.array([145.0])
    turn = lambda light: float(_polar(scheme._ink(light, green, np.ones(1)))[2][0])
    assert turn(0.25) > 145.0 + 3.0 and turn(0.9) < 145.0 - 3.0  # 深绿偏蓝，浅绿偏黄


def test_tone_opens_up_the_range_and_keeps_the_order():
    light, area = np.array([0.45, 0.52, 0.60, 0.70]), np.ones(4)
    out = scheme._tone(light, area)
    assert np.all(np.diff(out) > 0) and np.ptp(out) > 1.5 * np.ptp(light)
    flat = np.array([0.60, 0.61, 0.62])  # 一片雾：没有明暗可拉
    assert np.allclose(scheme._tone(flat, np.ones(3)), flat)


# ---------- 认料 ----------


def _stuffs(fills, area, own, meet=None, back=None):
    count = len(fills)
    return scheme._stuffs(_lab(fills), np.array(area, float), np.array(own), np.zeros(count, bool) if back is None else np.array(back),
                          np.zeros((count, count)) if meet is None else np.array(meet, float))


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


# ---------- 整张 ----------


def test_the_picture_gets_brighter_stronger_and_the_shadow_stays_darker():
    given = _scene()
    before, after = _lab(given[2]), _design(*given)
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
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#141c18", "#d9a06a", "#a86c3c"]
    after, before = _design(board, who, fills, _photo(board, fills), eye), _lab(fills)
    assert _light(after)[0] < _light(before)[0] + 0.1 and _light(after)[1] > _light(after)[0] + 0.35


def test_a_grey_wall_is_blue_grey_or_beige_never_pink():
    """照着灰墙偏的那点红去画，墙会成脏粉：偏暖的一律用米色，偏冷的用灰蓝。"""
    board, who, _fills, _lab_, eye = _scene()
    for wall, low, high in (("#b5aeae", 50.0, 110.0), ("#a9adb5", 160.0, 280.0)):
        fills = [wall, "#a02020", "#701616"]
        hue = float(_polar(_design(board, who, fills, _photo(board, fills), eye))[2][0])
        assert low < hue < high


def test_a_brick_wall_is_not_bleached():
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#7b6a62", "#3a1414", "#240c0c"]
    assert _light(_design(board, who, fills, _photo(board, fills), eye))[0] < _light(_lab(fills))[0] + 0.36


def test_a_grey_cat_on_a_pink_sofa_stays_grey_unless_the_photo_is_dark():
    """拍得够亮的照片里，画面最亮的东西是灰猫，也不提成白的；整张拍暗了的才跟着提亮。"""
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#d6429a", "#a18f90", "#6c5f60"]
    seen = _photo(board, fills)
    dim = _light(_design(board, who, fills, seen, eye))[1]
    seen[:12, :12] = (0.98, 0.0, 0.0)  # 照片里有白的高光：不是拍暗了
    lit = _light(_design(board, who, fills, seen, eye))[1]
    assert lit < _light(_lab(fills))[1] + 0.2 and lit <= dim


def test_a_brown_subject_on_a_brown_ground_gets_a_light_ground():
    """猫和水泥地差不多深：背景往亮处让，不闷成一团黑。照片里背景明明深得多的，才照旧留着深。"""
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#6e5a40", "#8a6a44", "#4a3420"]
    after = _design(board, who, fills, _photo(board, fills), eye)
    assert _light(after)[0] > _light(after)[1] + 0.1
    fills = ["#2b2118", "#a07c50", "#7a5a38"]
    after = _design(board, who, fills, _photo(board, fills), eye)
    assert _light(after)[0] < _light(after)[1] - 0.2


def test_what_is_behind_is_taken_from_the_silhouette():
    """有剪影就听剪影的：显眼的墙也是背景，不显眼的主角也是主角。"""
    board, who, _fills, _lab_, eye = _scene(back="#6a6a6a", thing="#4a3a34", shade="#3a2d28")
    fills, look = _fills, _lab_
    told = _design(board, who, fills, look, eye, behind=np.array([True, False]))
    assert np.allclose(told, _design(board, who, fills, look, eye))  # 猜得对的时候，说不说都一样
    dull = _design(board, who, fills, look, np.full(board.shape, 0.9), behind=np.array([True, False]))  # 处处都显眼：猜不出来
    assert np.allclose(dull, told) and not np.allclose(_design(board, who, fills, look, np.full(board.shape, 0.9)), told)


@pytest.mark.parametrize("face, shade", [("#6b4632", "#4a2f22"), ("#8d5a3c", "#5c3826"), ("#c68e6d", "#94603f"), ("#e8b999", "#c08d6c")])
def test_skin_keeps_the_depth_it_has_in_the_photo(face, shade):
    """各种深浅的肤色都跟着照片：暗处拍的深色皮肤不许跟着整张图提亮。这里认不出是不是皮肤，只看颜色。"""
    board, who, _fills, _lab_, eye = _scene()
    for ground in ("#101634", "#3cd9d6", "#8a8d8c"):
        fills = [ground, face, shade]
        after = _design(board, who, fills, _photo(board, fills), eye, behind=np.array([True, False]))
        before = _lab(fills)
        assert abs(_light(after)[1] - _light(before)[1]) < 0.13, ground
        assert _light(after)[2] < _light(after)[1]
        dense = (_chroma(before) / _light(before))[1:].max() * _light(before)[1]  # 底色和影子里浓的那块有多浓
        assert np.all(_chroma(after)[1:] < 1.45 * dense + 0.02), ground  # 也不许提成橙色
    assert np.all(scheme._tan(_lab([face, shade])) == 1.0)
    assert np.all(scheme._tan(_lab(["#1f4fd0", "#20a050", "#909090", "#d01818", "#f5c400"])) == 0.0)


def test_a_vivid_backdrop_is_left_alone():
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#2fd3c8", "#8a8a20", "#5c5c14"]
    after, before = _design(board, who, fills, _photo(board, fills), eye), _lab(fills)
    assert abs(_light(after)[0] - _light(before)[0]) < 0.08 and _chroma(after)[0] > 0.9 * _chroma(before)[0]


def test_black_hair_stays_black_and_white_paper_stays_paper():
    board, who, _fills, _lab_, eye = _scene()
    hair = ["#a6d4da", "#080c06", "#0a100c"]
    after = _design(board, np.arange(3), hair, _photo(board, hair), eye)
    assert max(_chroma(after)[1:]) < 0.03 and max(_light(after)[1:]) < 0.32  # 头发上那点绿是环境光
    paper = ["#f8f1da", "#10308c", "#10308c"]
    after, before = _design(board, who, paper, _photo(board, paper), eye), _lab(paper)
    assert abs(_light(after)[0] - _light(before)[0]) < 0.06 and _chroma(after)[0] > 0.7 * _chroma(before)[0]


def test_brown_is_not_turned_into_orange():
    board, _who, _fills, _lab_, eye = _scene()
    fills = ["#1f241e", "#714937", "#4a2f22"]
    after, before = _design(board, np.array([0, 1, 1]), fills, _photo(board, fills), eye), _lab(fills)
    assert _chroma(after)[1] < 1.4 * _chroma(before)[1] + 0.03


def test_touching_things_keep_their_own_ink_but_strangers_share():
    lab, area = np.array([[0.60, 0.05, 0.05], [0.63, 0.06, 0.06], [0.61, 0.05, 0.06]]), np.array([50.0, 40.0, 10.0])
    free = np.zeros((3, 3), bool)
    assert len(set(scheme._inks(lab, area, 23, free).tolist())) == 1
    split = free.copy()
    split[0, 1] = split[1, 0] = True  # 猫和地上的影子
    use = scheme._inks(lab, area, 23, split)
    assert use[0] != use[1]
    assert len(set(scheme._inks(lab, area, 1, split).tolist())) == 1  # 墨实在太多才破例


def test_the_least_visible_pair_is_merged_first():
    """只多一种时，并掉的是最小、最像的那块，不是别的大块。"""
    lab = np.array([[0.3, 0.0, 0.0], [0.5, 0.1, 0.0], [0.9, 0.0, 0.0], [0.42, 0.1, 0.02]])
    use = scheme._inks(lab, np.array([50.0, 30.0, 19.0, 1.0]), 3, np.zeros((4, 4), bool))
    assert use.tolist() == [0, 1, 2, 1]


def test_grey_photographs_stay_grey():
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#909090", "#404040", "#202020"]
    assert np.all(_chroma(_design(board, who, fills, _photo(board, fills), eye)) < 0.03)


def test_grey_fur_is_not_turned_orange():
    board, who, _fills, _lab_, eye = _scene()
    fills = ["#d8504e", "#8a7a70", "#6a5c54"]
    after, before = _design(board, who, fills, _photo(board, fills), eye), _lab(fills)
    assert _chroma(after)[1] < 1.9 * _chroma(before)[1] + 0.03


def test_the_number_of_colours_is_kept_under_the_limit():
    dice = np.random.default_rng(3)
    board = np.repeat(np.repeat(np.arange(64).reshape(8, 8), 16, axis=0), 16, axis=1)
    fills = ["#%02x%02x%02x" % tuple(int(v) for v in row) for row in dice.integers(20, 240, (64, 3))]
    eye = np.full(board.shape, 0.5)
    for most in (5, 12, 23):
        after = _design(board, np.arange(64), fills, _photo(board, fills), eye, most=most)
        assert len(set(_hex(_shown(after)))) <= most


def test_amount_mixes_and_the_result_is_repeatable():
    given = _scene()
    before, half, full = _lab(given[2]), _design(*given, amount=0.5), _design(*given)
    assert np.allclose(half, 0.5 * (before + full), atol=1e-6)
    assert np.array_equal(full, _design(*given))


def test_one_flat_colour_and_unseen_regions_do_not_break_it():
    board = np.zeros((40, 40), np.int64)
    alone = _design(board, np.array([0]), ["#7f8f9f"], _photo(board, ["#7f8f9f"]), np.full(board.shape, 0.1))
    assert alone.shape == (1, 3) and np.all(np.isfinite(alone)) and _light(alone)[0] > 0.3
    big = np.zeros((1300, 1300), np.int64)
    big[7, 7] = 1  # 缩小之后一个像素都不剩
    fills = ["#7f8f9f", "#7f8f90"]
    out = _design(big, np.array([0, 0]), fills, _photo(big, fills), np.full(big.shape, 0.1))
    assert np.allclose(out[0], out[1])


# ---------- 换色、并块 ----------


def _partition():
    labels = np.zeros((12, 12), np.int32)
    labels[:, 4:8], labels[:, 8:] = 1, 2
    fills = ["#ff0000", "#00ff00", "#0000ff"]
    lab = _lab(fills).astype(np.float32)
    area = np.bincount(labels.ravel()).astype(np.float64)
    return {"labels": labels, "hex": fills, "fill": lab, "mean": lab, "area": area, "saliency": np.array([0.1, 0.2, 0.6], np.float32), "chroma": _chroma(lab).astype(np.float32),
            "palette": [], "region_count": 3, "thing": np.array([0, 0, 1]), "behind": np.array([True, True, False]),
            "extraction": {"regions": [{"id": k, "kind": "material", "material": k, "layer": "base", "parent": -1, "hex": fills[k]} for k in range(3)],
                           "boundaries": [{"a": 0, "b": 1, "type": "shadow", "length": 12.0, "apart": 0.05, "support": 1.0}, {"a": 1, "b": 2, "type": "material", "length": 12.0, "apart": 0.95, "support": 1.0}]}}


def test_same_coloured_neighbours_of_one_thing_become_one_piece():
    before = _partition()
    held = before["labels"].copy()
    one = _lab(["#8899aa", "#8899aa", "#8899aa"])
    after = scheme.repaint(before, one)
    assert after["region_count"] == 2 and after["hex"] == ["#8899aa"] * 2 and after["area"].tolist() == [96.0, 48.0]
    assert after["thing"].tolist() == [0, 1]  # 两样东西同色也还是两块
    assert after["behind"].tolist() == [True, False]
    assert [round(item["length"]) for item in after["extraction"]["boundaries"]] == [12] and after["extraction"]["boundaries"][0]["apart"] == pytest.approx(0.95)
    assert after["saliency"][0] == pytest.approx(0.15) and after["palette"] == [{"hex": "#8899aa", "ratio": 1.0}]
    assert np.array_equal(before["labels"], held) and before["hex"][0] == "#ff0000"  # 传进来的不改


# ---------- 接进绘制层 ----------


