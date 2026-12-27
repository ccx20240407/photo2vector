"""颜色收拢（S-12，stage3/swatches.py）：怎么认料、怎么分档、色样怎么并，放大的窗口怎么用全图的颜色，接进照草稿画；
扁平（S-13）：柔光怎么抹平。小合成图，不碰模型。"""

import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import parse_params
from stage3 import sketch as K
from stage3 import swatches as W


def _lab(*colors):
    return srgb_to_oklab(np.array([[[int(c[i : i + 2], 16) / 255.0 for i in (1, 3, 5)] for c in colors]], np.float32))[0].astype(np.float64)


def _sides(*pairs):
    return [{"a": a, "b": b, "length": float(n), "apart": 0.95} for a, b, n in pairs]


def _source(colors, area, thing, sides, swatch=None, saliency=0.5):
    """色样那几步要的分区，只有账，没有图。"""
    lab, area = _lab(*colors), np.asarray(area, float)
    count = len(area)
    labels = np.repeat(np.arange(count), 4).reshape(count, 4)
    return {"fill": lab.astype(np.float32), "area": area, "thing": np.asarray(thing), "labels": labels, "saliency": np.full(count, saliency, np.float32),
            "hex": list(colors), "swatch": np.arange(count) if swatch is None else np.asarray(swatch), "extraction": {"boundaries": sides, "regions": []}}


# ---------- 认料 ----------


def test_light_and_shade_are_one_material_but_other_colors_are_not():
    lit, shade, red, cream = _lab("#6299cb", "#3a70b5", "#99201c", "#cbb39c")
    assert W.alike(lit, shade) and not W.alike(red, cream)
    # 强光下的皮肤发白、暗处发橙：知道整样东西是皮肤才算一种
    bright, dark = _lab("#ebcfc1", "#bd886b")
    assert W.alike(bright, dark, pure=True) and not W.alike(bright, dark)


def test_equally_bright_pieces_must_share_their_tint():
    """泳池里：脸和湿胳膊一样亮、色味不同，是两种料，取平均脸就灰了；毛毡、猫毛那点差别还是一种。"""
    face, wet, felt, fur = _lab("#b4957d", "#9b988c", "#342f29", "#483930")
    assert not W.alike(face, wet) and W.alike(felt, fur)


@pytest.mark.parametrize("name, skin, hair", [
    ("person-皮肤", True, False), ("左手", True, False), ("face", True, False), ("person-头发", False, True), ("脸-眉毛", False, True),
    ("armor", False, False), ("armchair", False, False), ("扶手", False, False), ("桌腿", False, False), ("surface", False, False), ("脸-嘴唇", False, False)])
def test_names_are_matched_as_whole_words(name, skin, hair):
    assert (W.skinny(name), W.hairy(name)) == (skin, hair)


def test_skin_is_one_material_over_the_whole_picture():
    """手、腿、脸是一套；肤色明显不同的另一个人自己一套；衣服不算；脸上占得最多的墨镜不是肤色；嘴唇、嘴里、牙各是各的。"""
    names = ["左手", "腿", "person-脸", "person-皮肤", "衣服"]
    colors = ["#ebcfc1", "#d3a288", "#daad96", "#1b1b1d", "#5a3a2a", "#4a6ea0", "#c8604f", "#4a2018", "#f6f3f1"]
    thing = np.array([0, 1, 2, 2, 3, 4, 2, 2, 2])
    area = np.array([900.0, 1200, 500, 800, 1000, 3000, 40, 30, 20])
    stuff, skins = W.stuffs(_lab(*colors), area, thing, names)
    assert stuff[0] == stuff[1] == stuff[2] and stuff[2] in skins
    assert stuff[4] != stuff[0] and stuff[4] in skins and stuff[5] not in skins and stuff[3] not in skins
    assert len({stuff[2], stuff[6], stuff[7], stuff[8]}) == 4


def test_white_glasses_are_not_skin_unless_the_photo_is_grey():
    """「脸」那一层里全是白眼镜和黑头发：画面里别处有暖色的皮肤，它就不算；黑白照片里灰的也算。"""
    names, area = ["脸", "person-脸"], np.array([480.0, 400, 110])
    stuff, skins = W.stuffs(_lab("#d1d1d1", "#292524", "#d9b49b"), area, np.array([0, 0, 1]), names)
    assert skins == {int(stuff[2])} and stuff[0] != stuff[2]
    stuff, skins = W.stuffs(_lab("#b8b8b8", "#202020", "#a6a6a6"), area, np.array([0, 0, 1]), names)
    assert len(skins) == 1 and stuff[2] in skins


def test_the_shadow_under_the_chin_stays_skin_not_lips():
    """嘴唇和下巴的影子颜色很近：影子先归皮肤，嘴唇自己一块。"""
    stuff, _skins = W.stuffs(_lab("#cb9c81", "#8d4b3e", "#96604e"), np.array([900.0, 80, 60]), np.zeros(3, np.int64), ["脸"])
    assert stuff[0] == stuff[2] != stuff[1]


def test_hair_is_shared_like_skin():
    """马尾和垂在手边的那一缕是一套；黑头发的另一个人自己一套；头发不算皮肤。"""
    stuff, skins = W.stuffs(_lab("#cd9158", "#dcad83", "#2a211c"), np.array([700.0, 300, 500]), np.arange(3), ["person-头发", "hair", "头发"])
    assert stuff[0] == stuff[1] != stuff[2] and not skins


def test_deep_skin_shade_is_not_taken_for_lips():
    """皮肤越暗越红：深一档的影子还是皮肤，同样明暗、红得多的才是嘴唇。"""
    lit, shade, lips = _lab("#ebcfc1", "#98684b", "#c77656")
    assert not W._other(lit, shade, 0.3) and W._other(lit, lips, 0.3)
    assert not W._other(shade, lit, 0.3)  # 反过来，影子占得多时亮面也还是皮肤


def test_an_unnamed_neck_joins_the_skin_but_a_sweater_does_not():
    """没认出来的脖子挨着脸、颜色一样，算皮肤；一样颜色的毛衣不算，不管它写没写是衣服（比脸大得多的不算）。"""
    names = ["脸", "emotion", "衣服", "背景", "pillow"]
    colors, area = ["#c5aa95", "#c0a68f", "#c4a890", "#404040", "#c3a88f"], np.array([2000.0, 260, 300, 9000, 1200])
    sides = _sides((0, 1, 60), (1, 2, 20), (0, 2, 60), (0, 3, 100), (2, 3, 60), (0, 4, 90), (4, 3, 60))
    swatch, notes = W.gather(_lab(*colors), area, np.arange(5), sides, names, 2)
    kinds = notes["stuffs"][swatch]
    assert kinds[0] == kinds[1] and kinds[0] not in (kinds[2], kinds[4])


# ---------- 分档 ----------


def test_even_material_gets_one_tone_and_shaded_material_two():
    area = np.array([10.0, 8, 5])
    assert set(W.tones(np.array([0.70, 0.71, 0.69]), area, [], 2)) == {0}
    level = W.tones(np.array([0.80, 0.78, 0.60]), area, [], 2)
    assert level[0] == level[1] > level[2]


def test_touching_pieces_that_look_apart_stay_apart():
    """中间明度的一条腿：不挨着时归离它近的亮面；挨着亮的那条腿、照片上又分得清，就归暗面，两条腿不并成一块。"""
    light, area = np.array([0.87, 0.80, 0.70]), np.array([40.0, 14.0, 30.0])
    assert W.tones(light, area, [], 2).tolist() == [1, 1, 0]
    assert W.tones(light, area, [(0, 1, 1.0, False)], 2).tolist() == [1, 0, 0]


def test_order_of_light_is_never_reversed_between_neighbors():
    """三片一片比一片暗，亮的那片最小：为了和中间那片分开，把它归进暗面最省，可是明暗就颠倒了。"""
    pairs = [(0, 1, 1.0, False), (1, 2, 1.0, False)]
    assert W.tones(np.array([0.87, 0.84, 0.80]), np.array([6.0, 51.0, 22.0]), pairs, 2).tolist() == [1, 1, 0]


def test_a_small_cast_shadow_keeps_its_own_tone():
    """车底、脚下的影子只有一点点大，却比两档都黑得多：多给一档。"""
    level = W.tones(np.array([0.45, 0.33, 0.12]), np.array([50.0, 45.0, 1.0]), [], 2)
    assert len(set(level.tolist())) == 3 and level[2] == 0
    assert len(set(W.tones(np.array([0.82, 0.58]), np.array([50.0, 0.4]), [], 2).tolist())) == 2
    assert set(W.tones(np.array([0.45, 0.33, 0.12]), np.array([50.0, 45.0, 1.0]), [], 2, extra=0)) == {0, 1}  # 皮肤不多给


def test_one_tone_still_keeps_black_and_white_apart():
    shoe = np.array([0.93, 0.18, 0.91])
    assert W.tones(shoe, np.array([5.0, 5.0, 4.0]), [], 1).tolist() == [1, 0, 1]
    assert set(W.tones(np.array([0.80, 0.63]), np.array([5.0, 5.0]), [], 1)) == {0}
    assert set(W.tones(np.array([0.80, 0.63, 0.45]), np.array([40.0, 60.0, 3.0]), [], 1)) == {0}  # 外套上的亮面、暗面、一道深褶：一档就是一档


# ---------- 并块 ----------


def test_only_touching_pieces_of_one_thing_and_one_swatch_are_joined():
    swatch, thing = np.array([0, 0, 0, 1, 0]), np.array([0, 0, 0, 0, 1])
    into = W.joined(swatch, thing, _sides((0, 1, 9), (1, 3, 9), (3, 2, 9), (2, 4, 9)))
    assert into[0] == into[1] and len(set(into.tolist())) == 4 and set(into.tolist()) == set(range(4))


def test_leftover_fragments_follow_what_surrounds_them():
    """草稿认错的一片天空只剩两个零碎，一个在灰墙上、一个在米色墙上：各跟着自己那面墙，不许取平均冒出两个斑。"""
    names = ["背景", "summer evening"]
    colors = ["#9f9c9d", "#d6bfa5", "#a4a09f", "#cfb79c"]
    area, thing = np.array([5000.0, 4000, 12, 14]), np.array([0, 0, 1, 1])
    swatch, _notes = W.gather(_lab(*colors), area, thing, _sides((0, 1, 200), (0, 2, 30), (1, 3, 30)), names, 2)
    assert swatch[2] == swatch[0] != swatch[1] == swatch[3]


# ---------- 并色 ----------


def test_settling_merges_the_least_visible_and_never_the_fixed():
    colors = ["#d4c8b8", "#d2c6b9", "#8ec8be", "#97c2b7", "#e9b9a0", "#202226"]
    source = _source(colors, [900, 700, 60, 50, 80, 400], [0, 1, 2, 3, 4, 5], _sides((2, 3, 40), (0, 4, 30), (1, 2, 30)))
    board = W.board(source)
    out = W.settle(board, 4, fixed=[4])
    assert len(set(out["hex"])) == 4 and out["hex"][4] == board["hex"][4]
    assert out["hex"][0] == out["hex"][1]
    assert out["hex"][2] == out["hex"][3] != out["hex"][0]  # 两件薄荷绿挨着也并在一起，不会各自并成米白


def test_touching_things_with_different_colors_do_not_become_one():
    """帽子和背景都是绿松石色，两种绿差得更远：不挨着时先并帽子；挨着的，一并帽子就没了，宁可并两种绿。"""
    colors = ["#3cd7d5", "#32b2b3", "#6d9a3d", "#a9c552", "#bc7d49"]
    touching, away = (W.settle(W.board(_source(colors, [5000, 100, 700, 500, 500], range(5), sides)), 4)["hex"]
                      for sides in (_sides((0, 1, 80), (2, 4, 10)), _sides((2, 4, 10))))
    assert touching[0] != touching[1] and touching[2] == touching[3]
    assert away[0] == away[1] and away[2] != away[3]


def test_warm_and_cool_whites_are_not_mixed():
    """奶油的暖白和镜框的冷白，数值上比两种木头色还近，并了却看着换了颜色：宁可并两种木头色。"""
    out = W.settle(W.board(_source(["#dfceca", "#bdd5e3", "#c8a888", "#a07850"], [160, 140, 300, 280], range(4), [])), 3)["hex"]
    assert out[0] != out[1] and out[2] == out[3]


FACE = ["#e9b9a0", "#b5705f", "#3b2a22", "#6b4a3a", "#c0a090"], [900, 4, 200, 150, 300]  # 脸、小小的嘴唇、两种深棕、墙


def test_features_outweigh_their_size():
    board = W.board(_source(*FACE, range(5), _sides((0, 1, 9))))
    lips = [W.settle(board, 4, loud=loud)["hex"] for loud in ([1], [])]
    assert lips[0].count(lips[0][1]) == 1 and lips[1].count(lips[1][1]) == 2


def test_a_contact_is_not_diluted_by_the_rest_of_the_swatch():
    """皮肤用在好几处：手和墙挨着的那一段照旧算数。"""
    sides = _sides((0, 1, 100), (0, 2, 5), (3, 2, 5))
    source = _source(["#e9c8b5", "#dfd2ca", "#e9c8b5", "#404040"], [200, 5000, 4000, 900], [0, 1, 2, 3], sides, swatch=[0, 1, 0, 2])
    edge = next(item for item in W.board(source)["extraction"]["boundaries"] if {item["a"], item["b"]} == {0, 1})
    assert edge["meet"] > 0.9


def test_telling_apart_moves_the_small_and_leaves_skin_alone():
    """皮肤定死不动，也不外借；大面的墙几乎不动：挨着的沙子自己让开。"""
    colors = ["#ebcfc1", "#e9cfc2", "#dfd2ca"]
    source = _source(colors, [600, 500, 6000], [0, 1, 2], _sides((0, 1, 90), (0, 2, 60), (1, 2, 40)))
    board = W.board(source)
    out = K.set_apart(board, board, 23, K.HEAVY, fixed=[0], dear=[0])
    assert out["hex"][0] == board["hex"][0] and out["hex"][1] != out["hex"][0]
    assert abs(float(out["fill"][2][0] - board["fill"][2][0])) <= K._FAR * K._FIRM + 1e-6
    assert np.linalg.norm(out["fill"][0] - out["fill"][1]) > np.linalg.norm(board["fill"][0] - board["fill"][1])


def test_skin_color_is_never_lent():
    """沙子和墙一样的颜色，要分开；画面里离得最近的现成颜色是肤色，不许借。"""
    source = _source(["#ebcfc1", "#d9c1b5", "#d9c1b5", "#404040"], [600, 300, 320, 20000], [0, 1, 2, 3], _sides((1, 2, 90)))
    board = W.board(source)
    lent, kept = (K.set_apart(board, board, 3, K.HEAVY, fixed=[0], dear=dear)["hex"] for dear in ([], [0]))
    assert lent.count(lent[0]) == 2 and kept.count(kept[0]) == 1


def test_a_big_wall_moves_a_little_at_most():
    """六样定死的东西都和墙一个颜色：墙让一点，不许整面变暗。"""
    wall = "#dfd2ca"
    source = _source([wall] * 7, [9000] + [500] * 6, range(7), _sides(*((0, k, 90) for k in range(1, 7))))
    board = W.board(source)
    out = K.set_apart(board, board, 23, K.HEAVY, fixed=range(1, 7))
    moved = abs(float(out["fill"][0][0] - board["fill"][0][0]))
    assert 0.02 < moved <= K._FAR * K._FIRM + 1e-6


# ---------- 抹平柔光 ----------


def _greys(*light):
    return np.array([(value, 0.0, 0.0) for value in light])


def _jumps(*pairs):
    return [{"a": a, "b": b, "length": float(n), "jump": jump} for a, b, n, jump in pairs]


def _calm(light, sides, area=None, thing=None, amount=1.0, exact=(False, False)):
    area = np.ones(len(light)) if area is None else np.asarray(area, float)
    into, color, lead = W.calmed(_greys(*light), area, np.zeros(len(light), int) if thing is None else np.asarray(thing), sides, amount, list(exact))
    assert len(color) == len(lead) == into.max() + 1
    return into.tolist(), color[:, 0].round(3).tolist(), lead


def test_soft_light_is_ironed_out_and_real_edges_stay():
    """天空一头亮一头暗，中间没有边：一整块，用亮面的颜色；下面影子的边是真的：留着。力度 0.3 时，稍微有点边的也留着。"""
    into, light, lead = _calm([0.80, 0.68, 0.45], _jumps((0, 1, 90, 0.004), (1, 2, 90, 0.12)), [50, 30, 40])
    assert into == [0, 0, 1] and light == [0.80, 0.45] and lead == [0, 2]
    assert _calm([0.80, 0.68], _jumps((0, 1, 90, 0.004)), exact=(True,))[0] == [0, 1]  # 量准的五官不动
    faint = _jumps((0, 1, 90, 0.026))
    assert _calm([0.80, 0.68], faint)[0] == [0, 0] and _calm([0.80, 0.68], faint, amount=0.3)[0] == [0, 1]


def test_a_real_edge_is_not_crossed_by_a_detour():
    """两条腿都和胳膊是软的，腿和腿之间有清楚的边：不能借胳膊连成一块。"""
    sides = _jumps((0, 1, 20, 0.004), (1, 2, 20, 0.006), (0, 2, 120, 0.15))
    assert _calm([0.80, 0.72, 0.60], sides)[0] == [0, 0, 1]
    assert _calm([0.80, 0.72, 0.60], sides[:2])[0] == [0, 0, 0]


def test_a_step_seen_at_a_glance_is_an_edge_however_different_the_sides():
    """毛茸茸的狼，眼白和深色的毛：紧挨着只跳了整体差的两成，可是那一跳本身就很显眼。"""
    assert W.real({"a": 0, "b": 1, "jump": 0.071}, _greys(0.36, 0.69), 1.0) >= 1.0 > W.real({"a": 0, "b": 1, "jump": 0.035}, _greys(0.36, 0.69), 1.0)
    assert W.real({"a": 0, "b": 1, "jump": 0.035}, _greys(0.60, 0.63), 1.0) < 1.0  # 差得少，占得再多也得跳够
    assert W.real({"a": 0, "b": 1, "jump": 0.045}, _greys(0.36, 0.76), 1.0) < 1.0 < W.real({"a": 0, "b": 1, "jump": 0.045}, _greys(0.60, 0.72), 1.0)  # 不显眼的，还要看占整体差的多少


def test_a_wall_cut_in_two_by_a_chair_is_one_wall():
    """椅背和椅座之间露出来的墙，和外面的墙隔断了，没有分界可量：差得不多就是一片。差得多的、量准的五官、别的东西不算；
    没隔断的（猫的眼圈和身子，中间还是猫）也不算。"""
    sides = _jumps((0, 1, 50, 0.2), (1, 2, 50, 0.2))
    assert _calm([0.60, 0.20, 0.52], sides, [90, 40, 9], [0, 1, 0])[0] == [0, 1, 0]
    assert _calm([0.60, 0.20, 0.40], sides, [90, 40, 9], [0, 1, 0])[0] == [0, 1, 2]
    assert _calm([0.60, 0.20, 0.52], sides, [90, 40, 9], [0, 1, 0], exact=(True, False))[0] == [0, 1, 2]
    assert _calm([0.60, 0.20, 0.52], sides, [90, 40, 9], [0, 1, 1])[0] == [0, 1, 2]
    assert _calm([0.30, 0.60, 0.25], sides, [90, 40, 9], [0, 0, 0])[0] == [0, 1, 2]
    grey, peach = _greys(0.62), np.array([[0.70, 0.02, 0.05]])
    assert W.calmed(np.concatenate([grey, _greys(0.2), peach]), np.array([90.0, 40, 30]), np.array([0, 1, 0]), sides, 1.0, [False, False])[0].tolist() == [0, 1, 2]


def test_a_piece_beyond_the_chair_does_not_bring_its_shadow_along():
    """椅子那头的墙并过来了，那头墙上的影子和它有清楚的边：影子和这头的墙差得再少，也不许跟着并。"""
    sides = _jumps((0, 1, 50, 0.2), (1, 2, 50, 0.2), (1, 3, 20, 0.2), (2, 3, 40, 0.09))
    assert _calm([0.60, 0.20, 0.66, 0.55], sides, [90, 40, 20, 9], [0, 1, 0, 0])[0] == [0, 1, 0, 2]


def test_edges_are_measured_where_the_two_sides_meet():
    """渐变切成两片，紧挨着几乎不跳；硬边跳得足；一条分界半段软半段硬，也看得出来。毛茸茸的料自己就有起伏，要扣掉。"""
    rng = np.random.default_rng(1)
    lab = np.zeros((120, 400, 3), np.float32)
    lab[:, :200, 0] = np.linspace(0.45, 0.80, 200)
    lab[:, 200:, 0] = 0.60
    lab[:, 300:, 0] = 0.80
    lab[60:, 300:, 0] = 0.60 + 0.20 * np.clip((np.arange(100) - 0) / 90.0, 0, 1)
    labels = np.repeat(np.arange(4), 100)[None].repeat(120, 0).astype(np.int32)
    sides = [{"a": 0, "b": 1, "length": 120.0}, {"a": 2, "b": 3, "length": 120.0}]
    soft, half = K._pried(labels, [dict(item) for item in sides], lab)
    color = np.stack([lab[labels == k].mean(axis=0) for k in range(4)])
    assert soft["jump"] < 0.01 and W.real(soft, color, 1.0) < 0.2 and W.loose(soft, color, 1.0) == 1.0
    assert 0.3 < W.loose(half, color, 1.0) < 0.7
    fur = lab.copy()
    fur[..., 0] += rng.normal(0, 0.03, fur.shape[:2]).astype(np.float32)
    assert K._pried(labels, [dict(sides[0])], fur)[0]["jump"] < 0.03
    assert K._pried(np.zeros((30, 40), np.int32), [], lab[:30, :40]) == []


def test_soft_neighbours_prefer_one_tone():
    """脸的两半差得够分两档，可是中间没有边：归进同一档，不然凭空多一条边。"""
    light, area = np.array([0.80, 0.66]), np.array([10.0, 4.0])
    assert len(set(W.tones(light, area, [(0, 1, 1.0, False)], 2).tolist())) == 2
    assert len(set(W.tones(light, area, [(0, 1, 1.0, False, 1.0)], 2).tolist())) == 1


def test_a_half_soft_border_counts_only_between_two_things():
    """一样东西里面，半软的边前面已经整条判过了；两样东西（被拆开的脸）才看有多长一段是软的。"""
    sides = [{**item, "real": 1.5, "loose": 0.6} for item in _sides((0, 1, 50), (1, 2, 50))]
    pairs = W._pairs(np.arange(3), sides, np.array([80.0, 120, 80]), np.array([0, 0, 1]))
    assert [pair[4] for pair in pairs] == [0.0, 0.6]
    assert W._pairs(np.arange(3), [{**sides[0], "real": 0.25}], np.array([80.0, 120, 80]), np.array([0, 0, 1]))[0][4] == 0.75


def _skins(names, colors, area, sides):
    swatch, notes = W.gather(_lab(*colors), np.array(area, float), np.arange(len(names)), sides, names, 2)
    return [int(notes["stuffs"][k]) in notes["skins"] for k in swatch]


def test_a_face_split_over_two_things_is_still_one_skin():
    """草稿把一张脸拆给了「脸」和「socialite」：额头那段没有边，下巴那段有。量过分界的，有一段是软的就是同一张脸；没量过的照旧。"""
    names, colors, area = ["脸", "socialite", "外套"], ["#d1a48a", "#bc886c", "#9fb3c9"], [2000, 1100, 5000]
    plain = _sides((0, 1, 100), (0, 2, 60), (1, 2, 200))
    assert _skins(names, colors, area, plain) == [True, False, False]
    for part, joined in ((0.5, True), (0.1, False)):
        assert _skins(names, colors, area, [{**item, "real": 1.5, "loose": part if item["b"] == 1 else 0.0} for item in plain]) == [True, joined, False]
    # 「socialite」还带着脖子上的一大片影子：看亮的那片像不像皮肤，不看平均
    sides = [{**item, "real": 1.5, "loose": 0.5} for item in _sides((0, 1, 100), (0, 2, 60), (1, 2, 200), (1, 3, 40))]
    shaded = np.array([(0.71, 0.05, 0.05), (0.63, 0.05, 0.05), (0.76, -0.02, -0.05), (0.52, 0.042, 0.042)])
    swatch, notes = W.gather(shaded, np.array([2000.0, 1100, 5000, 900]), np.array([0, 1, 2, 1]), sides, names, 2)
    assert (1100 * 0.63 + 900 * 0.52) / 2000 < 0.71 - W._SURE  # 平均下来已经太暗，不然这一条没有意义
    assert [int(notes["stuffs"][k]) in notes["skins"] for k in swatch] == [True, True, False, True]


def test_body_parts_are_skin_only_when_they_look_like_it():
    names, area = ["脸", "neckline", "外套"], [2000, 1900, 5000]
    measured = [{**item, "real": 3.0, "loose": 0.0} for item in _sides((0, 2, 60), (1, 2, 200))]
    assert _skins(names, ["#c99780", "#c89e85", "#9fb3c9"], area, measured) == [True, True, False]
    assert _skins(names, ["#c99780", "#e8e4e0", "#9fb3c9"], area, measured) == [True, False, False]  # 白衣服的领口
    assert _skins(names, ["#c99780", "#c89e85", "#9fb3c9"], area, _sides((0, 2, 60), (1, 2, 200))) == [True, False, False]  # 扁平关着：照旧


# ---------- 接进照草稿画 ----------

WIDE, HIGH = 480, 360


def _ring(cx, cy, rx, ry, n=16):
    return [[cx + rx * np.cos(t), cy + ry * np.sin(t)] for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]


@pytest.fixture(scope="module")
def photo():
    """灰墙前面一只手、一张脸，各有两三种深浅的肤色；蓝衣服上有一道暗褶。"""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    image = np.full((HIGH, WIDE, 3), (196, 202, 206), np.uint8)
    hand, face = ((xx - 110) / 70) ** 2 + ((yy - 120) / 80) ** 2 < 1, ((xx - 330) / 80) ** 2 + ((yy - 110) / 85) ** 2 < 1
    coat = (yy > 230) & (xx > 200) & (xx < 460)
    image[hand], image[hand & (xx > 120)], image[hand & (yy > 165)] = (242, 214, 198), (216, 174, 150), (170, 118, 90)
    image[face], image[face & (xx < 300)] = (228, 190, 168), (188, 134, 106)
    image[coat], image[coat & (np.abs(xx - 300 - 0.3 * (yy - 230)) < 26)] = (60, 96, 170), (36, 60, 118)
    return np.clip(image + rng.normal(0, 2, image.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def scene(photo):
    plan = {"w": WIDE, "h": HIGH, "things": [
        {"name": "墙", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [WIDE, 0], [WIDE, HIGH], [0, HIGH]]]},
        {"name": "左手", "fill": "auto", "kind": "smooth", "polys": [_ring(110, 120, 70, 80)]},
        {"name": "脸", "fill": "auto", "kind": "smooth", "polys": [_ring(330, 110, 80, 85)]},
        {"name": "衣服", "fill": "auto", "kind": "straight", "polys": [[[200, 231], [460, 231], [460, HIGH], [200, HIGH]]]}]}
    out = stage3.extract(srgb_to_oklab(photo.astype(np.float32) / 255.0), [], {"preset": "flat"}, display_size=(WIDE, HIGH), source_rgb=photo)
    return {**out, "sketch": K.check(plan)}


def _drawn(scene, **params):
    full = parse_params({"preset": "flat", "sketch": 1, **params})
    return stage3.draw(scene, {key: full[key] for key in stage3.DRAW_KEYS})


def _fills(out, layer):
    return {shape["fill"] for shape in out["shapes"] if shape["layer"] == layer}


def test_hand_and_face_share_one_base_and_one_shade(scene):
    before, after = _drawn(scene, sk_tones=0), _drawn(scene)
    skin = _fills(after, "左手") | _fills(after, "脸")
    assert len(skin) == 2 and _fills(after, "左手") == _fills(after, "脸")
    assert len(_fills(before, "左手") | _fills(before, "脸")) > 2
    assert len(_fills(after, "衣服")) == 2 and not skin & (_fills(after, "衣服") | _fills(after, "墙"))
    assert after["illustration_stats"]["shape_count"]["fg"] + after["illustration_stats"]["shape_count"]["bg"] < before["illustration_stats"]["shape_count"]["fg"] + before["illustration_stats"]["shape_count"]["bg"]
    assert after["svg_text"] == _drawn(scene)["svg_text"]


def test_one_tone_makes_every_thing_one_flat_color(scene):
    out = _drawn(scene, sk_tones=1)
    assert len(_fills(out, "左手") | _fills(out, "脸")) == 1 and len(_fills(out, "衣服")) == 1


def test_a_zoomed_window_uses_the_colors_of_the_whole_picture(scene):
    """放大的窗口：同样的皮肤、衣服直接用全图的颜色，全图没有的（一颗红扣子）才另开。"""
    book = stage3._sketched(scene, scene["partition"], parse_params({"preset": "flat", "sketch": 1}))[1]["book"]
    assert len(book["dear"]) == 2 and set(book["dear"]) <= set(book["hex"])
    names, origin = ["脸", "衣服", "button"], [2, 3, None]
    colors = ["#e8c4b0", "#c4957a", "#3e62a8", "#c03030"]
    swatch, notes = W.gather(_lab(*colors), np.array([900.0, 500, 800, 30]), np.array([0, 0, 1, 2]), _sides((0, 1, 50), (0, 2, 20), (2, 3, 12)), names, 2, book, origin)
    lent = notes["lent"]
    assert {book["hex"][lent[int(swatch[k])]] for k in (0, 1)} == set(book["dear"])
    assert int(swatch[2]) in lent and int(swatch[3]) not in lent


def test_borrowed_colors_do_not_use_up_the_window():
    """窗口里二十来种颜色都是借全图的，剩下的五官照样各有各的颜色。"""
    shades = [f"#{r:02x}{g:02x}{b:02x}" for r in (40, 120, 200) for g in (40, 130, 220) for b in (60, 160)] + ["#101010", "#f0f0f0", "#808080", "#a0a0a0"]
    lips = ["#c8614f", "#3a2418", "#6b4a3a", "#f3e6da"]
    source = _source([*shades, *lips], [500.0] * len(shades) + [6.0] * len(lips), range(26), _sides((0, 1, 5)))
    lent, book = {k: k for k in range(len(shades))}, {"hex": shades}
    board = W.board(source)
    most = W.allowed(23, lent, book)
    own = [len(set(W.settle(board, n - W.SPARE, lent)["hex"][len(shades):])) for n in (most, 23)]
    assert own == [4, 1] and W.allowed(23, {}, None) == 23


def test_a_zoomed_face_is_drawn_in_the_same_skin(scene, photo, monkeypatch):
    """自动放大的整套：脸在窗口里重画，肤色和全图的手一样；接缝按每一片收拢之前的颜色找。"""
    import auto_focus
    import closeup

    ring = np.array(_ring(330, 110, 80, 85, 36)) / (WIDE, HIGH)
    eyes = [{"name": "脸-眼睛", "color": "#30201a", "fill": "flat", "kind": "fixed", "width": 0.0, "polys": [(np.array(_ring(x, 95, 9, 5, 12)) / (WIDE, HIGH)).tolist()]} for x in (305, 355)]
    spot = {"kind": "face", "oval": ring, "features": eyes, "box": auto_focus._around(ring, (WIDE, HIGH), 0.12), "wide": 60.0}
    near = closeup.add_focus(scene, photo, [], {"preset": "flat"}, spots=[spot])
    seen, real = [], stage3.focus_layer.seams
    monkeypatch.setattr(stage3.focus_layer, "seams", lambda main, windows, parts, eye: seen.append((main, parts)) or real(main, windows, parts, eye))
    monkeypatch.setattr(stage3.focus_layer, "_GAIN_FLOOR", -1.0)  # 合成图太干净，窗口不比全图好：硬用上
    out = _drawn(near)
    zoomed = {shape["layer"]: _fills(out, shape["layer"]) for shape in out["shapes"] if shape["layer"].startswith("放大1-")}
    assert zoomed["放大1-脸"] and zoomed["放大1-脸"] <= _fills(out, "左手") and "放大1-脸-眼睛" in zoomed and len(out["palette"]) < 24
    main, (part,) = seen[0]
    assert all(np.array_equal(item["fill"], item["own"]) for item in (main, part))
    skins = [{tuple(row) for row, k in zip(item["fill"].tolist(), item["thing"]) if W.skinny(things[k]["name"])}
             for item, things in ((main, near["sketch"]["things"]), (part, K.closer(near["sketch"], near["focus"][0])["things"]))]
    assert not skins[0] & skins[1]  # 找接缝时，窗口内外的皮肤仍是各自的颜色


def test_zero_switches_it_off_and_leaves_the_book_out(scene, monkeypatch):
    plain = _drawn(scene, sk_tones=0)["svg_text"]

    def never(*_args, **_more):
        raise AssertionError("sk_tones=0 不该收拢颜色")

    for name in ("gather", "settle", "board"):
        monkeypatch.setattr(W, name, never)
    assert _drawn(scene, sk_tones=0)["svg_text"] == plain
    with pytest.raises(AssertionError):
        _drawn(scene)


@pytest.fixture(scope="module")
def studio():
    """一面从左到右慢慢变亮的墙，前面一个球，球上的影子边很清楚。"""
    rng = np.random.default_rng(9)
    yy, xx = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    image = np.repeat((70.0 + 150.0 * xx / WIDE)[..., None], 3, axis=2) + (0, 4, 8)
    ball = ((xx - 240) / 90) ** 2 + ((yy - 180) / 90) ** 2 < 1
    image[ball], image[ball & (xx + yy > 460)] = (226, 96, 60), (138, 42, 30)
    photo = np.clip(image + rng.normal(0, 1.5, image.shape), 0, 255).astype(np.uint8)
    plan = {"w": WIDE, "h": HIGH, "things": [
        {"name": "墙", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [WIDE, 0], [WIDE, HIGH], [0, HIGH]]]},
        {"name": "球", "fill": "auto", "kind": "ellipse", "polys": [_ring(240, 180, 90, 90)]}]}
    out = stage3.extract(srgb_to_oklab(photo.astype(np.float32) / 255.0), [], {"preset": "flat"}, display_size=(WIDE, HIGH), source_rgb=photo)
    return {**out, "sketch": K.check(plan)}


def test_the_wall_becomes_one_flat_color_and_the_shadow_stays(studio):
    before, after = _drawn(studio, sk_flat=0), _drawn(studio)
    assert len(_fills(before, "墙")) > 1 == len(_fills(after, "墙")) and len(_fills(after, "球")) == 2
    light = lambda name: int(name[1:3], 16)
    assert light(next(iter(_fills(after, "墙")))) > 145  # 用亮的那一边，不是平均


def test_the_book_says_whether_light_was_ironed_out(studio):
    """派墨时要知道是不是扁平（inks.repaint）。"""
    for flat in (1.0, 0.0):
        assert stage3._sketched(studio, studio["partition"], parse_params({"preset": "flat", "sketch": 1, "sk_flat": flat}))[1]["book"]["flat"] is (flat > 0)


def test_flat_can_be_switched_off(studio, monkeypatch):
    plain = _drawn(studio, sk_flat=0)["svg_text"]

    def never(*_args, **_more):
        raise AssertionError("sk_flat=0 不该量分界")

    for name in ("_pried", "_calmed"):
        monkeypatch.setattr(K, name, never)
    assert _drawn(studio, sk_flat=0)["svg_text"] == plain
    with pytest.raises(AssertionError):
        _drawn(studio)


def test_a_zoomed_face_is_drawn_as_boldly_as_the_rest_when_flat():
    """不扁平时窗口里的轮廓只重画六成，扁平时和全图一样；力度过了 1 不再加。"""
    assert [round(K.focus_bold({"sk_bold": 1.0, "sk_flat": flat}), 3) for flat in (0.0, 0.5, 1.0, 2.0)] == [0.6, 0.8, 1.0, 1.0]
    assert K.focus_bold({"sk_bold": 0.0, "sk_flat": 1.0}) == 0.0


def test_a_face_mostly_in_the_dark_takes_the_lit_side():
    """脸只有四分之一受光：并成一片时用亮的；不是皮肤的、差得少的（深色皮肤上的反光）照旧用大半那边的。"""
    lit, dark, shine, deep = _lab("#c1875f", "#2b1509", "#7d6a5e", "#544d46")
    soft = lambda a, b: [{"a": a, "b": b, "length": 50.0, "apart": 0.1, "jump": 0.0, "jumps": np.zeros(9)}]
    calm = lambda pair, bare: W.calmed(np.array(pair), np.array([25.0, 75.0]), np.array([0, 0]), soft(0, 1), 1.0, [False], [bare])[1]
    assert np.allclose(calm((lit, dark), True), [lit]) and np.allclose(calm((lit, dark), False), [dark])
    assert np.allclose(calm((shine, deep), True), [deep])


def test_flat_is_checked_and_belongs_to_the_drawing_layer():
    assert parse_params({"preset": "flat"})["sk_flat"] == 0.4 and "sk_flat" in stage3.DRAW_KEYS
    assert parse_params({"preset": "flat", "sk_flat": 9})["sk_flat"] == K.SKETCH_RANGES["sk_flat"][1]


def test_photo_colors_are_averaged_when_the_palette_is_off(scene):
    out = _drawn(scene, palette_mode="off")
    assert len(_fills(out, "左手") | _fills(out, "脸")) == 2 and out["svg_text"].startswith("<svg")


def test_any_label_map_goes_through():
    """乱七八糟的分法也走得通，颜色不超过上限。"""
    rng = np.random.default_rng(11)
    names = ["背景", "person-皮肤", "person-头发", "脸", "衣服", "armor"]
    for _ in range(40):
        n = int(rng.integers(1, 40))
        colors = ["#%02x%02x%02x" % tuple(rng.integers(0, 256, 3)) for _ in range(n)]
        thing = np.sort(rng.integers(0, len(names), n))
        sides = _sides(*[(int(a), int(b), float(rng.integers(1, 60))) for a, b in zip(rng.integers(0, n, 2 * n), rng.integers(0, n, 2 * n)) if a != b])
        area = rng.uniform(1.0, 900.0, n)
        swatch, notes = W.gather(_lab(*colors), area, thing, sides, names, int(rng.integers(1, 4)))
        source = {**_source(colors, area, thing, sides), **W.kept(swatch, notes)}
        board = W.board(source)
        fixed = W.famed(source, board)
        out = K.set_apart(W.settle(board, 9, fixed), board, 10, K.HEAVY, fixed, fixed)
        assert len(set(out["hex"])) <= max(10, len(fixed)) and all(out["hex"][k] == board["hex"][k] for k in fixed)
        plain, painted = W.spread(source, out)
        assert "swatch" not in plain and len(painted["hex"]) == n


def test_parameter_is_checked_and_belongs_to_the_drawing_layer():
    assert parse_params({"preset": "flat"})["sk_tones"] == 2 and "sk_tones" in stage3.DRAW_KEYS
    assert parse_params({"preset": "flat", "sk_tones": 9})["sk_tones"] == K.SKETCH_RANGES["sk_tones"][1]
    assert isinstance(parse_params({"preset": "flat", "sk_tones": "1"})["sk_tones"], int)


def test_final_count_keeps_skin_and_features():
    """整幅画的总色数最后再收一次：最像的是脸和米色的墙，可是脸不许动；小小的嘴唇也留着，并的是两种深棕。"""
    from stage3.focus import Canvas

    colors, area = [*FACE[0][:4], "#c8b8a8"], FACE[1]
    order = np.array([3, 4, 2, 0, 1])  # 从上到下排成横条；两种深棕不挨着
    labels = np.repeat(order, np.array(area)[order] * 10).reshape(140, 111).astype(np.int32)
    part = {"labels": labels, "hex": colors, "fill": _lab(*colors).astype(np.float32), "area": np.bincount(labels.ravel()).astype(float)}
    canvas = Canvas(part)
    moved = canvas.settle(4, [], fixed=colors[:1], loud=colors[1:2])
    assert set(moved) == {colors[2], colors[3]} and len(set(moved.values())) == 1 and len(canvas.shares()) == 4
    assert colors[1] in Canvas(part).settle(4, [], fixed=colors[:1]) and colors[0] in Canvas(part).settle(4, [], loud=colors[1:2])
