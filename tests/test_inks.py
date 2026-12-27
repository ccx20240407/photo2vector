"""照参考图画（S-8，stage3/inks.py）：读参考图的墨色、配比、直线、描线；给每块派一种墨。小合成图。"""

import asyncio
import io
import itertools
import re

import cv2
import numpy as np
import pytest
from PIL import Image

import stage3
from stage3 import inks as K
from stage3 import parse_params
from tests.test_redraw import _scene

NAVY, RED, BLUE, PEACH, CREAM = (33, 32, 45), (125, 45, 40), (12, 109, 192), (242, 158, 116), (247, 206, 151)
REF = "#7d2d28:42.0,#f29e74:33.0,#21202d:15.0,#0c6dc0:5.0,#f7ce97:5.0;straight=0.20;line=0.0000"


def _poster(lines=False, straight=True, seed=0):
    """一张假的参考插画：红底、桃色、深蓝、蓝、米色，带纸纹；lines：黑描线；straight：方块还是圆。"""
    image = np.zeros((800, 600, 3), np.uint8)
    image[:] = RED
    boxes = [((60, 60), (330, 420), PEACH), ((360, 120), (560, 500), NAVY), ((100, 480), (300, 700), CREAM), ((380, 560), (520, 720), BLUE)]
    for (x0, y0), (x1, y1), color in boxes:
        middle, size = ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2)
        for fill, width in ((color, -1), ((10, 10, 12), 4)):
            if width > 0 and not lines:
                continue
            if straight:
                cv2.rectangle(image, (x0, y0), (x1, y1), fill, width)
            else:
                cv2.ellipse(image, middle, size, 0, 0, 360, fill, width, cv2.LINE_AA)
    if lines:
        for y in range(40, 800, 60):
            cv2.line(image, (0, y), (600, y + 20), (10, 10, 12), 4, cv2.LINE_AA)
    grain = np.random.default_rng(seed).normal(0, 7, image.shape)
    return np.clip(image + grain, 0, 255).astype(np.uint8)


def test_reads_the_inks_and_their_shares():
    style = K.read_style(_poster())
    found = [tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in style["inks"]]
    assert len(found) == 5
    for color in (RED, PEACH, NAVY, CREAM, BLUE):
        assert min(np.abs(np.array(f) - color).max() for f in found) <= 8
    assert np.abs(np.array(found[0]) - RED).max() <= 8 and style["shares"] == sorted(style["shares"], reverse=True)
    assert sum(style["shares"]) == pytest.approx(1.0, abs=0.01)
    assert style["line"] == 0.0
    assert style == K.read_style(_poster())


def test_reads_straight_edges_and_drawn_lines():
    square, round_ = K.read_style(_poster()), K.read_style(_poster(straight=False))
    assert square["straight"] > 0.8 and round_["straight"] < 0.35
    drawn = K.read_style(_poster(lines=True))
    assert drawn["line"] * 800 == pytest.approx(4.0, abs=1.5)
    darkest = min(drawn["inks"], key=lambda c: int(c[1:3], 16) + int(c[3:5], 16) + int(c[5:], 16))
    assert max(int(darkest[i : i + 2], 16) for i in (1, 3, 5)) < 40  # 线的墨也算一种


def test_a_small_loud_accent_beats_a_fourth_blue():
    """占得少但和别的都不像的点缀色要留住，差不多的蓝可以少一种。"""
    image = np.zeros((600, 600, 3), np.uint8)
    for k in range(12):
        image[:, k * 50 : k * 50 + 50] = (30 + 9 * k, 50 + 13 * k, 150 + 8 * k)
    image[280:340, 280:340] = (240, 110, 12)
    style = K.read_style(image)
    assert len(style["inks"]) <= K._MOST
    assert any(int(c[1:3], 16) > 200 and int(c[5:], 16) < 60 for c in style["inks"])


def test_style_travels_as_one_line_of_text():
    text = K.pack(K.read_style(_poster()))
    assert K.pack(K.parse(text)) == text == parse_params({"ink_ref": text})["ink_ref"]
    assert K.parse("#112233, #ddeeff")["shares"] == [0.5, 0.5]  # 只给颜色也行
    for bad in ("", None, "red", "#112233:50;line=1", 5):
        assert K.parse(bad) is None and parse_params({"ink_ref": bad})["ink_ref"] == ""
    assert not K.active(parse_params(None)) and K.active({"ink_ref": text})


def _pick(colors, areas, pairs, text=REF, apart=0.9, length=0.4):
    style = K.parse(text)
    color, area = np.array(colors, float), np.array(areas, float) / sum(areas)
    inks, shares = K._lab(style["inks"]), np.array(style["shares"])
    pairs = np.array(pairs, np.int64).reshape(-1, 2)
    pick = K.assign(color, K._wanted(color, area, inks, shares), area, np.full(len(color), 0.4), pairs, np.full(len(pairs), length),
                    np.full(len(pairs), apart), inks, shares)
    return [style["inks"][k] for k in pick], inks[pick]


def test_things_that_differ_get_different_inks_and_keep_their_order():
    sky, coat, face, hair = (0.80, -0.03, -0.06), (0.45, -0.02, -0.08), (0.72, 0.05, 0.05), (0.20, 0.01, 0.01)
    colors = [sky, coat, face, hair, (0.30, -0.02, -0.06)]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (1, 4)]
    even = "#21202d,#7d2d28,#0c6dc0,#8fb8e8,#f29e74,#f7ce97"  # 冷暖、深浅都有，配比不偏向哪一种
    names, lab = _pick(colors, [50, 25, 8, 6, 11], pairs, even)
    assert all(names[a] != names[b] for a, b in pairs)
    for a, b in pairs:
        assert (lab[a][0] - lab[b][0]) * np.sign(colors[a][0] - colors[b][0]) > -0.02  # 谁亮谁暗不颠倒
    assert lab[2][1] > 0.02  # 脸还是暖的
    assert names == _pick(colors, [50, 25, 8, 6, 11], pairs, even)[0]


def test_a_warm_thing_never_turns_cold_just_to_stand_out():
    """只剩冷色能和四周分开时，脸宁可和旁边同色，也不派成蓝的。"""
    skin = (0.60, 0.07, 0.06)
    around = [(0.62, 0.08, 0.09), (0.45, 0.10, 0.05), (0.85, 0.04, 0.07), (0.20, 0.03, 0.02)]
    names, lab = _pick([skin, *around], [10, 25, 25, 25, 15], [(0, 1), (0, 2), (0, 3), (0, 4)])
    assert lab[0][2] > 0  # 不是蓝的


def test_scattered_pieces_of_one_background_share_an_ink():
    wall = [(0.61, 0.16, 0.08), (0.62, 0.16, 0.08), (0.60, 0.155, 0.08)]
    colors = [*wall, (0.35, 0.0, 0.01), (0.80, 0.01, 0.02)]
    names, _lab = _pick(colors, [25, 20, 10, 25, 20], [(0, 3), (1, 3), (2, 4), (3, 4)])
    assert names[0] == names[1] == names[2]


def test_a_faint_border_does_not_become_glaring():
    """同一样东西里几乎看不出的明暗：派成同一种墨（并掉），不许一半红一半蓝。"""
    names, _lab = _pick([(0.62, 0.0, 0.0), (0.585, 0.0, 0.0), (0.2, 0.0, 0.0)], [40, 35, 25], [(0, 1), (0, 2), (1, 2)], apart=0.05)
    assert names[0] == names[1]


def _picture():
    yy, xx = np.mgrid[:200, :300]
    labels = np.zeros((200, 300), np.int32)
    labels[(np.abs(xx - 110) <= 60) & (yy >= 70)] = 1  # 外套
    labels[((xx - 110) / 32.0) ** 2 + ((yy - 50) / 36.0) ** 2 <= 1] = 2  # 脸
    labels[((xx - 110) / 34.0) ** 2 + ((yy - 22) / 20.0) ** 2 <= 1] = 3  # 头发
    labels[(np.abs(xx - 240) <= 25) & (np.abs(yy - 150) <= 30)] = 4  # 盒子
    labels[(np.abs(xx - 240) <= 25) & (np.abs(yy - 150) <= 30) & (xx > 240)] = 5  # 盒子的背光面，几乎看不出
    colors = [(0.82, -0.02, -0.05), (0.42, -0.02, -0.10), (0.72, 0.05, 0.05), (0.22, 0.01, 0.01), (0.55, 0.12, 0.08), (0.535, 0.12, 0.08)]
    return _scene(labels, colors, noise=0.003)


def test_repaint_uses_only_the_reference_inks_and_joins_equal_neighbours():
    part, lab = _picture()
    out = K.repaint(part, part, lab, {"ink_ref": REF})
    inks = K.parse(REF)["inks"]
    assert set(out["hex"]) <= set(inks) and out["region_count"] == len(out["hex"])
    assert out["area"].sum() == part["labels"].size and np.array_equal(np.bincount(out["labels"].ravel()), out["area"])
    hexes = np.array(out["hex"])[out["labels"]]
    for a, b in ((out["labels"][:, :-1], out["labels"][:, 1:]), (out["labels"][:-1], out["labels"][1:])):
        edge = a != b
        assert (np.array(out["hex"])[a[edge]] != np.array(out["hex"])[b[edge]]).all()
    assert hexes[150, 225] == hexes[150, 255]  # 盒子两面并成了一块
    assert hexes[50, 110] not in {hexes[10, 10], hexes[150, 110], hexes[12, 110]}  # 脸和背景、外套、头发都分得开
    assert {item["type"] for item in out["extraction"]["boundaries"]} <= {"material", "shadow"}
    assert out["palette"][0]["ratio"] == max(item["ratio"] for item in out["palette"])


def test_windows_follow_the_full_picture():
    """重点区域的窗口：明暗对应用全图的，全图在这里用什么墨就跟着用什么墨。"""
    part, lab = _picture()
    full = K.repaint(part, part, lab, {"ink_ref": REF})
    inks = K.parse(REF)["inks"]
    used = np.array([inks.index(h) for h in full["hex"]])[full["labels"]]
    crop = np.s_[10:110, 50:170]
    small, _lab = _scene(np.unique(part["labels"][crop], return_inverse=True)[1].reshape(100, 120), part["fill"][np.unique(part["labels"][crop])])
    again = K.repaint(small, small, lab[crop], {"ink_ref": REF}, (used[crop], full["ink_tone"]))
    assert np.mean(np.array(again["hex"])[again["labels"]] == np.array(inks)[used[crop]]) > 0.97


def _person(wall, coat, face, hand, table):
    """墙、衣服、脸、衣服前面的手、桌子。颜色收拢过（见 swatches.py）：脸和手是同一个色样，桌子和墙碰巧也是。
    返回 (没说哪是皮肤的, 说了的, 照片上的分区, 工作图)。"""
    yy, xx = np.mgrid[:200, :300]
    labels = np.zeros((200, 300), np.int32)
    labels[(np.abs(xx - 90) <= 60) & (yy >= 80)] = 1
    labels[((xx - 90) / 30.0) ** 2 + ((yy - 48) / 34.0) ** 2 <= 1] = 2
    labels[((xx - 90) / 24.0) ** 2 + ((yy - 140) / 18.0) ** 2 <= 1] = 3
    labels[(xx > 170) & (yy > 110)] = 4
    part, lab = _scene(labels, [wall, coat, face, hand, table], noise=0.003)
    same = {**part, "hex": [part["hex"][k] for k in (0, 1, 2, 2, 0)]}
    return same, {**same, "own": part["fill"], "book": {"dear": [part["hex"][2]]}}, part, lab


def _inks_at(out, *spots):
    return [out["hex"][out["labels"][y, x]] for y, x in spots]


FACE_AT, HAND_AT, WALL_AT, TABLE_AT = (48, 90), (140, 90), (10, 10), (180, 280)


def test_skin_takes_one_ink_and_the_rest_stays_free():
    """脸亮、手暗，一块一块挑会派成两种墨；收拢过的要派成一种。桌子和墙虽然是一个色样，照片上分得清，还是分开派。"""
    same, gathered, part, lab = _person((0.50, -0.03, -0.08), (0.70, 0.04, 0.05), (0.78, 0.05, 0.05), (0.62, 0.06, 0.06), (0.62, -0.03, -0.08))
    face, hand = _inks_at(K.repaint(same, part, lab, {"ink_ref": REF}), FACE_AT, HAND_AT)
    assert face != hand  # 不收拢时就是两种，不然这个测试没有意义
    out = K.repaint(gathered, part, lab, {"ink_ref": REF})
    face, hand, wall, table = _inks_at(out, FACE_AT, HAND_AT, WALL_AT, TABLE_AT)
    assert face == hand and wall != table
    assert out["ink_of"] == {gathered["book"]["dear"][0]: K.parse(REF)["inks"].index(face)}
    nobody = K.repaint({**gathered, "book": {"dear": []}}, part, lab, {"ink_ref": REF})  # 画面里没有皮肤：和不收拢时一样
    assert np.array_equal(nobody["labels"], K.repaint(same, part, lab, {"ink_ref": REF})["labels"]) and nobody["ink_of"] == {}


def test_skin_is_not_made_dark_or_loud():
    """皮肤要像皮肤：为了和衣服分开也不派成深红；苍白的脸不派成最近的那种橙。"""
    light = lambda name: float(K._lab([name])[0, 0])
    for wall, coat in (((0.30, 0.0, 0.0), (0.86, 0.02, 0.05)), ((0.50, -0.03, -0.08), (0.75, -0.02, -0.05))):  # 暗墙前的白外套，蓝墙前的浅蓝外套
        same, gathered, part, lab = _person(wall, coat, (0.78, 0.05, 0.05), (0.62, 0.06, 0.06), (0.62, -0.03, -0.08))
        assert min(light(name) for name in _inks_at(K.repaint(same, part, lab, {"ink_ref": REF}), FACE_AT, HAND_AT)) < 0.45
        assert light(_inks_at(K.repaint(gathered, part, lab, {"ink_ref": REF}), FACE_AT)[0]) > 0.7
    inks = K._lab(["#f06d0a", "#fbdcae", "#1b2250"])
    pale = (np.array([[0.76, 0.03, 0.045], [0.25, 0.0, -0.05]]), np.array([0.74, 0.25]), np.array([0.3, 0.7]), np.full(2, 0.4), np.array([[0, 1]]),
            np.array([0.3]), np.array([0.9]), inks, np.full(3, 1 / 3))
    assert K.assign(*pale)[0] == 0 and K.assign(*pale, dear=np.array([True, False]))[0] == 1


def test_windows_give_skin_the_ink_of_the_full_picture():
    """放大的脸：全图的皮肤派了什么墨，窗口里就用什么墨，哪怕全图在这个位置上画的是别的。"""
    _same, gathered, part, lab = _person((0.50, -0.03, -0.08), (0.70, 0.04, 0.05), (0.78, 0.05, 0.05), (0.62, 0.06, 0.06), (0.62, -0.03, -0.08))
    full = K.repaint(gathered, part, lab, {"ink_ref": REF})
    inks, skin = K.parse(REF)["inks"], gathered["book"]["dear"][0]
    for wanted in range(len(inks)):
        around = np.full(part["labels"].shape, (wanted + 1) % len(inks)), full["ink_tone"], {skin: wanted}
        assert set(_inks_at(K.repaint(gathered, part, lab, {"ink_ref": REF}, around), FACE_AT, HAND_AT)) == {inks[wanted]}


def test_one_wall_in_two_places_takes_one_ink_when_flat():
    """扁平：椅背和椅座之间露出来的墙，和外面的墙是同一样东西、同一个色样，派同一种墨；是两样东西的不管。"""
    _same, gathered, part, lab = _person((0.50, -0.03, -0.08), (0.70, 0.04, 0.05), (0.78, 0.05, 0.05), (0.62, 0.06, 0.06), (0.62, -0.03, -0.08))
    for flat, table, one in ((True, 0, True), (True, 4, False), (False, 0, False)):
        designed = {**gathered, "thing": np.array([0, 1, 2, 3, table]), "book": {**gathered["book"], "flat": flat}}
        out = K.repaint(designed, part, lab, {"ink_ref": REF})
        wall, corner = _inks_at(out, WALL_AT, TABLE_AT)
        assert (wall == corner) is one


def _bill(pick, own, a, b, edge, bond, area, shares, part):
    """一种派法的总账。"""
    used = np.bincount(pick, area, own.shape[1])
    return own[np.arange(len(own)), pick].sum() + edge[np.arange(len(a)), pick[a], pick[b]].sum() + 0.5 * (bond * (pick[:, None] != pick[None])).sum() \
        + 2.0 * part * (used * np.log((used + K._PART_LEAST) / (shares + K._PART_LEAST))).sum()


def _puzzle(rng, count, kinds):
    a, b = np.array([(i, j) for i in range(count) for j in range(i + 1, count) if rng.random() < 0.35 or j == i + 1]).T
    own, area = rng.random((count, kinds)) * 3.0, rng.dirichlet(np.ones(count))
    edge = rng.random((len(a), 1, 1)) * 4.0 * np.eye(kinds)[None] + rng.random((len(a), kinds, kinds)) * 0.8
    bond = np.triu(rng.random((count, count)) * (rng.random((count, count)) < 0.2), 1)
    return own, a, b, edge, bond + bond.T, area, rng.dirichlet(np.ones(kinds))


def _found(own, a, b, edge, bond, area, shares, part, odd=None, clear=None, meet=None):
    return K._search(own, np.zeros_like(own, bool) if odd is None else odd, a, b, edge, edge if meet is None else meet, np.zeros(len(a)) if clear is None else clear,
                     bond, bond > 0.5, area, shares, part)


def test_the_finer_search_finds_the_cheapest_way():
    """小例子上把所有派法都试一遍对答案；块多时比原来的派法省。"""
    rng = np.random.default_rng(4)
    for part in (0.0, 0.4) * 12:
        own, *rest = _puzzle(rng, 6, 3)
        every = min(_bill(np.array(way), own, *rest, part) for way in itertools.product(range(3), repeat=6))
        assert _bill(_found(own, *rest, part), own, *rest, part) == pytest.approx(every, abs=1e-9)
    saved = []
    for _ in range(8):
        own, a, b, edge, bond, area, shares = given = _puzzle(rng, 40, 5)
        old = K._solve(own, np.zeros_like(own, bool), a, b, edge, edge, np.zeros(len(a)), np.eye(5), bond, bond > 0.5, area, area, shares, 0.4)
        saved.append(1.0 - _bill(_found(*given, 0.4), *given, 0.4) / _bill(old, *given, 0.4))
    assert np.mean(saved) > 0.02 and min(saved) > -0.02


def test_pieces_of_one_color_move_together():
    """颜色差不多的几块捆得很紧：每一群一起挑，总账最省的那种墨，不被先动的一两块带偏。"""
    rng = np.random.default_rng(7)
    for _ in range(6):
        herd = np.repeat(np.arange(5), 6)
        own = rng.random((30, 4)) * 2.0
        bond = 3.0 * (herd[:, None] == herd[None]) * (1.0 - np.eye(30))
        nothing = np.zeros(0, np.int64)
        pick = _found(own, nothing, nothing, np.zeros((0, 4, 4)), bond, np.full(30, 1 / 30), np.full(4, 0.25), 0.0)
        assert pick.tolist() == np.stack([own[herd == h].sum(axis=0) for h in range(5)]).argmin(axis=1)[herd].tolist()


def test_flat_pictures_use_the_finer_search_and_others_never_do(monkeypatch):
    _same, gathered, part, lab = _person((0.50, -0.03, -0.08), (0.70, 0.04, 0.05), (0.78, 0.05, 0.05), (0.62, 0.06, 0.06), (0.62, -0.03, -0.08))

    def never(*_args, **_more):
        raise AssertionError("不该走到这里")

    for flat, other in ((True, "_solve"), (False, "_search")):
        with monkeypatch.context() as patch:
            patch.setattr(K, other, never)
            K.repaint({**gathered, "thing": np.arange(5), "book": {**gathered["book"], "flat": flat}}, part, lab, {"ink_ref": REF})


def test_clear_borders_are_kept_unless_the_other_ink_is_too_far():
    """分得清的两块都最像第一种墨：第二种也还像，就让一块换过去；第二种离得太远，宁可同色。"""
    a, b, meet = np.array([0]), np.array([1]), np.eye(2)[None]
    rest = (a, b, meet, np.zeros((2, 2)), np.array([0.6, 0.4]), np.full(2, 0.5), 0.0)
    near, distant = np.array([[0.0, 2.6], [0.1, 2.5]]), np.array([[0.0, 2.6], [0.1, 2.5]])
    assert _found(near, *rest, clear=np.array([3.0]), meet=meet).tolist() == [0, 1]
    assert _found(near, *rest, clear=np.array([0.3]), meet=meet).tolist() == [0, 0]  # 看不清的边不加重
    assert _found(distant, *rest, odd=distant > 2.0, clear=np.array([3.0]), meet=meet).tolist() == [0, 0]


def test_one_piece_per_group_changes_nothing():
    """一组只有一块时，和不分组派得一样，组怎么编号都一样；整张只有一组也派得出来。"""
    sky, coat, face, hair = (0.80, -0.03, -0.06), (0.45, -0.02, -0.08), (0.72, 0.05, 0.05), (0.20, 0.01, 0.01)
    color, area = np.array([sky, coat, face, hair, (0.30, -0.02, -0.06)]), np.array([50, 25, 8, 6, 11]) / 100.0
    style = K.parse("#21202d,#7d2d28,#0c6dc0,#8fb8e8,#f29e74,#f7ce97")
    inks, shares = K._lab(style["inks"]), np.array(style["shares"])
    given = (color, K._wanted(color, area, inks, shares), area, np.full(5, 0.4), np.array([(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (1, 4)]),
             np.full(6, 0.4), np.full(6, 0.9), inks, shares)
    for unit in (np.arange(5), np.arange(5)[::-1].copy(), np.array([2, 0, 4, 1, 3])):
        assert np.array_equal(K.assign(*given, unit=unit), K.assign(*given))
    assert len(set(K.assign(*given, unit=np.zeros(5, np.int64)).tolist())) == 1


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:220, :300]
    rgb = np.empty((220, 300, 3), np.float32)
    rgb[:] = (0.75, 0.85, 0.95)
    rgb[((xx - 120) / 60.0) ** 2 + ((yy - 120) / 70.0) ** 2 <= 1] = (0.85, 0.55, 0.40)
    rgb[(np.abs(xx - 230) <= 35) & (np.abs(yy - 110) <= 60)] = (0.15, 0.20, 0.45)
    rgb[yy > 185] = (0.45, 0.35, 0.20)
    rgb = np.clip(rgb + rng.normal(0, 0.01, rgb.shape), 0, 1).astype(np.float32)
    from color_space import srgb_to_oklab

    return stage3.extract(srgb_to_oklab(rgb), [], {"preset": "flat"}, display_size=(900, 660), source_rgb=rgb)


def test_the_whole_drawing_uses_only_those_inks(scene):
    plain = stage3.draw(scene)
    out = stage3.draw(scene, {"ink_ref": REF})
    assert set(re.findall(r"#[0-9a-f]{6}", out["svg_text"])) <= set(K.parse(REF)["inks"])
    assert {item["hex"] for item in out["palette"]} <= set(K.parse(REF)["inks"])
    assert out["params"]["ink_ref"] == REF and out["params"]["grade_vivid"] == plain["params"]["grade_vivid"]  # 参数原样还给界面
    assert stage3.draw(scene, {"ink_ref": ""})["svg_text"] == plain["svg_text"]
    assert stage3.draw(scene, {"ink_ref": REF})["svg_text"] == out["svg_text"]


def test_a_reference_with_drawn_lines_brings_lines_in_its_darkest_ink(scene):
    lined = REF.replace("line=0.0000", "line=0.0040")
    out = stage3.draw(scene, {"ink_ref": lined})
    widths = [float(w) for w in re.findall(r'stroke-width="([\d.]+)"', out["svg_text"])]
    assert widths and max(widths) == pytest.approx(0.004 * 900, rel=0.05)
    assert set(re.findall(r'stroke="(#[0-9a-f]{6})"', out["svg_text"])) == {"#21202d"}
    assert not re.findall(r'stroke-width', stage3.draw(scene, {"ink_ref": REF})["svg_text"])


def test_other_settings_follow_the_reference():
    base = parse_params({"preset": "flat", "gen_shade": 0.0, "grade_ref": "#112233,#445566"})
    got = K.adapt({**base, "ink_ref": REF.replace("0.20", "0.60")}, 0.8)
    assert got["gen_shade"] == 0.8 and got["gen_blade"] == 1.0 and got["grade_vivid"] == 0 and got["grade_ref"] == ""
    assert got["line_color_mode"] == base["line_color_mode"] == "none"
    assert K.adapt({**base, "ink_ref": REF}, 0.8)["gen_blade"] == 0.0


def test_reference_upload_returns_the_style():
    import server

    raw = io.BytesIO()
    Image.fromarray(_poster()).save(raw, "PNG")
    reply = asyncio.run(server.reference_style(server.UploadFile(io.BytesIO(raw.getvalue()), filename="a.png")))
    assert reply["style"] == K.pack(K.read_style(_poster())) and len(reply["inks"]) == 5
    plain = io.BytesIO()
    Image.fromarray(np.full((200, 200, 3), 120, np.uint8)).save(plain, "PNG")
    with pytest.raises(server.HTTPException):
        asyncio.run(server.reference_style(server.UploadFile(io.BytesIO(plain.getvalue()), filename="b.png")))


def test_soft_light_is_ironed_out_more_when_following_a_picture():
    """墨少、颜色跳，块越少越清楚：扁平的力度加到 2.5 倍，有上限；关着的还是关着；不照草稿画时没有这个参数，不添。"""
    flat = lambda value: K.adapt({"ink_ref": REF, "sk_flat": value}, 0.5)["sk_flat"]
    assert flat(0.4) == pytest.approx(1.0) and flat(1.5) == 2.0 and flat(0.0) == 0.0
    assert "sk_flat" not in K.adapt({"ink_ref": REF}, 0.5)
