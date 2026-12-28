"""收碎斑（S-6，redraw._settle、_repaint）：纹理切出来的迷彩似的碎块收成大块；边缘清楚的、不挤的不动；颜色从原来那几块里挑。小合成图。"""

import cv2
import numpy as np

from stage3 import draw_params, parse_params
from stage3 import redraw as G
from tests.test_redraw import _scene

ON, OFF = {"gen_level": 0.0, "gen_neat": 0, "gen_spots": 0.8}, {"gen_level": 0.0, "gen_neat": 0, "gen_spots": 0.0}
WALL, HAIR, GUM = (0.80, -0.03, -0.05), [(0.62, 0.02, 0.05), (0.50, 0.02, 0.05), (0.38, 0.02, 0.04)], (0.35, 0.12, 0.06)
TOOTH, SHADOW = (0.88, 0.09, 0.07), (0.70, -0.03, -0.05)


def _portrait(seed=0):
    """左边一头卷发：三种深浅、随机弯曲的碎块，照片上满是纹理，分界不清楚；右边一排牙，一样挤，但边是清楚的；
    右下角墙上一个单独的影子，边是糊的。返回 (分区, 工作图, 头发, 牙, 影子)。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:300, :420]
    hair = ((xx - 110) / 90.0) ** 2 + ((yy - 120) / 85.0) ** 2 <= 1
    field = cv2.GaussianBlur(rng.normal(size=(300, 420)).astype(np.float32), (0, 0), 5.0)
    low, high = np.quantile(field[hair], [0.3, 0.62])
    tone = np.where(field > high, 0, np.where(field > low, 1, 2))
    labels, colors = np.zeros((300, 420), np.int32), [WALL]
    for k in range(3):
        count, parts = cv2.connectedComponents((hair & (tone == k)).astype(np.uint8), connectivity=4)
        for i in range(1, count):
            labels[parts == i] = len(colors)
            colors.append(HAIR[k])
    gum = (np.abs(xx - 310) <= 85) & (np.abs(yy - 100) <= 30)
    labels[gum] = len(colors)
    colors.append(GUM)
    teeth = np.zeros_like(gum)
    for x in range(236, 390, 15):
        one = ((xx - x) / 5.5) ** 2 + ((yy - 100) / 22.0) ** 2 <= 1
        labels[one] = len(colors)
        colors.append(TOOTH)
        teeth |= one
    shadow = ((xx - 320) / 45.0) ** 2 + ((yy - 220) / 30.0) ** 2 <= 1
    labels[shadow] = len(colors)
    colors.append(SHADOW)
    part, lab = _scene(labels, colors, noise=0.004, seed=seed)
    # 头发：深浅只是大概，底下是一根根的发丝
    strands = rng.normal(size=(300, 420)).astype(np.float32)
    strands = cv2.GaussianBlur(strands, (0, 0), 1.2)
    lab[..., 0] = np.where(hair, 0.5 + 0.5 * (cv2.GaussianBlur(lab[..., 0], (0, 0), 4.0) - 0.5) + 0.10 * strands / strands.std(), lab[..., 0])
    lab[..., 0] = np.where(cv2.dilate(shadow.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0, cv2.GaussianBlur(lab[..., 0], (0, 0), 7.0), lab[..., 0])
    return part, lab, hair, teeth, shadow


def _blocks(labels, where, least=20):
    return sum(int(n) >= least for n in np.unique(labels[where], return_counts=True)[1])


def test_texture_patches_are_gathered_and_nothing_else_moves():
    part, lab, hair, teeth, shadow = _portrait()
    before = part["labels"].copy()
    patches = _blocks(before, hair)
    assert patches > 25
    out = G.neaten(part, part, part, lab, ON)
    after = out["labels"]
    assert (part["labels"] == before).all()  # 不改传进来的分区
    assert _blocks(after, hair) <= patches / 4
    core = cv2.erode(hair.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert np.bincount(after[core]).max() > 0.6 * core.sum()  # 大半是一整块
    # 牙一样挤，但边是清楚的；影子的边不清楚，但只有它一个：都不动
    assert (after[~hair] == before[~hair]).all()
    assert _blocks(after, teeth) == _blocks(before, teeth) == 11 and _blocks(after, shadow) == 1
    # 颜色只从原来的里挑，占的面积重算过
    assert out["hex"] == part["hex"] and (np.bincount(after.ravel(), minlength=len(out["area"])) == out["area"]).all()


def test_dark_leaf_on_a_grey_cloth_is_not_a_patch():
    """暗处的颜色 a、b 都很小：绿叶和灰布只差 0.05，照样不是同一样东西的明暗；布自己的几块深浅并成一块。"""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:300, :420]
    field = cv2.GaussianBlur(rng.normal(size=(300, 420)).astype(np.float32), (0, 0), 4.5)
    cloth = np.digitize(field, np.quantile(field, [0.33, 0.66]))
    leaf = ((xx - 210) / 12.0) ** 2 + ((yy - 150) / 7.0) ** 2 <= 1
    labels, colors = np.zeros((300, 420), np.int32), []
    for k in range(3):
        count, parts = cv2.connectedComponents((cloth == k).astype(np.uint8), connectivity=4)
        for i in range(1, count):
            labels[parts == i] = len(colors)
            colors.append((0.30 + 0.07 * k, -0.004, -0.008))
    labels[leaf] = len(colors)
    colors.append((0.36, -0.02, 0.036))
    ids, flat = np.unique(labels, return_inverse=True)
    part, lab = _scene(flat.reshape(labels.shape), np.array(colors)[ids], noise=0.0)
    weave = cv2.GaussianBlur(rng.normal(size=(300, 420)).astype(np.float32), (0, 0), 1.0)
    lab[..., 0] = cv2.GaussianBlur(lab[..., 0], (0, 0), 3.0) + 0.06 * weave / weave.std()
    before, after = part["labels"], G.neaten(part, part, part, lab, ON)["labels"]
    assert _blocks(after, ~leaf) < _blocks(before, ~leaf) / 3
    assert (after[leaf] == before[leaf]).mean() > 0.95


def test_two_large_pieces_do_not_merge_like_patches(monkeypatch):
    """碎斑是小块。手搭在球棒上：颜色相近、分界也糊，旁边挤满木纹；木纹照收，手和球棒都是完整的一大块，不轻易并。"""
    yy, xx = np.mgrid[:300, :420]
    labels = np.zeros((300, 420), np.int32)
    bat, hand = (yy >= 150) & (yy < 230), (np.abs(xx - 210) <= 60) & (yy >= 96) & (yy < 150)
    labels[bat], labels[hand] = 1, 2
    grain = np.zeros_like(bat)
    colors = [(0.85, -0.10, -0.03), (0.67, 0.055, 0.080), (0.72, 0.060, 0.088)]
    for x in range(12, 420, 17):
        for y, where in ((157, bat), (168, bat), (141, hand), (130, hand)):
            one = (np.abs(xx - x) <= 6) & (np.abs(yy - y) <= 2) & where
            if one.sum() == 65:
                labels[one] = len(colors)
                colors.append(tuple(np.array(colors[1 if where is bat else 2]) * 0.93))
                grain |= one
    part, lab = _scene(labels, colors)
    monkeypatch.setattr(G, "_edge_map", lambda labels, lab, grade: np.zeros(labels.shape, np.float32))  # 处处看不清边
    for name in ("odds", "apart"):
        monkeypatch.setattr(G._Canvas, name, lambda self, r, s: 0.1 if min(r, s) > 0 else 0.9)  # 除了背景，像是同一样东西
    assert _blocks(labels, grain) > 50
    after = G.neaten(part, part, part, lab, ON)["labels"]
    assert _blocks(after, grain) <= 5 and after[100, 210] != after[200, 5]
    monkeypatch.setattr(G, "_SOLID", 1.0)  # 不另眼看待整块的话，手就成了球棒
    after = G.neaten(part, part, part, lab, ON)["labels"]
    assert after[100, 210] == after[200, 5]


def test_spots_off_returns_the_same_partition():
    part, lab, *_ = _portrait()
    assert G.neaten(part, part, part, lab, OFF) is part


def test_more_strength_never_leaves_more_patches():
    part, lab, hair, *_ = _portrait(1)
    left = [_blocks(G.neaten(part, part, part, lab, {**ON, "gen_spots": v})["labels"], hair) for v in (0.2, 0.5, 0.8, 1.0)]
    assert left == sorted(left, reverse=True) and left[-1] < left[0]


def test_gathered_block_takes_the_lit_colour():
    """分量差不多的两种，取受光面的；亮的那种只有一点点，或者发灰（反光、落灰），不算。"""
    lit, dim, dust = np.array([0.70, 0.05, 0.05]), np.array([0.55, 0.05, 0.04]), np.array([0.78, 0.01, 0.01])
    pick = lambda color, weight: G._main_color(np.array(color), np.array(weight, float), True)
    np.testing.assert_allclose(pick([dim, lit], [100, 70]), lit)
    np.testing.assert_allclose(pick([dim, lit], [100, 30]), dim)
    np.testing.assert_allclose(pick([dim, dust], [100, 90]), dim)
    np.testing.assert_allclose(G._main_color(np.array([dim, lit]), np.array([100.0, 70.0])), dim)


def test_gathered_block_does_not_blend_into_its_neighbour():
    """蓝衬衫收成一块后，亮的那种蓝正好和旁边的蓝墙一样：改用原来的深一点的那种，两样东西还分得开。
    旁边只是同一件衬衫上剩下的一小片亮的，就不必让开。"""
    light, deep = (0.62, -0.05, -0.09), (0.52, -0.04, -0.09)
    for wall, sure, expect in ((True, 1.0, deep), (False, 0.0, light)):
        labels = np.zeros((120, 200), np.int32)
        labels[:, 60:130], labels[:, 130:] = 1, 2
        if not wall:
            labels[:, :] = 3
            labels[20:100, 60:130], labels[20:100, 130:190], labels[45:75, 45:60] = 1, 2, 0
        part, lab = _scene(labels, [light, deep, light] + ([] if wall else [(0.9, 0.0, 0.0)]), noise=0.002)
        canvas = G._Canvas(part, G._cue_table(part, part, lab))
        canvas.apart = lambda r, s: sure
        canvas.unite(1, 2)
        root = canvas.roots()
        after = np.arange(len(part["area"]))
        G._repaint(canvas, [int(root[1])], after, root, np.asarray(part["fill"], float), part["area"])
        np.testing.assert_allclose(part["fill"][after[root[1]]], expect, atol=1e-6)


def test_blocks_that_only_lost_a_sliver_keep_their_colour():
    """墙和牙龈之间夹着一条过渡色，理边时并给了墙。墙没有收过碎斑，配好的颜色就不许变——哪怕那条的颜色离照片上的墙更近。"""
    part, lab, hair, *_ = _portrait(2)
    labels = part["labels"].copy()
    gum = int(labels[72, 310])
    ring = (cv2.dilate((labels == gum).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (labels == 0)
    between = tuple(0.6 * np.array(WALL) + 0.4 * np.array(GUM))
    labels[ring] = labels.max() + 1
    colors = [tuple(c) for c in part["fill"]] + [between]
    part, _lab = _scene(labels, colors, noise=0.004)
    lab[ring] = between
    designed = {**part, "fill": part["fill"].copy()}
    designed["fill"][0] = np.array(WALL) + (0.04, 0.0, 0.0)
    designed["fill"][-1] = WALL
    plain = G.neaten(designed, part, part, lab, {**OFF, "gen_neat": 1})["labels"]
    after = G.neaten(designed, part, part, lab, {**ON, "gen_neat": 1})["labels"]
    assert (plain[ring] == 0).mean() > 0.9 and _blocks(after, hair) < _blocks(plain, hair) / 2
    far = cv2.dilate(hair.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    assert (after[far] == plain[far]).all()


def test_presets_and_old_scenes():
    for preset in ("illustration", "flat", "poster"):
        assert parse_params({"preset": preset})["gen_spots"] == 0.8
    assert parse_params({"preset": "flat", "photo_detail": 1})["gen_spots"] == 0.0  # 照片细节档要的就是细碎的色面
    assert parse_params(None)["gen_spots"] == 0.0
    old = {k: v for k, v in parse_params({"preset": "flat"}).items() if k != "gen_spots"}
    assert draw_params({"params": old})["gen_spots"] == 0.0  # 旧场景重画出来和当时一样
