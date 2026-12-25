"""照参考图画（S-8，stage3/inks.py）：读参考图的墨色、配比、直线、描线；给每块派一种墨。小合成图。"""

import asyncio
import io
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
