"""调色（S-3b，stage3/grade.py）：只换颜色不改形状；相近的不跳开、分得开的不混、明暗不颠倒；从参考图取色。"""

import asyncio
import io
import re

import numpy as np
import pytest
from PIL import Image

import server
import stage3
from stage3 import grade as G

WARM = "#7d2e29,#f09d74,#25222f,#216caf,#f4cb97"  # 砖红、桃、藏蓝黑、蓝、奶油
MODES = [{"grade_vivid": 1.0}, {"grade_vivid": 0.7, "grade_ref": WARM, "grade_mix": 1.0}, {"grade_ref": "#1f3f8f,#eef2fb", "grade_mix": 1.0}]


def _polar(color):
    light, a, b = G._lab([color])[0]
    return light, float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def _random_colors(seed, count=22):
    return ["#%02x%02x%02x" % tuple(row) for row in np.random.default_rng(seed).integers(0, 256, (count, 3))]


def test_reference_colors_are_cleaned_up():
    assert G.parse_palette(" #AABBCC, 112233;#zzzzzz #aabbcc,red ") == ["#aabbcc", "#112233"]
    assert G.parse_palette(["#010203", 5, None]) == ["#010203"]
    assert G.parse_palette(None) == []
    assert len(G.parse_palette(",".join(_random_colors(1, 40)))) == G._MOST
    assert stage3.parse_params({"grade_ref": ["#AABBCC", "nope"]})["grade_ref"] == "#aabbcc"
    assert stage3.parse_params({"preset": "flat", "grade_vivid": 9})["grade_vivid"] == 1.0


def test_off_changes_nothing():
    colors = _random_colors(2)
    assert G.grade(colors, [1] * len(colors), G.GRADE_DEFAULTS) == {c: c for c in colors}
    assert not G.active({"grade_ref": WARM, "grade_mix": 0.0}) and not G.active({})
    assert stage3.parse_params({"preset": "faithful"})["grade_vivid"] == 0  # 写实预设不调色


def test_vivid_lifts_dull_colors_and_leaves_vivid_and_grey_ones():
    colors = ["#9e8f7a", "#7a8794", "#f0402a", "#808080", "#1c050b"]  # 发闷的褐、发闷的蓝、鲜红、中灰、近黑的酒红
    out = G.grade(colors, [1] * 5, {"grade_vivid": 0.7})
    before, after = [_polar(c) for c in colors], [_polar(out[c]) for c in colors]
    assert after[0][1] > before[0][1] * 1.3 and after[1][1] > before[1][1] * 1.3
    assert abs(after[2][1] - before[2][1]) < 0.01
    assert after[3][1] < 0.01
    assert after[4][0] > before[4][0] + 0.03  # 看得出是酒红，不是黑
    # 黑白照片不染色
    greys = ["#101010", "#606060", "#c0c0c0", "#f0f0f0"]
    assert G.grade(greys, [1] * 4, {"grade_vivid": 1.0}) == {c: c for c in greys}


@pytest.mark.parametrize("params", MODES)
def test_colors_that_could_be_told_apart_still_can(params):
    for seed in range(12):
        # 一半是随便的颜色，一半是彼此只差一点的：后者最容易被并到一起
        base = _random_colors(seed, 10)
        near = ["#%02x%02x%02x" % tuple(np.clip(np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) + d, 0, 255)) for c in base for d in ([14, 6, -10],)]
        colors = list(dict.fromkeys(base + near))
        out = G.grade(colors, [1] * len(colors), params)
        a, b = G._lab(colors), G._lab([out[c] for c in colors])
        gap, now = (np.linalg.norm(x[:, None] - x[None], axis=2) for x in (a, b))
        watch = (gap >= G._NOTICE[0]) & (gap <= G._NOTICE[1])
        assert (now[watch] >= G._KEEP_APART * gap[watch] - 1e-6).all()
        # 原来差不多的也不会被拉得很开
        most = G._PULL_APART_REF if params.get("grade_ref") else G._PULL_APART
        assert (now <= most[0] * gap + most[1] + 1e-6)[gap <= G._NOTICE[1]].all()
        # 明显一亮一暗的不颠倒
        step, after = a[:, None, 0] - a[None, :, 0], b[:, None, 0] - b[None, :, 0]
        assert (after[step > 0.08] > 0).all()


@pytest.mark.parametrize("params", MODES)
def test_nearly_equal_colors_stay_close(params):
    rng = np.random.default_rng(3)
    lab = np.stack([rng.uniform(0.15, 0.95, 3000), rng.uniform(-0.14, 0.14, 3000), rng.uniform(-0.14, 0.14, 3000)], axis=1)
    nudge = rng.normal(size=lab.shape)
    nudge *= 0.004 / np.linalg.norm(nudge, axis=1)[:, None]

    def run(x):
        out = G._vivid(x, params.get("grade_vivid", 0.0), True)
        return G._toward(out, G._lab(G.parse_palette(params["grade_ref"])), params["grade_mix"]) if params.get("grade_ref") else out

    assert np.percentile(np.linalg.norm(run(lab + nudge) - run(lab), axis=1), 99) < 0.03
    # 正好在色相环接头处的两种也一样
    seam = np.array([[0.5, 0.06, 0.0005], [0.5, 0.06, -0.0005]])
    assert np.linalg.norm(np.diff(run(seam), axis=0)) < 0.01


def test_reference_pulls_hues_tints_greys_and_spares_vivid_colors():
    colors = ["#5f9ea0", "#a06a5a", "#1a1a1a", "#e8e8e8", "#f03010", "#3a8a2a"]  # 灰青、灰褐、黑、白、鲜红、绿
    out = G.grade(colors, [1] * 6, {"grade_ref": WARM, "grade_mix": 1.0})
    blue = _polar("#216caf")[2]
    assert abs(G._turn(blue, _polar(out["#5f9ea0"])[2])) < abs(G._turn(blue, _polar(colors[0])[2])) - 15
    assert _polar(out["#1a1a1a"])[1] > 0.012 and 240 < _polar(out["#1a1a1a"])[2] < 320  # 黑走藏蓝
    assert 50 < _polar(out["#e8e8e8"])[2] < 100 and _polar(out["#e8e8e8"])[1] > 0.03  # 白走奶油
    assert _polar(out["#f03010"])[1] > 0.8 * _polar("#f03010")[1]  # 鲜艳的不压灰
    assert abs(G._turn(_polar("#3a8a2a")[2], _polar(out["#3a8a2a"])[2])) < 40  # 参考里没有绿：叶子还是叶子
    # 参考图本身淡雅，才跟着淡下来
    muted = G.grade(colors, [1] * 6, {"grade_ref": "#c9b8a8,#8f9a94,#b98f82", "grade_mix": 1.0})
    assert _polar(muted["#f03010"])[1] < 0.7 * _polar(out["#f03010"])[1]


def test_palette_is_read_from_a_picture():
    want = ["#7d2e29", "#f09d74", "#25222f", "#216caf"]
    image = np.zeros((300, 400, 3), np.uint8)
    for color, box in zip(want, (np.s_[:, :], np.s_[:, 230:], np.s_[200:, :230], np.s_[20:60, 40:110])):
        image[box] = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    noisy = np.clip(image + np.random.default_rng(0).normal(0, 9, image.shape), 0, 255).astype(np.uint8)
    found = G.read_palette(noisy)
    assert found == G.read_palette(noisy)
    assert len(found) <= 6
    for color in want:  # 小而鲜艳的蓝也在
        assert min(G.contrast(color, c) for c in found) < 0.04, (color, found)
    assert G.contrast(found[0], want[1]) < 0.04 or G.contrast(found[0], want[0]) < 0.04
    raw = io.BytesIO()
    Image.fromarray(image).save(raw, "PNG")
    reply = asyncio.run(server.reference_palette(server.UploadFile(io.BytesIO(raw.getvalue()), filename="a.png")))
    assert reply["colors"] == G.read_palette(image)
    with pytest.raises(server.HTTPException):
        asyncio.run(server.reference_palette(server.UploadFile(io.BytesIO(b"nope"), filename="a.png")))


def test_draw_only_swaps_colors():
    """同一份场景：调不调色，色块、轮廓、线的形状逐字相同，只有颜色不同；色卡、底色一起换，缓存里的几何不被改到。"""
    from color_space import srgb_to_oklab

    image = np.full((160, 200, 3), (150, 158, 170), np.uint8)
    image[90:, :] = (128, 112, 92)
    image[40:130, 60:140] = (150, 96, 82)
    image[60:90, 80:110] = (40, 26, 30)
    lab = srgb_to_oklab(image.astype(np.float32) / 255.0)
    line = [{"id": 0, "closed": False, "width": 2.0, "commands": [{"op": "M", "p": [20, 90]}, {"op": "L", "p": [180, 90]}]}]
    scene = stage3.extract(lab, line, {"preset": "flat"}, display_size=(200, 160), source_key="grade-test", paths_key="p", source_rgb=image)
    plain = stage3.draw(scene, {"grade_vivid": 0})
    vivid = stage3.draw(scene, {"grade_vivid": 1})
    ref = stage3.draw(scene, {"grade_vivid": 0.7, "grade_ref": WARM, "grade_mix": 0.9})
    again = stage3.draw(scene, {"grade_vivid": 0})
    assert again["svg_text"] == plain["svg_text"]
    bare = [re.sub(r"#[0-9a-f]{6}", "#", item["svg_text"]) for item in (plain, vivid, ref)]
    assert bare[0] == bare[1] == bare[2]
    assert len({item["svg_text"] for item in (plain, vivid, ref)}) == 3
    for item in (plain, vivid, ref):
        used = set(re.findall(r'fill="(#[0-9a-f]{6})"', item["svg_text"]))
        assert used <= {swatch["hex"] for swatch in item["palette"]}
        assert item["illustration_stats"]["palette_hex"] == [swatch["hex"] for swatch in item["palette"]]


def test_gradients_lines_and_ground_follow_the_same_mapping():
    shapes = [{"fill": "#7a8794", "commands": [1]}, {"fill": "#9e8f7a", "gradient_id": 3, "gradient": ((0, 0), (9, 9), "#9e8f7a", "#c8bba8")}]
    lines = [{"hex": "#3a3026", "commands": [2]}]
    palette = [{"hex": "#7a8794", "ratio": 0.6}, {"hex": "#9e8f7a", "ratio": 0.4}]
    user = stage3.parse_params({"preset": "illustration", "grade_vivid": 1, "line_color_mode": "colored"})
    painted, ground, strokes, swatches = stage3._graded(shapes, "#9e8f7a", lines, palette, user)
    assert [item["fill"] for item in shapes] == ["#7a8794", "#9e8f7a"] and lines[0]["hex"] == "#3a3026"  # 传进来的没被改
    assert ground == painted[1]["fill"] == painted[1]["gradient"][2] == swatches[1]["hex"] != "#9e8f7a"
    assert painted[1]["gradient"][3] != "#c8bba8" and painted[1]["gradient"][:2] == ((0, 0), (9, 9))
    assert strokes[0]["hex"] != "#3a3026"
    # 黑线照旧是黑线
    black = stage3._graded(shapes, "#9e8f7a", [{"hex": "#000000"}], palette, {**user, "line_color_mode": "black"})
    assert black[2] == [{"hex": "#000000"}]
