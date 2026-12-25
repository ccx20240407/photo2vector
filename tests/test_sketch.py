"""照草稿画（S-9，stage3/sketch.py）：检查草稿、连线、对准、跟边、上色、分色，接进绘制层。小合成图，不碰模型。"""

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import parse_params
from stage3 import sketch as K

W, H = 480, 360
SKY, BALL, COAT, HAIR = (150, 190, 220), (205, 60, 50), (34, 32, 36), (30, 28, 32)


def _photo(noise=2.0):
    """天空里一个红球，下面一个黑头发、黑外套的人（两样东西同色、挨着），头发和外套之间看不出边。"""
    image = np.zeros((H, W, 3), np.uint8)
    image[:] = SKY
    cv2.circle(image, (130, 130), 62, BALL, -1, cv2.LINE_AA)
    cv2.rectangle(image, (300, 90), (420, 200), HAIR, -1)
    cv2.rectangle(image, (260, 200), (460, 359), COAT, -1)
    grain = np.random.default_rng(0).normal(0, noise, image.shape)
    return np.clip(image + grain, 0, 255).astype(np.uint8)


def _plan(ball=(130, 130, 62), **change):
    x, y, r = ball
    ring = [[x + r * np.cos(t), y + r * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
    things = [
        {"name": "天空", "color": "#96bedc", "fill": "flat", "kind": "straight", "polys": [[[0, 0], [W, 0], [W, H], [0, H]]]},
        {"name": "红球", "color": "#cd3c32", "fill": "flat", "kind": "smooth", "polys": [ring]},
        {"name": "人-外套", "color": "#222024", "fill": "flat", "kind": "straight", "polys": [[[260, 190], [460, 190], [460, 360], [260, 360]]]},
        {"name": "人-头发", "color": "#1e1c20", "fill": "flat", "kind": "straight", "polys": [[[300, 90], [420, 90], [420, 200], [300, 200]]]},
    ]
    return {"w": W, "h": H, "things": things, **change}


def _lab(image):
    return srgb_to_oklab(image.astype(np.float32) / 255.0)


@pytest.fixture(scope="module")
def scene():
    image = _photo()
    return stage3.extract(_lab(image), [], {"preset": "flat"}, display_size=(W, H), source_rgb=image)


def _drawn(scene, plan, **params):
    full = parse_params({"preset": "flat", "sketch": 1, **params})
    return stage3.draw({**scene, "sketch": K.check(plan)}, {key: full[key] for key in stage3.DRAW_KEYS})


def _at(out, x, y):
    return tuple(int(v) for v in out["previews"]["shapes"][y, x])


# ---------- 草稿的格式 ----------


def test_accepts_what_models_really_write():
    """前后带话、带 ``` 围栏、少一层括号、首尾重复的点、多余的字段，都认得。"""
    text = '好的，草稿如下：\n```json\n{"w": 100, "h": 80, "note": 1, "things": [{"name": " 杯子\\n", "color": "AABBCC", "polys": [[1,2],[50,2],[50,60],[1,2]]}]}\n```\n画完了。'
    plan = K.check(text)
    assert plan["things"] == [{"name": "杯子", "color": "#aabbcc", "fill": "flat", "kind": "smooth", "polys": [[[1.0, 2.0], [50.0, 2.0], [50.0, 60.0]]]}]
    assert K.check(plan) == plan and K.check(json.dumps(plan)) == plan


@pytest.mark.parametrize("given, said", [
    ("没有画", "JSON"), ('{"w": 10, "h": 10, "things": [', "JSON"), ({"w": 10, "h": 10}, "things"), ({"w": 0, "h": 10, "things": []}, "宽和高"),
    ({"w": 100, "h": 100, "things": []}, "形状"), ({"w": 100, "h": 100, "things": [{"name": "点", "polys": [[[1, 1], [2, 2]]]}]}, "形状"),
    ({"w": 100, "h": 100, "things": [{"polys": [[[1, 1], [9, 1], [5, 5]]]}] * 500}, "最多"),
])
def test_says_what_is_wrong(given, said):
    with pytest.raises(ValueError, match=said):
        K.check(given)


def test_untrusted_values_are_tamed():
    wild = {"w": 100, "h": 100, "things": [
        {"name": "a\x00b\u202e" + "长" * 90, "color": "red;}<script>", "fill": "??", "kind": 7, "polys": [[[1e30, 5], [float("nan"), 3], [40, -1e30], [30, 30], [True, 2]]]},
        "不是东西", {"name": "线", "kind": "line", "width": -5, "polys": [[[0, 0], [50, 50]]]}]}
    plan = K.check(wild)
    first, line = plan["things"]
    assert len(first["name"]) <= 24 and first["name"].isprintable() and first["color"] is None
    assert first["polys"] == [[[150.0, 5.0], [40.0, -50.0], [30.0, 30.0]]] and (first["fill"], first["kind"]) == ("flat", "smooth")
    assert line["width"] == 0.5


def test_layer_names_are_valid_and_unique():
    names = [{"name": n, "polys": [[[0, 0], [9, 0], [5, 9]]]} for n in ("脸", "脸", '"/><script>', "3 号车", "a b&c")]
    found = K.layer_names(K.check({"w": 10, "h": 10, "things": names}))
    assert found[:2] == ["脸", "脸-2"] and len(set(found)) == 5
    for name in found:
        ET.fromstring(f'<g id="{name}"/>')
        assert not name[0].isdigit()


# ---------- 连线 ----------


def test_curves_are_smooth_and_corners_stay():
    ring = [[50 + 40 * np.cos(t), 50 + 40 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    curve = K._through(np.array(ring), True)
    assert np.abs(np.hypot(*(curve - 50).T) - 40).max() < 1.5  # 八个点就是一个圆
    leaf = np.array([[10, 50], [40, 30], [70, 30], [100, 50], [70, 70], [40, 70]], float)
    curve = K._through(leaf, True)
    step = np.roll(curve, -1, axis=0) - curve
    way = np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    turn = np.abs((way - np.roll(way, 1) + 180) % 360 - 180)
    tips = np.minimum(*(np.abs(curve - tip).sum(axis=1) for tip in ([10, 50], [100, 50]))) < 1e-6
    assert tips.sum() == 2 and turn[tips].min() > 90 and turn[~tips].max() < 20  # 叶子的两头是尖的，别处是顺的


def test_four_points_make_an_ellipse_and_two_make_a_brush_stroke():
    plan = K.check({"w": 200, "h": 200, "things": [
        {"name": "盘子", "kind": "ellipse", "polys": [[[100, 60], [160, 100], [100, 140], [40, 100]]]},
        {"name": "眉毛", "kind": "line", "width": 10, "polys": [[[40, 180], [100, 170]]]}]})
    plate, brow = K._trace(plan, (200, 200))
    x, y = ((plate["curve"] + 0.5 - 100) / [60, 40]).T
    assert np.abs(np.hypot(x, y) - 1).max() < 0.01
    mask = K._cover([{"curve": np.array([[0, 0], [199, 0], [199, 199], [0, 199]], float)}, brow], (200, 200)) == 1
    width = mask.sum(axis=0)[45:96]
    assert 8 <= width.max() <= 12 and width[0] < 0.8 * width.max()  # 两头收细


# ---------- 对准、跟边 ----------


def test_outline_moves_onto_the_real_edge_and_stays_round():
    lab = cv2.GaussianBlur(_lab(_photo()), (0, 0), 1.0)
    shapes = K._trace(K.check(_plan(ball=(137, 125, 56))), (W, H))
    before, after = shapes[1]["curve"], K._fit(shapes, lab, 1.0)[1]["curve"]
    off = lambda curve: np.abs(np.hypot(*(curve + 0.5 - [130, 130]).T) - 62)
    assert off(before).max() > 12 and off(after).mean() < 1.5 and off(after).max() < 5
    step = np.roll(after, -1, axis=0) - after
    turn = np.diff(np.unwrap(np.arctan2(step[:, 1], step[:, 0])))
    assert turn.min() > -0.12  # 没有跟着噪点来回拐
    assert np.array_equal(K._fit(shapes, lab, 0.0)[1]["curve"], before)


def test_where_nothing_can_be_seen_the_sketch_is_kept():
    """头发和外套一样黑：之间的边照片上没有，草稿画在哪就是哪；外面的边照样对准。"""
    lab = cv2.GaussianBlur(_lab(_photo()), (0, 0), 1.0)
    plan = _plan()
    plan["things"][3]["polys"] = [[[306, 95], [414, 95], [414, 215], [306, 215]]]
    curve = K._fit(K._trace(K.check(plan), (W, H)), lab, 1.0)[3]["curve"]
    assert abs(curve[:, 1].max() - 214.5) < 2.5  # 下沿没有依据，不动
    assert abs(curve[:, 1].min() - 89.5) < 2.0 and abs(curve[:, 0].min() - 299.5) < 2.0 and abs(curve[:, 0].max() - 420) < 2.0


def test_a_missed_part_with_a_clear_edge_goes_back_to_its_owner():
    """草稿把一半的球划给了天空：球是一块匀的红色，外面的边清清楚楚，整截还给球。"""
    lab = cv2.GaussianBlur(_lab(_photo()), (0, 0), 1.0)
    owner = np.zeros((H, W), np.int64)
    yy, xx = np.mgrid[:H, :W]
    ball = np.hypot(xx - 130, yy - 130) <= 62
    owner[ball & (xx < 160)] = 1
    plan = K.check(_plan())
    fixed = K._follow(owner, ball.astype(np.int64), lab, plan, 1.0)
    assert (fixed == 1)[ball].mean() > 0.99 and (fixed == 1)[~ball].mean() < 0.01
    assert np.array_equal(K._follow(owner, ball.astype(np.int64), lab, plan, 0.0), owner)


def test_two_things_of_one_colour_are_not_joined():
    """头发和外套在原来的分区里是一整块黑：中间那一刀只有草稿知道，要留着。"""
    lab = cv2.GaussianBlur(_lab(_photo()), (0, 0), 1.0)
    yy, xx = np.mgrid[:H, :W]
    hair, coat = (yy >= 90) & (yy < 200) & (xx >= 300) & (xx <= 420), (yy >= 200) & (xx >= 260) & (xx <= 460)
    owner = np.where(hair, 3, np.where(coat, 2, 0))
    fixed = K._follow(owner, (hair | coat).astype(np.int64), lab, K.check(_plan()), 1.0)
    assert (fixed == 3)[hair].mean() > 0.98 and (fixed == 2)[coat].mean() > 0.98


# ---------- 接进绘制层 ----------


def test_things_become_named_layers_in_order(scene):
    out = _drawn(scene, _plan())
    root = ET.fromstring(out["svg_text"])
    layers = [node.attrib["id"] for node in root if node.attrib["id"] in ("天空", "红球", "人-外套", "人-头发")]
    assert layers == ["天空", "红球", "人-外套", "人-头发"]  # 从最远到最近
    r, g, b = _at(out, 130, 130)
    assert r > 150 and g < 110 and b < 110
    full = parse_params({"preset": "flat"})
    assert len(out["palette"]) <= int(full["pal_colors"]) + int(full["pal_detail_colors"]) < 24


def test_black_hair_is_told_from_the_black_coat(scene):
    """原来的画法把两样黑的涂成一块；照草稿画，看得出是两样东西。"""
    plain = stage3.draw(scene, {key: parse_params({"preset": "flat"})[key] for key in stage3.DRAW_KEYS})
    assert np.abs(np.subtract(_at(plain, 360, 140), _at(plain, 360, 280))).max() <= 3
    out = _drawn(scene, _plan())
    hair, coat = (np.array([[_at(out, x, y)]], np.float32) / 255.0 for x, y in ((360, 140), (360, 280)))
    gap = srgb_to_oklab(hair)[0, 0] - srgb_to_oklab(coat)[0, 0]
    assert np.linalg.norm(gap) >= 0.03 and np.hypot(*gap[1:]) < 0.02  # 只差深浅，不换色味


def test_off_or_without_a_sketch_nothing_changes(scene):
    keys = stage3.DRAW_KEYS
    base = parse_params({"preset": "flat"})
    want = stage3.draw(scene, {key: base[key] for key in keys})["svg_text"]
    on = parse_params({"preset": "flat", "sketch": 1})
    assert stage3.draw(scene, {key: on[key] for key in keys})["svg_text"] == want  # 场景里没有草稿
    assert stage3.draw({**scene, "sketch": K.check(_plan())}, {key: base[key] for key in keys})["svg_text"] == want  # 有草稿、没打开


def test_reference_inks_lines_and_repeatability(scene):
    style = "#7d2d28:42.0,#f29e74:33.0,#21202d:15.0,#0c6dc0:5.0,#f7ce97:5.0;straight=0.20;line=0.0030"
    out = _drawn(scene, _plan(), ink_ref=style)
    fills = {item["hex"].lower() for item in out["palette"]}
    assert fills <= {"#7d2d28", "#f29e74", "#21202d", "#0c6dc0", "#f7ce97"}
    assert out["illustration_stats"]["stroke_paths"] > 0  # 参考图描线，这里也描
    assert out["svg_text"] == _drawn(scene, _plan(), ink_ref=style)["svg_text"]


def test_sketch_survives_the_scene_file(scene, tmp_path):
    whole = {**scene, "sketch": K.check(_plan())}
    stage3.save_scene(whole, tmp_path / "s.npz")
    again = stage3.load_scene(tmp_path / "s.npz")
    assert again["sketch"] == whole["sketch"]


# ---------- 里面怎么分、颜色 ----------


def test_auto_keeps_clear_inner_shapes_and_joins_vague_ones():
    """草稿没写到的东西不丢：外套上的白口袋边缘清楚，留着；从亮到暗慢慢过渡的几块并起来重切。"""
    lab = np.zeros((200, 200, 3), np.float32)
    lab[..., 0] = np.linspace(0.62, 0.34, 200)[None]
    lab[..., 1:] = (-0.05, 0.04)
    cells = np.repeat(np.arange(200)[None] // 40, 200, axis=0).astype(np.int64)
    lab[40:80, 120:160], cells[40:80, 120:160] = (0.92, 0.0, 0.01), 9
    lab += np.random.default_rng(0).normal(0, 0.004, lab.shape).astype(np.float32)
    mask = np.ones(cells.shape, bool)
    parts, spots = K._sorted_out(mask, lab, cells, K._clearness(cells, lab), 200, 0.0)
    pocket = np.unique(parts[45:75, 125:155])
    assert len(pocket) == 1 and (parts == pocket[0]).sum() == pytest.approx(1600, abs=80)
    assert 2 <= len(np.unique(parts)) <= 4  # 口袋，加上重切出来的两三片
    others = [int(k) for k in np.unique(parts) if k != pocket[0]]
    assert len({int(spots[k]) for k in others}) == 1 and spots[pocket[0]] != spots[others[0]]  # 几片明暗是同一处，口袋是另一处
    kin = np.array([0, *spots[1:]])
    kinds = {(b["a"] == pocket[0]) | (b["b"] == pocket[0]): b["type"] for b in K._boundaries(parts, np.zeros(len(spots), int), kin)}
    assert kinds == {True: "material", False: "shadow"}


def test_a_few_new_colours_and_never_too_many():
    """十块一样的灰排成一排：分色之后挨着的都分得开，总数不超过上限，不挨着的可以同色。"""
    count = 10
    labels = np.repeat(np.arange(count)[None] , 40, axis=0).repeat(30, axis=1)
    fill = np.tile([0.5, 0.0, 0.0], (count, 1)).astype(np.float32)
    source = {"fill": fill, "thing": np.arange(count), "extraction": {"boundaries": K._boundaries(labels, np.arange(count))}}
    designed = {"fill": fill, "area": np.full(count, 1200.0), "hex": ["#777777"] * count}
    out = K.set_apart(designed, source, 4)
    light = out["fill"][:, 0]
    assert np.abs(np.diff(light)).min() > 0.02 and len({*out["hex"]}) <= 4
    assert np.abs(out["fill"][:, 1:]).max() < 0.01


def test_fixed_shapes_are_drawn_as_given():
    lab = cv2.GaussianBlur(_lab(_photo()), (0, 0), 1.0)
    plan = _plan()
    ring = [[130 + 40 * np.cos(t), 130 + 40 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)]
    plan["things"].append({"name": "眼睛", "kind": "fixed", "polys": [ring]})
    shapes = K._trace(K.check(plan), (W, H))
    assert np.array_equal(K._fit(shapes, lab, 1.0)[-1]["curve"], shapes[-1]["curve"])


def test_a_colour_merged_across_hues_goes_back():
    """配色把一小块灰的并成了粉的：分色时要回到灰的，旁边真是粉的那块不动。"""
    labels = np.repeat(np.arange(3)[None], 40, axis=0).repeat(30, axis=1)
    own = np.array([[0.75, 0.06, 0.0], [0.72, 0.0, 0.01], [0.45, -0.04, -0.09]], np.float32)
    source = {"fill": own, "thing": np.arange(3), "extraction": {"boundaries": K._boundaries(labels, np.arange(3))}}
    given = own.copy()
    given[1] = given[0]
    designed = {"fill": given, "area": np.full(3, 1200.0), "hex": ["#d9a0b0", "#d9a0b0", "#2f6fa0"]}
    out = K.set_apart(designed, source, 4)
    assert np.hypot(*out["fill"][1, 1:]) < 0.02 and out["hex"][0] == "#d9a0b0" and out["hex"][2] == "#2f6fa0"
    tight = K.set_apart(designed, source, 2)  # 一种都不许加：从现成的里挑，不报错
    assert len({*tight["hex"]}) <= 2
