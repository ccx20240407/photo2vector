"""重点区域（F-3）：窗口、接缝、标签图上切开、颜色对齐、裁线，以及整条流程。"""

import math
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

import closeup
import stage3
from stage3 import focus, redraw

GREY = (0.70, 0.0, 0.0)
DARK = (0.25, 0.0, 0.0)
SKIN = (0.75, 0.05, 0.05)
BLUE = (0.55, -0.03, -0.12)


# ---------- 窗口 ----------


def test_plan_pads_box_and_limits_zoom():
    (item,) = focus.plan([(0.4, 0.4, 0.6, 0.5)], (1000, 1000))
    assert np.allclose(item["window"], (0.34, 0.37, 0.66, 0.53))
    assert item["zoom"] == pytest.approx(1000 / 320)
    (small,) = focus.plan([(0.45, 0.45, 0.55, 0.55)], (1000, 1000))
    assert small["zoom"] == 4.0
    assert focus.plan([(0.45, 0.45, 0.55, 0.55)], (1000, 1000), zoom_max=2.0)[0]["zoom"] == 2.0


def test_plan_clips_reorders_and_drops_useless_boxes():
    (edge,) = focus.plan([(0.3, 0.2, 0.0, -0.5)], (1000, 1000))
    assert edge["box"] == (0.0, 0.0, 0.3, 0.2) and edge["window"][:2] == (0.0, 0.0)
    assert focus.plan([(0.0, 0.0, 1.0, 1.0)], (1000, 1000)) == []  # 框住全图：放大不出东西
    assert focus.plan([(0.5, 0.5, 0.505, 0.6)], (1000, 1000)) == []  # 细得没有意义
    assert focus.plan([(0.1, float("nan"), 0.3, 0.3), ("a", 0, 1, 1), (0.1, 0.2)], (1000, 1000)) == []
    assert focus.plan(None, (1000, 1000)) == []
    many = [(0.1, 0.1, 0.2, 0.2)] * (focus.MAX_WINDOWS + 3)
    assert len(focus.plan(many, (1000, 1000))) == focus.MAX_WINDOWS


# ---------- 接缝 ----------


def _photo_with_dot():
    photo = np.full((120, 160, 3), SKIN, np.float32)
    cv2.circle(photo, (80, 60), 6, DARK, -1)
    return photo


BOX = (0.35, 0.3, 0.65, 0.7)
WINDOW = (0.26, 0.18, 0.74, 0.82)


def _window_view(image, size=(308, 308)):
    return focus.to_local(image, WINDOW, size, nearest=True)


def test_seam_takes_the_feature_only_where_the_closeup_is_closer_to_the_photo():
    photo = _photo_with_dot()
    canvas = np.full_like(photo, SKIN)  # 全图把小圆点抹掉了
    dot = (_window_view(photo)[..., 0] < 0.5).astype(np.int32)
    mask, gain = focus._seam(canvas, _partition(dot, [SKIN, DARK]), photo, BOX, WINDOW)
    assert mask[60, 80] and gain > focus._PIECE_GAIN
    outside = ~focus._window_mask(WINDOW, (160, 120))
    assert not mask[outside].any()
    # 反过来：局部没有、全图有，就什么也不搬
    assert focus._seam(photo, _partition(np.zeros_like(dot), [SKIN]), photo, BOX, WINDOW) is None


def test_seam_returns_nothing_when_both_versions_agree():
    photo = _photo_with_dot()
    dot = (_window_view(photo)[..., 0] < 0.5).astype(np.int32)
    assert focus._seam(photo, _partition(dot, [SKIN, DARK]), photo, BOX, WINDOW) is None


def test_seam_hugs_the_feature_and_leaves_the_surface_around_it_alone():
    """伸出窗口的面（天空）局部的颜色更准也不搬：最后反正要改成窗外的颜色，搬过来只会多出一块补丁。"""
    sky, light, deep = (0.50, -0.02, -0.10), (0.53, -0.02, -0.10), (0.47, -0.02, -0.10)
    photo = np.full((120, 160, 3), sky, np.float32)
    cv2.circle(photo, (80, 60), 7, (0.8, 0.0, 0.05), -1)
    canvas = np.full((120, 160, 3), deep, np.float32)
    canvas[60:] = light  # 全图把天空分成两档，火箭头没有分出来
    dot = (_window_view(photo)[..., 0] > 0.6).astype(np.int32)
    mask, _gain = focus._seam(canvas, _partition(dot, [sky, (0.8, 0.0, 0.05)]), photo, BOX, WINDOW)
    truth = photo[..., 0] > 0.6
    assert mask[truth].mean() > 0.9
    assert mask.sum() < 1.8 * truth.sum()


def test_seam_does_not_cut_through_a_flat_object():
    """一个平涂的东西（泡泡）只有顶上一截局部更准，往下是柔和的过渡：不许把顶上切给局部，凭空多出一条边。"""
    ball, tint = np.array((0.66, 0.02, -0.05)), np.array((0.66, 0.05, 0.00))
    yy, xx = np.mgrid[:120, :160]
    disc = np.hypot(xx - 80, yy - 60) <= 16
    canvas = np.full((120, 160, 3), DARK, np.float32)
    canvas[disc] = ball
    photo = canvas.copy()
    toward = 0.8 * np.clip((56 - yy) / 12.0, 0.0, 1.0)[..., None]
    photo[disc] = (ball + toward * (tint - ball))[disc]
    inside = (_window_view(disc.astype(np.float32)) > 0.5).astype(np.int32)
    found = focus._seam(canvas, _partition(inside, [DARK, tuple(tint)]), photo, BOX, WINDOW)
    share = 0.0 if found is None else found[0][disc].mean()
    assert share < 0.05 or share > 0.95


def test_seams_hands_later_windows_the_composite():
    photo = _photo_with_dot()
    labels = np.zeros((120, 160), np.int32)
    plain = _partition(labels, [SKIN])
    local = _window_view(photo)
    part = _partition((local[..., 0] < 0.5).astype(np.int32), [SKIN, DARK])
    window = {"box": BOX, "window": WINDOW}
    first, second = focus.seams(plain, [window, dict(window)], [part, part], photo)
    assert first is not None and first[0][60, 80]
    # 第一个窗口已经把圆点并进画面，第二个一样的窗口至多补几个重采样留下的边缘像素
    assert second is None or second[0].sum() < 0.35 * first[0].sum()


# ---------- 标签图上切开 ----------


def _partition(labels, colors, kinds=None, materials=None):
    from stage3.edge_routing import lab_to_hex
    from stage3.material import _pair_lengths

    count = len(colors)
    fill = np.asarray(colors, np.float32)
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    hexes = [lab_to_hex(color) for color in fill]
    regions = [{"id": i, "kind": (kinds or ["material"] * count)[i], "material": (materials or list(range(count)))[i],
                "area": float(area[i])} for i in range(count)]
    boundaries = [{"a": a, "b": b, "type": "material", "length": n, "lined": True} for (a, b), n in _pair_lengths(labels).items()]
    return {
        "labels": labels.astype(np.int32), "fill": fill, "mean": fill.copy(), "area": area, "saliency": np.full(count, 0.6, np.float32),
        "chroma": np.hypot(fill[:, 1], fill[:, 2]), "hex": hexes, "palette": focus.palette_shares(hexes, area), "region_count": count,
        "previews": {}, "basins": count, "extraction": {"regions": regions, "boundaries": boundaries, "materials": count, "shade_parts": 0},
    }


def test_regroup_keeps_metadata_and_marks_the_seam():
    labels = np.repeat(np.array([[0, 0, 1, 1]]), 4, axis=0)
    part = _partition(labels, [GREY, DARK], kinds=["material", "shade"], materials=[0, 0])
    split = np.repeat(np.array([[0, 2, 1, 1]]), 4, axis=0)  # 区域 0 切成两块
    out = focus.regroup(part, split, np.array([0, 1, 0]), below=np.array([False, False, True]))
    assert out["hex"] == [part["hex"][0], part["hex"][1], part["hex"][0]]
    assert out["area"].tolist() == [4, 8, 4]
    kinds = {(b["a"], b["b"]): b["type"] for b in out["extraction"]["boundaries"]}
    assert kinds == {(0, 2): "shadow", (1, 2): "material"}
    info = {r["id"]: r for r in out["extraction"]["regions"]}
    assert info[1]["material"] == 0 and info[2]["material"] == 2  # 阴影仍跟同一侧的受光部


def test_carve_main_fills_the_hole_and_drops_misplaced_slivers():
    labels = np.zeros((600, 800), np.int32)
    labels[130:470, 200:600] = 1  # 粗分区的物体，比真实的大三像素
    labels[:, 700:] = 2
    part = _partition(labels, [GREY, SKIN, BLUE])
    hole = np.zeros(labels.shape, bool)
    hole[133:467, 203:597] = True
    window = {"mask": hole, "window": (0.1, 0.1, 0.9, 0.9), "box": (0.2, 0.2, 0.8, 0.8)}
    # 局部说：洞外就是背景
    truth = np.full((*labels.shape, 3), GREY, np.float32)
    truth[hole] = SKIN
    flat = focus.to_local(truth, window["window"], (960, 720), nearest=True)
    out = focus.carve_main(part, [window], [flat])
    assert set(out["hex"]) == {part["hex"][0], part["hex"][2]}  # 物体整个让出来，边上的薄片也没留
    assert out["labels"].shape == labels.shape and out["area"].sum() == labels.size
    # 局部说这圈薄片本来就是物体的颜色：不动
    kept = focus.carve_main(part, [window], [np.full((720, 960, 3), SKIN, np.float32)])
    assert part["hex"][1] in kept["hex"]
    # 没有洞：原样返回
    assert focus.carve_main(part, [{**window, "mask": np.zeros_like(hole)}], [flat]) is part


def test_carve_main_keeps_a_long_thin_thing_that_leaves_the_hole():
    labels = np.zeros((600, 800), np.int32)
    labels[298:302, 100:740] = 1  # 一根穿过洞的细杆
    part = _partition(labels, [GREY, DARK])
    hole = np.zeros(labels.shape, bool)
    hole[200:400, 250:450] = True
    window = {"mask": hole, "window": (0.2, 0.2, 0.7, 0.8), "box": (0.3, 0.3, 0.6, 0.7)}
    out = focus.carve_main(part, [window], [np.full((90, 90, 3), GREY, np.float32)])
    assert out["hex"][out["labels"][300, 700]] == part["hex"][1]


def _local_case():
    """局部：背景（跨过接缝）上一个圆，圆里两只小眼睛。"""
    labels = np.zeros((200, 200), np.int32)
    cv2.circle(labels_u8 := np.zeros(labels.shape, np.uint8), (100, 100), 50, 1, -1)
    cv2.circle(labels_u8, (82, 90), 7, 2, -1)
    cv2.circle(labels_u8, (118, 90), 7, 2, -1)
    part = _partition(labels_u8.astype(np.int32), [GREY, SKIN, DARK])
    main_mask = np.zeros((100, 100), np.uint8)
    cv2.circle(main_mask, (50, 50), 32, 1, -1)  # 归局部的部分比圆大一圈：接缝在背景里
    item = {"mask": main_mask > 0, "window": (0.1, 0.1, 0.9, 0.9), "box": (0.2, 0.2, 0.8, 0.8), "zoom": 2.0,
            "scene": {"size": {"width": 200, "height": 200}}}
    return part, item


def test_cut_local_splits_crossing_regions_and_flags_the_outside():
    part, item = _local_case()
    cut = focus.cut_local(part, item)
    below = cut["below"]
    assert cut["area"].sum() == part["labels"].size
    inside = focus.inside_mask(item, (200, 200))
    assert not below[cut["labels"][inside]].any() and below[cut["labels"][~inside]].all()
    # 背景切成内外两块，来源相同；圆和眼睛整个在里面
    sources = cut["source"]
    assert set(sources[below].tolist()) == {0} and set(sources[~below].tolist()) == {0, 1, 2}


def test_align_colors_makes_the_seam_disappear_without_merging_neighbours():
    part, item = _local_case()
    cut = focus.cut_local(part, item)
    near_grey = np.array([0.73, 0.005, 0.0])  # 全图的背景色略有不同
    near_skin = np.array(SKIN) + 0.01
    palette = {"#aaaaaa": near_grey, "#ccbbaa": near_skin}
    around = np.zeros(cut["labels"].shape, np.int64)  # 洞外到处是第一种颜色
    out, faced = focus.align_colors(cut, around, palette)
    by_source = {int(s): k for k, s in enumerate(cut["source"]) if not cut["below"][k]}
    assert out["hex"][by_source[0]] == "#aaaaaa" and faced == {by_source[0]: "#aaaaaa"}
    assert out["hex"][by_source[1]] == "#ccbbaa"  # 与全图调色盘里的颜色很近，也用它
    assert out["hex"][by_source[2]] == part["hex"][2]  # 眼睛离哪种都远，不动
    # 两块相邻、原来分得清的，不许都变成同一种颜色
    close = np.array([0.725, 0.025, 0.025])
    out, _ = focus.align_colors(cut, around, {"#c0b0a0": close})
    assert out["hex"][by_source[0]] != out["hex"][by_source[1]]


def test_same_surface_follows_the_picture_further_when_redrawing():
    """重绘时全图的天空并成了一块，窗口里的天可能浅一档：跨过接缝的同一个面仍改用洞外的颜色，脸旁边才不会露出一个方块。"""
    part, item = _local_case()
    cut = focus.cut_local(part, item)
    palette = {"#8f9fb0": np.array(GREY) - (0.14, 0.0, 0.0)}
    around = np.zeros(cut["labels"].shape, np.int64)
    ground = next(k for k, s in enumerate(cut["source"]) if s == 0 and not cut["below"][k])
    assert focus.align_colors(cut, around, palette)[0]["hex"][ground] == part["hex"][0]
    assert focus.align_colors(cut, around, palette, loose=True)[0]["hex"][ground] == "#8f9fb0"
    # 深浅可以差一档，色味不行：皮肤不改用头发的灰
    skin = next(k for k, s in enumerate(cut["source"]) if s == 1 and not cut["below"][k])
    greyer = {"#b2b2b2": np.array(GREY), "#a29080": np.array(SKIN) - (0.0, 0.015, 0.010)}
    assert focus.align_colors(cut, around, greyer)[0]["hex"][skin] == "#a29080"
    assert focus.align_colors(cut, around, greyer, loose=True)[0]["hex"][skin] == part["hex"][1]


# ---------- 总色数 ----------


def _canvas(colors, widths, height=60):
    """竖条拼成的画面：每条一种颜色。"""
    labels = np.tile(np.repeat(np.arange(len(widths)), widths), (height, 1)).astype(np.int32)
    fill = np.asarray(colors, np.float32)
    return focus.Canvas({"labels": labels, "fill": fill, "hex": [f"#{k:06x}" for k in range(len(widths))],
                         "area": np.bincount(labels.ravel()).astype(np.float64)})


def test_limit_caps_the_number_of_colours_and_keeps_the_rest():
    rng = np.random.default_rng(0)
    canvas = _canvas(rng.uniform((0.2, -0.1, -0.1), (0.9, 0.1, 0.1), (30, 3)), rng.integers(6, 30, 30))
    assert canvas.limit(30, []) == {}
    before = {item["hex"] for item in canvas.shares()}
    moved = canvas.limit(12, [])
    left = {item["hex"] for item in canvas.shares()}
    assert len(left) == 12
    assert set(moved.values()) <= left and not set(moved) & left
    assert before - set(moved) == left - set(moved.values())  # 没并的颜色原样不动


def test_limit_gives_up_a_shade_before_changing_a_hue():
    """粉背心的受光、暗部挨着，画面别处有顶橙红的帽子：少一种颜色时暗部并进受光，不借帽子的颜色。"""
    lit, dark, cap = (0.70, 0.135, 0.015), (0.62, 0.125, 0.030), (0.61, 0.135, 0.085)
    canvas = _canvas([lit, dark, (0.55, -0.03, -0.12), cap], [60, 30, 60, 40])
    moved = canvas.limit(3, [])
    assert set(moved) == {"#000000", "#000001"} and len(set(moved.values())) == 1  # 两边各让一步，帽子和蓝天不动


def test_limit_keeps_touching_things_apart():
    """米白的手挨着浅蓝的天，别处有两种差不多的灰：先并两种灰。"""
    canvas = _canvas([(0.85, -0.004, -0.035), (0.90, 0.014, 0.017), (0.40, 0.0, 0.0), (0.60, 0.1, 0.1), (0.47, 0.0, 0.0)],
                     [80, 12, 60, 30, 60])
    moved = canvas.limit(4, [])
    assert set(moved) == {"#000002", "#000004"} and len(set(moved.values())) == 1


def test_limit_can_be_told_to_spare_a_small_vivid_accent():
    """奶昔上的一小颗樱桃：按面积算，它最先被并进粉色；说好鲜艳的小块算大一点，就先并两种差不多的褐色。"""
    pink, cherry, brown, tan = (0.66, 0.115, 0.045), (0.50, 0.150, 0.085), (0.45, 0.030, 0.050), (0.495, 0.030, 0.052)
    colors, widths = [pink, (0.5, -0.03, -0.1), cherry, brown, (0.9, 0.0, 0.0), tan], [120, 200, 1, 90, 300, 90]
    assert "#000002" in _canvas(colors, widths).limit(5, [])
    assert set(_canvas(colors, widths).limit(5, [], accent=0.004)) == {"#000003", "#000005"}


# ---------- 裁线 ----------


def _length(commands):
    from stage3.outline import _flatten, _length as total

    return total(_flatten(commands, 0.5))


def _left_half(points):
    return np.asarray(points)[:, 0] < 50.0


def test_clip_path_splits_lines_and_curves_without_changing_their_shape():
    line = [{"op": "M", "p": [0, 10]}, {"op": "L", "p": [100, 10]}]
    ((left, closed),) = focus.clip_path(line, _left_half, True)
    ((right, _),) = focus.clip_path(line, _left_half, False)
    assert not closed and left[-1]["p"][0] == pytest.approx(50, abs=0.05) == right[0]["p"][0]
    curve = [{"op": "M", "p": [0, 0]}, {"op": "C", "h1": [30, 60], "h2": [70, 60], "p": [100, 0]}]
    parts = focus.clip_path(curve, _left_half, True) + focus.clip_path(curve, _left_half, False)
    assert sum(_length(cmds) for cmds, _ in parts) == pytest.approx(_length(curve), rel=1e-3)
    assert parts[0][0][-1]["p"][1] == pytest.approx(45, abs=0.1)  # 曲线在 t = 0.5 处的高度


def test_clip_path_keeps_whole_paths_and_rejoins_closed_loops():
    square = [{"op": "M", "p": [40, 0]}, {"op": "L", "p": [80, 0]}, {"op": "L", "p": [80, 40]}, {"op": "L", "p": [20, 40]},
              {"op": "L", "p": [20, 0]}, {"op": "Z"}]
    assert focus.clip_path(square, lambda p: np.ones(len(p), bool), True) == [(square, True)]
    assert focus.clip_path(square, lambda p: np.zeros(len(p), bool), True) == []
    ((loop, closed),) = focus.clip_path(square, _left_half, True)  # 起点在留下的那一半里：头尾接成一条
    assert not closed and loop[0]["p"][0] == pytest.approx(50, abs=0.05) and loop[-1]["p"][0] == pytest.approx(50, abs=0.05)
    assert focus.clip_path([{"op": "M", "p": [48, 0]}, {"op": "L", "p": [60, 0]}], _left_half, True, min_len=5.0) == []


def test_mask_test_grows_and_shrinks():
    mask = np.zeros((100, 100), bool)
    mask[30:70, 30:70] = True
    points = np.array([[56.0, 100.0], [64.0, 100.0]])  # 掩码左边界在显示坐标 60
    assert focus.mask_test(mask, (200, 200))(points).tolist() == [False, True]
    assert focus.mask_test(mask, (200, 200), 6.0)(points).tolist() == [True, True]
    assert focus.mask_test(mask, (200, 200), -6.0)(points).tolist() == [False, False]


# ---------- 整条流程 ----------


def _portrait(width=360, height=300):
    """一张小脸在大背景里：脸宽约画面的六分之一，眼睛、嘴只有几个像素，全图的参数看不见它们。"""
    big = np.full((height * 3, width * 3, 3), (150, 175, 200), np.uint8)
    cv2.rectangle(big, (0, 700), (1080, 900), (90, 110, 80), -1)
    cv2.ellipse(big, (540, 420), (100, 125), 0, 0, 360, (60, 40, 30), -1, cv2.LINE_AA)
    cv2.ellipse(big, (540, 440), (78, 98), 0, 0, 360, (232, 190, 165), -1, cv2.LINE_AA)
    for x in (508, 572):
        cv2.ellipse(big, (x, 425), (15, 8), 0, 0, 360, (45, 35, 40), -1, cv2.LINE_AA)
    cv2.ellipse(big, (540, 495), (24, 8), 0, 0, 360, (175, 50, 55), -1, cv2.LINE_AA)
    return cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)


FACE = [(0.39, 0.29, 0.61, 0.62)]


@pytest.fixture(scope="module")
def portrait():
    from pipeline import get_diagnosis, run_phase1
    from stage2 import vectorize

    rgb = _portrait()
    token = "test-focus"
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    size = (result.ink.shape[1], result.ink.shape[0])
    vector = vectorize(result.ink, result.oklab, source_key=token, display_size=size)

    def extract(params):
        return stage3.extract(result.oklab, vector["vector_data"]["paths"], params, display_size=size, source_key=token, paths_key="d",
                              w_tex=diag.get("w_tex_256"), energy_norm=result.energy_norm, source_rgb=rgb)

    params = {"preset": "flat"}
    scene = extract(params)
    return {"rgb": rgb, "scene": scene, "focus": closeup.add_focus(scene, rgb, FACE, params, zoom_max=3.0), "params": params, "extract": extract}


def _render(svg, width):
    from metrics import render

    native = render.svg_size(svg)
    return render.render(svg, (width, round(width * native[1] / native[0]))).astype(np.int32)


def test_focus_brings_back_small_features(portrait):
    plain, close = stage3.draw(portrait["scene"]), stage3.draw(portrait["focus"])
    photo = portrait["rgb"].astype(np.int32)
    before, after = (_render(out["svg_text"], photo.shape[1]) for out in (plain, close))
    # 眼睛、嘴所在的几块：放大之后离原图近得多
    miss = {}
    for name, image in (("before", before), ("after", after)):
        miss[name] = np.mean([np.abs(image[y - 2 : y + 3, x - 4 : x + 5] - photo[y - 2 : y + 3, x - 4 : x + 5]).mean()
                              for x, y in ((169, 142), (191, 142), (180, 165))])
    assert miss["after"] < 0.6 * miss["before"]
    # 框外不变
    far = np.s_[:60, :]
    assert np.abs(before[far] - after[far]).max() <= 2


def test_outlines_loosen_with_the_zoom(portrait, monkeypatch):
    """窗口里的容差跟着放大倍数走（最多 EASE 倍）：缩回全图时轮廓不比别处碎；提得再高也不超过参数的上限。"""
    asked = []
    real = stage3.draw_params
    inner = {id(item["scene"]): float(item["zoom"]) for item in portrait["focus"]["focus"]}

    def spy(scene, params=None):
        if id(scene) in inner:
            asked.append((inner[id(scene)], params["geo_ease"]))
        return real(scene, params)

    monkeypatch.setattr(stage3, "draw_params", spy)
    stage3.draw(portrait["focus"], {"geo_ease": 0.8})
    stage3.draw(portrait["focus"], {"geo_ease": 1.9})
    (zoom, first), (_zoom, second) = asked
    assert first == pytest.approx(0.8 * min(zoom, focus.EASE)) and first > 0.8
    assert second == 2.0


def test_windows_gather_patches_more_gently(portrait, monkeypatch):
    """重点框里是特意留细节的地方：收碎斑的力度打折，全图照给的来；关掉时窗口里也关。"""
    asked = []
    real = redraw._settle
    monkeypatch.setattr(redraw, "_settle", lambda canvas, labels, lab, amount: asked.append(amount) or real(canvas, labels, lab, amount))
    stage3.draw(portrait["focus"], {"gen_spots": 0.8, "palette_mode": "design"})
    assert sorted(set(asked)) == pytest.approx([0.8 * redraw.FOCUS_SPOTS, 0.8])
    asked.clear()
    stage3.draw(portrait["focus"], {"gen_spots": 0.0, "palette_mode": "design"})
    assert not asked


def test_focus_output_is_clean_vector_structure(portrait):
    out = stage3.draw(portrait["focus"])
    root = ET.fromstring(out["svg_text"])
    groups = {node.get("id"): node for node in root}
    assert "fg-focus-1-shapes" in groups and len(groups["fg-focus-1-shapes"]) >= 3
    assert "clip" not in out["svg_text"].lower()  # 真正切开，不靠裁剪路径
    ids = re.findall(r'\bid="([^"]+)"', out["svg_text"])
    assert len(ids) == len(set(ids))
    stats = out["illustration_stats"]
    assert stats["shape_count"]["focus"] == len(groups["fg-focus-1-shapes"]) == stats["focus"][0]["shapes"]
    assert stats["shape_count"]["bg"] + stats["shape_count"]["fg"] == len(out["shapes"])
    assert stats["shape_coverage"] == 1.0
    assert sum(item["ratio"] for item in out["palette"]) == pytest.approx(1.0, abs=0.01)
    # 局部的色块都落在窗口里
    x0, y0, x1, y1 = portrait["focus"]["focus"][0]["window"]
    w, h = out["size"]["width"], out["size"]["height"]
    pts = np.array([c["p"] for s in out["shapes"] if s["group"] == "focus-1" for c in s["commands"] if "p" in c])
    assert (pts >= [x0 * w - 1, y0 * h - 1]).all() and (pts <= [x1 * w + 1, y1 * h + 1]).all()


def test_focus_can_be_switched_off_and_plain_scenes_do_not_change(portrait):
    plain = stage3.draw(portrait["scene"])["svg_text"]
    assert stage3.draw(portrait["focus"], {"focus_level": 0})["svg_text"] == plain
    assert stage3.draw(portrait["scene"], {"focus_level": 1})["svg_text"] == plain
    assert "focus" not in closeup.add_focus(portrait["scene"], portrait["rgb"], [], portrait["params"])
    assert "focus" not in portrait["scene"]  # 不改传入的场景


def test_focus_redraws_identically_and_survives_a_scene_file(portrait, tmp_path):
    first = stage3.draw(portrait["focus"])["svg_text"]
    assert stage3.draw(portrait["focus"])["svg_text"] == first
    path = tmp_path / "focus.npz"
    stage3.save_scene(portrait["focus"], path)
    loaded = stage3.load_scene(path)
    assert loaded["focus"][0]["box"] == portrait["focus"]["focus"][0]["box"]
    assert loaded["focus"][0]["scene"]["source_key"] == ""
    assert stage3.draw(loaded)["svg_text"] == first
    broken = {**portrait["focus"], "focus": [{"box": FACE[0]}]}
    with pytest.raises(ValueError):
        stage3.save_scene(broken, tmp_path / "broken.npz")


def test_outline_style_draws_lines_of_the_same_weight_and_none_inside_the_seam_twice(portrait):
    outline = stage3.parse_params({"preset": "illustration"})
    out = stage3.draw(portrait["focus"], {key: outline[key] for key in stage3.DRAW_KEYS})
    primary = {round(float(node.get("stroke-width")), 1) for group in ET.fromstring(out["svg_text"]) if group.get("id") == "strokes-primary"
               for node in group}
    full = outline["line_width"] * max(out["size"].values()) / 1024.0
    assert primary and all(focus.LINE_SCALE * full - 0.11 <= width <= full + 0.11 for width in primary)


@pytest.mark.parametrize("params", [
    {"preset": "faithful"},
    {"preset": "illustration", "gradients": 2},
    {"preset": "flat", "photo_detail": 1},
    {"preset": "flat", "palette_mode": "off", "detail_level": 0, "tidy_scale": 0.0, "geo_curved": False},
])
def test_focus_works_with_the_other_profiles(portrait, params):
    scene = closeup.add_focus(portrait["extract"](params), portrait["rgb"], FACE, params, zoom_max=3.0)
    out = stage3.draw(scene)
    stats = out["illustration_stats"]
    assert stats["shape_coverage"] == 1.0
    assert "nan" not in out["svg_text"].lower()
    assert [item["status"] for item in closeup.report(FACE, scene, stats)] == ["used"]
    # 局部确实更接近原图，框外不变（和原图比，都在调色之前量）
    photo = portrait["rgb"].astype(np.int32)
    out = stage3.draw(scene, {"grade_vivid": 0})
    x0, y0, x1, y1 = (int(v * side) for v, side in zip(FACE[0], (photo.shape[1], photo.shape[0]) * 2))
    plain, close = (_render(item["svg_text"], photo.shape[1]) for item in (stage3.draw(scene, {"focus_level": 0, "grade_vivid": 0}), out))
    assert np.abs(close - photo)[y0:y1, x0:x1].mean() < np.abs(plain - photo)[y0:y1, x0:x1].mean()
    assert np.abs(plain - close)[:60].max() <= 2


def test_closeup_extraction_is_cached_per_window(portrait, monkeypatch):
    calls = []
    real = stage3.extract
    monkeypatch.setattr(stage3, "extract", lambda *a, **k: calls.append(1) or real(*a, **k))
    again = closeup.add_focus(portrait["scene"], portrait["rgb"], FACE, portrait["params"], zoom_max=3.0)
    assert not calls and again["focus"][0]["scene"] is portrait["focus"]["focus"][0]["scene"]
    # 换绘制参数不重新提取，换提取参数才重新提取
    closeup.add_focus(portrait["scene"], portrait["rgb"], FACE, {**portrait["params"], "geo_scale": 3.0}, zoom_max=3.0)
    assert not calls
    closeup.add_focus(portrait["scene"], portrait["rgb"], FACE, {**portrait["params"], "ts_merge": 0.08}, zoom_max=3.0)
    assert calls == [1]


def test_window_budget_shrinks_with_zoom():
    def cap(limit, zoom):
        return closeup._window_params({"preset": "flat", "ts_max_regions": limit}, zoom)["ts_max_regions"]

    assert cap(120, 1.3) == cap(120, 1.8) == 120  # 大窗口与全图同一上限
    assert cap(120, 1.8) > cap(120, 2.7) > cap(120, 3.6) == cap(120, 4.0) == 60
    assert cap(30, 4.0) == 30  # 只减不增
    full = stage3.parse_params({"preset": "flat"})
    changed = {key for key, value in closeup._window_params({"preset": "flat"}, 4.0).items() if value != full[key]}
    assert changed == {"ts_max_regions"}


def test_report_says_what_happened_to_every_box(portrait):
    boxes = [(0.5, 0.5, 0.505, 0.6), FACE[0], (0.02, 0.02, 0.2, 0.2)]  # 细得没有意义、脸、空白背景
    scene = closeup.add_focus(portrait["scene"], portrait["rgb"], boxes, portrait["params"], zoom_max=3.0)
    out = closeup.report(boxes, scene, stage3.draw(scene)["illustration_stats"])
    assert [item["status"] for item in out] == ["skipped", "used", "no_gain"]
    assert out[1]["shapes"] >= 3 and out[1]["gain"] > 0 and out[1]["zoom"] > 1.25
    off = closeup.report(boxes, scene, stage3.draw(scene, {"focus_level": 0})["illustration_stats"])
    assert [item["status"] for item in off] == ["skipped", "off", "off"]
    assert closeup.report([], portrait["scene"], {}) == []


def test_parse_box():
    assert closeup.parse_box("0.1, 0.2,0.3,0.4") == (0.1, 0.2, 0.3, 0.4)
    for text in ("0.1,0.2,0.3", "0.3,0.2,0.1,0.4", "0,0,1.2,1", "a,b,c,d"):
        with pytest.raises(ValueError):
            closeup.parse_box(text)


# ---------- 用到的底层选项 ----------


def test_covered_region_is_grown_a_little_instead_of_reaching_the_far_side():
    """arc_tuck_only：四周全是更高层的区域只比自己大一圈，不会与上层的外缘重合（接缝处会渗出颜色）。"""
    from stage3.arcs import build_shapes

    labels = np.zeros((120, 120), np.int32)
    cv2.circle(ring := np.zeros(labels.shape, np.uint8), (60, 60), 45, 1, -1)
    cv2.circle(ring, (60, 60), 20, 2, -1)
    labels = ring.astype(np.int32)
    part = _partition(labels, [GREY, SKIN, DARK])
    part["below"] = np.array([True, False, False])
    part["area"] = np.array([labels.size, 10.0, 5000.0])  # 让中间的圆盘排在圆环下面
    shapes, *_ = build_shapes(part, 1.5, (120, 120), {"geo_scale": 0.0, "arc_tuck_only": True})
    assert {shape["region"] for shape in shapes} == {1, 2}  # 接缝外侧的区域不输出
    pts = np.array([c["p"] for s in shapes if s["region"] == 2 for c in s["commands"] if "p" in c])
    radius = np.hypot(pts[:, 0] - 60, pts[:, 1] - 60)
    assert 19 <= radius.min() and radius.max() <= 26


def test_small_patches_are_not_outlined_when_asked():
    labels = np.zeros((200, 200), np.int32)
    labels[40:160, 30:110] = 1
    labels[90:100, 140:150] = 2
    part = _partition(labels, [(0.95, 0, 0), BLUE, (0.45, 0.12, 0.06)])
    from stage3.arcs import build_shapes
    from stage3.outline import OUTLINE_DEFAULTS, build

    _shapes, _ground, _stats, arcs = build_shapes(part, 1.5, (200, 200), {"geo_scale": 0.0})
    lab = part["fill"][labels]
    sal = np.ones(labels.shape, np.float32)
    params = {**OUTLINE_DEFAULTS, "line_gate": 0.0, "line_form": 0.0, "line_thin": 0.0, "line_thin_light": 0.0, "line_width": 6.0}

    def boxes(extra):
        strokes, _ = build(arcs, part, [], [], lab, sal, {**params, **extra}, (200, 200))
        return sorted(round(min(c["p"][0] for c in s["commands"] if "p" in c)) for s in strokes)

    assert boxes({}) == [30, 140]
    assert boxes({"line_small": 12.0}) == [30]  # 边长 10 的小块不到 12 倍线宽
    assert math.isclose(OUTLINE_DEFAULTS["line_small"], 0.0)


@pytest.mark.parametrize("preset", ["flat", "poster"])
def test_whole_picture_with_closeups_stays_below_the_colour_limit(portrait, preset):
    """窗口里另开的颜色也算在总数里；重绘和底稿都一样。"""
    params = {**stage3.parse_params({"preset": preset}), "pal_colors": 5, "pal_detail_colors": 1}
    out = stage3.draw(portrait["focus"], {key: params[key] for key in stage3.DRAW_KEYS})
    assert len({shape["fill"] for shape in out["shapes"]}) <= 6
    assert {shape["fill"] for shape in out["shapes"]} <= {item["hex"] for item in out["palette"]}
    assert out["illustration_stats"]["shape_coverage"] == 1.0
