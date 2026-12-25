"""自动画脸（可选）：量五官、理顺皮肤、画成形状、颜色数、开关。脸是画出来的，关键点是照着它摆的，不需要模型。"""

import hashlib
import io
import zipfile

import cv2
import numpy as np
import pytest

import closeup
import fetch_models
import find_faces
import server
import stage3
from color_space import srgb_to_oklab
from stage3 import faces
from stage3.edge_routing import lab_to_hex

W, H = 440, 520
CX, CY = 220, 260  # 脸的中心
SKIN, SHADE, HAIR, SHIRT, WALL = (226, 178, 148), (168, 116, 88), (62, 44, 38), (60, 90, 150), (150, 176, 184)
LIPS, WHITE, IRIS, INK = (186, 74, 78), (240, 238, 232), (96, 120, 84), (36, 26, 24)


def _points() -> np.ndarray:
    """478 个关键点（像素），用得到的那些照着 _photo 里的脸摆。"""
    at = np.tile(np.array([CX, CY], np.float64), (478, 1))

    def put(ids, xs, ys):
        at[ids] = np.stack([CX + np.asarray(xs, float), CY + np.asarray(ys, float)], axis=1)

    turn = np.linspace(0, 2 * np.pi, len(faces._OVAL), endpoint=False)
    put(faces._OVAL, 92 * np.sin(turn), -122 * np.cos(turn))
    put(faces._RIDGE, np.zeros(7), np.linspace(-34, 34, 7))
    put(list(faces._TEMPLES), [-90, 90], [-25, -25])
    for sign, eye, (upper, lower), wing, flank in zip((-1, 1), faces._EYES, faces._BROWS, faces._WINGS, faces._FLANKS):
        t = np.linspace(-1, 1, 9)  # 外眼角 → 内眼角
        put(eye["up"], sign * (40 - 19 * t), -26 - 8 * (1 - t**2))
        put(eye["low"], sign * (40 - 19 * t), -26 + 6 * (1 - t**2))
        put(eye["fold"], sign * (40 - 17 * np.linspace(-1, 1, 7)), -32 - 9 * (1 - np.linspace(-1, 1, 7) ** 2))
        put([eye["iris"]], [sign * 40], [-27])
        put(eye["rim"], sign * 40 + np.array([7, 0, -7, 0]), -27 + np.array([0, 7, 0, -7]))
        ring = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        put(eye["ring"], sign * 40 + 29 * np.cos(ring), -27 + 17 * np.sin(ring))
        b = np.linspace(0, 1, 5)
        put(upper, sign * (18 + 46 * b), -60 - 5 * np.sin(np.pi * b))
        put(lower, sign * (18 + 46 * b), -52 - 5 * np.sin(np.pi * b))
        put(wing, sign * np.array([17, 12, 5]), [30, 36, 37])
        put(flank, sign * np.linspace(0, 17, 6), np.linspace(-34, 30, 6))
    x = np.linspace(-1, 1, 11)
    bow = np.array([0, 5, 8, 9, 10, 8, 10, 9, 8, 5, 0])
    put(faces._LIP_UP, 32 * x, 64 - bow)
    put(faces._LIP_LOW, 32 * x, 64 + 11 * (1 - x**2))
    put(faces._GAP_UP, 28 * x, 64 - 0.4 * (1 - x**2))
    put(faces._GAP_LOW, 28 * x, 64 + 0.4 * (1 - x**2))
    put(faces._ABOVE_LIP, np.linspace(-36, 36, 9), [56, 50, 48, 46, 47, 46, 48, 50, 56])
    put(faces._NOSE_BASE, [-12, -5, 0, 5, 12], [36, 37, 38, 37, 36])
    for patch, (px, py) in zip(faces._BARE, ((0, -85), (-50, 22), (50, 22), (0, -20), (0, 96))):
        a = np.linspace(0, 2 * np.pi, len(patch), endpoint=False)
        put(patch, px + 11 * np.cos(a), py + 9 * np.sin(a))
    put([10], [0], [-122])
    return at


def _photo(**what) -> np.ndarray:
    """一张画出来的正面照：左边三分之一背光。what：glasses 墨镜、frames 透明镜片的眼镜、mask 口罩、stick 嘴里叼着白棒、
    fist 拳头挡住嘴、moustache 小胡子、dusk 只有嘴那一侧受光，大半张脸在很深的影子里。"""
    big = 4
    rgb = np.zeros((H * big, W * big, 3), np.uint8)
    rgb[:] = WALL

    def blob(center, axes, color, start=0, end=360):
        cv2.ellipse(rgb, (round((CX + center[0]) * big), round((CY + center[1]) * big)), (round(axes[0] * big), round(axes[1] * big)), 0, start, end, color, -1, cv2.LINE_AA)

    def shape(points, color):
        cv2.fillPoly(rgb, [np.round((np.asarray(points, float) + [CX, CY]) * big).astype(np.int32)], color, cv2.LINE_AA)

    blob((0, 250), (190, 110), SHIRT)
    blob((0, -40), (118, 130), HAIR)
    shape([(-36, 90), (36, 90), (40, 160), (-40, 160)], SHADE)
    blob((0, 0), (92, 122), SKIN)
    dark = np.zeros(rgb.shape[:2], np.uint8)
    cv2.ellipse(dark, (CX * big, CY * big), (92 * big, 122 * big), 0, 0, 360, 1, -1)
    dark[:, round((CX - 34) * big) :] = 0
    rgb[dark > 0] = SHADE
    if what.get("dusk"):
        cv2.ellipse(dark, (CX * big, CY * big), (92 * big, 122 * big), 0, 0, 360, 1, -1)
        rgb[dark > 0] = (104, 68, 52)
        dark[: (CY + 26) * big], dark[:, : (CX - 40) * big] = 0, 0
        rgb[dark > 0] = (182, 136, 110)
    own = _points() - [CX, CY]
    for eye, (upper, lower) in zip(faces._EYES, faces._BROWS):
        shape(np.concatenate([own[eye["up"]], own[eye["low"]][::-1]]), WHITE)
        blob(own[eye["iris"]], (6.5, 6.5), IRIS)
        blob(own[eye["iris"]], (3, 3), INK)
        lid = own[eye["up"]]
        cv2.polylines(rgb, [np.round((lid + [CX, CY]) * big).astype(np.int32)], False, INK, 3 * big, cv2.LINE_AA)
        shape(np.concatenate([own[upper], own[lower][::-1]]), HAIR)
    for wing in faces._WINGS:
        cv2.polylines(rgb, [np.round((own[wing] + [CX, CY - 2]) * big).astype(np.int32)], False, INK, 4 * big, cv2.LINE_AA)
    shape(np.concatenate([own[faces._LIP_UP], own[faces._LIP_LOW][::-1]]), LIPS)
    cv2.polylines(rgb, [np.round((own[faces._GAP_UP] + [CX, CY]) * big).astype(np.int32)], False, INK, 2 * big, cv2.LINE_AA)
    if what.get("glasses"):
        for sign in (-1, 1):
            blob((sign * 42, -30), (38, 27), (26, 28, 40))
        shape([(-10, -40), (10, -40), (10, -32), (-10, -32)], (26, 28, 40))
    if what.get("frames"):
        for sign in (-1, 1):
            cv2.ellipse(rgb, ((CX + sign * 42) * big, (CY - 26) * big), (36 * big, 26 * big), 0, 0, 360, INK, 4 * big, cv2.LINE_AA)
    if what.get("mask"):
        shape([(-92, 10), (92, 10), (70, 112), (0, 130), (-70, 112)], (22, 22, 24))
    if what.get("stick"):
        shape([(-140, 72), (-18, 60), (-16, 68), (-140, 82)], (246, 246, 240))
    if what.get("fist"):
        shape([(-60, 48), (24, 48), (24, 96), (-60, 96)], (246, 246, 240))
    if what.get("moustache"):
        shape([(-40, 62), (-20, 44), (0, 47), (20, 44), (40, 62), (20, 56), (0, 57), (-20, 56)], INK)
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    if what.get("blur"):
        rgb = cv2.GaussianBlur(rgb, (0, 0), 9)
    noise = np.random.default_rng(3).normal(0, 1.5, rgb.shape)
    return np.clip(rgb + noise, 0, 255).astype(np.uint8)


def _found(**change) -> list[dict]:
    points = _points()
    low, high = points[faces._OVAL].min(axis=0), points[faces._OVAL].max(axis=0)
    face = {"box": tuple((np.concatenate([low, high]) / [W, H, W, H]).tolist()), "score": 0.93, "sure": 15.0,
            "points": (points / [W, H]).astype(np.float32), "depth": np.zeros(478, np.float32), "px": float(high[0] - low[0])}
    return [{**face, **change}]


def _study(found=None, **what) -> dict:
    out = faces.study(_photo(**what), found or _found(), (W, H))
    assert len(out) == 1
    return out[0]


def _names(face: dict) -> list[str]:
    return [part["name"] for part in face["parts"]]


def _scene(params=None, rgb=None, face=None) -> dict:
    rgb = _photo() if rgb is None else rgb
    scene = stage3.extract(srgb_to_oklab(rgb.astype(np.float32) / 255.0), [], {"preset": "flat", **(params or {})}, source_rgb=rgb)
    return {**scene, "faces": [face or _study()]}


# ---------- 量 ----------


def test_a_plain_face_gets_a_few_clean_closed_shapes():
    face = _study()
    names = _names(face)
    assert sorted(names) == sorted(["lip", "upper-lip", "mouth", "nose-side"] + ["nose", "lid", "white", "iris", "pupil", "lash", "brow"] * 2)
    for part in face["parts"]:
        curve = np.array(part["curve"])
        assert curve.shape[1:] == (4, 2) and len(curve) <= 8  # 每个形状只有几段曲线
        assert np.allclose(curve[:, 3], np.roll(curve[:, 0], -1, axis=0), atol=2e-3)  # 首尾相接
        assert curve.min() > 0 and curve.max() < 1
    middle = {name: np.mean([np.array(p["curve"]).reshape(-1, 2).mean(axis=0) for p in face["parts"] if p["name"] == name], axis=0) for name in set(names)}
    assert middle["brow"][1] < middle["lash"][1] < middle["nose"][1] < middle["lip"][1]
    light = {name: np.mean([p["color"][0] for p in face["parts"] if p["name"] == name]) for name in set(names)}
    assert light["white"] > face["skin"]["lit"][0] > light["lip"] > light["upper-lip"] > light["mouth"]
    assert light["lid"] == light["nose-side"] == face["skin"]["shade"][0]
    assert face["skin"]["shade"][0] < face["skin"]["lit"][0] - 0.1 and not face["masked"] and face["guards"] == []


def test_what_cannot_be_seen_is_not_drawn():
    behind = _study(glasses=True)
    assert behind["masked"] and "lip" in _names(behind) and not {"white", "iris", "lash", "brow"} & set(_names(behind))
    assert len(behind["guards"]) == 2  # 墨镜那两处原来的色块不许动
    fist = _study(fist=True)
    assert "white" in _names(fist) and not {"lip", "upper-lip", "mouth", "teeth"} & set(_names(fist)) and fist["guards"]
    masked = _study(mask=True)
    assert "white" in _names(masked) and not {"lip", "mouth", "nose", "nose-side"} & set(_names(masked))
    assert abs(masked["skin"]["middle"][0] - srgb_to_oklab(np.array([[SKIN]], np.uint8))[0, 0, 0]) < 0.12  # 皮肤没有认成口罩的黑


def test_lit_lips_on_a_face_in_shadow_are_still_lips():
    face = _study(dusk=True)
    lips = next(part for part in face["parts"] if part["name"] == "lip")
    assert face["skin"]["middle"][0] + 0.06 < lips["color"][0] < face["skin"]["lit"][0]  # 比大半张脸亮，不比受光的皮肤亮


def test_the_mouth_makes_room_for_what_is_in_front_of_it():
    held = _study(stick=True)
    assert {"lip", "upper-lip"} <= set(_names(held)) and len(held["guards"]) == 1  # 棒子原来的色块不许动
    stick = faces._cover(held["guards"], (H, W)) & np.all(_photo(stick=True) > 230, axis=2)
    lips = [part["curve"] for part in held["parts"] if part["name"] in ("lip", "upper-lip", "mouth")]
    drawn = faces._cover([faces._dense(curve) for curve in lips], (H, W))
    whole = faces._cover([faces._dense(part["curve"]) for part in _study()["parts"] if part["name"] == "lip"], (H, W))
    assert (stick & whole).sum() > 60 and (stick & drawn).sum() < 0.1 * (stick & whole).sum() and drawn.sum() > 0.6 * whole.sum()


def test_sunglasses_cover_both_eyes_a_shadow_only_one(monkeypatch):
    look = type("Look", (), {"mask": lambda self, *polygons, grow=0.0: np.zeros((4, 4), bool)})()
    for odd, hidden in (((0.95, 0.70), [True, True]), ((0.58, 0.10), [False, False]), ((0.90, 0.10), [True, False])):
        values = iter(odd)
        monkeypatch.setattr(faces, "_odd", lambda look, where, skin: next(values))
        assert faces._covered(look, _points(), None) == hidden


def test_clear_glasses_become_regular_rims():
    face = _study(frames=True)
    names = _names(face)
    assert 5 <= names.count("frame") <= 7 and {"white", "iris", "lash"} <= set(names) and not face["masked"]
    rims = [part for part in face["parts"] if part["name"] == "frame"]
    assert all(part["color"][0] < 0.4 for part in rims[:4])
    line = np.concatenate([faces._dense(part["curve"]) for part in rims[:4]]) * [W, H] - [CX, CY + -26]
    away = np.hypot((np.abs(line[:, 0]) - 42) / 36, line[:, 1] / 26)  # 1 就在画上去的镜框上
    assert np.percentile(np.abs(away - 1), 90) < 0.15
    for other in ({}, {"glasses": True}, {"moustache": True}):
        assert "frame" not in _names(_study(**other))


def test_a_face_cut_by_the_edge_stays_on_the_canvas():
    wide = CX + 48
    rgb, points = _photo()[:, :wide], _points()
    face = faces.study(rgb, _found(points=(points / [wide, H]).astype(np.float32)), (wide, H))[0]
    names = _names(face)
    assert names.count("iris") == 2 and all(np.array(part["curve"])[..., 0].max() <= 1.0 + 1e-3 for part in face["parts"])
    assert all(np.array(part["curve"])[..., 0].max() < 1.0 + 0.05 for part in face["parts"])


def test_moustache_is_one_stroke_and_hides_the_nostrils():
    face = _study(moustache=True)
    assert _names(face).count("moustache") == 1 and "nose" not in _names(face)


def test_small_blurred_and_side_faces():
    rgb = _photo()
    assert faces.study(rgb, _found(px=20.0), (W, H)) == []  # 原图里没几个像素
    assert faces.study(_photo(blur=True), _found(), (W, H)) == []
    tiny = _found()
    tiny[0]["box"] = (0.5, 0.5, 0.53, 0.55)
    assert faces.study(rgb, tiny, (W, H)) == []
    points = _points()
    depth = ((points[:, 0] - CX) * 2.0 / W).astype(np.float32)  # 转过去六十多度
    for found in (_found(depth=depth), _found(sure=1.0)):
        side = faces.study(rgb, found, (W, H))[0]
        assert side["skin"] is None and side["parts"] == []  # 只当重点区域放大
        assert len(faces.boxes([side], [])) == 1


def test_users_own_box_replaces_the_automatic_one():
    face = _study()
    x0, y0, x1, y1 = faces.boxes([face], None)[0]
    assert x0 < face["box"][0] < face["box"][2] < x1 and y0 < face["box"][1] < face["box"][3] < y1
    assert faces.boxes([face], [(0.0, 0.0, 0.2, 0.2)]) == [(x0, y0, x1, y1)]
    assert faces.boxes([face], [(0.3, 0.3, 0.8, 0.8)]) == []


# ---------- 皮肤 ----------


def test_skin_becomes_two_calm_pieces_and_nothing_else_moves():
    face, scene = _study(), _scene()
    base = scene["partition"]
    _source, styled, _design = stage3._styled(scene, scene["params"])
    out = faces.calm(styled, base, scene["lab"], [face])
    labels, oval = out["labels"], faces._cover([face["oval"]], out["labels"].shape)
    lit, shade = lab_to_hex(face["skin"]["lit"]), lab_to_hex(face["skin"]["shade"])
    inside = {out["hex"][k] for k in np.unique(labels[oval])}
    assert {lit, shade} <= inside
    share = np.isin(labels[oval], [k for k, value in enumerate(out["hex"]) if value in (lit, shade)]).mean()
    assert share > 0.93  # 眉、眼、唇原来的碎块都并进了皮肤
    x, y = labels.shape[1] / W, labels.shape[0] / H
    assert out["hex"][labels[int(CY * y), int((CX + 60) * x)]] == lit and out["hex"][labels[int(CY * y), int((CX - 70) * x)]] == shade
    for k in np.unique(labels):
        assert cv2.connectedComponents((labels == k).astype(np.uint8), connectivity=4)[0] == 2 or out["area"][k] < 40  # 每个编号是连着的一块
    # 墙、头发、衣服（脖子和脸是同一块皮肤，跟着变）一点不变
    photo = cv2.resize(_photo(), labels.shape[::-1], interpolation=cv2.INTER_AREA).astype(int)
    away = np.any([np.all(np.abs(photo - color) < 10, axis=2) for color in (WALL, HAIR, SHIRT)], axis=0) & ~faces._cover([face["oval"]], labels.shape, 6)
    assert away.mean() > 0.6
    assert np.array_equal(np.asarray(out["fill"])[labels][away], np.asarray(styled["fill"])[styled["labels"]][away])


def test_a_bubble_beside_the_mouth_is_not_taken_for_skin():
    """全图上完整的一块泡泡糖，放大之后有一半和皮肤并成一块：窗口参考全图，把它整个让出来。"""
    photo, face = _photo(), _study()
    cv2.circle(photo, (CX + 128, CY + 60), 46, (224, 176, 190), -1, cv2.LINE_AA)
    scene = _scene(rgb=photo)
    _source, styled, _design = stage3._styled(scene, scene["params"])
    base = scene["partition"]
    labels = np.asarray(base["labels"])
    x, y = labels.shape[1] / W, labels.shape[0] / H
    disc = np.zeros(labels.shape, np.uint8)
    cv2.circle(disc, (round((CX + 128) * x), round((CY + 60) * y)), round(40 * x), 1, -1)
    disc = (disc > 0) & ~faces._cover([face["oval"]], labels.shape, 3)
    seen = faces.beside(base, [face])
    assert seen[disc].mean() > 0.95 and not seen[faces._cover([face["oval"]], labels.shape)].any()
    # 装作窗口里没分清：泡泡和脸颊是同一块
    cheek = labels[round(CY * y), round((CX + 60) * x)]
    merged = {**base, "labels": np.where(disc | (labels == labels[round((CY + 60) * y), round((CX + 140) * x)]), cheek, labels)}

    def skin(others):
        out = faces.calm(styled, merged, scene["lab"], [face], others)
        return np.asarray(out["pinned"])[out["labels"]]

    assert skin(None)[disc].mean() > 0.9
    kept = skin(seen)
    assert kept[disc].mean() < 0.02 and kept[faces._cover([face["oval"]], labels.shape, 0)].mean() > 0.9
    # 暗的（头发）不归它管：听窗口自己的
    hair = np.all(np.abs(cv2.resize(photo, labels.shape[::-1], interpolation=cv2.INTER_AREA).astype(int) - HAIR) < 10, axis=2)
    assert seen[hair].mean() < 0.02


def test_flat_light_gives_one_tone():
    rgb = _photo()
    bright = np.all(np.abs(rgb.astype(int) - SHADE) < 12, axis=2)
    rgb[bright] = np.clip(rgb[bright].astype(int) + np.subtract(SKIN, SHADE), 0, 255)
    face = faces.study(rgb, _found(), (W, H))[0]
    assert face["skin"]["shade"] is None and face["skin"]["lit"] == face["skin"]["middle"]


# ---------- 画 ----------


def test_features_are_editable_paths_on_top_within_the_colour_budget():
    scene = _scene()
    off, on = stage3.draw(scene, {"faces": 0}), stage3.draw(scene, {"faces": 1})
    drawn = [shape for shape in on["shapes"] if shape["group"] == "face-1"]
    # 背光那只眼的眼皮落在脸的阴影里，同一种颜色，不画
    assert len(drawn) == len(scene["faces"][0]["parts"]) - 1 == on["illustration_stats"]["shape_count"]["faces"]
    assert on["shapes"][-len(drawn) :] == drawn and [shape["id"] for shape in on["shapes"]] == list(range(len(on["shapes"])))
    assert '<g id="fg-face-1-shapes"' in on["svg_text"] and "fg-face" not in off["svg_text"] and "clip" not in on["svg_text"]
    for shape in drawn:
        assert [command["op"] for command in shape["commands"]] == ["M"] + ["C"] * (len(shape["commands"]) - 2) + ["Z"]
        assert len(shape["anchors"]) == len(shape["commands"]) - 2
    listed = {item["hex"] for item in on["palette"]}
    assert {shape["fill"] for shape in on["shapes"]} <= listed and len(listed) <= 23
    # 调色的一步也管五官：不提纯时颜色不同
    plain = stage3.draw(scene, {"faces": 1, "grade_vivid": 0.0})
    assert [s["fill"] for s in plain["shapes"] if s["group"] == "face-1"] != [s["fill"] for s in drawn]


def test_switch_is_off_by_default_and_changes_nothing_then():
    for preset in stage3.PRESETS:
        assert stage3.parse_params({"preset": preset})["faces"] == 0
    assert stage3.parse_params({"preset": "flat", "faces": 1})["faces"] == 1
    assert stage3.parse_params({"preset": "faithful", "faces": 1})["faces"] == 0
    assert stage3.parse_params({"preset": "flat", "faces": 1, "photo_detail": 1})["faces"] == 0
    assert "faces" in stage3.DRAW_KEYS and "faces" not in stage3.EXTRACT_KEYS
    scene = _scene()
    bare = {key: value for key, value in scene.items() if key != "faces"}
    plain = stage3.draw(bare)["svg_text"]
    assert stage3.draw(scene)["svg_text"] == plain  # 场景里有脸，开关没开
    assert stage3.draw(bare, {"faces": 1})["svg_text"] == plain  # 开了，场景里没有脸


def test_inner_lines_stay_off_the_face():
    scene = _scene({"preset": "illustration"})
    line = {"op": "M", "p": [CX - 60.0, CY + 80.0]}, {"op": "L", "p": [CX + 60.0, CY + 80.0]}
    strokes = [{"commands": list(line), "paint_tier": tier, "closed": False, "index": 0, "mode": "colored", "hex": "#000000", "paint_width": 2.0}
               for tier in ("secondary", "primary")]
    layers = {"partition": scene["partition"], "shapes": [], "strokes": strokes, "ground": "#ffffff", "shape_stats": {"shape_count": {"bg": 0, "fg": 0}, "shape_anchors": 0}}
    out = stage3._add_faces(layers, stage3.parse_params({"preset": "illustration", "faces": 1}), (W, H), scene["faces"])
    assert [stroke["paint_tier"] for stroke in out["strokes"]] == ["primary"]  # 皱纹、发丝不画；真正的轮廓线留着


def test_colours_are_shared_only_within_one_kind():
    face = _study()
    fills, fresh = faces.choose([face], {}, faces.NEW)
    by_name = dict(zip(_names(face), fills[0]))
    assert fresh <= faces.NEW and by_name["lash"] == by_name["pupil"] and by_name["lip"] != by_name["upper-lip"] != by_name["white"]
    # 画面里正好有的颜色就用它，不另开
    own = {value: np.array(part["color"]) for value, part in zip(fills[0], face["parts"])}
    assert faces.choose([face], own, faces.NEW)[1] == 0
    # 没有位置了：只用已有的
    few = {"#202020": np.array([0.24, 0.0, 0.0]), "#e0b090": np.array([0.8, 0.04, 0.06])}
    fills, fresh = faces.choose([face], few, 0)
    assert fresh == 0 and set(fills[0]) <= set(few)
    # 和皮肤几乎一样的颜色不能拿来画眼白
    skin = lab_to_hex(face["skin"]["lit"])
    fills, _fresh = faces.choose([face], {skin: np.array(face["skin"]["lit"])}, faces.NEW)
    assert skin not in fills[0]


def test_only_the_face_itself_weighs_in_full_when_colours_run_short():
    """自动放大的窗口里，画了五官的脸只有脸廓里面全算要紧，头发、衣领打折；你框的窗口、只放大的脸整个都算。"""
    face, mask = _study(), np.ones((H, W), bool)
    mask[:20] = False
    item = {"window": (0.0, 0.0, 1.0, 1.0), "mask": mask, "face": True}
    inside = faces._cover([face["oval"]], mask.shape)
    found = faces.matters([face], item)
    assert (found[inside] == 1.0).all() and (found[~inside & mask] == faces.AROUND).all() and not found[~mask].any()
    for whole in (faces.matters([face], {**item, "face": False}), faces.matters([{**face, "skin": None}], item), faces.matters([], item)):
        assert np.array_equal(whole, mask.astype(float))


def test_window_keeps_the_whole_face_in_one_piece(monkeypatch, tmp_path):
    def local(image, params, stage2, objects=None):
        return stage3.extract(srgb_to_oklab(image.astype(np.float32) / 255.0), [], params, source_rgb=image)

    monkeypatch.setattr(closeup, "_scene", local)
    rgb = _photo()
    params = {"preset": "flat", "faces": 1}
    base = stage3.extract(srgb_to_oklab(rgb.astype(np.float32) / 255.0), [], params, source_rgb=rgb)
    scene = closeup.add_focus(base, rgb, [], params, faces=_found(), zoom_max=1.3)  # 少放大一点，省时间
    assert len(scene["focus"]) == 1 and scene["focus"][0]["face"] and len(scene["faces"]) == 1 and "faces" not in base
    path = tmp_path / "scene.npz"
    stage3.save_scene(scene, path)
    scene = stage3.load_scene(path)
    on = stage3.draw(scene)
    assert on["illustration_stats"]["shape_count"]["faces"] > 0 and len(on["illustration_stats"]["focus"]) == 1
    # 关掉画脸：自动加的窗口也不画，与没有它时一样
    assert stage3.draw(scene, {"faces": 0})["svg_text"] == stage3.draw(base, {"faces": 0})["svg_text"]
    # 用户自己框过这张脸：不再自动加框，五官照画
    given = closeup.add_focus(base, rgb, [(0.2, 0.2, 0.8, 0.8)], params, faces=_found(), zoom_max=1.3)
    assert len(given["focus"]) == 1 and not given["focus"][0].get("face")
    assert stage3.draw(given)["illustration_stats"]["shape_count"]["faces"] > 0
    report = closeup.report_faces({"status": "used", "found": 3, "ms": 20}, scene)
    assert (report["drawn"], report["enlarged"], report["left"]) == (1, 0, 2) and "1 张画了五官" in closeup.describe_faces(report)


# ---------- 模型缺了、下载 ----------


def test_missing_models_are_explained_everywhere(monkeypatch, tmp_path):
    monkeypatch.setenv("P2V_FACE_DIR", str(tmp_path))
    monkeypatch.setattr(find_faces, "_FOUND_CACHE", {})
    rgb = _photo()
    assert find_faces.for_params(rgb, {"preset": "flat"}) == (None, {"status": "off"})
    found, note = find_faces.for_params(rgb, {"preset": "flat", "faces": 1})
    assert found is None and note["status"] == "unavailable" and "--model faces" in note["reason"]
    assert note["reason"] in closeup.describe_faces(closeup.report_faces(note, {}))
    with pytest.raises(find_faces.Unavailable):
        find_faces.find(rgb)
    control = next(item for item in server.stage3_meta()["params"] if item["key"] == "faces")
    assert control["kind"] == "toggle" and set(control["defaults"].values()) == {0} and "--model faces" in control["missing"]
    for name in find_faces.FILES:
        (tmp_path / name).write_bytes(b"not a model")
    with pytest.raises(find_faces.Unavailable):
        find_faces.find(rgb)


def test_downloads_are_checked(monkeypatch, tmp_path):
    good = {"yunet_n_dynamic.onnx": b"detector", "face_landmarks_detector.tflite": b"landmarks"}
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("face_landmarks_detector.tflite", good["face_landmarks_detector.tflite"])
        archive.writestr("other.tflite", b"unused")
    monkeypatch.setattr(fetch_models, "FACES", {name: hashlib.sha256(data).hexdigest() for name, data in good.items()})
    monkeypatch.setattr(fetch_models, "_LANDMARKER_SHA", hashlib.sha256(bundle.getvalue()).hexdigest())
    monkeypatch.setattr(fetch_models, "_download", lambda url: bundle.getvalue() if url.endswith(".task") else good["yunet_n_dynamic.onnx"])
    assert fetch_models.main(["--model", "faces", "--dir", str(tmp_path / "a"), "--check"]) == 1
    assert fetch_models.main(["--model", "faces", "--dir", str(tmp_path / "a")]) == 0
    assert sorted(path.name for path in (tmp_path / "a").iterdir()) == sorted(good)
    monkeypatch.setattr(fetch_models, "_download", lambda url: b"something else")
    assert fetch_models.main(["--model", "faces", "--dir", str(tmp_path / "b")]) == 1
    assert not (tmp_path / "b").exists() or not list((tmp_path / "b").iterdir())
