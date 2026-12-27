"""自动放大（backend/auto_focus.py、find_text.py，stage3/sketch.py 的 closer，stage3/focus.py 的 held）：放大哪几处、窗口里换哪些、草稿怎么裁。
不需要模型文件：模型的结果都是造出来的。"""

import cv2
import numpy as np
import pytest

import auto_focus as A
import closeup
import find_faces
import find_text
import stage3
from stage3 import focus as F
from stage3 import sketch as K

SIZE = (1000, 800)


def _oval(cx, cy, rx, ry, count=36):
    return np.array([[cx + rx * np.cos(t), cy + ry * np.sin(t)] for t in np.linspace(0, 2 * np.pi, count, endpoint=False)])


def _face(cx, cy, rx=0.04, ry=0.06, features=()):
    oval = _oval(cx, cy, rx, ry)
    return {"kind": "face", "oval": oval, "features": list(features), "box": A._around(oval, SIZE, 0.12), "wide": 2 * rx * SIZE[0]}


def _word(x0, y0, x1, y1, text="Sizzle"):
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    return {"kind": "text", "quad": quad, "text": text, "box": A._around(quad, SIZE, 0.35), "wide": (y1 - y0) * SIZE[1]}


# ---------- 放大哪几处 ----------


def test_small_things_are_enlarged_more_and_big_ones_not_at_all():
    small, middle, huge = _face(0.2, 0.3, 0.03, 0.045), _face(0.7, 0.5, 0.08, 0.12), _face(0.5, 0.5, 0.3, 0.45)
    zoom = [A.windows([spot], SIZE)[0]["zoom"] for spot in (small, middle)]
    assert zoom[0] == pytest.approx(4.0) and 1.25 < zoom[1] < zoom[0]
    assert A.windows([huge], SIZE) == []  # 特写：全图的精细程度已经够了


def test_close_words_share_a_window_and_far_ones_do_not():
    first, second, far = _word(0.40, 0.50, 0.50, 0.53), _word(0.40, 0.535, 0.50, 0.565), _word(0.1, 0.1, 0.2, 0.13)
    found = A.windows([first, second, far], SIZE)
    assert sorted(len(window["spots"]) for window in found) == [1, 2]
    for window in found:
        x0, y0, x1, y1 = window["window"]
        assert all(np.all(spot["quad"] > [x0, y0]) and np.all(spot["quad"] < [x1, y1]) for spot in window["spots"])


def test_boxes_drawn_by_the_user_come_first():
    spots = [_face(0.2, 0.3), _face(0.8, 0.3)]
    assert len(A.windows(spots, SIZE, [(0.1, 0.1, 0.4, 0.5)])) == 1  # 左边那张用户框过了
    assert A.windows(spots, SIZE, most=1)[0]["spots"][0] is spots[0]
    many = [_face(0.05 + 0.1 * k, 0.2 + 0.6 * (k % 2), 0.02, 0.03) for k in range(9)]
    assert len(A.windows(many, SIZE)) == F.MAX_WINDOWS


def test_only_words_that_can_be_read_count(monkeypatch):
    quad = np.array([[0.2, 0.2], [0.4, 0.2], [0.4, 0.25], [0.2, 0.25]], np.float32)
    seen = [("Sizzle", 0.9, quad), ("Sizzle", 0.3, quad), ("米", 0.97, quad), ("·！", 0.9, quad), ("2014", 0.99, quad * [1, 0.08] + [0, 0.5])]
    monkeypatch.setattr(find_text, "find", lambda _rgb: [{"text": text, "score": score, "quad": np.asarray(q, np.float32)} for text, score, q in seen])

    def absent(_rgb):
        raise find_faces.Unavailable("没有模型文件")

    monkeypatch.setattr(find_faces, "find", absent)
    spots, note = A.find(np.full((80, 100, 3), 7, np.uint8), SIZE)
    assert [spot["text"] for spot in spots] == ["Sizzle"]  # 没把握的、单个字、标点、太矮的都不算
    assert note["faces"] == 0 and "找脸" in note["missing"] and "1 处字（Sizzle）" in A.describe({"status": "used", "windows": 1, **note})


def test_switch_follows_the_sketch(monkeypatch):
    photo = np.zeros((8, 8, 3), np.uint8)
    for params in ({"preset": "flat"}, {"preset": "flat", "sketch": 1, "sk_zoom": 0}):
        assert A.for_params(photo, params, SIZE) == (None, {"status": "off"})
    monkeypatch.setattr(A, "status", lambda: {"ready": False, "reason": "缺模型"})
    spots, note = A.for_params(photo, {"preset": "flat", "sketch": 1}, SIZE)
    assert spots is None and note["status"] == "unavailable" and "按不放大画" in A.describe(note)
    assert A.describe({"status": "off"}) == "" and A.report({"status": "off"}, {}) == {"status": "off"}


# ---------- 找字：读图里的条、读字 ----------


def test_lines_are_found_and_grown_back():
    soft = np.zeros((200, 300), np.float32)
    cv2.fillPoly(soft, [cv2.boxPoints(((150, 100), (120, 16), 10)).astype(np.int32)], 0.9)
    soft[10:12, 10:60] = 0.9  # 太细
    soft[150:170, 20:60] = 0.35  # 没把握
    quads = find_text._lines(soft)
    assert len(quads) == 1
    wide, tall = np.linalg.norm(quads[0][1] - quads[0][0]), np.linalg.norm(quads[0][3] - quads[0][0])
    assert 135 < wide < 160 and 32 < tall < 48 and quads[0][0][0] < quads[0][1][0]


def test_reading_merges_repeats_and_skips_blanks():
    class Fake:
        def get_inputs(self):
            return [type("Input", (), {"name": "x"})]

        def run(self, _names, _feed):
            out = np.full((1, 7, 4), 0.02)
            for step, letter in enumerate((1, 1, 0, 1, 2, 2, 0)):
                out[0, step, letter] = 0.8
            return [out]

    text, score = find_text._read(Fake(), ["", "z", "e", " "], np.zeros((48, 96, 3), np.uint8))
    assert text == "zze" and score == pytest.approx(0.8)


def test_text_status_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("P2V_TEXT_DIR", str(tmp_path))
    state = find_text.status()
    assert state["ready"] is False and ("pip install" in state["reason"] or "--model text" in state["reason"])
    with pytest.raises(find_text.Unavailable):
        find_text.find(np.zeros((64, 64, 3), np.uint8))


# ---------- 窗口的草稿 ----------


def _plan():
    return K.check({"w": 400, "h": 300, "things": [
        {"name": "墙", "color": "#8090a0", "fill": "flat", "kind": "straight", "polys": [[[0, 0], [400, 0], [400, 300], [0, 300]]]},
        {"name": "人-衣服", "color": "#303040", "fill": "auto", "polys": [[[120, 120], [280, 120], [300, 300], [100, 300]]]},
        {"name": "人-头发", "color": "#402010", "fill": "auto", "polys": [[[150, 30], [250, 30], [250, 120], [150, 120]]]},
        {"name": "角落里的球", "color": "#ff0000", "fill": "flat", "kind": "ellipse", "polys": [[[380, 280], [390, 290], [380, 300], [370, 290]]]}]})


def _features():
    dot = _oval(0.0, 0.0, 0.01, 0.008, 12)
    return [{"name": "脸-眼睛", "color": "#201008", "fill": "flat", "kind": "fixed", "width": 0.0, "polys": [(dot + [x, 0.24]).tolist() for x in (0.47, 0.53)]}]


def test_crop_keeps_only_what_the_window_shows():
    part = K.crop(_plan(), (0.25, 0.0, 0.75, 0.5))
    assert [thing["name"] for thing in part["things"]] == ["墙", "人-衣服", "人-头发"] and (part["w"], part["h"]) == (200, 150)
    assert np.allclose(np.array(part["things"][2]["polys"][0]).min(axis=0), [50, 30])  # 坐标换成窗口的
    empty = K.crop({**_plan(), "things": _plan()["things"][3:]}, (0.0, 0.0, 0.2, 0.2))
    assert len(empty["things"]) == 1 and len(empty["things"][0]["polys"][0]) == 4  # 什么都没有时留一层底


def test_window_gets_a_face_with_simple_features():
    window = (0.25, 0.0, 0.75, 0.5)
    spot = _face(0.5, 0.25, 0.08, 0.11, _features())
    item = {"window": window, **A.place([spot], window)}
    things = K.closer(_plan(), item)["things"]
    names = [thing["name"] for thing in things]
    assert names == ["墙", "人-衣服", "人-头发", "脸", "脸-眼睛"]  # 脸在头发上面、五官在最上面
    face, hair, eyes = things[3], things[2], things[4]
    assert face["fill"] == "shade" and face["tones"] == 2 and hair["fill"] == "shade"  # 头发不许切成一丝一缕
    assert np.allclose(np.array(eyes["polys"][0]).mean(axis=0), [(0.47 - 0.25) * 400, 0.24 * 300], atol=1.0)
    hidden = K.closer(_plan(), {"window": window, **A.place([{**spot, "features": []}], window)})["things"]
    assert hidden[3]["fill"] == "auto" and len(hidden) == 4  # 墨镜：照照片留


def test_features_already_in_the_sketch_are_kept():
    plan = _plan()
    plan["things"] += [{"name": name, "color": "#000000", "fill": "flat", "kind": "ellipse", "width": 0.0, "polys": [[[x, 70], [x + 4, 73], [x, 76], [x - 4, 73]]]}
                       for name, x in (("左眼", 188), ("右眼", 212))]
    window = (0.25, 0.0, 0.75, 0.5)
    names = [thing["name"] for thing in K.closer(plan, {"window": window, **A.place([_face(0.5, 0.25, 0.08, 0.11, _features())], window)})["things"]]
    assert "左眼" in names and "脸-眼睛" not in names


def test_what_the_word_is_printed_on_keeps_its_inner_shapes():
    window = (0.25, 0.4, 0.75, 1.0)
    plan = _plan()
    plan["things"][1]["fill"] = "shade"
    things = K.closer(plan, {"window": window, **A.place([_word(0.4, 0.6, 0.6, 0.66)], window)})["things"]
    assert [thing["fill"] for thing in things[:2]] == ["flat", "auto"]


# ---------- 并回全图 ----------


def test_only_the_face_and_a_narrow_ring_may_change():
    item = {"hold": [_oval(0.5, 0.5, 0.2, 0.25).tolist()]}
    found = F.held(item, (200, 160))
    assert found["held"][80, 100] and not found["held"][10, 10] and not found["near"][10, 10]
    assert found["near"].sum() > 1.3 * found["held"].sum() and np.all(found["near"][found["held"]])
    assert F.held({}, (200, 160)) == {}


def test_a_face_touching_the_seam_by_a_few_pixels_keeps_its_colour():
    """脸整张在窗里，边上只有几个像素碰到窗外的深色：不许整张改成那种颜色。"""
    labels = np.zeros((60, 60), np.int32)
    labels[:, 54:] = 1  # 同一个面在窗外的那一半
    labels[0:54, 54:] = 2
    partition = {"labels": labels, "below": np.array([False, True, True]), "source": np.array([0, 0, 1]), "area": np.array([3240.0, 36.0, 324.0]),
                 "fill": np.array([[0.70, 0.04, 0.03], [0.70, 0.04, 0.03], [0.3, 0, 0]], np.float32), "hex": ["#b7948b", "#b7948b", "#2e2e2e"]}
    around = np.zeros((60, 60), np.int64)
    dark = {"#937169": np.array([0.58, 0.04, 0.02])}
    assert F.align_colors(partition, around, dark, True)[0]["hex"][0] == "#937169"
    assert F.align_colors(partition, around, dark, True, F.TOUCH)[0]["hex"][0] == "#b7948b"


def _scene():
    """合成的照片：深底上一块浅牌子，牌子上三个小字块。"""
    rng = np.random.default_rng(2)
    image = np.full((300, 400, 3), (40, 60, 90), np.uint8)
    image[90:190, 90:310] = (225, 215, 195)
    for x in (170, 195, 220):
        image[132:148, x : x + 8] = (30, 30, 40)
    image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    from pipeline import get_diagnosis, run_phase1

    diagnosis = get_diagnosis(image, "auto-focus-test")
    result = run_phase1(image, diagnosis["recommended_params"], token="auto-focus-test", diagnosis=diagnosis)
    scene = stage3.extract(result.oklab, [], {"preset": "flat"}, display_size=(400, 300), source_key="auto-focus-test", paths_key="-", source_rgb=image)
    return image, scene


def test_words_come_back_and_the_rest_stays(tmp_path):
    image, scene = _scene()
    scene["sketch"] = K.check({"w": 400, "h": 300, "things": [
        {"name": "底", "color": "#283c5a", "fill": "flat", "kind": "straight", "polys": [[[0, 0], [400, 0], [400, 300], [0, 300]]]},
        {"name": "牌子", "color": "#e1d7c3", "fill": "flat", "kind": "straight", "polys": [[[90, 90], [310, 90], [310, 190], [90, 190]]]}]})
    spot = _word(168 / 400, 130 / 300, 230 / 400, 150 / 300, "III")
    spot.update(box=A._around(spot["quad"], (400, 300), 0.35), wide=20.0)
    near = closeup.add_focus(scene, image, [], {"preset": "flat"}, spots=[spot])
    assert len(near["focus"]) == 1 and near["focus"][0]["auto"] and near["focus"][0]["texts"]
    params = {name: value for name, value in stage3.parse_params({"preset": "flat", "sketch": 1}).items() if name in stage3.DRAW_KEYS}
    plain, drawn = stage3.draw(scene, params), stage3.draw(near, params)
    off = stage3.draw(near, {**params, "sk_zoom": 0})
    assert off["svg_text"] == plain["svg_text"]  # 关掉：和没有窗口时一样
    before, after = plain["previews"]["shapes"], drawn["previews"]["shapes"]
    assert before[140, 199].mean() > 150 and after[140, 199].mean() < 120  # 小字块回来了
    changed = np.abs(before.astype(int) - after.astype(int)).max(axis=2) > 24
    ys, xs = np.nonzero(changed)
    assert xs.min() > 150 and xs.max() < 250 and ys.min() > 115 and ys.max() < 165  # 别处不动
    assert '<g id="放大1-牌子">' in drawn["svg_text"] and len(drawn["palette"]) < 24
    path = tmp_path / "scene.npz"
    stage3.save_scene(near, path)
    assert stage3.draw(stage3.load_scene(path), params)["svg_text"] == drawn["svg_text"]
