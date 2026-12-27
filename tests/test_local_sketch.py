"""本地写草稿（backend/local_sketch.py、find_things.py）：把圈出来的东西整理成草稿。模型的结果都是造出来的，不需要模型文件。"""

import cv2
import numpy as np
import pytest

import find_things
import local_sketch as L
from stage3 import sketch

W, H = 320, 240


def _box(x0, y0, x1, y1, name="cup", score=0.8, cut=0.0):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return {"name": name, "score": score, "mask": mask, "cut": cut}


def _photo(*patches):
    image = np.full((H, W, 3), (120, 170, 210), np.uint8)
    for x0, y0, x1, y1, color in patches:
        image[y0:y1, x0:x1] = color
    return image


def _names(plan):
    return [thing["name"] for thing in plan["things"]]


def test_result_is_a_valid_sketch_from_far_to_near():
    photo = _photo((40, 60, 280, 230, (90, 60, 40)), (100, 90, 180, 170, (230, 230, 220)))
    plan = L.compose(photo, [_box(100, 90, 180, 170, "cup"), _box(40, 60, 280, 230, "table")])
    assert _names(plan) == ["背景", "table", "cup"]
    assert sketch.check(plan)["things"][2]["name"] == "cup" and (plan["w"], plan["h"]) == (W, H)
    cup = np.array(plan["things"][2]["polys"][0])
    assert np.abs(cup.min(axis=0) - [100, 90]).max() < 4 and np.abs(cup.max(axis=0) - [180, 170]).max() < 4
    assert int(plan["things"][2]["color"][1:3], 16) > 200  # 颜色从照片里取


def test_doubles_biters_and_box_cut_masks_are_dropped():
    good = _box(60, 60, 160, 160, "cat", 0.9)
    double = _box(62, 61, 161, 162, "dog", 0.5)
    biter = _box(110, 60, 210, 160, "rug", 0.4)  # 和猫互相咬一半
    inside = _box(80, 80, 110, 110, "ear", 0.3)  # 套在猫里面，留下
    cut = _box(230, 40, 300, 120, "wall", 0.15, cut=0.3)  # 三成轮廓是被方框切断的
    kept = L.select([good, double, biter, inside, cut], (H, W))
    assert [item["name"] for item in kept] == ["cat", "ear"]


def test_a_person_is_split_and_the_cup_in_hand_is_left_alone():
    person, cup = _box(100, 40, 220, 230, "young woman"), _box(150, 150, 180, 180, "cup", 0.7)
    chances = np.zeros((190, 120, 6), np.float32)
    chances[..., 4] = 0.6
    chances[:50, :, 1] = 0.9
    chances[20:60, 40:80, 3] = 0.95
    seen = []

    def split(item):
        seen.append(item["name"])
        return chances, (100 / W, 40 / H, 220 / W, 230 / H)

    plan = L.compose(_photo((100, 40, 220, 230, (60, 60, 90))), [person, cup], split)
    assert seen == ["young woman"]
    assert set(_names(plan)) == {"背景", "young woman-衣服", "young woman-头发", "young woman-脸", "cup"}


def test_left_over_strips_go_to_a_neighbour_and_big_gaps_stay():
    wall, floor = _box(0, 0, W, 116, "wall"), _box(0, 120, 200, H, "floor")
    plan = L.compose(_photo((0, 116, 200, H, (90, 60, 40))), [wall, floor])
    top = max(np.array(p)[:, 1].max() for p in plan["things"][_names(plan).index("wall")]["polys"])
    assert top > 116.5  # 墙和地之间的窄条没有空着
    assert _names(plan)[0] == "背景"  # 右下角那一大块没人认，留给背景


def test_things_reach_the_edge_without_a_slit():
    """模型圈的东西离画布边总差几个像素，四角是圆的：补到边，四个角也要到，不然会画出一圈边框。离边远的照旧。"""
    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (14, 4), (W - 15, H - 1), 1, -1)
    cv2.rectangle(mask, (4, 14), (W - 5, H - 1), 1, -1)
    for x in (14, W - 15):
        cv2.circle(mask, (x, 14), 10, 1, -1)
    owner = mask.astype(np.int32)
    owner[60:70, 150:160] = 0  # 里面的空不是缝
    lab = np.zeros((H, W, 3), np.float32)
    lab[..., 0] = np.linspace(0.2, 0.9, H)[:, None]
    L._to_edge(owner, lab, set())
    assert owner[:20].all() and owner[:, :20].all() and not owner[60:70, 150:160].any()
    far = np.zeros((H, W), np.int32)
    far[40:, 40:] = 1
    L._to_edge(far, lab, set())
    assert far[:40].sum() == 0 and far[:, :40].sum() == 0
    plan = L.compose(_photo((0, 0, W, 90, (220, 190, 160))), [{"name": "sky", "score": 0.8, "mask": np.arange(H)[:, None].repeat(W, 1) < 90, "cut": 0.0}])
    drawn = np.zeros((plan["h"], plan["w"]), np.uint8)
    cv2.fillPoly(drawn, [np.round(np.asarray(points)).astype(np.int32) for points in next(t for t in plan["things"] if t["name"] == "sky")["polys"]], 1)
    assert drawn[:60].all()  # 一直画到角上


def test_a_slice_cut_off_at_the_edge_goes_back_if_the_colour_fits():
    """沙发的上沿被模型整条切掉：颜色还是沙发的，补回去；颜色不同的（后面的墙）、是人的，不补。"""
    owner = np.zeros((H, W), np.int32)
    owner[16:150] = 1
    same = np.full((H, W, 3), (0.3, -0.03, 0.05), np.float32)
    wall = same.copy()
    wall[:16] = (0.8, 0.0, 0.0)
    for lab, people, filled in ((same, set(), True), (wall, set(), False), (same, {1}, False)):
        out = owner.copy()
        L._to_edge(out, lab, people)
        assert bool(out[:16].all()) is filled and bool(out[:16].any()) is filled
        assert not out[170:].any()


def test_one_wall_seen_as_two_is_joined_but_a_person_is_not():
    left, right = _box(0, 0, 160, H, "wall"), _box(160, 0, W, H, "backdrop", 0.7)
    assert len(_names(L.compose(_photo(), [left, right]))) == 2  # 底，加并好的一面墙
    right["name"] = "man"
    chances = np.zeros((8, 8, 6), np.float32)
    chances[..., 4] = 1.0
    assert "man-衣服" in _names(L.compose(_photo(), [left, right], lambda item: (chances, (0.5, 0.0, 1.0, 1.0))))


def _face(**change):
    """一张量好的脸：脸廓、一双眼、一条嘴。"""
    def lens(cx, cy, rx, ry):
        at = lambda t: [cx + rx * np.cos(t), cy + ry * np.sin(t)]
        turns = np.linspace(0, 2 * np.pi, 5)
        return [np.array([at(a), at(a + (b - a) / 3), at(a + 2 * (b - a) / 3), at(b)]) for a, b in zip(turns, turns[1:])]

    oval = np.array([[0.5 + 0.09 * np.cos(t), 0.47 + 0.13 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 36, endpoint=False)])
    dark, red = [0.25, 0.02, 0.02], [0.5, 0.12, 0.05]
    parts = [{"name": "nose", "curve": lens(0.5, 0.46, 0.01, 0.02), "color": dark}, {"name": "lip", "curve": lens(0.5, 0.54, 0.03, 0.012), "color": red}]
    parts += [{"name": name, "curve": lens(x, 0.45, 0.02, 0.01), "color": color} for x in (0.46, 0.54) for name, color in (("white", [0.95, 0, 0]), ("lash", dark))]
    return {"oval": oval, "parts": parts, **change}


def test_faces_get_a_few_simple_shapes():
    photo = _photo((60, 20, 260, 230, (205, 150, 120)))
    plan = L.compose(photo, [_box(60, 20, 260, 230, "statue")], None, [_face()])
    names = _names(plan)
    assert "脸" in names and names[-2:] == ["脸-嘴唇", "脸-眼睛"] and not any("鼻" in name for name in names)
    eyes, face = plan["things"][-1], plan["things"][names.index("脸")]
    assert len(eyes["polys"]) == 2 and eyes["kind"] == "fixed" and int(eyes["color"][1:3], 16) < 90
    assert face["fill"] == "shade"  # 五官重画，照片里的碎块不留
    masked = L.compose(photo, [_box(60, 20, 260, 230, "statue")], None, [_face(parts=[])])
    assert _names(masked)[-1] == "脸" and masked["things"][-1]["fill"] == "auto"  # 戴墨镜、看不清：照照片留


# ---------- 开关 ----------


def test_for_params_reports_what_happened(monkeypatch):
    photo, on = _photo(), {"preset": "flat", "sketch": 1}
    assert L.for_params(photo, {"preset": "flat"}) == (None, {"status": "off"}) and L.describe({"status": "off"}) == ""

    def absent(_rgb):
        raise find_things.Unavailable("没有模型文件")

    monkeypatch.setattr(L, "write", absent)
    plan, note = L.for_params(photo, on)
    assert plan is None and note["status"] == "unavailable" and "照常画" in L.describe(note)
    given = {"w": 10, "h": 10, "things": [{"name": "球", "polys": [[[1, 1], [9, 1], [5, 9]]]}]}
    plan, note = L.for_params(photo, on, given)
    assert plan["things"][0]["name"] == "球" and note == {"status": "used", "source": "given", "things": 1}
    assert L.for_params(photo, on, "乱写的")[1]["status"] == "unavailable"


def test_status_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("P2V_THINGS_DIR", str(tmp_path))
    state = find_things.status()
    assert state["ready"] is False and ("pip install" in state["reason"] or "fetch_models.py --model things" in state["reason"])
    with pytest.raises(find_things.Unavailable):
        find_things.find(_photo())


def test_only_masks_cut_by_the_frame_count_as_cut():
    whole = np.zeros((100, 100), bool)
    whole[20:60, 20:90] = True
    book, half = whole.copy(), whole.copy()
    half[:, 50:] = False
    assert find_things._cut(book, whole, (20, 20, 90, 60)) == 0.0  # 方的东西贴着框，不算切断
    assert find_things._cut(half, whole, (20, 20, 50, 60)) == pytest.approx(40 / 140, abs=0.02)  # 右边那一刀外面还是它
    assert find_things._cut(whole[:, :50], whole[:, :50], (20, 20, 50, 60)) == 0.0  # 画布边不算


@pytest.mark.parametrize("name, person", [
    ("person", True), ("gymnast", True), ("jazz artist", True), ("mountain biker", True), ("bus driver", True),
    ("cowboy boot", False), ("police car", False), ("guard dog", False), ("record player", False), ("aircraft model", False), ("cat", False), ("", False)])
def test_the_last_word_says_whether_it_is_a_person(name, person):
    assert L.is_person(name) is person


def _found_face(sure, where=(0.3, 0.2, 0.6, 0.6)):
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    x0, y0, x1, y1 = where
    oval = np.stack([(x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(turn), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(turn)], axis=1)
    return {"oval": oval, "sure": sure, "parts": [], "masked": False}


def test_a_puppy_does_not_get_a_human_face():
    """找脸的模型把小狗认成了人：没把握、底下又圈出来是动物的，不当人脸。被认成狗的老人，把握大，照样是人。"""
    for name, sure, faces in (("poodle", 6.9, 0), ("dog", 12.0, 1), ("statue", 6.9, 1)):
        plan = L.compose(_photo((60, 20, 220, 200, (240, 230, 210))), [_box(60, 20, 220, 200, name)], None, [_found_face(sure)])
        assert sum(thing["name"] == "脸" for thing in plan["things"]) == faces
        assert L.on_beast(plan, _found_face(sure)) is (faces == 0)


def test_big_photos_are_averaged_when_shrunk():
    """一像素宽的黑白条缩小四倍：应当是均匀的灰，隔几个取一个就成了条纹。"""
    image = np.zeros((2560, 2560, 3), np.uint8)
    image[:, ::2] = 255
    small, scale, _left, _top = find_things._letterbox(image)
    assert scale == 0.25 and np.ptp(small[:, 1:-1].astype(int)) <= 2 and abs(int(small[100, 100, 0]) - 128) <= 2


def test_boxes_are_read_from_distance_distributions():
    raw = np.full((1, 64), -20.0, np.float32)
    for side, far in enumerate((2, 1, 3, 4)):
        raw[0, side * 16 + far] = 20.0
    np.testing.assert_allclose(find_things._boxes(raw, np.array([[5.0, 10.0]], np.float32), 8), [[84 - 16, 44 - 8, 84 + 24, 44 + 32]], atol=1e-3)
    image, scale, left, top = find_things._letterbox(np.zeros((300, 400, 3), np.uint8))
    assert image.shape == (480, 640, 3) and scale == 1.6 and (left, top) == (0, 0)
