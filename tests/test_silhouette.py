"""轮廓重画（S-11，stage3/silhouette.py）：一条边怎么取舍，整幅图怎么让，里面的块怎么合，接进照草稿画。小合成图，不碰模型。"""

import math

import cv2
import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import parse_params
from stage3 import silhouette as O
from stage3 import sketch as K


def _path(*points, step=1.0):
    """折线，每隔 step 一个点。"""
    out = []
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(round(math.hypot(*(b - a)) / step)))
        out.append(a + np.linspace(0.0, 1.0, n, endpoint=False)[:, None] * (b - a))
    return np.vstack([*out, np.asarray(points[-1], float)[None]])


def _far(line, points):
    """每个点离折线多远。"""
    a, d = line[:-1], np.diff(line, axis=0)
    size = np.maximum((d * d).sum(axis=1), 1e-12)
    rel = np.asarray(points, float)[:, None] - a[None]
    t = np.clip((rel * d[None]).sum(axis=2) / size[None], 0.0, 1.0)
    return np.hypot(*(rel - t[..., None] * d[None]).transpose(2, 0, 1)).min(axis=1)


def _bends(line, step=6):
    """每走 step 个点转多少度。"""
    way = np.diff(line[::step], axis=0)
    return np.degrees((np.diff(np.arctan2(way[:, 1], way[:, 0])) + np.pi) % (2 * np.pi) - np.pi)


def _disc(hw, center, r, k=1, base=None):
    out = np.zeros(hw, np.int64) if base is None else base.copy()
    yy, xx = np.mgrid[: hw[0], : hw[1]]
    out[np.hypot(xx - center[0], yy - center[1]) <= r] = k
    return out


# ---------- 一条边 ----------


def test_small_bumps_go_and_long_shifts_stay():
    """取舍按面积：8 像素高的小鼓包抹掉；同样 8 像素高、却有 600 像素长的一截是真的台阶，留着。"""
    ones = np.ones
    bump = _path((0, 0), (110, 0), (117, 8), (123, 8), (130, 0), (240, 0))
    line = O.stroke(bump, False, 8.0, ones(len(bump)))
    assert np.abs(line[:, 1]).max() < 2.0
    step = _path((0, 0), (100, 0), (108, 8), (700, 8), (708, 0), (800, 0))
    line = O.stroke(step, False, 8.0, ones(len(step)))
    assert float(line[(line[:, 0] > 200) & (line[:, 0] < 600), 1].mean()) > 6.5


def test_a_clear_edge_is_followed_more_closely():
    """同样一个鼓包：照片上边很清楚就留着，看不出边就抹掉。"""
    bump = _path((0, 0), (80, 0), (92, 11), (108, 11), (120, 0), (200, 0))
    kept, gone = (O.stroke(bump, False, 9.0, np.full(len(bump), w)) for w in (O._CLEAR, 0.25 * O._VAGUE))
    assert kept[:, 1].max() > 7.0 and gone[:, 1].max() < 4.0


def test_corners_stay_sharp_and_sides_straight():
    """毛糙的方块：四个角还是尖的，四条边是直的。"""
    noise = np.random.default_rng(1)
    square = _path((20, 20), (180, 20), (180, 140), (20, 140), (20, 20))
    rough = square + noise.normal(0, 0.9, square.shape)
    rough[-1] = rough[0]
    line = O.stroke(rough, True, 8.0, np.ones(len(rough)))
    assert _far(line, [(20, 20), (180, 20), (180, 140), (20, 140)]).max() < 2.5
    assert _far(square, line).max() < 2.5
    assert np.count_nonzero(np.abs(_bends(np.vstack([line, line[:12]]))) > 25) <= 8  # 只有四个角在转


def test_round_things_become_true_ellipses():
    """坑坑洼洼的圆，还有一个小缺口：画出来是正圆。"""
    t = np.linspace(0, 2 * np.pi, 400)
    r = 60 + 2.0 * np.sin(9 * t) + np.where(np.abs(t - 2.0) < 0.06, -5.0, 0.0)
    rough = np.stack([100 + r * np.cos(t), 100 + r * np.sin(t)], axis=1)
    rough[-1] = rough[0]
    line = O.stroke(rough, True, 8.0, np.ones(len(rough)))
    away = np.hypot(*(line - 100).T)
    assert away.std() < 0.6 and abs(away.mean() - 60) < 1.5


def test_an_ellipse_with_something_attached_keeps_both():
    """杯口带一截勺柄：圆的那一段是圆，伸出去的一截还在。"""
    t = np.linspace(0.35, 2 * np.pi - 0.35, 300)
    ring = np.stack([100 + 60 * np.cos(t), 100 + 60 * np.sin(t)], axis=1)
    path = np.vstack([ring, _path(ring[-1], (215, 79), (215, 121), ring[0])[1:]])
    line = O.stroke(path, True, 6.0, np.full(len(path), 2.0))
    assert line[:, 0].max() > 205
    left = line[line[:, 0] < 140]
    assert np.abs(np.hypot(*(left - 100).T) - 60).max() < 1.0


def test_fill_rule_counts_pixel_centres():
    square = np.array([[1.5, 1.5], [4.5, 1.5], [4.5, 3.5], [1.5, 3.5]])
    want = np.zeros((6, 7), bool)
    want[2:4, 2:5] = True
    assert np.array_equal(O._odd([square], (6, 7)), want)
    assert not O._odd([square, square], (6, 7)).any()  # 绕两遍等于没绕


# ---------- 整幅图 ----------


def _scene_labels():
    """后面一片地（0），中间一个毛边的方块（1），前面一个毛边的圆（2）压在方块角上。"""
    noise = np.random.default_rng(3)
    field = cv2.GaussianBlur(noise.normal(0, 1, (220, 300)).astype(np.float32), (0, 0), 3.0)
    field *= 5.0 / np.abs(field).max()
    yy, xx = np.mgrid[:220, :300].astype(np.float32)
    labels = np.zeros((220, 300), np.int64)
    labels[(np.maximum(np.abs(xx - 120) / 80, np.abs(yy - 110) / 60) - 1) * 60 + field < 0] = 1
    labels[np.hypot(xx - 200, yy - 160) - 45 + field < 0] = 2
    return labels


def test_redraw_is_smoother_and_leaves_no_gap():
    labels = _scene_labels()
    area = np.bincount(labels.ravel())
    out = O.redraw(labels, np.arange(3), O.rooms(area, labels.shape, 2.0), np.zeros(labels.shape))
    assert out.shape == labels.shape and set(np.unique(out)) == {0, 1, 2}
    # 面积几乎不变，边短了：毛刺没了
    assert np.abs(np.bincount(out.ravel()) / area - 1).max() < 0.04

    def around(mask):
        found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return sum(cv2.arcLength(c, True) for c in found)

    assert around(out == 2) < 0.95 * around(labels == 2)
    # 圆画成了圆
    ys, xs = np.nonzero(out == 2)
    r = math.sqrt(len(xs) / math.pi)
    assert np.hypot(xs - xs.mean(), ys - ys.mean()).max() < r + 1.5
    assert np.array_equal(out, O.redraw(labels, np.arange(3), O.rooms(area, labels.shape, 2.0), np.zeros(labels.shape)))


def test_only_the_same_group_gives_way():
    labels = _scene_labels()
    area = np.bincount(labels.ravel())
    out = O.redraw(labels, np.arange(3), O.rooms(area, labels.shape, 2.0), np.zeros(labels.shape), np.array([0, 0, 1]))
    assert np.array_equal(out == 2, labels == 2) and not np.array_equal(out, labels)


def test_small_shapes_and_the_frame_are_left_alone():
    labels = _disc((120, 160), (80, 60), 5)
    room = O.rooms(np.bincount(labels.ravel()), labels.shape, 1.0)
    assert room[1] == 0 and np.array_equal(O.redraw(labels, np.arange(2), room, np.zeros(labels.shape)), labels)
    # 顶着画面边的形状：贴边的一面还贴着
    half = np.zeros((120, 160), np.int64)
    half[:, 100:] = 1
    half[50:56, 96:100] = 1
    out = O.redraw(half, np.arange(2), np.array([0.0, 8.0]), np.zeros(half.shape))
    assert (out[:, 104:] == 1).all() and (out[:, :96] == 0).all()


def test_slender_parts_are_not_broken():
    """三脚架：细腿比允许抹掉的起伏还窄，也不许画断。"""
    labels = np.zeros((260, 260), np.int64)
    cv2.rectangle(view := labels.astype(np.int32), (100, 20), (160, 70), 1, -1)
    for foot in ((60, 240), (130, 250), (205, 240)):
        cv2.line(view, (130, 60), foot, 1, 4)
    labels = view.astype(np.int64)
    out = O.redraw(labels, np.arange(2), np.array([0.0, 9.0]), np.full(labels.shape, 0.1))
    assert cv2.connectedComponents((out == 1).astype(np.uint8), connectivity=4)[0] == 2
    for foot in ((63, 232), (130, 242), (202, 232)):
        assert (out[foot[1] - 4 : foot[1] + 5, foot[0] - 6 : foot[0] + 7] == 1).any()


def test_a_leg_keeps_its_square_foot():
    """椅子腿：两条边不许收成一个尖。"""
    view = np.zeros((300, 300), np.int32)
    cv2.rectangle(view, (40, 40), (260, 90), 1, -1)
    for x in (70, 220):
        cv2.rectangle(view, (x, 90), (x + 12, 250), 1, -1)
    out = O.redraw(view.astype(np.int64), np.arange(2), np.array([0.0, 9.0]), np.zeros(view.shape))
    for x in (70, 220):
        assert (out[244, x - 4 : x + 17] == 1).sum() >= 9 and (out[256:, x - 4 : x + 17] == 0).all()


def test_moved_pixels_take_after_their_new_owner():
    before, now = np.zeros((20, 40), np.int64), np.zeros((20, 40), np.int64)
    before[:, 20:], now[:, 24:] = 1, 1
    color = np.where(before == 1, 0.9, 0.1)
    (out,) = O.carried(before != now, now, color)
    assert (out[now == 0] == 0.1).all() and (out[now == 1] == 0.9).all()


def test_line_drawings_are_recognised():
    paper = np.full((400, 400, 3), (246, 240, 226), np.uint8)
    for k in range(5):
        cv2.circle(paper, (200, 200), 30 + 34 * k, (20, 50, 120), 5, cv2.LINE_AA)
    shade = np.repeat(np.repeat(np.linspace(30, 230, 200).astype(np.uint8)[None, :, None], 200, 0), 3, 2)
    assert O.inked(srgb_to_oklab(paper.astype(np.float32) / 255)) and not O.inked(srgb_to_oklab(shade.astype(np.float32) / 255))
    assert not O.inked(np.full((40, 40, 3), 0.5))
    ball = np.full((200, 200, 3), (150, 190, 220), np.uint8)  # 只有两种颜色的大块不是线稿
    cv2.circle(ball, (100, 100), 60, (205, 60, 50), -1, cv2.LINE_AA)
    assert not O.inked(srgb_to_oklab(ball.astype(np.float32) / 255))


# ---------- 一样东西里面 ----------


def test_an_eye_in_two_tones_is_one_circle():
    """眼白分成亮暗两块，合起来是一个圆：先当一个整体画，外面那一圈没有接缝。"""
    rough = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (240, 240)).astype(np.float32), (0, 0), 2.5)
    rough *= 3.0 / np.abs(rough).max()
    yy, xx = np.mgrid[:240, :240].astype(np.float32)
    eye = np.hypot(xx - 120, yy - 120) - 60 + rough < 0
    labels = np.zeros((240, 240), np.int64)
    labels[eye] = np.where((yy - xx + rough)[eye] > 10, 2, 1)
    whose = np.zeros(3, np.int64)
    unit = O.units(labels, whose)
    assert unit[1] == unit[2] != unit[0]
    out = O.inner(labels, whose, 1.5, np.zeros(labels.shape), 10)
    ys, xs = np.nonzero(out > 0)
    far = np.hypot(xs - xs.mean(), ys - ys.mean()).max()
    assert far < math.sqrt(len(xs) / math.pi) + 1.5 and set(np.unique(out)) == {0, 1, 2}


def test_inner_shapes_never_leave_their_thing():
    noise = np.random.default_rng(8)
    labels = np.kron(noise.integers(0, 6, (12, 14)), np.ones((18, 18), np.int64))
    whose = np.array([0, 0, 0, 1, 1, 1])
    out = O.inner(labels, whose, 2.0, np.zeros(labels.shape), 30)
    assert np.array_equal(whose[out], whose[labels])


# ---------- 接进照草稿画 ----------

W, H = 480, 360


def _photo():
    """天空前面一个毛边的红色大圆，里面有深红的条纹、贴边一条虚边。"""
    rng = np.random.default_rng(2)
    rough = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 4.0)
    rough *= 6.0 / np.abs(rough).max()
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    ball = np.hypot(xx - 240, yy - 180) - 120 + rough < 0
    image = np.full((H, W, 3), (150, 190, 220), np.uint8)
    image[ball] = (205, 60, 50)
    for k in range(6):
        image[ball & (np.abs(xx - 150 - 36 * k) < 7) & (np.abs(yy - 180) < 70)] = (90, 20, 24)
    return np.clip(image + rng.normal(0, 2, image.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def scene():
    image = _photo()
    ring = [[240 + 122 * np.cos(t), 180 + 122 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
    plan = {"w": W, "h": H, "things": [
        {"name": "天空", "color": "#96bedc", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [W, 0], [W, H], [0, H]]]},
        {"name": "球", "color": "#cd3c32", "fill": "auto", "kind": "smooth", "polys": [ring]}]}
    out = stage3.extract(srgb_to_oklab(image.astype(np.float32) / 255.0), [], {"preset": "flat"}, display_size=(W, H), source_rgb=image)
    return {**out, "sketch": K.check(plan)}


def _drawn(scene, **params):
    full = parse_params({"preset": "flat", "sketch": 1, **params})
    return stage3.draw(scene, {key: full[key] for key in stage3.DRAW_KEYS})


def test_bold_drawing_has_fewer_points_and_keeps_stripes(scene):
    plain, bold = _drawn(scene, sk_bold=0), _drawn(scene)
    count = [out["illustration_stats"]["shape_anchors"] for out in (plain, bold)]
    assert count[1] < 0.8 * count[0]
    shapes = bold["previews"]["shapes"].astype(int)
    row = shapes[180, 140:345]
    dark = (row.sum(axis=1) < 260).astype(int)
    assert np.count_nonzero(np.diff(dark) == 1) + dark[0] == 6  # 六道条纹都在
    # 球画成了圆
    ball = shapes[..., 0] > shapes[..., 2] + 20
    ys, xs = np.nonzero(ball)
    assert np.hypot(xs - xs.mean(), ys - ys.mean()).max() < math.sqrt(len(xs) / math.pi) + 2.5
    assert bold["svg_text"] == _drawn(scene)["svg_text"]


def test_small_patches_are_weighed_by_size_contrast_and_hue():
    """一张脸上：小片的影子并掉；一样大、色味不同的嘴唇留着；外形边上里外掺出来的一条并掉。"""
    skin, shade, lips, sky = (222, 178, 150), (196, 156, 131), (205, 130, 122), (90, 140, 200)
    image = np.full((300, 400, 3), sky, np.uint8)
    cells = np.zeros((300, 400), np.int64)
    parts = [("face", skin), ("shade", shade), ("lips", lips), ("rim", tuple((np.array(skin) + sky) // 2))]
    masks = {"face": np.zeros((300, 400), bool)}
    masks["face"][60:240, 80:320] = True
    for name, box in (("shade", np.s_[100:112, 140:172]), ("lips", np.s_[190:202, 180:212]), ("rim", np.s_[80:220, 80:86])):
        masks[name] = np.zeros((300, 400), bool)
        masks[name][box] = True
    for k, (name, color) in enumerate(parts, start=1):
        image[masks[name]], cells[masks[name]] = color, k
    lab = srgb_to_oklab(image.astype(np.float32) / 255.0)
    pieces, _spots = K._sorted_out(masks["face"], lab, cells, np.full((300, 400), 3.0), 400, 0.0, 1.0)
    face, shaded, mouth, rim = (int(np.bincount(pieces[masks[name] & (cells == k)]).argmax()) for k, (name, _color) in enumerate(parts, start=1))
    assert shaded == face == rim != mouth
    apart, _spots = K._sorted_out(masks["face"], lab, cells, np.full((300, 400), 3.0), 400, 0.0, 0.0)
    assert int(apart.max()) == 4  # 不重画的时候边缘清楚的都留着


def test_zero_switches_it_off(scene, monkeypatch):
    def never(*_args, **_more):
        raise AssertionError("sk_bold=0 不该重画")

    for name in ("redraw", "inner", "carried"):
        monkeypatch.setattr(O, name, never)
    assert _drawn(scene, sk_bold=0)["svg_text"].startswith("<svg")
    with pytest.raises(AssertionError):
        _drawn(scene)
    monkeypatch.setattr(O, "inked", lambda _lab: True)  # 线稿：开着也不重画
    assert _drawn(scene)["svg_text"] == _drawn(scene, sk_bold=0)["svg_text"]


def test_parameter_is_checked_and_belongs_to_the_drawing_layer():
    assert parse_params({"preset": "flat"})["sk_bold"] == 1.0 and "sk_bold" in stage3.DRAW_KEYS
    assert parse_params({"preset": "flat", "sk_bold": 9})["sk_bold"] == K.SKETCH_RANGES["sk_bold"][1]
