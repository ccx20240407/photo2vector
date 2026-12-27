"""轮廓重画（S-18，stage3/silhouette.py）：一条边怎么取舍，整幅图怎么让，里面的块怎么合。小合成图。"""

import math

import cv2
import numpy as np

from color_space import srgb_to_oklab
from stage3 import silhouette as O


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
