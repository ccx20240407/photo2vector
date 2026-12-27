"""主角的剪影（S-18，stage3/figure.py）：圈得出、圈不出、身子、沿剪影切开、背景收成大块。小合成图，不用任何模型。"""

import cv2
import numpy as np

from color_space import srgb_to_oklab
from stage3 import figure, zones

H, W = 300, 400


def _grain(sigma, amount, seed=0, shape=(H, W)):
    out = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=shape).astype(np.float32), (0, 0), sigma)
    return amount * out / out.std()


def _photo(shape, ground=(120, 110, 100), coat=(128, 112, 96)):
    """虚掉的背景前面一个对着焦的东西，颜色和背景差不多。shape：主角在哪。返回 (照片, 显著度)。"""
    image = np.empty((H, W, 3), np.float32)
    image[:] = ground
    image += _grain(14.0, 8.0, 1)[..., None]
    image[shape] = coat
    fur = _grain(0.9, 22.0, 2)[..., None]
    image = np.where(shape[..., None], image + fur, image)
    edge = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    image[edge] *= 0.7
    sal = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 12.0) * 0.6 + 0.1
    return np.clip(image, 0, 255).astype(np.uint8), sal


def _seen(rgb, sal, sharp=True):
    scene = {"lab": srgb_to_oklab(rgb.astype(np.float32) / 255.0), "saliency": sal.astype(np.float32), "measured": [], "work_size": {"width": W, "height": H}}
    if sharp:
        scene["sharp"] = zones.sharp(rgb, (W, H))
    return zones.maps(scene)


def _overlap(a, b):
    return (a & b).sum() / (a | b).sum()


def _disc(center, r):
    yy, xx = np.mgrid[:H, :W]
    return np.hypot(xx - center[0], yy - center[1]) <= r


# ---------- 圈主角 ----------


def test_a_sharp_subject_is_found_on_a_blurred_ground_of_nearly_the_same_colour():
    ball = _disc((200, 150), 70)
    mask = figure.outline(_seen(*_photo(ball)))
    assert mask is not None and mask.dtype == bool and mask.shape == (H, W)
    assert _overlap(mask, ball) > 0.8


def test_the_body_at_the_lower_edge_belongs_to_the_head():
    """人像：头在中间，身子压着画面下边，颜色和头不一样。只看贴不贴边会当成背景。"""
    head, body = _disc((200, 110), 45), np.zeros((H, W), bool)
    body[160:, 120:280] = True
    rgb, sal = _photo(head | body)
    rgb[body] = np.clip(rgb[body].astype(int) - 70, 0, 255).astype(np.uint8)
    mask = figure.outline(_seen(rgb, sal))
    assert mask is not None and mask[200:290, 140:260].mean() > 0.9 and mask[90:130, 180:220].mean() > 0.9


def test_the_body_grows_downwards_ring_by_ring_and_stays():
    """头 → 胸 → 腿，一圈一圈往下认：认到腿的时候，胸不能又忘了。左边一块草地也压着下边，可它还顶着左边，不算。"""
    labels = np.zeros((120, 100), np.int64)
    labels[10:40, 35:65], labels[40:80, 30:70], labels[80:, 30:70], labels[60:, :30] = 1, 2, 3, 4
    labels[70:, 45:55] = 5  # 胸口到下边的一条领带
    links, area = [], np.bincount(labels.ravel()).astype(float)
    a, b, n, _on = zones.pairs(labels, np.zeros(labels.shape))
    links = [(i, j, float(k), 0.95) for i, j, k in zip(a.tolist(), b.tolist(), n.tolist())]
    labels[118:, 30:45] = 2  # 胸也碰到下边一点
    lean = np.array([-3.0, 3.0, -1.5, -1.5, -1.5, -1.5])
    first = figure._cut(lean, area, links)
    assert first.tolist() == [False, True, False, False, False, False]
    assert figure._body(labels, links, area, lean, first).tolist() == [False, True, True, True, False, True]


def test_a_picture_of_nothing_but_texture_has_no_subject():
    rgb = np.repeat(np.clip(120 + _grain(1.5, 40.0, 5), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    assert figure.outline(_seen(rgb, np.full((H, W), 0.4))) is None
    flat = np.full((H, W, 3), 140, np.uint8)
    assert figure.outline(_seen(flat, np.full((H, W), 0.2))) is None


def test_scenes_without_the_sharp_layer_are_drawn_without_a_subject():
    assert figure.outline(_seen(*_photo(_disc((200, 150), 70)), sharp=False)) is None


def test_cutting_prefers_the_real_boundary_over_a_wrong_vote():
    """中间一块被判成背景，可它和四周的主角分不开：跟着邻居走。"""
    lean, area = np.array([3.0, 3.0, -0.4, -3.0]), np.array([900.0, 900.0, 300.0, 5000.0])
    links = [(0, 1, 40.0, 0.1), (0, 2, 50.0, 0.03), (1, 2, 50.0, 0.03), (0, 3, 60.0, 0.95), (1, 3, 60.0, 0.95)]
    assert figure._cut(lean, area, links).tolist() == [True, True, True, False]
    assert figure._cut(-lean, area, links).tolist() == [False, False, False, True]


# ---------- 沿剪影切开 ----------


def _split(fine):
    labels = np.zeros((200, 300), np.int64)
    labels[:, 150:] = 1
    mask = np.zeros((200, 300), bool)
    mask[:, 150:] = True
    mask[60:140, 90:150] = True  # 左边那块里有一片也在剪影里
    return (labels, mask, *figure.along(labels, mask, fine))


def test_a_block_is_cut_where_the_silhouette_crosses_it():
    fine = np.full((200, 300), -5.0, np.float32)
    fine[60:140, 90:] = -3.0  # 切下来的那片确实清楚得多
    labels, mask, out, front = _split(fine)
    assert out.max() == 2 and front.sum() == 2 and np.array_equal(front[out], mask)


def test_a_sliver_that_is_as_blurred_as_the_rest_stays():
    labels, _mask, out, front = _split(np.full((200, 300), -5.0, np.float32))
    assert np.array_equal(out, labels) and front.tolist() == [False, True]


def test_thin_legs_left_outside_come_back_to_the_subject():
    """桌子在剪影里，四条腿落在外面：颜色和地面差得多，又接着桌子。远处不相干的一块、和地面差不多的影子都不算。"""
    labels = np.zeros((200, 300), np.int64)
    labels[60:90, 80:220] = 1
    labels[90:170, 90:96], labels[90:170, 204:210] = 2, 3  # 腿
    labels[90:100, 120:180], labels[20:40, 20:50] = 4, 5  # 影子；远处的灯
    color = np.array([[0.70, 0.0, 0.0], [0.35, 0.05, 0.05], [0.30, 0.04, 0.05], [0.30, 0.04, 0.05], [0.66, 0.0, 0.0], [0.95, 0.0, 0.05]])
    front = np.array([False, True, False, False, False, False])
    assert figure.limbs(labels, front, color[labels].astype(np.float32)).tolist() == [False, True, True, True, False, False]
    assert front.tolist() == [False, True, False, False, False, False]  # 传进来的不改


# ---------- 背景收成大块 ----------


def test_the_ground_becomes_a_few_masses_and_the_subject_is_untouched():
    dice = np.random.default_rng(3)
    labels = np.kron(np.arange(48).reshape(6, 8), np.ones((20, 20), np.int64))
    front = np.zeros(48, bool)
    front[[19, 20, 27, 28]] = True
    light = np.where(np.arange(48) < 24, 0.8, 0.35) + dice.uniform(-0.04, 0.04, 48)  # 上半亮、下半暗
    color = np.stack([light, dice.uniform(-0.02, 0.02, 48), dice.uniform(-0.02, 0.02, 48)], axis=1)
    lab = color[labels].astype(np.float32)
    calm = figure.ground(labels, front, lab, 0.002, least=2)
    outside = np.unique(calm[~front[labels]])
    assert len(outside) == 2 and calm[5, 5] != calm[115, 5]  # 天和地还是两块
    assert len(np.unique(calm[front[labels]])) == 4 and not np.intersect1d(outside, calm[front[labels]]).size
    counts = [len(np.unique(figure.ground(labels, front, lab, stop, least=1))) for stop in (0.0, 1e-5, 1e-4, 1e-3, 1.0)]
    assert counts == sorted(counts, reverse=True) and counts[0] == 48 and counts[-1] == 5


def test_masses_with_a_clear_line_between_them_merge_last():
    labels = np.kron(np.arange(3)[None], np.ones((60, 40), np.int64))
    lab = np.zeros((60, 120, 3), np.float32)
    lab[..., 0] = np.array([0.50, 0.55, 0.61], np.float32)[labels]  # 左边两块的颜色更近
    edge = np.zeros(labels.shape, np.float32)
    edge[:, 38:42] = 1.0  # 可是它们中间有一条清楚的线：桌边、地平线
    front = np.zeros(3, bool)
    plain, lined = (figure.ground(labels, front, lab, 1.0, drawn, least=2) for drawn in (None, edge))
    assert plain[0, 0] == plain[0, 60] != plain[0, 110]
    assert lined[0, 0] != lined[0, 60] == lined[0, 110]


def test_nothing_is_merged_when_everything_is_subject():
    labels = np.kron(np.arange(6).reshape(2, 3), np.ones((10, 10), np.int64))
    out = figure.ground(labels, np.ones(6, bool), np.full((20, 30, 3), 0.5, np.float32), 1.0)
    assert np.array_equal(out, labels)


def test_the_result_is_repeatable():
    seen = _seen(*_photo(_disc((180, 140), 60)))
    assert np.array_equal(figure.outline(seen), figure.outline(seen))


def test_every_measure_has_a_weight():
    assert len(figure.WEIGHTS) == len(figure.NAMES) == 10
