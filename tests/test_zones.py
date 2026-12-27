"""分区（S-18，stage3/zones.py）：虚实层、贴线的格子、照颜色分区接着并、认东西、排远近。小合成图。"""

import cv2
import numpy as np
import pytest

from color_space import srgb_to_oklab
from stage3 import cues, zones


def _seen(rgb, sharp=True, sal=0.3):
    """一张小图 → 判断用的几张图。"""
    height, width = rgb.shape[:2]
    scene = {"lab": srgb_to_oklab(rgb.astype(np.float32) / 255.0), "saliency": np.full((height, width), sal, np.float32), "measured": [],
             "work_size": {"width": width, "height": height}}
    if sharp:
        scene["sharp"] = zones.sharp(rgb, (width, height))
    return zones.maps(scene)


def _grain(shape, sigma, amount, seed=0):
    out = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=shape).astype(np.float32), (0, 0), sigma)
    return amount * out / out.std()


def _two_grounds():
    """左右两半颜色一样，左边对着焦（细节多）、右边虚了。"""
    image = np.full((240, 360), 128.0, np.float32)
    image[:, :180] += _grain((240, 180), 0.8, 16.0)
    image[:, 180:] += _grain((240, 180), 9.0, 5.0, 1)
    return np.repeat(np.clip(image, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


# ---------- 虚实层 ----------


def test_sharp_layer_tells_focus_from_blur_and_ignores_brightness():
    rgb = _two_grounds()
    deep = zones.sharp(rgb, (360, 240)).astype(np.float32)
    assert deep.shape == (120, 180, zones.SHARP + 1)
    left, right = deep[20:100, 15:70].mean(axis=(0, 1)), deep[20:100, 110:165].mean(axis=(0, 1))
    assert left[0] > right[0] + 1.0 and left[5] > right[5] + 1.0  # 最细的一层，和看得窄的那一层
    dim = zones.sharp((rgb * 0.5).astype(np.uint8), (360, 240)).astype(np.float32)  # 曝光减半：几乎不变
    assert np.abs(dim[20:100, 15:70].mean(axis=(0, 1)) - left).max() < 0.35
    same = zones.sharp(rgb.astype(np.float32) / 255.0, (360, 240)).astype(np.float32)
    assert np.allclose(same, deep, atol=2e-2)


def test_sharp_layer_accepts_any_size():
    for shape, size in (((9, 7), (7, 9)), ((40, 2000), (896, 18)), ((300, 200), (200, 300))):
        out = zones.sharp(np.full((*shape, 3), 90, np.uint8), size)
        assert out.shape == ((size[1] + 1) // 2, (size[0] + 1) // 2, zones.SHARP + 1) and np.isfinite(out.astype(np.float32)).all()


def test_two_grounds_of_one_colour_are_told_apart_only_by_the_sharp_layer():
    labels = np.zeros((240, 360), np.int64)
    labels[:, 180:] = 1
    with_layer, without = (zones.Graph(labels, _seen(_two_grounds(), sharp)).apart(0, 1) for sharp in (True, False))
    assert with_layer > 0.9 and with_layer > without + 0.15


# ---------- 判断用的图 ----------


def test_zone_map_drops_light_and_keeps_hue():
    """同一件红衣服的亮面和暗面，分区图上是一个颜色；红和绿差得很远。"""
    lab = srgb_to_oklab(np.array([[[0.80, 0.25, 0.22], [0.44, 0.14, 0.12], [0.20, 0.60, 0.30]]], np.float32))
    red, dark, green = zones.zone_map(lab)[0]
    assert np.abs(red - dark).max() < 0.35 < np.abs(red - green).max()
    tint = zones.tint(lab)[0]
    assert np.hypot(*(tint[0] - tint[1])) < 0.05 < 0.3 < np.hypot(*(tint[0] - tint[2]))


def test_cells_follow_lines_and_fill_the_picture():
    rgb = np.full((120, 160, 3), (200, 80, 60), np.uint8)
    rgb[:, 83:] = (60, 90, 200)
    seen = _seen(rgb)
    cells = zones.grid(seen["edge"], seen["thin"])
    assert cells.min() == 0 and len(np.unique(cells)) == cells.max() + 1 and 200 < cells.max() < 700
    left, right = np.unique(cells[:, :82]), np.unique(cells[:, 84:])
    assert not np.intersect1d(left, right).size  # 没有一格横跨分界（差一个像素不算）


def test_pairs_and_means():
    labels = np.array([[0, 0, 1], [0, 2, 1]])
    a, b, length, on = zones.pairs(labels, np.where(labels == 1, 1.0, 0.0))
    assert list(zip(a.tolist(), b.tolist(), length.tolist())) == [(0, 1, 1), (0, 2, 2), (1, 2, 1)] and on.tolist() == [1.0, 0.0, 1.0]
    area, mean = zones.means(labels, np.dstack([labels, labels * 2.0]))
    assert area.tolist() == [3, 2, 1] and mean.tolist() == [[0, 0], [1, 2], [2, 4]]


# ---------- 并块 ----------


def _stripes():
    """左边一块布，亮的一条挨着暗的一条（同一个红）；右边是蓝的。"""
    rgb = np.full((160, 240, 3), (198, 62, 52), np.uint8)
    labels = np.zeros((160, 240), np.int64)
    rgb[:, 60:120], labels[:, 60:120] = (180, 55, 46), 1
    rgb[:, 120:], labels[:, 120:] = (60, 90, 200), 2
    return cv2.GaussianBlur(rgb, (0, 0), 1.0), labels


def test_same_zone_is_merged_and_another_colour_is_not():
    rgb, labels = _stripes()
    seen = _seen(rgb)
    out = zones.refine(labels, seen, 1.0)
    assert out[80, 20] == out[80, 90] != out[80, 200]
    held = zones.refine(labels, seen, 1.0, side=np.array([0, 1, 1]))  # 不同边的不许并
    assert held[80, 20] != held[80, 90]
    firm = zones.refine(labels, seen, np.array([0.0, 1.0, 1.0]))  # 不许动的那块不动
    assert firm[80, 20] != firm[80, 90]
    assert np.array_equal(labels, _stripes()[1])


def test_higher_level_never_leaves_more_blocks():
    dice = np.random.default_rng(4)
    labels = np.kron(np.arange(48).reshape(6, 8), np.ones((20, 20), np.int64))
    rgb = dice.integers(90, 170, (48, 3)).astype(np.uint8)[labels]
    seen = _seen(rgb)
    counts = [int(zones.refine(labels, seen, level).max()) + 1 for level in (0.2, 0.6, 1.0, 1.6, 2.5)]
    assert counts == sorted(counts, reverse=True) and counts[0] > counts[-1]


def test_merging_keeps_the_same_books_as_a_fresh_start():
    """并过几次之后的累计量，和照现在的分块从头量一遍一样。"""
    dice = np.random.default_rng(7)
    labels = np.kron(np.arange(30).reshape(5, 6), np.ones((24, 24), np.int64))
    seen = _seen(np.clip(dice.integers(40, 215, (30, 3))[labels] + dice.normal(0, 6, (*labels.shape, 3)), 0, 255).astype(np.uint8))
    graph = zones.Graph(labels, seen)
    for keep, gone in ((0, 1), (0, 6), (13, 14), (13, 20)):
        graph.unite(keep, gone)
    name = graph.names()
    fresh = zones.Graph(name[labels], seen)
    for i in (0, 13, 7, 25):
        for j in graph.near[i]:
            if graph.alive[i] and graph.alive[j]:
                p, q = int(name[i]), int(name[j])
                assert graph.near[i][j][:3] == pytest.approx(fresh.near[p][q][:3]) and graph.area[i] == fresh.area[p]
                assert graph.deep[i] == pytest.approx(fresh.deep[p]) and graph.mean[i] == pytest.approx(fresh.mean[p])


def test_clues_are_the_ones_odds_uses():
    rgb, labels = _stripes()
    table = cues.table(labels, _seen(rgb)["base"], None)
    track, given = cues.Tracker(table), (0, 1, 160.0, 30.0, 90.0, 0.04)
    z = cues.BIAS + sum(w * x for w, x in zip(cues.WEIGHTS, track.clues(*given)))
    assert len(track.clues(*given)) == len(cues.NAMES) and track.odds(*given) == pytest.approx(1.0 / (1.0 + np.exp(-z)))
    assert len(zones.WEIGHTS) == len(cues.NAMES) + zones.SHARP


# ---------- 认东西、排远近 ----------


def test_light_and_shade_of_one_thing_are_one_family():
    rgb = np.full((160, 240, 3), (90, 150, 210), np.uint8)
    labels = np.zeros((160, 240), np.int64)
    rgb[40:120, 60:120], labels[40:120, 60:120] = (205, 60, 50), 1
    rgb[40:120, 120:150], labels[40:120, 120:150] = (140, 40, 34), 2
    kin = zones.family(labels, _seen(rgb))
    assert kin[1] == kin[2] != kin[0]


def test_far_things_come_first_and_the_ground_stays_behind_the_subject():
    labels = np.zeros((100, 100), np.int64)
    labels[30:70, 30:70], labels[45:55, 45:55] = 1, 2
    sal = np.where(labels == 0, 0.1, 0.6).astype(np.float32)
    thing = zones.far_to_near(labels, np.arange(3), sal)
    assert thing.tolist() == [0, 1, 2]
    labels[80:90, 80:90] = 3  # 背景里的一小片：单看大小排在很前面，说了是背景就在主角后面
    assert zones.far_to_near(labels, np.arange(4), sal, np.array([False, True, True, False])).tolist() == [0, 2, 3, 1]
