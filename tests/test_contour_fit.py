"""轮廓规整的新拟合（S-1，stage3/contour.py）：直的画直、尖角留住、弯的用长弧，交汇点不留缝。小合成图，几秒内跑完。"""

import math

import cv2
import numpy as np
import pytest

from stage3 import contour as C
from stage3.arcs import ARC_DEFAULTS
from stage3.arcs import fit_arc, planar_map
from stage3.regularize import REG_DEFAULTS as GEO_DEFAULTS
from stage3.regularize import crossing_arcs

OPTS = {**ARC_DEFAULTS, **GEO_DEFAULTS, "geo_scale": 6.0, "geo_thin": 1.2, "geo_ease": 0.8}


def _fit(labels: np.ndarray, **extra):
    """标签图 → (平面图, 拟合好的弧, 交汇点, 统计)，显示像素 = 标签像素。"""
    labels = np.asarray(labels, np.int32)
    pm = planar_map(labels)
    size = (labels.shape[1], labels.shape[0])
    opts = {**OPTS, "geo_scale": OPTS["geo_scale"] * 1024.0 / max(size), **extra}
    fitted, jxy, info = C.outline(pm, labels, (1.0, 1.0), size, opts, lambda arc: fit_arc(arc, 1.5, (1.0, 1.0), opts))
    return pm, fitted, jxy, info


def _polygon(size, *shapes) -> np.ndarray:
    """按次序把多边形填进标签图：第 k 个的标签是 k + 1。"""
    out = np.zeros((size[1], size[0]), np.uint8)
    for k, points in enumerate(shapes, 1):
        cv2.fillPoly(out, [np.round(np.asarray(points, float) * 16).astype(np.int32).reshape(-1, 1, 2)], k, lineType=cv2.LINE_8, shift=4)
    return out.astype(np.int32)


def _points(fit, step: float = 1.0) -> np.ndarray:
    """沿拟合好的弧密密取点。"""
    out, last = [np.asarray(fit["start"], float)[None]], np.asarray(fit["start"], float)
    for seg in fit["segs"]:
        end = np.asarray(seg["p"], float)
        t = np.linspace(0, 1, max(3, int(np.hypot(*(end - last)) / step)))[1:, None]
        if seg["op"] == "L":
            out.append(last + t * (end - last))
        else:
            a, b = np.asarray(seg["h1"], float), np.asarray(seg["h2"], float)
            out.append((1 - t) ** 3 * last + 3 * t * (1 - t) ** 2 * a + 3 * t * t * (1 - t) * b + t**3 * end)
        last = end
    return np.vstack(out)


def _around(pm, fitted, label: int) -> list[dict]:
    return [fit for arc, fit in zip(pm["arcs"], fitted) if label in (arc["left"], arc["right"])]


def test_tilted_pane_keeps_four_straight_sides_and_sharp_corners():
    """斜着的窗格（插画里的光斑）：四条直边、四个尖角，角的位置误差不到 1.5 像素。"""
    truth = np.array([(150, 60), (330, 54), (230, 230), (50, 236)], float)
    pm, fitted, _jxy, info = _fit(_polygon((400, 300), truth))
    (fit,) = _around(pm, fitted, 1)
    assert [seg["op"] for seg in fit["segs"]] == ["L"] * 4
    corners = np.array([fit["start"]] + [seg["p"] for seg in fit["segs"][:-1]])
    assert np.hypot(*(truth[:, None] - corners[None]).transpose(2, 0, 1)).min(axis=1).max() < 1.5
    assert info["fallback"] == 0 and info["unsafe"] == 0


def test_rounded_corner_in_the_labels_does_not_bend_the_sides():
    """角在标签图上被磨圆了几个像素：边仍是直的，角仍是尖的。"""
    truth = np.array([(60, 60), (340, 60), (340, 240), (60, 240)], float)
    mask = _polygon((400, 300), truth).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    pm, fitted, _jxy, _info = _fit(mask)
    (fit,) = _around(pm, fitted, 1)
    long_sides = [seg for seg in fit["segs"] if seg["op"] == "L"]
    assert len(long_sides) >= 4
    pts = _points(fit)
    for axis, value in ((1, 60), (0, 340), (1, 240), (0, 60)):
        side = pts[np.abs(pts[:, axis] - value) < 6]
        inner = side[(side[:, 1 - axis] > 90) & (side[:, 1 - axis] < 210)]
        assert np.abs(inner[:, axis] - value).max() < 1.5


def test_ellipse_is_a_few_long_arcs_close_to_the_truth():
    """椭圆桌面：不超过 6 段弧，离真椭圆不到 1.5 像素。"""
    labels = np.zeros((300, 400), np.uint8)
    cv2.ellipse(labels, (200, 150), (150, 60), 0, 0, 360, 1, -1)
    pm, fitted, _jxy, _info = _fit(labels)
    (fit,) = _around(pm, fitted, 1)
    assert len(fit["segs"]) <= 6
    x, y = (_points(fit) - (200, 150)).T
    gap = np.abs(np.hypot(x / 150, y / 60) - 1.0) / np.hypot(x / 150**2, y / 60**2) * np.hypot(x / 150, y / 60)
    assert gap.max() < 1.5


def test_straight_edge_runs_through_the_junctions_on_it():
    """桌沿被三条桌腿的顶端碰到：几截都落在同一条直线上，端点正好在交汇点上。"""
    legs = [[(x, 150), (x + 24, 150), (x + 24, 300), (x, 300)] for x in (70, 180, 290)]
    pm, fitted, jxy, _info = _fit(_polygon((400, 300), [(0, 60), (400, 60), (400, 150), (0, 150)], *legs))
    edge = [fit for arc, fit in zip(pm["arcs"], fitted) if 1 in (arc["left"], arc["right"]) and min(arc["left"], arc["right"]) >= 0
            and np.abs(arc["pts"][:, 1] - 150).max() < 4]
    assert len(edge) == 7  # 四截露在外面，三截压着桌腿
    pts = np.vstack([_points(fit) for fit in edge])
    assert pts[:, 1].std() < 0.05
    assert all(seg["op"] == "L" for fit in edge for seg in fit["segs"])


@pytest.mark.parametrize("seed", [0, 1])
def test_arcs_meet_exactly_and_do_not_cross_on_a_busy_map(seed):
    """杂乱的分区图：每条弧的两端正好在交汇点上，没有交叉，闭合的弧首尾相接。"""
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(size=(180, 240)).astype(np.float32), (0, 0), 7.0)
    labels = np.digitize(noise, np.quantile(noise, [0.25, 0.5, 0.75])).astype(np.int32)
    pm, fitted, jxy, info = _fit(labels)
    for arc, fit in zip(pm["arcs"], fitted):
        if arc["closed"]:
            assert fit["segs"][-1]["p"] == pytest.approx(fit["start"])
        else:
            assert fit["start"] == pytest.approx(jxy[arc["start"]].tolist())
            assert fit["segs"][-1]["p"] == pytest.approx(jxy[arc["end"]].tolist())
    assert info["unsafe"] == 0
    assert not crossing_arcs(pm, fitted, None, False)


def test_one_pixel_and_hairline_regions_survive():
    """一两个像素的小块、一像素宽的细线不出错。"""
    labels = np.zeros((60, 80), np.int32)
    labels[10, 10] = 1
    labels[20:22, 30:32] = 2
    labels[40, 5:70] = 3
    _pm, fitted, _jxy, _info = _fit(labels)
    assert all(fit["segs"] for fit in fitted)


def test_hook_at_the_end_is_straightened_and_real_curves_are_left_alone():
    """直边在画布边上的最后几个像素拐一下：拉直；整段都是弯的不动。"""
    x = np.arange(0, 141.0)
    hooked = np.stack([x, np.where(x > 133, 50 - 0.9 * (x - 133), 50.0)], axis=1)
    tol = np.full(len(x), 6.0)
    out = C._unhook(hooked, tol)
    assert np.abs(out[:, 1] - 50).max() < 0.2 and out[-1, 0] == pytest.approx(140, abs=0.2)
    arc = np.stack([100 * np.cos(x / 90), 100 * np.sin(x / 90)], axis=1)
    np.testing.assert_allclose(C._unhook(arc, np.full(len(x), 2.0)), arc)


def test_skeleton_separates_straight_from_curved():
    """直线接圆弧：直的一段标成直线，方向准；圆弧不会被标成直线。"""
    line = np.stack([np.arange(0, 100.0), np.zeros(100)], axis=1)
    turn = np.linspace(-math.pi / 2, math.pi / 2, 120)
    arc = np.stack([100 + 50 * np.cos(turn), 50 + 50 * np.sin(turn)], axis=1)
    pieces = C.skeleton(np.vstack([line, arc]), np.full(220, 2.0))
    assert pieces[0]["line"] and abs(pieces[0]["d0"][1]) < 0.03
    assert pieces[0]["b"] == pytest.approx(100, abs=12)
    assert not any(item["line"] for item in pieces[1:])


def test_covering_costs_match_a_plain_loop():
    """一批终点一起算的代价，与逐个终点单独算的一致。"""
    rng = np.random.default_rng(4)
    P = np.cumsum(rng.normal(0.4, 0.6, (300, 2)), axis=0)
    tol = rng.uniform(1.5, 4.0, 300)
    ends = np.array([12, 20, 41, 42, 90, 180, 299])
    batch = C._covers(P, tol, 10, ends)
    single = [C._covers(P, tol, 10, ends[k : k + 1])[0] for k in range(len(ends))]
    assert [[(kind, round(cost, 9)) for cost, kind, _p in item] for item in batch] == [
        [(kind, round(cost, 9)) for cost, kind, _p in item] for item in single]
    assert any(batch)
