"""几何规整（D-3）：圆、方、对齐、概括尺度、细结构保护、T 形交汇 G1，以及安全不变量。"""

import math

import cv2
import numpy as np
import pytest

from stage3 import arcs as A
from stage3 import paperstack as ps
from stage3 import regularize as R

GROUND = (255, 0, 255)


def _partition(labels: np.ndarray, saliency=None) -> dict:
    count = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    colors = [f"#{(70 * i + 30) % 256:02x}{(150 * i + 60) % 256:02x}{(40 * i + 200) % 256:02x}" for i in range(count)]
    return {
        "labels": labels.astype(np.int32),
        "area": area,
        "saliency": np.asarray(saliency if saliency is not None else [0.0] * count, np.float32),
        "chroma": np.zeros(count, np.float32),
        "hex": colors,
    }


def _scale_for(px: float, size: int) -> float:
    """想要 px 像素的概括尺度时，在边长 size 的画布上 geo_scale 该取多少（geo_scale 按长边 1024 计）。"""
    return px * 1024.0 / size


def _jitter_polygon(points: np.ndarray, size, seed: int, amp: float = 1.2) -> np.ndarray:
    """沿多边形法向加一点随机抖动再填充：模拟分块边界的毛刺，同时保持一个单连通区域。"""
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float64)
    nxt = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    normal = np.stack((nxt[:, 1], -nxt[:, 0]), axis=1)
    normal /= np.maximum(np.hypot(normal[:, 0], normal[:, 1])[:, None], 1e-9)
    noise = np.convolve(rng.normal(0.0, amp, len(pts)), np.ones(3) / 3.0, mode="same")
    jittered = pts + normal * noise[:, None]
    labels = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(labels, [np.round(jittered * 16).astype(np.int32).reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=4)
    return labels.astype(np.int32)


def _sample(commands, step=0.5) -> np.ndarray:
    from stage3.edge_routing import _flatten

    return _flatten(commands, step).astype(np.float64)


def _build(labels, size, geo_px, **extra):
    opts = {"geo_scale": _scale_for(geo_px, max(size)), **extra}
    return A.build_shapes(_partition(labels), 2.8, size, opts)


def test_noisy_circle_becomes_circle_with_few_arcs():
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    labels = _jitter_polygon(np.stack((100 + 60 * np.cos(t), 100 + 60 * np.sin(t)), axis=1), (200, 200), 1)
    _s, _g, _st, arcs = _build(labels, (200, 200), 3.0)
    loop = [arc for arc in arcs["arcs"] if arc["closed"]]
    assert len(loop) == 1
    loop = loop[0]
    assert loop["primitive"] == "circle"
    assert set(loop["kinds"]) == {"arc"}
    assert 3 <= len(loop["kinds"]) <= 5
    pts = _sample(loop["commands"])
    sol, *_ = np.linalg.lstsq(np.column_stack((pts, np.ones(len(pts)))), -(pts * pts).sum(axis=1), rcond=None)
    centre = -0.5 * sol[:2]
    radius = np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1])
    assert radius.max() - radius.min() < 0.1  # 几乎是正圆
    assert abs(radius.mean() - 60.0) < 1.0 and np.hypot(*(centre - 100.0)) < 1.0


def test_curve_mode_fits_a_quarter_arc_and_preserves_an_l_corner():
    angle = np.linspace(0, 0.5 * np.pi, 52)
    samples = np.stack((22 * np.cos(angle), 22 * np.sin(angle)), axis=1)
    fitter = R.SpanFitter({**R.REG_DEFAULTS, "geo_curved": True})
    pieces = fitter.fit(samples, np.full(len(samples), 1.2))
    assert len(pieces) == 1 and pieces[0]["kind"] == "C"
    assert R._cubic_dist(samples, pieces[0]).max() < 0.8

    side = np.arange(22, dtype=np.float64)
    points = np.column_stack((np.r_[side, np.full(21, 21.0)], np.r_[np.zeros(22), side[1:]]))
    corners = A._corners(points, False, 8, 70.0)
    verified = R._persistent_corners(points, corners, False, 8, 70.0)
    assert np.flatnonzero(verified).tolist() == [21]
    theta = np.linspace(0, 2.0 * np.pi, 48, endpoint=False)
    ring = np.column_stack((12 * np.cos(theta), 12 * np.sin(theta)))
    broad_turns = A._corners(ring, True, 13, 70.0)
    assert broad_turns.any()
    assert not R._persistent_corners(ring, broad_turns, True, 13, 70.0).any()


def test_curve_mode_keeps_a_smooth_closed_seam_and_coverage():
    y, x = np.mgrid[:100, :100]
    labels = (((x - 50) / 26)**2 + ((y - 50) / 18)**2 < 1).astype(np.int32)
    shapes, _, _, arcs = _build(labels, (100, 100), 2.0, geo_curved=True, geo_whole=False)
    [loop] = [arc for arc in arcs["arcs"] if arc["closed"]]
    cmds = loop["commands"]
    assert cmds[1]["op"] == "C" and cmds[-2]["op"] == "C"
    start = np.asarray(cmds[0]["p"])
    into = start - np.asarray(cmds[-2]["h2"])
    out = np.asarray(cmds[1]["h1"]) - start
    assert float((into @ out) / (np.linalg.norm(into) * np.linalg.norm(out))) > 0.995

    image = _render(shapes, (100, 100))
    assert not np.any(np.all(image == GROUND, axis=-1))


def test_noisy_square_becomes_four_exact_sides():
    side = np.linspace(0, 100, 50, endpoint=False)
    square = np.concatenate([
        np.stack((50 + side, np.full(50, 50.0)), axis=1),
        np.stack((np.full(50, 150.0), 50 + side), axis=1),
        np.stack((150 - side, np.full(50, 150.0)), axis=1),
        np.stack((np.full(50, 50.0), 150 - side), axis=1),
    ])
    labels = _jitter_polygon(square, (200, 200), 2, amp=0.8)
    _s, _g, _st, arcs = _build(labels, (200, 200), 3.0)
    loop = [arc for arc in arcs["arcs"] if arc["closed"]][0]
    assert loop["kinds"] == ["line"] * 4
    pts = [cmd["p"] for cmd in loop["commands"] if "p" in cmd]
    xs = sorted({round(p[0], 1) for p in pts})
    ys = sorted({round(p[1], 1) for p in pts})
    # 四条边严格水平、竖直，四个角
    assert len(xs) == 2 and len(ys) == 2
    assert abs(xs[0] - 50) < 1.5 and abs(xs[1] - 150) < 1.5


def _tilted(deg: float):
    labels = np.zeros((150, 300), np.int32)
    yy, xx = np.mgrid[:150, :300]
    labels[yy > 75 + math.tan(math.radians(deg)) * (xx - 150)] = 1
    return labels


def _inner_arc(arcs):
    return [arc for arc in arcs["arcs"] if arc["left"] >= 0 and arc["right"] >= 0][0]


def test_tilted_line_snaps_only_when_alignment_on():
    labels = _tilted(1.0)
    _s, _g, _st, on = _build(labels, (300, 150), 4.0, geo_align=True)
    _s, _g, _st, off = _build(labels, (300, 150), 4.0, geo_align=False)
    a = _inner_arc(on)["commands"]
    assert a[0]["p"][1] == a[-1]["p"][1]
    b = _inner_arc(off)["commands"]
    assert abs((b[-1]["p"][1] - b[0]["p"][1]) - 300 * math.tan(math.radians(1.0))) < 1.5


def test_bump_below_scale_removed_and_larger_kept():
    def max_dev(bump_h, bump_w):
        labels = np.zeros((150, 400), np.int32)
        labels[75:, :] = 1
        labels[75 - bump_h : 75, 200 - bump_w // 2 : 200 + bump_w // 2] = 1
        _s, _g, _st, arcs = _build(labels, (400, 150), 4.0)
        pts = _sample(_inner_arc(arcs)["commands"])
        return float(np.abs(pts[:, 1] - 75.0).max())

    assert max_dev(2, 6) < 0.6  # 比尺度小的小鼓包抹平成直线
    assert max_dev(14, 40) > 10.0  # 比尺度大的留下


@pytest.mark.parametrize("curved", [False, True])
def test_thin_bar_survives_default_scale(curved):
    labels = np.zeros((160, 320), np.int32)
    labels[78:82, 20:300] = 1  # 4 像素宽的细条
    labels[82:, :] = 2
    shapes, _g, _st, arcs = A.build_shapes(_partition(labels), 2.8, (320, 160), {"geo_scale": 4.0, "geo_curved": curved})
    bar = [arc for arc in arcs["arcs"] if 1 in (arc["left"], arc["right"])]
    # 细条上下两条边界都还在细条附近，没有交叉，面积大体保住
    pm = A.planar_map(labels)
    fitted = [{"start": arc["commands"][0]["p"], "segs": [c for c in arc["commands"][1:] if c["op"] != "Z"]} for arc in arcs["arcs"]]
    assert not R.crossing_arcs(pm, fitted)
    assert not R.area_violations(pm, labels, fitted, (1.0, 1.0), 0.2)
    for arc in bar:
        pts = _sample(arc["commands"])
        inner = pts[(pts[:, 0] > 30) & (pts[:, 0] < 290)]
        assert (np.abs(inner[:, 1] - 80.0) <= 2.6).all()


def test_t_junction_through_boundary_is_g1():
    labels = np.zeros((240, 400), np.int32)
    yy, xx = np.mgrid[:240, :400]
    # 一条缓弯的长边界（大圆弧），中段下方贴着一小块
    labels[(xx - 200) ** 2 + (yy - 900) ** 2 < 780**2] = 1
    labels[(labels == 1) & ((xx - 200) ** 2 + (yy - 120) ** 2 < 35**2)] = 2
    _s, _g, _st, arcs = _build(labels, (400, 240), 4.0)
    assert arcs["primitives"]["through"] >= 1
    by_id = {arc["id"]: arc for arc in arcs["arcs"]}

    def tangent(arc, at_start):
        cmds = arc["commands"]
        if at_start:
            p0, nxt = np.array(cmds[0]["p"]), cmds[1]
            q = np.array(nxt["h1"] if nxt["op"] == "C" else nxt["p"])
            return (q - p0) / np.linalg.norm(q - p0)
        last, prev = cmds[-1], cmds[-2]
        p1 = np.array(last["p"])
        q = np.array(last["h2"] if last["op"] == "C" else prev["p"])
        return (p1 - q) / np.linalg.norm(p1 - q)

    checked = 0
    for junction in arcs["junctions"]:
        x, y = junction["p"]
        if not (0 < x < 400 and 0 < y < 240) or len(junction["arcs"]) != 3:
            continue
        # 两条 0|1、0|2 的弧在交汇点上切向相同（G1），第三条 1|2 的弧止于此
        through = [by_id[i] for i in junction["arcs"] if 0 in (by_id[i]["left"], by_id[i]["right"])]
        assert len(through) == 2
        dirs = []
        for arc in through:
            at_start = arc["start"] == junction["id"]
            t = tangent(arc, at_start)
            dirs.append(-t if at_start else t)
        cos = float(dirs[0] @ dirs[1])
        assert cos > math.cos(math.radians(1.0)) or cos < -math.cos(math.radians(1.0))
        checked += 1
    assert checked == 2


def _render(shapes, size, skip=None):
    width, height = size
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[:] = GROUND
    for shape in sorted(shapes, key=lambda item: item["z"]):
        if skip is not None and shape["id"] == skip:
            continue
        cnts = [np.round(poly * 8).astype(np.int32).reshape(-1, 1, 2) for poly in ps._polygons(shape["commands"], 0.25)]
        cv2.fillPoly(canvas, cnts, ps._hex_rgb(shape["fill"]).tolist(), lineType=cv2.LINE_8, shift=3)
    return canvas


def test_invariants_on_multi_region_map():
    rng = np.random.default_rng(5)
    small = rng.integers(0, 7, (7, 9))
    labels = cv2.resize(small.astype(np.uint8), (270, 210), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    labels = cv2.medianBlur(labels.astype(np.uint8), 7).astype(np.int32)
    cv2.circle(labels, (130, 100), 25, 7, -1)
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.reshape(210, 270)
    count = int(labels.max()) + 1
    part = _partition(labels, saliency=list(np.linspace(0.0, 0.9, count)))
    size = (324, 252)
    shapes, _g, _st, arcs = A.build_shapes(part, 2.8, size, {"geo_scale": 8.0})
    # 交汇点一致：每条弧的端点逐位等于交汇点
    for junction in arcs["junctions"]:
        for arc_id in junction["arcs"]:
            arc = arcs["arcs"][arc_id]
            if arc["start"] == junction["id"]:
                assert arc["commands"][0]["p"] == junction["p"]
            if arc["end"] == junction["id"]:
                assert arc["commands"][-1]["p"] == junction["p"]
    # 不交叉、面积有界
    pm = A.planar_map(labels)
    fitted = [{"start": arc["commands"][0]["p"], "segs": [c for c in arc["commands"][1:] if c["op"] != "Z"]} for arc in arcs["arcs"]]
    assert not R.crossing_arcs(pm, fitted)
    assert not R.area_violations(pm, labels, fitted, (size[0] / 270, size[1] / 210), 0.2)
    # 没有缝、挪开上层露出的是下层
    canvas = _render(shapes, size)
    assert not np.all(canvas == GROUND, axis=2).any()
    for shape in shapes[1:]:
        lifted = _render(shapes, size, skip=shape["id"])
        assert not np.all(lifted == GROUND, axis=2).any()


def test_zero_scale_is_identical_to_unregularized():
    labels = np.zeros((60, 80), np.int32)
    cv2.circle(labels, (30, 30), 15, 1, -1)
    labels[40:55, 50:75] = 2
    part = _partition(labels)
    plain = A.build_shapes(part, 2.8, (96, 72))
    zero = A.build_shapes(part, 2.8, (96, 72), {"geo_scale": 0.0})
    assert plain[0] == zero[0] and plain[2] == zero[2]
    assert [a["commands"] for a in plain[3]["arcs"]] == [a["commands"] for a in zero[3]["arcs"]]


def test_stage3_parameters():
    import stage3

    assert stage3.DEFAULTS["geo_scale"] > 0 and stage3.DEFAULTS["geo_align"] is True
    params = stage3.parse_params({"geo_scale": "0", "geo_align": "false"})
    assert params["geo_scale"] == 0.0 and params["geo_align"] is False
    assert stage3.parse_params({"geo_scale": 99})["geo_scale"] == 16.0
